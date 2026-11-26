"""Contract tests for the local ASL inference service (src/asl/service/app.py).

Model-dependent tests use the real exported checkpoint named by configs/inference.yaml. As in
tests/test_default_model.py, they skip when the git-ignored weights are absent, unless
ASL_REQUIRE_MODEL_ARTIFACTS=1 (then they fail).

The parity test replays a recorded live webcam session (real MediaPipe landmarks of signer S01, session 5b,
recorded with threshold 0 and cooldown 0) through the WebSocket service. Only MediaPipe is replaced, by the
recorded per-frame landmarks; JPEG transport, timestamps, segmentation, training preprocessing, model and
post-processing all run for real and must reproduce the recorded events. Nothing is written to reports/.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import asl.service.app as service
from asl.config import PROJECT_ROOT
from asl.inference import SignRecognizer, StreamingRecognizer
from asl.service.app import ModelState, create_app, load_model_state

SESSION = PROJECT_ROOT / "reports" / "step6" / "webcam_eval" / "20261020T063812Z_camera_S01"
REQUIRE_ENV = "ASL_REQUIRE_MODEL_ARTIFACTS"


def _skip_or_fail(msg: str):
    if os.environ.get(REQUIRE_ENV, "") == "1":
        pytest.fail(msg)
    pytest.skip(f"{msg}; source-only mode (set {REQUIRE_ENV}=1 to require it)")


@pytest.fixture(scope="module")
def state() -> ModelState:
    st = load_model_state()
    if st.recognizer is None:
        _skip_or_fail(f"default model not loadable: {st.error}")
    return st


@pytest.fixture(scope="module")
def recording():
    path = SESSION / "landmarks.npz"
    if not path.is_file():
        _skip_or_fail(f"recorded webcam session missing: {path}")
    d = np.load(path, allow_pickle=False)
    events = [json.loads(line) for line in (SESSION / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {k: d[k] for k in d.files}, events


def _jpeg(width: int, height: int, value: int = 128) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


def _frame(ts: float, jpeg: bytes) -> bytes:
    return struct.pack("<d", ts) + jpeg


def _drain(ws) -> list[dict]:
    """Read messages until the server closes the socket."""
    out = []
    while True:
        try:
            out.append(ws.receive_json())
        except WebSocketDisconnect:
            return out


def _replay(state, recording, monkeypatch, settings: dict, capture_shapes: list | None = None) -> list[dict]:
    lm, _ = recording
    w, h = int(lm["width"]), int(lm["height"])

    def recorded_push_rgb(self, frame_rgb, t, seq=None):
        # MediaPipe replaced by the recorded landmarks of frame `seq`; everything after it is real.
        assert frame_rgb.shape == (self.height, self.width, 3)
        return self.push(t, lm["coords"][seq], lm["observed"][seq], lm["pose_vis"][seq], seq)

    monkeypatch.setattr(StreamingRecognizer, "push_rgb", recorded_push_rgb)
    if capture_shapes is not None:
        original = SignRecognizer.predict_features

        def spy(self, x):
            a = np.asarray(x)
            capture_shapes.append((a.shape, a.dtype))
            return original(self, x)

        monkeypatch.setattr(SignRecognizer, "predict_features", spy)

    jpeg = _jpeg(w, h)
    app = create_app(state=state, keep_latest_only=False)  # deterministic: every frame processed
    with TestClient(app) as client, client.websocket_connect("/v1/sign-stream") as ws:
        ws.send_json({"type": "start", "frame_width": w, "frame_height": h, "settings": settings})
        ready = ws.receive_json()
        assert ready["type"] == "ready", ready
        for t in lm["t"]:
            ws.send_bytes(_frame(float(t), jpeg))
        ws.send_json({"type": "stop"})
        messages = _drain(ws)
    errors = [m for m in messages if m["type"] == "error"]
    assert not errors, errors[:3]
    return [m for m in messages if m["type"] == "sign"]


# ---------------------------------------------------------------- model + health
def test_health_reports_the_real_default_checkpoint(state):
    with TestClient(create_app(state=state)) as client:
        r = client.get("/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == {"experiment_id": "hands_pose_w30_bilstm_e100_s3", "architecture": "bilstm",
                                 "num_classes": 100, "window": 30, "feature_dim": 261,
                                 "vocabulary_sha256": state.recognizer.info["label_mapping_sha256"]}
        # post-processing defaults come from configs/inference.yaml unchanged
        assert body["settings"]["confidence_threshold"] == 0.0
        assert body["settings"]["cooldown_s"] == 0.5
        labels = client.get("/v1/labels").json()["labels"]
        assert len(labels) == 100 and labels["0"] == "africa"


def test_service_loads_model_at_startup_when_not_injected():
    with TestClient(create_app()) as client:
        r = client.get("/v1/health")
    if r.status_code == 503:
        _skip_or_fail(f"default model not loadable: {r.json()}")
    assert r.json()["model"]["experiment_id"] == "hands_pose_w30_bilstm_e100_s3"


# ---------------------------------------------------------------- parity with the recorded live session
def test_replay_through_service_reproduces_recorded_live_events(state, recording, monkeypatch):
    shapes: list = []
    events = _replay(state, recording, monkeypatch, {"confidence_threshold": 0.0, "cooldown_s": 0.0}, shapes)
    _, recorded = recording
    assert len(events) == len(recorded) > 0
    for got, want in zip(events, recorded):
        assert got["status"] == want["status"]
        assert got["label"] == want["label"]
        assert got["emitted"] == want["emitted"]
        assert got["start_s"] == pytest.approx(want["start_s"], abs=1e-9)
        assert got["end_s"] == pytest.approx(want["end_s"], abs=1e-9)
        assert got["frames"] == want["frames"]
        if want["confidence"] is not None:
            assert got["confidence"] == pytest.approx(want["confidence"], abs=1e-5)
    # every classified segment reached the model as exactly [window, feature_dim] float32
    assert shapes and all(s == ((30, 261), np.dtype("float32")) for s in shapes)


def test_confidence_threshold_blocks_low_confidence_predictions(state, recording, monkeypatch):
    threshold = 0.57  # reports/step6/calibration_hands_pose_w30_bilstm_e100_s3.json (validation, 80 % precision)
    events = _replay(state, recording, monkeypatch, {"confidence_threshold": threshold, "cooldown_s": 0.0})
    scored = [e for e in events if e["confidence"] is not None]
    low = [e for e in scored if e["confidence"] < threshold]
    high = [e for e in scored if e["confidence"] >= threshold]
    assert low and high
    assert all(e["status"] == "low_confidence" and e["emitted"] is None for e in low)
    assert all(e["emitted"] == e["label"] for e in high)


def test_configured_cooldown_suppresses_duplicate_emissions(state, recording, monkeypatch):
    without = _replay(state, recording, monkeypatch, {"confidence_threshold": 0.0, "cooldown_s": 0.0})
    with_default = _replay(state, recording, monkeypatch, {})  # configs/inference.yaml: cooldown_s 0.5
    assert len(with_default) == len(without)
    suppressed = [e for e in with_default if e["emit_block_reason"] == "cooldown_suppressed"]
    assert suppressed, "this session contains back-to-back segments the cooldown should suppress"
    assert all(e["emitted"] is None for e in suppressed)
    emitted = lambda evs: [e for e in evs if e["emitted"] is not None]  # noqa: E731
    assert len(emitted(with_default)) == len(emitted(without)) - len(suppressed)


# ---------------------------------------------------------------- real JPEG + MediaPipe path
def test_real_jpeg_frames_run_through_mediapipe_without_hands(state, monkeypatch):
    monkeypatch.setattr(service, "STATS_INTERVAL_S", 0.0)  # stats after every frame
    w, h = 640, 360
    jpeg = _jpeg(w, h, 90)
    with TestClient(create_app(state=state, keep_latest_only=False)) as client, \
            client.websocket_connect("/v1/sign-stream", headers={"origin": "https://localhost:3000"}) as ws:
        ws.send_json({"type": "start", "frame_width": w, "frame_height": h})
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["settings"]["cooldown_s"] == 0.5
        for i in range(20):
            ws.send_bytes(_frame(i / 30.0, jpeg))
        ws.send_json({"type": "stop"})
        messages = _drain(ws)
    assert not [m for m in messages if m["type"] in ("error", "sign")]
    stats = [m for m in messages if m["type"] == "stats"]
    assert stats[-1]["frames_processed"] == 20
    assert stats[-1]["hands_visible"] == 0.0 and stats[-1]["segment_open"] is False


def _next(ws, kind: str) -> dict:
    """Next message of one type, skipping the per-frame stats this test turns on."""
    while True:
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg


def test_bad_frames_are_reported_and_the_session_continues(state, monkeypatch):
    monkeypatch.setattr(service, "STATS_INTERVAL_S", 0.0)
    w, h = 320, 240
    with TestClient(create_app(state=state, keep_latest_only=False)) as client, \
            client.websocket_connect("/v1/sign-stream") as ws:
        ws.send_json({"type": "start", "frame_width": w, "frame_height": h})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x00" * 8)                          # no JPEG
        assert _next(ws, "error")["code"] == "bad_frame"
        ws.send_bytes(_frame(1.0, b"not a jpeg"))
        assert _next(ws, "error")["code"] == "bad_frame"
        ws.send_bytes(_frame(1.1, _jpeg(640, 360)))          # wrong size
        assert _next(ws, "error")["code"] == "bad_size"
        ws.send_bytes(_frame(2.0, _jpeg(w, h)))
        while (stats := _next(ws, "stats"))["frames_processed"] < 1:
            pass                                             # stats sent after the rejected frames
        assert stats["frames_processed"] == 1
        ws.send_bytes(_frame(1.5, _jpeg(w, h)))              # time going backwards
        err = _next(ws, "error")
        assert err["code"] == "bad_timestamp" and err["fatal"] is False
        ws.send_bytes(_frame(2.1, _jpeg(w, h)))
        while (stats := _next(ws, "stats"))["frames_processed"] < 2:
            pass
        assert stats["frames_processed"] == 2
        ws.send_json({"type": "stop"})
        assert not [m for m in _drain(ws) if m["type"] == "error"]


# ---------------------------------------------------------------- session setup errors
def test_non_local_browser_origin_is_refused(state):
    with TestClient(create_app(state=state)) as client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/v1/sign-stream", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_json()
        assert exc.value.code == 1008


@pytest.mark.parametrize("start", [
    {"type": "hello"},
    {"type": "start", "frame_width": 10, "frame_height": 360},
    {"type": "start", "frame_width": 640, "frame_height": 360, "settings": {"window": 45}},
    {"type": "start", "frame_width": 640, "frame_height": 360, "settings": {"confidence_threshold": 2}},
])
def test_invalid_start_is_fatal(state, start):
    with TestClient(create_app(state=state)) as client, client.websocket_connect("/v1/sign-stream") as ws:
        ws.send_json(start)
        msg = ws.receive_json()
        assert msg["code"] == "bad_start" and msg["fatal"] is True


def test_missing_model_gives_503_and_a_fatal_session_error(tmp_path):
    st = ModelState(None, {}, tmp_path, "not found: best_model.pt")
    with TestClient(create_app(state=st)) as client:
        assert client.get("/v1/health").status_code == 503
        with client.websocket_connect("/v1/sign-stream") as ws:
            msg = ws.receive_json()
            assert msg["code"] == "model_unavailable" and msg["fatal"] is True
