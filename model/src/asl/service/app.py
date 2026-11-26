"""Local ASL inference service: browser frames -> MediaPipe -> training preprocessing -> model -> sign events.

Implements the WebSocket contract of docs/step7_integration_design.md (architecture A):

  GET  /v1/health        200 with model info, or 503 when the checkpoint could not be loaded
  GET  /v1/labels        index -> word
  WS   /v1/sign-stream   one recognition session per connection

Session protocol
  client -> {"type": "start", "frame_width": int, "frame_height": int,
             "settings"?: {"confidence_threshold", "smoothing_window", "smoothing_min_votes", "cooldown_s"}}
  server -> {"type": "ready", "model": {...}, "settings": {...}, ...}
  client -> binary frames: 8-byte little-endian float64 capture time in seconds (strictly increasing)
            followed by one JPEG of exactly frame_width x frame_height
  client -> {"type": "flush"} (classify an open segment) | {"type": "stop"} (flush, then close)
  server -> {"type": "sign", ...} once per detected signing segment; `emitted` is what a UI should show
            {"type": "stats", ...} every ~2 s while frames arrive
            {"type": "error", "code", "message", "fatal"}

Nothing here re-implements preprocessing or post-processing: each frame goes through
`StreamingRecognizer.push_rgb` (MediaPipe Holistic with the training settings, then the exact training
preprocessing at segment end) and the confidence filter / smoothing / cooldown of `configs/inference.yaml`.
A session may only override those post-processing settings, never the model input.

Back-pressure: the service keeps only the newest unprocessed frame (older ones are dropped and counted),
like the threaded webcam capture used in the Step 6 evaluation; it never queues frames without bound.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from asl.config import PROJECT_ROOT, STEP2_CONFIG, load_yaml
from asl.inference import InputError, ModelLoadError, SignEvent, SignRecognizer, StreamingRecognizer
from asl.landmarks.layout import GROUP_INDEX, SLICES

log = logging.getLogger("asl.service")

# Only pages served from this computer may open a session (the signer's own browser).
LOCAL_ORIGIN_PATTERN = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$"
LOCAL_ORIGIN = re.compile(LOCAL_ORIGIN_PATTERN)
MAX_FRAME_BYTES = 3_000_000
MIN_DIM, MAX_DIM = 64, 1920
START_TIMEOUT_S = 10.0
STATS_INTERVAL_S = 2.0
# Session-overridable post-processing settings: (type, min, max). The model input is fixed by the checkpoint.
OVERRIDES = {
    "confidence_threshold": (float, 0.0, 1.0),
    "smoothing_window": (int, 1, 10),
    "smoothing_min_votes": (int, 1, 10),
    "cooldown_s": (float, 0.0, 5.0),
}
POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER = 11, 12
# Median shoulder width / frame width of the training clips (reports/step6/webcam_eval/*/summary.json).
TRAINING_SHOULDER_WIDTH_RATIO = 0.371


# ---------------------------------------------------------------- model loading
@dataclass
class ModelState:
    recognizer: SignRecognizer | None
    settings: dict            # segmentation + post-processing defaults from configs/inference.yaml
    model_dir: Path
    error: str | None = None


def load_model_state(model_dir: Path | str | None = None) -> ModelState:
    """Load the default exported checkpoint exactly as scripts/s6_01_run_inference.py does."""
    cfg = load_yaml(PROJECT_ROOT / "configs" / "inference.yaml")
    md = Path(model_dir) if model_dir else PROJECT_ROOT / os.environ.get("ASL_MODEL_DIR", cfg["model_dir"])
    settings = {**cfg["segmentation"], **cfg["postprocess"]}
    try:
        rec = SignRecognizer.load(md / "best_model.pt", md / "class_mapping.json", load_yaml(STEP2_CONFIG),
                                  load_yaml(PROJECT_ROOT / "configs" / "step3_sequences.yaml"), top_k=cfg["top_k"])
    except ModelLoadError as e:
        log.error("ASL model unavailable: %s", e)
        return ModelState(None, settings, md, str(e))
    return ModelState(rec, settings, md)


def model_info(rec: SignRecognizer) -> dict:
    return {"experiment_id": rec.info.get("experiment_id"), "architecture": rec.info.get("model"),
            "num_classes": len(rec.classes), "window": rec.window, "feature_dim": rec.feature_dim,
            "vocabulary_sha256": rec.info.get("label_mapping_sha256")}


def event_json(ev: SignEvent) -> dict:
    p = ev.prediction
    return {"type": "sign", "segment_id": ev.segment_id, "status": p.status, "label": p.label,
            "confidence": p.confidence, "top_k": [[label, round(float(c), 4)] for label, c in p.top_k[:3]],
            "emitted": ev.emitted, "reason": p.reason, "emit_block_reason": ev.emit_block_reason,
            "start_s": ev.start_s, "end_s": ev.end_s, "frames": ev.frames, "forced_cut": ev.forced,
            "close_reason": ev.close_reason, "classify_ms": ev.classify_ms}


def origin_allowed(origin: str | None) -> bool:
    """Browsers always send Origin on WebSockets: only local pages are accepted. Non-browser clients
    (tests, scripts) send none and are allowed, since the service only listens on 127.0.0.1."""
    if origin is None:
        return True
    extra = {o.strip() for o in os.environ.get("ASL_SERVICE_ALLOWED_ORIGINS", "").split(",") if o.strip()}
    return bool(LOCAL_ORIGIN.match(origin)) or origin in extra


def parse_start(text: str, defaults: dict) -> tuple[int, int, dict]:
    msg = json.loads(text)
    if not isinstance(msg, dict) or msg.get("type") != "start":
        raise ValueError('the first message must be {"type": "start", ...}')
    w, h = msg.get("frame_width"), msg.get("frame_height")
    if not all(isinstance(v, int) and not isinstance(v, bool) and MIN_DIM <= v <= MAX_DIM for v in (w, h)):
        raise ValueError(f"frame_width and frame_height must be integers in [{MIN_DIM}, {MAX_DIM}]")
    settings = dict(defaults)
    overrides = msg.get("settings") or {}
    if not isinstance(overrides, dict):
        raise ValueError("settings must be an object")
    for key, value in overrides.items():
        if key not in OVERRIDES:
            raise ValueError(f"setting {key!r} cannot be overridden (allowed: {sorted(OVERRIDES)})")
        kind, lo, hi = OVERRIDES[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise ValueError(f"setting {key} must be a number in [{lo}, {hi}]")
        if kind is int and value != int(value):
            raise ValueError(f"setting {key} must be an integer")
        settings[key] = kind(value)
    return w, h, settings


# ---------------------------------------------------------------- one recognition session
class Session:
    """Frame decoding + StreamingRecognizer. All methods run on the session's single worker thread, so
    MediaPipe is always created, used and closed on the same thread and never blocks the event loop."""

    def __init__(self, rec: SignRecognizer, width: int, height: int, settings: dict):
        self.sr = StreamingRecognizer(rec, width, height, **settings)
        self.width, self.height = width, height
        self.processed = 0
        self.frame_ms: deque = deque(maxlen=60)
        self.hands: deque = deque(maxlen=60)
        self.shoulder: deque = deque(maxlen=60)

    def process(self, ts: float, jpeg: bytes, seq: int) -> tuple[SignEvent | None, tuple[str, str] | None]:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None, ("bad_frame", "frame is not a decodable JPEG")
        if img.shape[1] != self.width or img.shape[0] != self.height:
            return None, ("bad_size", f"frame is {img.shape[1]}x{img.shape[0]}, session declared "
                                      f"{self.width}x{self.height}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        try:
            ev = self.sr.push_rgb(rgb, ts, seq)
        except InputError as e:
            return None, ("bad_timestamp", str(e))
        self.frame_ms.append(1000.0 * (time.perf_counter() - t0))
        self.processed += 1
        self._observe_last_frame()
        return ev, None

    def _observe_last_frame(self) -> None:
        # Feedback for the signer only (hands visible, framing); read from the frame just pushed.
        frames = self.sr._frames  # noqa: SLF001 - observation only, never changes recognition
        if not frames:
            return
        coords, observed = frames[-1][1], frames[-1][2]
        self.hands.append(bool(observed[GROUP_INDEX["left_hand"]] or observed[GROUP_INDEX["right_hand"]]))
        if observed[GROUP_INDEX["pose"]]:
            p0 = SLICES["pose"].start
            self.shoulder.append(abs(float(coords[p0 + POSE_LEFT_SHOULDER, 0] - coords[p0 + POSE_RIGHT_SHOULDER, 0])))

    def flush(self) -> SignEvent | None:
        return self.sr.flush()

    def close(self) -> None:
        self.sr.close()

    def stats(self, fps: float, dropped: int) -> dict:
        return {"type": "stats", "fps_processed": round(fps, 1), "frames_processed": self.processed,
                "frames_dropped": dropped,
                "frame_ms_median": round(float(np.median(self.frame_ms)), 1) if self.frame_ms else None,
                "hands_visible": round(sum(self.hands) / len(self.hands), 2) if self.hands else 0.0,
                "segment_open": self.sr._active_start is not None,  # noqa: SLF001 - observation only
                "shoulder_width_ratio": round(float(np.median(self.shoulder)), 3) if self.shoulder else None,
                "training_shoulder_width_ratio": TRAINING_SHOULDER_WIDTH_RATIO}


# ---------------------------------------------------------------- app
def create_app(model_dir: Path | str | None = None, *, state: ModelState | None = None,
               keep_latest_only: bool = True) -> FastAPI:
    """`keep_latest_only=False` queues every frame (deterministic replay in tests); live use keeps only
    the newest unprocessed frame."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = state if state is not None else await asyncio.to_thread(load_model_state, model_dir)
        yield

    app = FastAPI(title="Signcall ASL inference", version="1", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL_ORIGIN_PATTERN, allow_methods=["GET"])

    @app.get("/v1/health")
    async def health():
        st: ModelState = app.state.model
        if st.recognizer is None:
            return JSONResponse({"status": "model_unavailable", "error": st.error, "model_dir": str(st.model_dir)},
                                status_code=503)
        return {"status": "ok", "model": model_info(st.recognizer), "settings": st.settings}

    @app.get("/v1/labels")
    async def labels():
        st: ModelState = app.state.model
        if st.recognizer is None:
            return JSONResponse({"error": st.error}, status_code=503)
        return {"labels": {str(i): c for i, c in enumerate(st.recognizer.classes)}}

    @app.websocket("/v1/sign-stream")
    async def sign_stream(ws: WebSocket):
        if not origin_allowed(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await ws.accept()
        st: ModelState = app.state.model
        if st.recognizer is None:
            await ws.send_json({"type": "error", "code": "model_unavailable", "message": st.error, "fatal": True})
            await ws.close(code=1011)
            return
        try:
            text = await asyncio.wait_for(ws.receive_text(), START_TIMEOUT_S)
            width, height, settings = parse_start(text, st.settings)
        except WebSocketDisconnect:
            return
        except (asyncio.TimeoutError, KeyError, ValueError, TypeError) as e:
            await ws.send_json({"type": "error", "code": "bad_start", "message": str(e) or type(e).__name__,
                                "fatal": True})
            await ws.close(code=1008)
            return

        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asl-session")
        try:
            session = await loop.run_in_executor(executor, Session, st.recognizer, width, height, settings)
        except ValueError as e:  # invalid segmentation settings
            executor.shutdown(wait=False)
            await ws.send_json({"type": "error", "code": "bad_start", "message": str(e), "fatal": True})
            await ws.close(code=1008)
            return
        await ws.send_json({"type": "ready", "model": model_info(st.recognizer), "settings": settings,
                            "frame_width": width, "frame_height": height, "keep_latest_only": keep_latest_only})

        pending: deque = deque(maxlen=1 if keep_latest_only else None)
        wake = asyncio.Event()
        flags = {"flush": False, "stop": False, "dropped": 0}

        async def worker() -> None:
            window_start, window_count = time.monotonic(), 0
            while True:
                await wake.wait()
                wake.clear()
                while pending:
                    ts, jpeg, seq = pending.popleft()
                    try:
                        ev, err = await loop.run_in_executor(executor, session.process, ts, jpeg, seq)
                    except Exception as e:  # never let one bad frame end the session
                        log.exception("frame processing failed")
                        ev, err = None, ("inference_failed", f"{type(e).__name__}: {e}")
                    if err:
                        await ws.send_json({"type": "error", "code": err[0], "message": err[1], "fatal": False})
                    else:
                        window_count += 1
                    if ev is not None:
                        await ws.send_json(event_json(ev))
                    now = time.monotonic()
                    if now - window_start >= STATS_INTERVAL_S:
                        await ws.send_json(session.stats(window_count / (now - window_start), flags["dropped"]))
                        window_start, window_count = now, 0
                if flags["flush"]:
                    flags["flush"] = False
                    ev = await loop.run_in_executor(executor, session.flush)
                    if ev is not None:
                        await ws.send_json(event_json(ev))
                if flags["stop"]:
                    return

        worker_task = asyncio.create_task(worker())
        seq = 0
        try:
            while not worker_task.done():
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data, text = msg.get("bytes"), msg.get("text")
                if data is not None:
                    if len(data) <= 8 or len(data) > MAX_FRAME_BYTES:
                        await ws.send_json({"type": "error", "code": "bad_frame", "fatal": False,
                                            "message": f"frame must be 8 timestamp bytes + a JPEG of at most {MAX_FRAME_BYTES} bytes"})
                        continue
                    (ts,) = struct.unpack_from("<d", data)
                    if not math.isfinite(ts):
                        await ws.send_json({"type": "error", "code": "bad_timestamp", "message": "timestamp is not finite",
                                            "fatal": False})
                        continue
                    if keep_latest_only and pending:
                        flags["dropped"] += 1
                    pending.append((ts, bytes(data[8:]), seq))
                    seq += 1
                    wake.set()
                elif text is not None:
                    try:
                        command = json.loads(text).get("type")
                    except (ValueError, AttributeError):
                        command = None
                    if command in ("flush", "stop"):
                        flags["flush"] = True
                        flags["stop"] = command == "stop"
                        wake.set()
                        if flags["stop"]:
                            await worker_task
                            await ws.close(code=1000)
                            break
                    else:
                        await ws.send_json({"type": "error", "code": "bad_message", "fatal": False,
                                            "message": 'expected {"type": "flush"} or {"type": "stop"}'})
        except (WebSocketDisconnect, RuntimeError):
            pass  # client went away
        finally:
            if not worker_task.done():
                worker_task.cancel()
            try:
                await worker_task
            except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                pass
            except Exception:
                log.exception("ASL session worker failed")
            await loop.run_in_executor(executor, session.close)
            executor.shutdown(wait=False)

    return app


app = create_app()
