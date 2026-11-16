"""Phase B5: capture instrumentation, frame accounting, FPS and stage timing (synthetic; no camera)."""
import hashlib
import importlib.util
import math
import queue
import time
from pathlib import Path

import numpy as np
import pytest

from asl.config import PROJECT_ROOT
from asl.inference.capture_metrics import (FrameInfo, capture_report, driver_timestamp, frame_accounting,
                                           inferred_gaps, rate_in_window, steady_window, timing_summary)
from asl.inference.evaluation import CameraSource


class FakeCap:
    """Unthreaded-friendly fake: n frames, optional driver timestamps."""

    def __init__(self, n=5, pos_msec=None):
        self.n, self.i, self.pos = n, 0, pos_msec

    def set(self, *a):
        return True

    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.pos(self.i) if self.pos else 0.0
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        self.i += 1
        return (self.i <= self.n), np.zeros((4, 4, 3), np.uint8)

    def release(self):
        pass


class QueueCap(FakeCap):
    """Threaded test double: read() blocks until the test releases a frame (deterministic overwrites)."""

    def __init__(self):
        super().__init__(n=10 ** 9)
        self.q = queue.Queue()
        self.first = True

    def read(self):
        if self.first:                      # the constructor's first read
            self.first = False
            return True, np.zeros((4, 4, 3), np.uint8)
        item = self.q.get()
        return (item is not None), np.zeros((4, 4, 3), np.uint8)


def _wait(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.002)
    assert cond()


# ---------------------------------------------------------------- frame capture
def test_unthreaded_sequence_and_counts():
    src = CameraSource(0, capture=FakeCap(5))
    infos = []
    while True:
        ok, rgb, t, info = src.read_info()
        if not ok:
            break
        infos.append(info)
    assert [i.seq for i in infos] == [1, 2, 3, 4, 5] and all(i.skipped_before == 0 for i in infos)
    assert src.captured == 5 and src.dropped is None and src.arrivals is None
    assert all(i.timestamp_source == "app_arrival_monotonic" and i.driver_pos_msec is None for i in infos)
    assert all(i.read_wait_ms >= 0 and i.convert_ms >= 0 for i in infos)
    ts = [i.t_arrival for i in infos]
    assert ts == sorted(ts)
    acc = frame_accounting([i.seq for i in infos], [i.skipped_before for i in infos], src.captured, False, "camera")
    assert acc["consistent"] and acc["frames_overwritten"] == 0 and acc["frames_unconsumed_at_end"] == 0
    assert acc["driver_drops"] is None


def test_read_keeps_its_three_value_signature():
    src = CameraSource(0, capture=FakeCap(2))
    ok, rgb, t = src.read()
    assert ok and src.last_info.seq == 1


def test_driver_timestamps_only_when_reported():
    assert driver_timestamp(0.0) is None and driver_timestamp(float("nan")) is None and driver_timestamp(-1) is None
    assert driver_timestamp("x") is None and driver_timestamp(33.3) == 33.3
    src = CameraSource(0, capture=FakeCap(3, pos_msec=lambda i: 33.3 * i))
    _, _, _, info = src.read_info()
    assert info.driver_pos_msec == pytest.approx(33.3) and info.timestamp_source == "app_arrival_monotonic"


def test_threaded_overwrites_are_counted_exactly():
    cap = QueueCap()
    src = CameraSource(0, capture=cap, threaded=True)
    ok, _, _, a = src.read_info()                               # the constructor's frame (seq 1)
    assert ok and (a.seq, a.skipped_before) == (1, 0)
    for _ in range(3):
        cap.q.put(1)
    _wait(lambda: src.captured == 4)
    ok, _, _, b = src.read_info()                               # newest: seq 4, seqs 2 and 3 overwritten
    assert (b.seq, b.skipped_before) == (4, 2) and src.dropped == 2
    cap.q.put(1)
    _wait(lambda: src.captured == 5)
    ok, _, _, c = src.read_info()
    assert (c.seq, c.skipped_before) == (5, 0)
    cap.q.put(1)                                                # received but never read
    _wait(lambda: src.captured == 6)
    acc = frame_accounting([1, 4, 5], [0, 2, 0], src.captured, True, "camera")
    assert acc["consistent"] and acc["frames_overwritten"] == 2 and acc["frames_unconsumed_at_end"] == 1
    assert acc["frames_received"] == acc["frames_processed"] + acc["frames_skipped_before_processing"] \
        + acc["frames_unconsumed_at_end"]                       # no double counting
    assert len(src.arrivals) == src.captured and src.arrivals == sorted(src.arrivals)
    cap.q.put(None)                                             # end of stream
    src.close()


def test_threaded_paced_reader_invariants():
    class Paced(FakeCap):
        def read(self):
            time.sleep(0.004)
            self.i += 1
            return (self.i <= self.n), np.zeros((4, 4, 3), np.uint8)

    src = CameraSource(0, capture=Paced(80), threaded=True)
    infos = []
    while True:
        ok, _, _, info = src.read_info()
        if not ok:
            break
        infos.append(info)
        time.sleep(0.012)                                       # slower consumer -> overwrites
    src.close()
    seq = [i.seq for i in infos]
    assert seq == sorted(set(seq)) and sum(i.skipped_before for i in infos) == src.dropped > 0
    acc = frame_accounting(seq, [i.skipped_before for i in infos], src.captured, True, "camera")
    assert acc["consistent"], acc["problems"]


def test_shutdown_and_restart():
    cap = QueueCap()
    src = CameraSource(0, capture=cap, threaded=True)
    src.read_info()
    cap.q.put(None)                                             # let the reader thread finish
    src.close()
    src.close()                                                 # idempotent
    assert not src._thread.is_alive()
    again = CameraSource(0, capture=FakeCap(2))
    assert again.read_info()[3].seq == 1                        # a new session starts at seq 1


def test_video_replay_source_info(tmp_path):
    import av

    path = tmp_path / "clip.mp4"
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=30)
    s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
    for _ in range(30):
        for p in s.encode(av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    from asl.inference.evaluation import VideoReplaySource
    clock = {"t": 0.0}
    src = VideoReplaySource(str(path), clock=lambda: clock["t"], sleep=lambda d: clock.update(t=clock["t"] + d))
    infos = []
    while True:
        ok, _, _, info = src.read_info()
        if not ok:
            break
        infos.append(info)
        clock["t"] += 0.1                                       # 100 ms of processing per frame
    assert all(i.timestamp_source == "video_pts" for i in infos) and infos[0].seq == 1
    acc = frame_accounting([i.seq for i in infos], [i.skipped_before for i in infos], src.captured, None, "video_replay")
    assert acc["consistent"] and acc["frames_skipped_before_processing"] > 0 and acc["frames_overwritten"] is None
    assert len(src.arrivals) == src.captured == 30


# ---------------------------------------------------------------- accounting
def test_accounting_cases():
    ok = frame_accounting(range(1, 11), [0] * 10, 10, True, "camera")
    assert ok["consistent"] and ok["frames_skipped_before_processing"] == 0
    known = frame_accounting([1, 3, 6], [0, 1, 2], 7, True, "camera")
    assert known["consistent"] and known["frames_overwritten"] == 3 and known["frames_unconsumed_at_end"] == 1
    assert not frame_accounting([1, 3], [0, 0], 3, True, "camera")["consistent"]        # gap not explained
    assert "not strictly increasing" in frame_accounting([1, 3, 2], [0, 1, 0], 3, True, "camera")["problems"][0]
    bad = frame_accounting([1, 2, 3], [0, 0, 0], 2, True, "camera")
    assert not bad["consistent"] and any("smaller" in p for p in bad["problems"])
    unknown = frame_accounting([1, 2], [None, None], None, False, "camera")
    assert unknown["frames_skipped_before_processing"] is None and unknown["frames_overwritten"] is None
    assert unknown["driver_drops"] is None and unknown["frames_unconsumed_at_end"] is None
    assert frame_accounting([1, 2], [0, 0], 2, None, "video_replay")["frames_overwritten"] is None


# ---------------------------------------------------------------- timing
def test_timing_summary_and_missing_samples():
    s = timing_summary([1.0, 2.0, None, float("nan"), 3.0])
    assert (s["n"], s["missing"], s["median"], s["unit"]) == (3, 2, 2.0, "ms") and s["p95"] is None
    big = timing_summary(list(range(1, 101)))
    assert big["p95"] == pytest.approx(95.05) and big["mean"] == 50.5
    empty = timing_summary([])
    assert empty["n"] == 0 and empty["median"] is None


def test_warmup_exclusion_and_short_sessions():
    t = [0.0, 0.5, 0.9] + [1.0 + i / 30 for i in range(90)]     # irregular warm-up, then 30 fps
    w = steady_window(t, 1.0)
    assert w == (1.0, t[-1])
    r = rate_in_window(t, w)
    assert r["fps_mean"] == pytest.approx(30.0) and r["frames"] == 90
    assert rate_in_window(t[:5], steady_window(t[:5], 0.1))["fps_mean"] is None                # too short
    assert steady_window([], 1.0) is None and steady_window([0.0, 0.5], 1.0) is None
    assert rate_in_window(t, None)["reason"] == "no window"


# ---------------------------------------------------------------- FPS
def test_capture_fps_excludes_warmup_unlike_legacy_formula():
    arrivals = [0.8 + i / 30 for i in range(300)]               # first frame 0.8 s after t0 (camera warm-up)
    proc = arrivals[::2]                                        # processing every second frame
    w = steady_window(proc, 1.0)
    cap, pr = rate_in_window(arrivals, w), rate_in_window(proc, w)
    assert cap["fps_mean"] == pytest.approx(30.0, abs=0.01) and pr["fps_mean"] == pytest.approx(15.0, abs=0.01)
    legacy = len(arrivals) / proc[-1]                           # the pre-B5 camera_fps_measured formula
    assert legacy < 28.0                                        # biased by the warm-up


def test_unequal_windows_and_irregular_intervals():
    arrivals = [i / 30 for i in range(400)]                     # capture continues after processing stops
    proc = [i / 30 for i in range(0, 200)]
    w = steady_window(proc, 1.0)
    cap = rate_in_window(arrivals, w)
    assert cap["frames"] == len([a for a in arrivals if w[0] <= a <= w[1]])                 # same window only
    irregular = [i / 30 for i in range(60)] + [2.0 + 0.2 + i / 30 for i in range(60)]       # one 0.2 s stall
    r = rate_in_window(irregular, (0.0, irregular[-1]))
    assert r["fps_median_interval"] == pytest.approx(30.0) and r["fps_mean"] < 29.0         # mean sees the stall
    g = inferred_gaps(irregular)
    assert g["gap_frames"] >= 6 and g["intervals_over_1_5x_median"] == 1


def test_requested_fps_is_never_a_measurement():
    arrivals = [i / 24 for i in range(240)]
    rep = capture_report(source_kind="camera", threaded=True, requested={"fps": 30.0}, reported_fps=30.0,
                         processed_t=arrivals, processed_seq=list(range(1, 241)), skipped_before=[0] * 240,
                         received_arrivals=arrivals, frames_received=240, timestamp_source="app_arrival_monotonic",
                         warmup_s=1.0, stage_ms={"loop_ms": [30.0] * 200}, segment_ms={"classify_ms": [2.0]})
    assert rep["requested"] == {"fps": 30.0} and rep["driver_reported_fps"] == 30.0
    assert rep["capture_fps"]["fps_mean"] == pytest.approx(24.0) and "never a measurement" in rep["requested_fps_note"]
    assert rep["frame_accounting"]["consistent"] and rep["capture_implementation"] == "threaded_reader"
    assert rep["stage_timing_per_frame"]["loop_ms"]["median"] == 30.0
    assert rep["stage_timing_per_segment"]["classify_ms"]["n"] == 1
    unthreaded = capture_report(source_kind="camera", threaded=False, requested=None, reported_fps=None,
                                processed_t=arrivals, processed_seq=list(range(1, 241)), skipped_before=[0] * 240,
                                received_arrivals=None, frames_received=240, timestamp_source="app_arrival_monotonic",
                                warmup_s=1.0, stage_ms={})
    assert unthreaded["capture_fps"]["fps_mean"] is None and "not separately observable" in unthreaded["capture_fps"]["reason"]


# ---------------------------------------------------------------- integration
_spec = importlib.util.spec_from_file_location("ti", Path(__file__).with_name("test_inference.py"))
ti = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ti)


@pytest.fixture()
def rec(tmp_path):
    from asl.inference import SignRecognizer
    p, c, _ = ti._export(tmp_path)
    return SignRecognizer.load(p, c, ti.C2, ti.C3)


def test_capture_sequence_reaches_signevent_and_v4(rec, tmp_path):
    """Frames from a threaded source with overwrites: event first_seq / last_seq are the capture seq of the
    segment's first / last frame (gaps preserved), and the v4 record validates."""
    from asl.inference import StreamingRecognizer
    from asl.inference.events import read_events, write_events
    sr = StreamingRecognizer(rec, 640, 480)
    seqs = [1 + 2 * i for i in range(120)]                      # every second capture frame processed
    evs, t = [], 0.0
    for i, (secs, hands) in enumerate([(1.0, False), (1.5, True), (1.5, False)]):
        for _ in range(int(secs * 30)):
            c, o, v = ti._frame(t, hands)
            k = int(round(t * 30))
            e = sr.push(t, c, o, v, seq=seqs[k])
            if e:
                evs.append(e)
            t += 1 / 30
    e = evs[0]
    assert (e.first_seq, e.last_seq) == (seqs[e.first_frame_index], seqs[e.last_frame_index])
    assert e.last_seq - e.first_seq == 2 * (e.frames - 1)
    write_events(tmp_path / "e.jsonl", [(e, e.end_s)], "live_wall_clock")
    back, _ = read_events(tmp_path / "e.jsonl")
    assert back[0][0].first_seq == e.first_seq


HIST = PROJECT_ROOT / "reports" / "step6" / "webcam_eval" / "20261019T084115Z_camera_S01"


@pytest.mark.skipif(not (HIST / "frames.csv").exists(), reason="historical session report not present")
def test_diagnostics_on_a_legacy_session_fabricate_nothing_and_change_nothing():
    spec = importlib.util.spec_from_file_location("ev02", PROJECT_ROOT / "scripts" / "ev_02_capture_diagnostics.py")
    ev02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev02)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HIST.iterdir() if p.is_file()}
    d = ev02.diagnose(HIST)
    assert d["instrumented"] is False and d["observed"]["available"] is False
    assert d["capture_fps"]["fps_mean"] is None and "sequence numbers" in d["unavailable"]
    assert d["processing_fps"]["fps_mean"] == pytest.approx(29.986, abs=0.01)
    assert d["legacy_summary"]["dropped_frames"]["value"] == 28
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HIST.iterdir() if p.is_file()} == before


def test_diagnostics_on_an_instrumented_session(tmp_path):
    """A B5-style session folder (synthetic): accounting recomputed from frames.csv and arrivals.csv."""
    import json

    import pandas as pd
    spec = importlib.util.spec_from_file_location("ev02", PROJECT_ROOT / "scripts" / "ev_02_capture_diagnostics.py")
    ev02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev02)
    arr = [0.6 + i / 30 for i in range(300)]
    seq = list(range(1, 301, 2))
    pd.DataFrame({"t": [arr[s - 1] for s in seq], "seq": seq, "skipped_before": [0] + [1] * (len(seq) - 1),
                  "mediapipe_ms": 28.0, "loop_ms": 60.0}).to_csv(tmp_path / "frames.csv", index=False)
    pd.DataFrame({"seq": range(1, 301), "t_arrival": arr}).to_csv(tmp_path / "arrivals.csv", index=False)
    (tmp_path / "summary.json").write_text(json.dumps({"mode": "camera", "capture": {
        "instrumentation_version": 1, "capture_implementation": "threaded_reader",
        "frame_accounting": {"frames_received": 300}}}))
    d = ev02.diagnose(tmp_path)
    assert d["instrumented"] and d["observed"]["consistent"] and d["observed"]["frames_overwritten"] == 149
    assert d["observed"]["frames_unconsumed_at_end"] == 1 and d["arrival_seq_continuous"]
    assert d["capture_fps"]["fps_mean"] == pytest.approx(30.0) and d["processing_fps"]["fps_mean"] == pytest.approx(15.0, abs=0.1)
