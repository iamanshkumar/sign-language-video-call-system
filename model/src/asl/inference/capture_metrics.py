"""Capture instrumentation (Phase B5): frame metadata, frame accounting, FPS and stage-timing statistics.

Measurement only: nothing here changes which frames are processed or how they are recognised. Shared by
scripts/s6_03_webcam_eval.py (live sessions) and scripts/ev_02_capture_diagnostics.py (recorded sessions).

Clocks: every timestamp `t*` is seconds on time.monotonic() relative to the source's start (never wall clock);
every duration `*_ms` is milliseconds from time.perf_counter() differences.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

INSTRUMENTATION_VERSION = 1
MIN_FPS_FRAMES = 10          # fewer frames in the window -> FPS is reported as unavailable
MIN_FPS_SPAN_S = 1.0         # shorter window -> FPS unavailable
MIN_PERCENTILE_SAMPLES = 20  # fewer samples -> p90/p95 not reported
TIMESTAMP_SOURCES = ("app_arrival_monotonic", "video_pts")


@dataclass(frozen=True)
class FrameInfo:
    """Metadata of one frame returned to the processing loop.

    seq: capture sequence number, 1-based and strictly increasing within one source (threaded: counted by the
    reader thread for every frame the driver delivered; unthreaded: every blocking read; video replay: frame
    position in the clip). t_arrival: when the application received the frame (s, monotonic, source time base),
    or the clip's own time for video replay - see timestamp_source. skipped_before: frames received after the
    previously returned frame and replaced before this one was read (threaded overwrites / replay frames
    already due); 0 when the path cannot skip (unthreaded reads block, so every received frame is returned);
    None only if unknown. read_wait_ms: how long read() blocked waiting for a frame newer than the last one.
    convert_ms: BGR->RGB conversion inside read(). driver_pos_msec: cv2.CAP_PROP_POS_MSEC as reported by
    the driver, only when it is a positive finite number (unvalidated; None otherwise - never invented)."""
    seq: int
    t_arrival: float
    timestamp_source: str
    skipped_before: int | None
    read_wait_ms: float | None
    convert_ms: float | None
    driver_pos_msec: float | None = None


def driver_timestamp(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


# ---------------------------------------------------------------- statistics
def timing_summary(samples, unit: str = "ms") -> dict:
    """n, mean, median, min, max, and p90/p95 when there are enough samples. Missing samples (None/NaN) are
    counted separately, never treated as zero."""
    vals = [float(x) for x in samples if x is not None and not (isinstance(x, float) and math.isnan(x))]
    out = {"unit": unit, "n": len(vals), "missing": len(list(samples)) - len(vals)}
    if not vals:
        return {**out, "mean": None, "median": None, "min": None, "max": None, "p90": None, "p95": None}
    a = np.asarray(vals)
    enough = len(a) >= MIN_PERCENTILE_SAMPLES
    return {**out, "mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max()), "p90": float(np.percentile(a, 90)) if enough else None,
            "p95": float(np.percentile(a, 95)) if enough else None}


def steady_window(processed_t, warmup_s: float) -> tuple[float, float] | None:
    """Measurement window [first processed frame + warmup_s, last processed frame] (None if empty)."""
    t = np.asarray(processed_t, float)
    if len(t) == 0:
        return None
    lo, hi = float(t[0]) + warmup_s, float(t[-1])
    return (lo, hi) if hi > lo else None


def rate_in_window(times, window) -> dict:
    """Mean rate of events (frames) inside the window: (n - 1) / (t_last - t_first) over the times that fall in
    it, plus the median-interval rate 1 / median(diff) for comparison. Unavailable (None, with a reason) if fewer
    than MIN_FPS_FRAMES frames or a span below MIN_FPS_SPAN_S."""
    if window is None:
        return {"fps_mean": None, "fps_median_interval": None, "frames": 0, "span_s": None, "reason": "no window"}
    t = np.asarray(times, float)
    t = t[(t >= window[0]) & (t <= window[1])]
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    if len(t) < MIN_FPS_FRAMES or span < MIN_FPS_SPAN_S:
        return {"fps_mean": None, "fps_median_interval": None, "frames": int(len(t)), "span_s": span,
                "reason": f"insufficient data (need >= {MIN_FPS_FRAMES} frames over >= {MIN_FPS_SPAN_S} s)"}
    d = np.diff(t)
    return {"fps_mean": (len(t) - 1) / span, "fps_median_interval": float(1.0 / np.median(d)),
            "frames": int(len(t)), "span_s": span, "reason": None}


def inferred_gaps(times, window=None) -> dict:
    """INFERRED missing frame periods from timestamp gaps: for each interval, round(gap / median gap) - 1 frames
    (>= 0). Not observed drops: a gap can be a camera stall, a driver drop or exposure change."""
    t = np.asarray(times, float)
    if window is not None:
        t = t[(t >= window[0]) & (t <= window[1])]
    if len(t) < 3:
        return {"gap_frames": None, "intervals_over_1_5x_median": None, "median_interval_ms": None}
    d = np.diff(t)
    med = float(np.median(d))
    return {"gap_frames": int(np.maximum(np.round(d / med) - 1, 0).sum()),
            "intervals_over_1_5x_median": int((d > 1.5 * med).sum()), "median_interval_ms": 1000 * med}


# ---------------------------------------------------------------- frame accounting
def frame_accounting(processed_seq, skipped_before, frames_received: int | None, threaded: bool | None,
                     source_kind: str) -> dict:
    """Counters with exact definitions (see EVALUATION_RELIABILITY_AUDIT.md §15) and consistency checks.

    frames_received: frames the application received from the driver (threaded: reader-thread reads;
    unthreaded: blocking reads; replay: clip frames up to the last processed one).
    frames_processed: frames returned by read() and processed by the loop.
    frames_skipped_before_processing: sum of skipped_before over processed frames (observed).
    frames_overwritten: the same count for a threaded camera (frames replaced in the reader before being read);
    0 for an unthreaded camera; None for other sources. It is the same frames, not an addition.
    frames_unconsumed_at_end: received after the last processed frame (still pending at shutdown).
    driver_drops: always None - OpenCV VideoCapture does not expose frames the driver never delivered.
    Identity (when frames_received is known): received = processed + skipped + unconsumed."""
    seq = [int(s) for s in processed_seq]
    sk = list(skipped_before)
    known = all(s is not None for s in sk)
    skipped = int(sum(sk)) if known else None
    problems = []
    if any(b <= a for a, b in zip(seq, seq[1:])):
        problems.append("sequence numbers not strictly increasing")
    if known and seq:
        expected = [seq[0] - 1] + [b - a - 1 for a, b in zip(seq, seq[1:])]
        if sk != expected:
            problems.append("skipped_before disagrees with sequence-number gaps")
    if any(s is not None and s < 0 for s in sk):
        problems.append("negative skipped_before")
    unconsumed = None
    if frames_received is not None and seq:
        unconsumed = frames_received - seq[-1]
        if unconsumed < 0:
            problems.append("frames_received is smaller than the last processed sequence number")
        if frames_received < len(seq):
            problems.append("frames_received < frames_processed")
        if known and frames_received != len(seq) + skipped + unconsumed:
            problems.append("received != processed + skipped + unconsumed")
    camera = source_kind == "camera"
    return {"frames_received": frames_received, "frames_processed": len(seq),
            "frames_skipped_before_processing": skipped,
            "frames_overwritten": (skipped if threaded else 0) if camera and known else None,
            "frames_unconsumed_at_end": unconsumed, "driver_drops": None,
            "driver_drops_note": "not observable through OpenCV VideoCapture",
            "sequence_first": seq[0] if seq else None, "sequence_last": seq[-1] if seq else None,
            "consistent": not problems, "problems": problems}


def capture_report(*, source_kind: str, threaded: bool | None, requested: dict | None, reported_fps,
                   processed_t, processed_seq, skipped_before, received_arrivals, frames_received: int | None,
                   timestamp_source: str, warmup_s: float, stage_ms: dict, segment_ms: dict | None = None) -> dict:
    """The session-level capture block written to summary.json (same window for capture and processing FPS)."""
    window = steady_window(processed_t, warmup_s)
    proc = rate_in_window(processed_t, window)
    if received_arrivals is not None:
        cap = rate_in_window(received_arrivals, window)
        cap_basis = ("arrival times of every frame received by the reader thread" if source_kind == "camera"
                     else "presentation times of every clip frame consumed")
        gaps = inferred_gaps(received_arrivals, window)
    else:
        cap = {"fps_mean": None, "fps_median_interval": None, "frames": None, "span_s": None,
               "reason": "not separately observable for this capture path (unthreaded camera: every read blocks, "
                         "so received frames = processed frames)"}
        cap_basis = "unavailable for this capture path"
        gaps = inferred_gaps(processed_t, window)
    return {
        "instrumentation_version": INSTRUMENTATION_VERSION, "source_kind": source_kind,
        "capture_implementation": ("threaded_reader" if threaded else "blocking_read") if source_kind == "camera" else source_kind,
        "timestamp_source": timestamp_source, "duration_clock": "time.perf_counter (ms)",
        "timestamp_clock": "time.monotonic, seconds since source start" if timestamp_source == "app_arrival_monotonic" else "clip presentation time (s)",
        "requested": requested, "driver_reported_fps": reported_fps,
        "requested_fps_note": ("requested: value passed to cap.set (an accepted call may not be applied); "
                               "driver_reported_fps: OpenCV CAP_PROP_FPS, not an echo of the request. "
                               "Reported values only, never a measurement: see capture_fps and processing_fps"),
        "measurement_window": {"warmup_s": warmup_s, "start_s": window[0] if window else None,
                               "end_s": window[1] if window else None,
                               "definition": "first processed frame + warmup_s .. last processed frame; capture and "
                                             "processing rates use the same window"},
        "capture_fps": {**cap, "basis": cap_basis, "represents": "frames delivered to the application (not a driver capture rate)"},
        "processing_fps": {**proc, "basis": "timestamps of processed frames"},
        "inferred_timestamp_gaps": {**gaps, "kind": "inferred, not observed drops"},
        "frame_accounting": frame_accounting(processed_seq, skipped_before, frames_received, threaded, source_kind),
        "stage_timing_per_frame": {k: timing_summary(v) for k, v in stage_ms.items()},
        "stage_timing_per_segment": {k: timing_summary(v) for k, v in (segment_ms or {}).items()},
        "timing_window": "per-frame timings exclude frames before the measurement window (warm-up)",
    }
