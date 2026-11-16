"""Phase B / B5: capture diagnostics for a recorded session (read-only).

  PYTHONPATH=src .venv/bin/python scripts/ev_02_capture_diagnostics.py --session reports/step6/webcam_eval/<folder>
  PYTHONPATH=src .venv/bin/python scripts/ev_02_capture_diagnostics.py --all-historical [--out <new dir>]

Reads frames.csv, summary.json and (B5 sessions) arrivals.csv; never writes into a session folder. Reports
sequence continuity, observed skipped/overwritten frames, inferred timestamp gaps, processed-frame count, capture
and processing rates over the B5 measurement window, per-stage timing distributions, and what the session's
instrumentation cannot tell. Observed and inferred quantities are kept in separate keys. Sessions recorded before
B5 have no sequence numbers or arrival log: those fields are reported as unavailable, never reconstructed; their
legacy summary values are shown with their known meaning. --out (optional) must be a new directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

from asl.config import PROJECT_ROOT
from asl.inference.capture_metrics import (frame_accounting, inferred_gaps, rate_in_window, steady_window,
                                           timing_summary)

WEBCAM_EVAL = PROJECT_ROOT / "reports" / "step6" / "webcam_eval"
STAGES = ["source_wait_ms", "convert_ms", "mediapipe_ms", "landmarks_ms", "push_ms", "preview_ms", "loop_ms"]


def diagnose(session: Path, warmup_s: float = 1.0) -> dict:
    session = Path(session)
    summ = json.loads((session / "summary.json").read_text())
    frames_file = session / "frames.csv"
    if not frames_file.exists():
        return {"session": session.name, "instrumented": False, "available": False,
                "reason": "no frames.csv (session predates per-frame logging)"}
    fl = pd.read_csv(frames_file)
    t = list(fl["t"])
    cap = summ.get("capture")
    instrumented = cap is not None and "seq" in fl.columns
    window = steady_window(t, warmup_s)
    proc = rate_in_window(t, window)
    steady = fl[fl.t >= window[0]] if window else fl.iloc[0:0]
    out = {"session": session.name, "mode": summ.get("mode"), "instrumented": instrumented,
           "instrumentation_version": (cap or {}).get("instrumentation_version"), "available": True,
           "frames_processed": len(fl), "measurement_window": {"warmup_s": warmup_s, "window": window},
           "processing_fps": proc, "timestamps_monotonic": bool(all(b > a for a, b in zip(t, t[1:]))),
           "inferred_gaps_processed_frames": inferred_gaps(t, window)}
    out["stage_timing_per_frame"] = {c: timing_summary(list(steady[c])) for c in STAGES if c in steady}
    if instrumented:
        arr_file = session / "arrivals.csv"
        received = (cap.get("frame_accounting") or {}).get("frames_received")
        out["observed"] = frame_accounting(list(fl["seq"]), [None if pd.isna(x) else int(x) for x in fl["skipped_before"]],
                                           received, (cap.get("capture_implementation") == "threaded_reader"),
                                           summ.get("mode") or "camera")
        if arr_file.exists():
            arr = pd.read_csv(arr_file)
            out["capture_fps"] = rate_in_window(list(arr.t_arrival), window)
            out["inferred_gaps_received_frames"] = inferred_gaps(list(arr.t_arrival), window)
            out["arrival_seq_continuous"] = bool((arr.seq.diff().dropna() == 1).all())
        else:
            out["capture_fps"] = {"fps_mean": None, "reason": "no arrivals.csv (capture path does not log arrivals)"}
        out["unavailable"] = ["driver_drops (not exposed by OpenCV VideoCapture)"]
    else:
        out["observed"] = {"available": False, "reason": "legacy session: no per-frame sequence numbers"}
        out["capture_fps"] = {"fps_mean": None, "reason": "legacy session: no arrival log; see legacy_summary"}
        out["legacy_summary"] = {
            "dropped_frames": {"value": summ.get("dropped_frames"),
                               "meaning": "threaded: frames overwritten before processing; null/0 when unthreaded "
                                          "(unobservable; sessions before 075328 recorded 0)"},
            "camera_frames_captured": {"value": summ.get("camera_frames_captured"),
                                       "meaning": "frames the reader thread received (threaded only)"},
            "camera_fps_measured": {"value": summ.get("camera_fps_measured"),
                                    "meaning": "captured / last processed t: biased low by camera warm-up"},
            "capture_fps_median": {"value": summ.get("capture_fps_median"),
                                   "meaning": "mislabelled: 1/median processed-frame interval"},
        }
        out["unavailable"] = ["sequence numbers", "per-frame overwrite counts", "arrival times of skipped frames",
                              "per-stage timings other than mediapipe_ms (which included landmark extraction)",
                              "driver_drops"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", action="append", help="session folder (repeatable)")
    g.add_argument("--all-historical", action="store_true", help="every camera session under reports/step6/webcam_eval")
    ap.add_argument("--warmup-s", type=float, default=1.0)
    ap.add_argument("--out", help="optional NEW directory for diagnostics.json")
    args = ap.parse_args()
    sessions = ([PROJECT_ROOT / s for s in args.session] if args.session else
                sorted(p for p in WEBCAM_EVAL.iterdir() if p.is_dir() and "_camera_" in p.name))
    report = {"tool": "scripts/ev_02_capture_diagnostics.py", "warmup_s": args.warmup_s,
              "sessions": [diagnose(s, args.warmup_s) for s in sessions]}
    if args.out:
        spec = importlib.util.spec_from_file_location("ev01", PROJECT_ROOT / "scripts" / "ev_01_replay_compare.py")
        ev01 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev01)
        out = ev01.prepare_out(PROJECT_ROOT / args.out, protected=ev01.protected_roots(sessions))
        (out / "diagnostics.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(f"saved to {out}")
    else:
        print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
