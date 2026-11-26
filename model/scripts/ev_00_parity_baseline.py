"""Phase B / B1: behaviour-parity baseline and gate for the streaming recognizer (OFFLINE replay only).

  PYTHONPATH=src .venv/bin/python scripts/ev_00_parity_baseline.py generate --out reports/evaluation_baselines/<name>
  PYTHONPATH=src .venv/bin/python scripts/ev_00_parity_baseline.py check --baseline reports/evaluation_baselines/<name>

Replays the saved landmarks of the 8 real-signer camera recordings of the frozen replay set
(reports/e0/webcam_replay_set; signer S01) through StreamingRecognizer under two explicitly fixed post-processing
configurations, and records every segment the recognizer closes:

- `recorded`: each session's own recorded settings (historical live settings: cooldown 0.0, threshold 0.0,
  smoothing off). Must reproduce the recorded live events.jsonl exactly.
- `live_default`: the same segmentation settings with the live post-processing defaults frozen at B1
  (cooldown 0.5 s, threshold 0.0, smoothing window 1 / min_votes 1). The values are stored in the baseline and
  used from there, not re-read from configs/inference.yaml; the gate checks separately that the config still
  matches.

`generate` refuses a non-empty --out. Inputs are verified first: landmark SHA-256 against the replay-set summary,
the model checkpoint against the default model. Outputs (no landmarks, no images): segments.csv (one row per
segment and configuration), attempts.csv (one row per attempt and configuration, user-facing emission scoring
from the canonical asl.inference.evaluation.score_attempt plus its raw first-segment diagnostic), metrics.json (exact counts and denominators) and
provenance.json (hashes, settings, code commit, date). `check` replays again and reports every difference beyond
the tolerances stored in provenance.json; exit code 1 on any difference. This is a regression baseline of the
current implementation, not an experimental result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from asl.config import PROJECT_ROOT
from asl.inference.evaluation import _signing_start, answer_event, assign_events, score_attempt

REPLAY_SET = PROJECT_ROOT / "reports" / "e0" / "webcam_replay_set"
GRACE_S = 1.5                     # as pp_01 / paper_04 (equal to s6_03/s6_05 on these sessions)
CONF_TOL = 1e-5                   # absolute tolerance on softmax probabilities (same as s6_05.matches_recorded)
TIME_TOL = 1e-9                   # seconds; timestamps come straight from landmarks.npz, so they must be exact
CONFIGS = {
    "recorded": {},
    "live_default": {"cooldown_s": 0.5, "confidence_threshold": 0.0, "smoothing_window": 1, "smoothing_min_votes": 1},
}
BOUNDARY = ["start_s", "end_s", "first_hand_s", "run_start_s", "last_hand_s"]
EXACT = ["frames", "forced", "status", "raw_status", "reason", "label", "top_k_labels", "suppressed", "emitted"]


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def recordings() -> dict:
    """The 8 real-signer camera recordings of the frozen replay set: key -> (folder path, core)."""
    e02 = _module(PROJECT_ROOT / "scripts" / "e0_02_webcam_replay_set.py", "e02")
    return {k: (PROJECT_ROOT / e02.R / folder, core) for k, (folder, _, core) in e02.SESSIONS.items()}


def verify_inputs() -> dict:
    """Landmark hashes vs the replay-set summary, recorded model vs default model. Raises on any mismatch."""
    recorded = json.loads((REPLAY_SET / "summary.json").read_text())["sessions"]
    out, problems = {}, []
    for key, (folder, core) in recordings().items():
        s = json.loads((folder / "summary.json").read_text())
        if s.get("mode") != "camera":
            problems.append(f"{key}: not a camera recording ({s.get('mode')})")
        lm = folder / "landmarks.npz"
        h = sha256(lm) if lm.exists() else None
        if h != recorded[key]["landmarks_sha256"]:
            problems.append(f"{key}: landmarks.npz SHA-256 {h} != replay-set summary {recorded[key]['landmarks_sha256']}")
        md = PROJECT_ROOT / s["model_dir"]
        out[key] = {"folder": folder.name, "core": core, "landmarks_sha256": h, "model_dir": s["model_dir"],
                    "model_sha256": sha256(md / "best_model.pt"), "recorded_settings": s["settings"]}
    default = sha256(PROJECT_ROOT / "models" / "best_model.pt")
    for key, v in out.items():
        if v["model_sha256"] != default:
            problems.append(f"{key}: recorded model {v['model_sha256']} != default models/best_model.pt {default}")
    if problems:
        raise RuntimeError("input verification failed:\n  " + "\n  ".join(problems))
    return out


def replay_tables(config: str, overrides: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay all 8 recordings with one configuration -> (segments, attempts)."""
    rp = _module(PROJECT_ROOT / "scripts" / "s6_05_replay_session.py", "replay")
    man = pd.read_csv(REPLAY_SET / "manifest.csv")
    segs, atts = [], []
    for key, (folder, core) in recordings().items():
        events, settings, attempts = rp.replay(folder, overrides)
        if not overrides:  # historical settings: must reproduce the recorded live events exactly
            rec = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
            if not rp.matches_recorded(events, rec):
                raise RuntimeError(f"{key}: replay at recorded settings does not reproduce events.jsonl")
        orphans = assign_events(attempts, events, GRACE_S)
        role = {}
        for a in attempts:
            answer = (answer_event(a) or (None,))[0]
            for e, _ in a.events:
                role[id(e)] = (a.index, "answer" if e is answer else
                               ("post_go" if _signing_start(e) >= a.start_s else "pre_go"))
            for e, _ in a.early_events:
                role[id(e)] = (a.index, "early")
        for e, _ in orphans:
            role[id(e)] = (None, "orphan")
        # effective values: keys absent from older recordings ran with the StreamingRecognizer defaults (0.0)
        thr, cd = settings.get("confidence_threshold", 0.0), settings.get("cooldown_s", 0.0)
        prev_accepted_end = None
        for i, (e, at) in enumerate(events):
            p = e.prediction
            raw_status = "rejected" if p.status == "rejected" else "ok"
            # gap the cooldown rule sees (Phase A: only non-rejected segments move the timer); derived, not recorded
            gap = None if prev_accepted_end is None else e.first_hand_s - prev_accepted_end
            if raw_status == "ok":
                prev_accepted_end = e.end_s
            attempt, r = role[id(e)]
            segs.append({"config": config, "session": key, "core_session": core, "seg_index": i,
                         **{k: getattr(e, k) for k in BOUNDARY}, "frames": e.frames, "forced": e.forced,
                         "raw_status": raw_status, "status": p.status, "reason": p.reason, "label": p.label,
                         "confidence": p.confidence,
                         "threshold": thr,
                         "passes_threshold": None if p.confidence is None else p.confidence >= thr,
                         "top_k_labels": json.dumps([l for l, _ in p.top_k]),
                         "top_k_confidences": json.dumps([c for _, c in p.top_k]),
                         "cooldown_s": cd, "cooldown_gap_s": gap, "suppressed": e.suppressed,
                         "emitted": e.emitted, "emitted_at_s": at, "attempt": attempt, "role": r})
        for a in attempts:
            m = man[(man.session == key) & (man.attempt == a.index)].iloc[0]
            sc = score_attempt(a)                    # canonical emission scorer (scorer v4)
            atts.append({"config": config, "session": key, "core_session": core, "attempt": a.index,
                         "expected": a.expected, "excluded": m.excluded if isinstance(m.excluded, str) else "",
                         "core_valid": bool(core and not isinstance(m.excluded, str)),
                         "segments_after_go": sc["segments_after_go"], "emitted_after_go": sc["emitted_after_go"],
                         "answer": sc["answer"], "correct": sc["correct"], "answered": sc["answered"],
                         "incorrect": sc["outcome"] == "incorrect",
                         "duplicate_emissions": sc["duplicate_emissions"], "no_segment": sc["no_segment_after_go"],
                         "suppressed_after_go": sc["cooldown_condition_after_go"],  # frozen B1 meaning: condition met
                         "raw_first_label": sc["raw_answer"], "raw_first_correct": sc["raw_correct"]})
    return pd.DataFrame(segs), pd.DataFrame(atts)


def metrics(segs: pd.DataFrame, atts: pd.DataFrame) -> dict:
    out = {}
    for config in CONFIGS:
        s, a = segs[segs.config == config], atts[atts.config == config]
        scopes = {"all_8_sessions": (s, a), "core_6_sessions": (s[s.core_session], a[a.core_session]),
                  "core_valid_attempts": (None, a[a.core_valid])}
        res = {}
        for name, (ss, aa) in scopes.items():
            r = {}
            if ss is not None:
                r["segments"] = {"total": len(ss), "accepted": int((ss.raw_status == "ok").sum()),
                                 "rejected": int((ss.raw_status == "rejected").sum()),
                                 "low_confidence": int((ss.status == "low_confidence").sum()),
                                 "forced_cut": int(ss.forced.sum()), "suppressed": int(ss.suppressed.sum()),
                                 "emitted": int(ss.emitted.notna().sum()),
                                 "orphan": int((ss.role == "orphan").sum())}
            r["attempts"] = {"total": len(aa), "answered": int(aa.answered.sum()),
                             "correct_emitted": int(aa.correct.sum()), "incorrect_emitted": int(aa.incorrect.sum()),
                             "not_answered": int((~aa.answered).sum()),
                             "not_answered_no_segment": int(aa.no_segment.sum()),
                             "not_answered_with_segments": int((~aa.answered & ~aa.no_segment).sum()),
                             "attempts_with_duplicates": int((aa.duplicate_emissions > 0).sum()),
                             "duplicate_emissions": int(aa.duplicate_emissions.sum()),
                             "suppressed_segments_after_go": int(aa.suppressed_after_go.sum()),
                             "raw_first_segment_correct": int(aa.raw_first_correct.sum())}
            res[name] = r
        out[config] = res
    return out


def _close(a, b, tol) -> bool:
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
        return (a is None or (isinstance(a, float) and np.isnan(a))) and (b is None or (isinstance(b, float) and np.isnan(b)))
    return abs(float(a) - float(b)) <= tol


def _norm(v):
    """CSV round-trip: NaN/None -> None, numpy scalars -> Python."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
        return None
    return v.item() if hasattr(v, "item") else v


def compare_segments(base: pd.DataFrame, cur: pd.DataFrame, conf_tol: float = CONF_TOL,
                     time_tol: float = TIME_TOL) -> list[str]:
    """Every difference between two segment tables (empty list = parity). Segments are compared in emission order
    per (config, session); a count difference is reported and the common prefix is still compared."""
    diffs = []
    for (config, session), b in base.groupby(["config", "session"], sort=False):
        c = cur[(cur.config == config) & (cur.session == session)]
        b, c = b.sort_values("seg_index").to_dict("records"), c.sort_values("seg_index").to_dict("records")
        if len(b) != len(c):
            diffs.append(f"{config}/{session}: segment count {len(b)} -> {len(c)}")
        for x, y in zip(b, c):
            where = f"{config}/{session}/seg {x['seg_index']}"
            for k in BOUNDARY + ["emitted_at_s"]:
                if not _close(_norm(x[k]), _norm(y[k]), time_tol):
                    diffs.append(f"{where}: {k} {_norm(x[k])} -> {_norm(y[k])}")
            for k in EXACT:
                if _norm(x[k]) != _norm(y[k]):
                    diffs.append(f"{where}: {k} {_norm(x[k])!r} -> {_norm(y[k])!r}")
            if not _close(_norm(x["confidence"]), _norm(y["confidence"]), conf_tol):
                diffs.append(f"{where}: confidence {_norm(x['confidence'])} -> {_norm(y['confidence'])} (tol {conf_tol})")
            xs, ys = json.loads(x["top_k_confidences"]), json.loads(y["top_k_confidences"])
            if len(xs) != len(ys) or any(abs(p - q) > conf_tol for p, q in zip(xs, ys)):
                diffs.append(f"{where}: top_k_confidences differ beyond {conf_tol}")
    for (config, session), _ in cur.groupby(["config", "session"], sort=False):
        if not ((base.config == config) & (base.session == session)).any():
            diffs.append(f"{config}/{session}: not in baseline")
    return diffs


def compare_metrics(base: dict, cur: dict) -> list[str]:
    diffs = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                walk(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        elif a != b:
            diffs.append(f"metrics {path}: {a} -> {b}")
    walk(base, cur, "")
    return diffs


def build() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    segs, atts = zip(*(replay_tables(c, o) for c, o in CONFIGS.items()))
    segs, atts = pd.concat(segs, ignore_index=True), pd.concat(atts, ignore_index=True)
    return segs, atts, metrics(segs, atts)


def provenance(inputs: dict) -> dict:
    cfg = PROJECT_ROOT / "configs"
    status = _git("status", "--porcelain", "--", "src", "configs")
    return {
        "kind": "B1 behaviour-parity regression baseline of the current implementation (offline replay); "
                "NOT an experimental result and not a new evaluation",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "scripts/ev_00_parity_baseline.py",
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty_any": bool(_git("status", "--porcelain")),
        "inference_code_and_configs_clean": status == "",
        "model": {"default_checkpoint": "models/best_model.pt",
                  "sha256": sha256(PROJECT_ROOT / "models" / "best_model.pt"),
                  "class_mapping_sha256": sha256(PROJECT_ROOT / "models" / "class_mapping.json")},
        "config_sha256": {n: sha256(cfg / n) for n in ("inference.yaml", "step2_landmarks.yaml", "step3_sequences.yaml")},
        "evaluation_set": {"manifest": "reports/e0/webcam_replay_set/manifest.csv",
                           "manifest_sha256": sha256(REPLAY_SET / "manifest.csv"),
                           "summary_sha256": sha256(REPLAY_SET / "summary.json")},
        "recordings": inputs,
        "configurations": {"recorded": "each session's recorded settings (see recordings.*.recorded_settings)",
                           "live_default": CONFIGS["live_default"]},
        "live_default_matches_configs_inference_yaml_at_generation": True,
        "grace_s": GRACE_S, "tolerances": {"confidence_abs": CONF_TOL, "time_s_abs": TIME_TOL},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{m: __import__(m).__version__ for m in ("numpy", "torch", "pandas")}},
        "notes": ["landmarks.npz are private and git-ignored; the tables here hold only timestamps, labels and "
                  "probabilities derived from them, like the tracked events.jsonl files",
                  "cooldown_gap_s and raw_status are derived from the events (Phase A rule), not read from the "
                  "recognizer", "emitted_at_s is the closing frame's time (offline replay), not the live wall clock"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--baseline", required=True)
    args = ap.parse_args()
    from asl.config import load_yaml
    live = load_yaml(PROJECT_ROOT / "configs" / "inference.yaml")["postprocess"]
    if args.cmd == "generate":
        out = PROJECT_ROOT / args.out
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} exists and is not empty")
        if live != CONFIGS["live_default"]:
            raise SystemExit(f"configs/inference.yaml postprocess {live} != frozen live_default {CONFIGS['live_default']}")
        inputs = verify_inputs()
        segs, atts, m = build()
        out.mkdir(parents=True, exist_ok=True)
        segs.to_csv(out / "segments.csv", index=False)
        atts.to_csv(out / "attempts.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
        (out / "provenance.json").write_text(json.dumps(provenance(inputs), indent=2) + "\n")
        print(json.dumps(m, indent=1))
        print(f"saved to {out}")
        return
    base = PROJECT_ROOT / args.baseline
    prov = json.loads((base / "provenance.json").read_text())
    inputs = verify_inputs()
    diffs = [f"{k}: model {v['model_sha256']} != baseline" for k, v in inputs.items()
             if v["model_sha256"] != prov["model"]["sha256"]]
    if live != prov["configurations"]["live_default"]:
        diffs.append(f"configs/inference.yaml postprocess {live} != baseline live_default")
    segs, atts, m = build()
    diffs += compare_segments(pd.read_csv(base / "segments.csv", keep_default_na=True), segs,
                              prov["tolerances"]["confidence_abs"], prov["tolerances"]["time_s_abs"])
    diffs += compare_metrics(json.loads((base / "metrics.json").read_text()), m)
    print("\n".join(diffs) if diffs else "parity: no differences")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
