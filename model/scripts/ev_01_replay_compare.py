"""Phase B / B4: safe replay comparison harness (OFFLINE replay of saved landmarks; no camera).

  # provenance only (no replay); exit 0 verified, 2 mismatch, 3 missing provenance
  PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py verify [--sessions S3,S4] [--legacy-diagnostic]
  # replay one session / all eight frozen recordings into a NEW directory
  PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py replay --sessions S3 --out reports/evaluation_runs/<name>
  PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py replay --out reports/evaluation_runs/<name>
  # compare a replay directory with a frozen baseline (B1 or an earlier ev_01 replay)
  PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py compare --replay <dir> --out <new dir> \
      [--baseline reports/evaluation_baselines/b1_parity_20261115]
  # replay + compare in one step (writes <out>/replay and <out>/comparison)
  PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py run --out reports/evaluation_runs/<name>
  # a session outside the frozen set (no recorded hash): only in diagnostic mode, never reported as verified
  ... replay --session-dir reports/step6/webcam_eval/<folder> --legacy-diagnostic --out <dir>

Safety: outputs go only to an explicit --out that must not exist (no reuse, no cleaning). --overwrite replaces an
existing directory only if this harness created it (marker file) and it does not overlap a protected source path.
Session folders, the replay set and baseline folders are protected; nothing is ever written there.

Exit codes: 0 = completed, provenance verified, no differences under the declared rules; 1 = differences found;
2 = provenance mismatch, invalid input or a refused (existing / protected) output path (nothing replayed / compared); 3 = incomplete: missing provenance
(diagnostic mode) or something that could not be compared. Precedence 2 > 1 > 3 > 0.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from asl.config import PROJECT_ROOT, load_yaml
from asl.inference.evaluation import SCORER_VERSION, _signing_start, answer_event, assign_events, score_attempt
from asl.inference.events import EVENT_SCHEMA_VERSION, read_events, write_events

HARNESS_VERSION = 1
MARKER = ".ev01_generated.json"
B1_BASELINE = PROJECT_ROOT / "reports" / "evaluation_baselines" / "b1_parity_20261115"
WEBCAM_EVAL = PROJECT_ROOT / "reports" / "step6" / "webcam_eval"
EXIT_OK, EXIT_DIFF, EXIT_PROVENANCE, EXIT_INCOMPLETE = 0, 1, 2, 3


class Refusal(SystemExit):
    """Invalid input or an unsafe output path: exit code 2 (never confused with 1 = differences)."""

    def __init__(self, message: str):
        super().__init__(EXIT_PROVENANCE)
        self.message = message

    def __str__(self) -> str:
        return self.message
DEFAULT_TOL = {"confidence_abs": 1e-5, "time_s_abs": 1e-9}
TIME_FIELDS = ["start_s", "end_s", "first_hand_s", "run_start_s", "last_hand_s"]
# segment field -> difference category
SEGMENT_FIELDS = {"segment_id": "segment_id", **{k: "boundary" for k in TIME_FIELDS}, "frames": "frame_count",
                  "forced": "forced_cut", "close_reason": "close_reason", "raw_status": "raw_status",
                  "status": "acceptance", "reason": "rejection_reason", "label": "raw_prediction",
                  "confidence": "confidence", "top_k_labels": "top5", "top_k_confidences": "top5_confidence",
                  "emit_block_reason": "emit_block_reason", "block_conditions": "block_conditions",
                  "cooldown_condition": "cooldown_condition", "cooldown_blocked": "cooldown_blocked",
                  "emitted": "emission", "emitted_at_s": "emission_time", "attempt": "attempt_matching",
                  "role": "attempt_matching"}
ATTEMPT_FIELDS = {"outcome": "outcome", "outcome_coarse": "outcome", "answer": "answer", "answered": "answered",
                  "correct": "outcome", "duplicate_emissions": "duplicates", "matched_segments": "attempt_matching",
                  "segments_after_go": "attempt_matching", "emitted_after_go": "emission",
                  "cooldown_condition_after_go": "cooldown_condition", "cooldown_blocked_after_go": "cooldown_blocked",
                  "not_emitted_reasons": "not_emitted_reasons", "uncertainties": "legacy_uncertainty",
                  "raw_answer": "raw_prediction", "raw_correct": "raw_prediction"}


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV00 = _module(PROJECT_ROOT / "scripts" / "ev_00_parity_baseline.py", "ev_00")   # recordings, configs, sha256
sha256, _git, CONFIGS, REPLAY_SET, GRACE_S = EV00.sha256, EV00._git, EV00.CONFIGS, EV00.REPLAY_SET, EV00.GRACE_S


# ---------------------------------------------------------------- output safety
def protected_roots(extra=()) -> list[Path]:
    return [p.resolve() for p in (WEBCAM_EVAL, REPLAY_SET, B1_BASELINE, *extra)]


def check_out(out: Path, overwrite: bool = False, protected=None) -> Path:
    """Validate an output path without creating anything (see prepare_out)."""
    out = Path(out).resolve()
    for p in protected_roots() if protected is None else [Path(x).resolve() for x in protected]:
        if out == p or p in out.parents or out in p.parents:
            raise Refusal(f"refusing --out {out}: overlaps protected source path {p}")
    if out.exists():
        if not overwrite:
            raise Refusal(f"refusing --out {out}: it already exists (choose a new directory or pass --overwrite "
                          f"for a directory this harness created)")
        if not (out / MARKER).exists():
            raise Refusal(f"refusing --overwrite of {out}: not created by ev_01 (no {MARKER})")
    return out


def prepare_out(out: Path, overwrite: bool = False, protected=None) -> Path:
    """Create a new, empty output directory. Refuses an existing one unless overwrite=True and the harness created
    it (marker file). Refuses any path that is, contains or lies inside a protected source path."""
    out = check_out(out, overwrite, protected)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARKER).write_text(json.dumps({"generated_by": "scripts/ev_01_replay_compare.py",
                                          "harness_version": HARNESS_VERSION,
                                          "created_utc": _now(), "note": "generated replay output, not source data"}) + "\n")
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- provenance
def _check(item, expected, actual, required=True):
    if expected is None:
        result = "missing_expected"
    elif actual is None:
        result = "missing_input"
    else:
        result = "match" if expected == actual else "mismatch"
    return {"item": item, "expected": expected, "actual": actual, "result": result, "required": required}


def _file_hash(path: Path):
    return sha256(path) if path.exists() else None


def verify_provenance(sessions: dict, baseline_prov: dict | None, *, legacy_diagnostic: bool = False,
                      replay_set_summary: dict | None = None, model_path: Path | None = None,
                      config_dir: Path | None = None, manifest_path: Path | None = None) -> dict:
    """Check every input against its recorded hash. sessions: key -> (folder, core).
    status: "verified" (every required check matched), "mismatch" (any required mismatch: never replay),
    "incomplete" (a required expected value or input is missing; allowed only in diagnostic mode, and then
    reported as "unverified_diagnostic")."""
    model_path = model_path or PROJECT_ROOT / "models" / "best_model.pt"
    config_dir = config_dir or PROJECT_ROOT / "configs"
    manifest_path = manifest_path or REPLAY_SET / "manifest.csv"
    if replay_set_summary is None:
        f = REPLAY_SET / "summary.json"
        replay_set_summary = json.loads(f.read_text()) if f.exists() else {}
    base = baseline_prov or {}
    rs = replay_set_summary.get("sessions", {})
    checks = []
    for key, (folder, _) in sessions.items():
        h = _file_hash(Path(folder) / "landmarks.npz")
        checks.append(_check(f"landmarks[{key}] vs replay-set summary", rs.get(key, {}).get("landmarks_sha256"), h))
        checks.append(_check(f"landmarks[{key}] vs baseline", base.get("recordings", {}).get(key, {}).get("landmarks_sha256"), h))
        summ = Path(folder) / "summary.json"
        md = json.loads(summ.read_text()).get("model_dir") if summ.exists() else None
        rec_model = _file_hash(PROJECT_ROOT / md / "best_model.pt") if md else None
        checks.append(_check(f"recorded model_dir[{key}] checkpoint vs default model", _file_hash(model_path), rec_model))
    checks.append(_check("model checkpoint vs baseline", base.get("model", {}).get("sha256"), _file_hash(model_path)))
    for n in ("inference.yaml", "step2_landmarks.yaml", "step3_sequences.yaml"):
        checks.append(_check(f"config {n} vs baseline", base.get("config_sha256", {}).get(n), _file_hash(config_dir / n)))
    checks.append(_check("replay manifest vs baseline", base.get("evaluation_set", {}).get("manifest_sha256"),
                         _file_hash(manifest_path)))
    live_base = base.get("configurations", {}).get("live_default")
    checks.append(_check("live_default replay settings vs baseline", live_base, CONFIGS["live_default"]))
    cfg_post = load_yaml(config_dir / "inference.yaml")["postprocess"] if (config_dir / "inference.yaml").exists() else None
    checks.append(_check("configs/inference.yaml postprocess vs live_default", CONFIGS["live_default"], cfg_post))
    info = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "baseline_git_commit": base.get("git_commit"), "event_schema_version": EVENT_SCHEMA_VERSION,
            "baseline_event_schema_version": base.get("event_schema_version", "not recorded"),
            "scorer_version": SCORER_VERSION, "baseline_scorer_version": base.get("scorer_version", "not recorded"),
            "harness_version": HARNESS_VERSION, "grace_s": GRACE_S}
    req = [c for c in checks if c["required"]]
    if any(c["result"] == "mismatch" for c in req):
        status = "mismatch"
    elif any(c["result"] != "match" for c in req):
        status = "unverified_diagnostic" if legacy_diagnostic else "incomplete"
    else:
        status = "verified"
    limitations = [f"{c['item']}: {c['result']}" for c in req if c["result"] != "match"]
    if info["baseline_event_schema_version"] == "not recorded":
        limitations.append("baseline does not record event_schema_version / scorer_version (predates them)")
    return {"status": status, "legacy_diagnostic": legacy_diagnostic, "checks": checks, "info": info,
            "limitations": limitations}


def provenance_exit(status: str) -> int:
    return {"verified": EXIT_OK, "mismatch": EXIT_PROVENANCE}.get(status, EXIT_INCOMPLETE)


# ---------------------------------------------------------------- replay
def select_sessions(keys: str | None, session_dir: str | None) -> dict:
    frozen = EV00.recordings()
    if session_dir:
        folder = (PROJECT_ROOT / session_dir).resolve()
        key = next((k for k, (f, _) in frozen.items() if Path(f).resolve() == folder), folder.name)
        return {key: (folder, frozen[key][1] if key in frozen else False)}
    if not keys:
        return frozen
    unknown = [k for k in keys.split(",") if k not in frozen]
    if unknown:
        raise Refusal(f"unknown session keys {unknown}; frozen recordings: {list(frozen)}")
    return {k: frozen[k] for k in keys.split(",")}


def _segment_row(config, key, core, i, e, at, settings, role, attempt):
    p = e.prediction
    return {"config": config, "session": key, "core_session": core, "seg_index": i, "segment_id": e.segment_id,
            **{k: getattr(e, k) for k in TIME_FIELDS}, "frames": e.frames, "forced": e.forced,
            "close_reason": e.close_reason, "raw_status": e.raw_status, "status": p.status, "reason": p.reason,
            "label": p.label, "confidence": p.confidence, "top_k_labels": json.dumps([l for l, _ in p.top_k]),
            "top_k_confidences": json.dumps([c for _, c in p.top_k]),
            "threshold": settings.get("confidence_threshold", 0.0), "cooldown_s": settings.get("cooldown_s", 0.0),
            "cooldown_gap_s": e.cooldown_gap_s, "cooldown_condition": e.cooldown_condition_met,
            "cooldown_blocked": e.cooldown_blocked, "emit_block_reason": e.emit_block_reason,
            "block_conditions": json.dumps(list(e.block_conditions or ())), "emitted": e.emitted,
            "emitted_at_s": at, "emitted_at_kind": "replay_closing_frame", "attempt": attempt, "role": role,
            "first_frame_index": e.first_frame_index, "last_frame_index": e.last_frame_index,
            "classify_ms": e.classify_ms}


def _coarse(outcome: str) -> str:
    return "missed_no_post_go_segment" if outcome in ("missed_no_segment", "missed_pre_go_only") else outcome


def replay_tables(sessions: dict, configs: dict | None = None, replay_fn=None, manifest: pd.DataFrame | None = None,
                  events_out: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replay sessions under each configuration -> (segments, attempts, per-session info). replay_fn defaults to
    s6_05.replay (saved landmarks -> StreamingRecognizer with the session's settings + overrides)."""
    configs = CONFIGS if configs is None else configs
    rp = _module(PROJECT_ROOT / "scripts" / "s6_05_replay_session.py", "s6_05")
    replay_fn = replay_fn or rp.replay
    if manifest is None and (REPLAY_SET / "manifest.csv").exists():
        manifest = pd.read_csv(REPLAY_SET / "manifest.csv")
    segs, atts, info = [], [], {}
    for config, overrides in configs.items():
        for key, (folder, core) in sessions.items():
            events, settings, attempts = replay_fn(Path(folder), overrides)
            entry = {"segments": len(events)}
            rec_file = Path(folder) / "events.jsonl"
            if not overrides and rec_file.exists():          # historical settings: compare with the recorded file
                _, rinfo = read_events(rec_file)
                raw = [json.loads(l) for l in rec_file.read_text().splitlines() if l.strip()]
                entry.update(recorded_events_schemas=rinfo["schemas"],
                             reproduces_recorded_events=bool(rp.matches_recorded(events, raw)))
            info[f"{config}/{key}"] = entry
            if events_out is not None:
                (events_out / config).mkdir(parents=True, exist_ok=True)
                write_events(events_out / config / f"{key}.jsonl", events, "replay_closing_frame")
            assign_events(attempts, events, GRACE_S)
            role = {}
            for a in attempts:
                ans = (answer_event(a) or (None,))[0]
                for e, _ in a.events:
                    role[id(e)] = (a.index, "answer" if e is ans else
                                   ("post_go" if _signing_start(e) >= a.start_s else "pre_go"))
                for e, _ in a.early_events:
                    role[id(e)] = (a.index, "early")
            for i, (e, at) in enumerate(events):
                attempt, r = role.get(id(e), (None, "orphan"))
                segs.append(_segment_row(config, key, core, i, e, at, settings, r, attempt))
            seg_ids = {id(e): e.segment_id for e, _ in events}
            for a in attempts:
                sc = score_attempt(a)
                excluded = ""
                if manifest is not None:
                    m = manifest[(manifest.session == key) & (manifest.attempt == a.index)]
                    excluded = m.iloc[0].excluded if len(m) and isinstance(m.iloc[0].excluded, str) else ""
                atts.append({"config": config, "session": key, "core_session": core, "attempt": a.index,
                             "expected": a.expected, "excluded": excluded, "core_valid": bool(core and not excluded),
                             "outcome": sc["outcome"], "outcome_coarse": _coarse(sc["outcome"]),
                             "answer": sc["answer"], "answered": sc["answered"], "correct": sc["correct"],
                             "duplicate_emissions": sc["duplicate_emissions"],
                             "matched_segments": json.dumps(sorted(seg_ids[id(e)] for e, _ in a.events)),
                             "segments_after_go": sc["segments_after_go"], "emitted_after_go": sc["emitted_after_go"],
                             "cooldown_condition_after_go": sc["cooldown_condition_after_go"],
                             "cooldown_blocked_after_go": sc["cooldown_blocked_after_go"],
                             "not_emitted_reasons": json.dumps(sc["not_emitted_reasons"], sort_keys=True),
                             "uncertainties": json.dumps(sc["uncertainties"]), "raw_answer": sc["raw_answer"],
                             "raw_correct": sc["raw_correct"]})
    return pd.DataFrame(segs), pd.DataFrame(atts), info


# ---------------------------------------------------------------- metrics (same function for every format)
def _macro(rows: pd.DataFrame) -> dict:
    """Macro precision / recall / F1 over the expected classes; an unanswered attempt counts as a miss."""
    classes = sorted(rows.expected.unique())
    ps, rs, fs = [], [], []
    for c in classes:
        tp = int(((rows.answer == c) & (rows.expected == c)).sum())
        pred = int((rows.answer == c).sum())
        sup = int((rows.expected == c).sum())
        p = tp / pred if pred else 0.0
        r = tp / sup if sup else 0.0
        ps.append(p), rs.append(r), fs.append(2 * p * r / (p + r) if p + r else 0.0)
    n = len(classes)
    return {"macro_precision": sum(ps) / n if n else None, "macro_recall": sum(rs) / n if n else None,
            "macro_f1": sum(fs) / n if n else None, "classes": n}


def compute_metrics(segs: pd.DataFrame, atts: pd.DataFrame) -> dict:
    out = {}
    for config in sorted(set(atts.config)):
        s, a = segs[segs.config == config], atts[atts.config == config]
        scopes = {"all_sessions": (s, a), "core_sessions": (s[s.core_session], a[a.core_session]),
                  "core_valid_attempts": (None, a[a.core_valid])}
        res = {}
        for name, (ss, aa) in scopes.items():
            n, ans = len(aa), int(aa.answered.sum())
            correct = int(aa.correct.sum())
            r = {"attempts": n, "answered": ans, "unanswered": n - ans, "correct": correct,
                 "incorrect": ans - correct, "accuracy": correct / n if n else None,
                 "precision_when_answered": correct / ans if ans else None,
                 "attempts_with_duplicates": int((aa.duplicate_emissions > 0).sum()),
                 "duplicate_emissions": int(aa.duplicate_emissions.sum()),
                 "cooldown_condition_after_go": int(aa.cooldown_condition_after_go.sum()),
                 "cooldown_blocked_after_go": int(aa.cooldown_blocked_after_go.sum()),
                 **{f"outcome_{k}": int(v) for k, v in aa.outcome_coarse.value_counts().sort_index().items()},
                 **_macro(aa)}
            if ss is not None:
                r["segments"] = {"total": len(ss), "accepted": int((ss.raw_status == "ok").sum()),
                                 "rejected": int((ss.raw_status == "rejected").sum()),
                                 "emitted": int(ss.emitted.notna().sum()),
                                 "cooldown_condition": int(ss.cooldown_condition.astype(bool).sum()),
                                 "cooldown_blocked": int(ss.cooldown_blocked.astype(bool).sum())}
            res[name] = r
        out[config] = res
    return out


# ---------------------------------------------------------------- loading a baseline (B1 or ev_01 replay)
def _derive_block_reason(r) -> str:
    if isinstance(r["emitted"], str):
        return "emitted"
    if r["status"] == "rejected":
        return "rejected"
    if r["status"] == "low_confidence":
        return "low_confidence"
    return "cooldown_suppressed" if bool(r["suppressed"]) else "smoother_withheld"


def load_result_dir(path: Path) -> dict:
    """{"format", "segments", "attempts", "provenance", "derived", "not_comparable"} in the common schema.
    B1 directories are normalised: segment_id = seg_index; cooldown_condition = suppressed; emit_block_reason and
    cooldown_blocked derived from status / emitted / suppressed with the recognizer's fixed decision order;
    emitted_at_kind from B1 provenance (closing frame). Fields B1 never recorded are listed as not comparable."""
    path = Path(path)
    prov = json.loads((path / "provenance.json").read_text())
    segs = pd.read_csv(path / "segments.csv", keep_default_na=True)
    atts = pd.read_csv(path / "attempts.csv", keep_default_na=True)
    if prov.get("format") == "ev01_replay":
        return {"format": "ev01_replay", "segments": segs, "attempts": atts, "provenance": prov, "derived": [],
                "not_comparable": []}
    if "B1 behaviour-parity" not in str(prov.get("kind", "")):
        raise Refusal(f"{path}: unknown result format")
    segs = segs.copy()
    segs["segment_id"] = segs.seg_index
    segs["cooldown_condition"] = segs.suppressed.astype(bool)
    segs["emit_block_reason"] = segs.apply(_derive_block_reason, axis=1)
    segs["cooldown_blocked"] = segs.emit_block_reason == "cooldown_suppressed"
    segs["emitted_at_kind"] = "replay_closing_frame"
    a = atts.copy()
    a["outcome_coarse"] = np.where(a.correct, "correct", np.where(a.answered, "incorrect",
                                   np.where(a.no_segment, "missed_no_post_go_segment", "missed_not_emitted")))
    a["cooldown_condition_after_go"] = a.suppressed_after_go
    a["raw_answer"], a["raw_correct"] = a.raw_first_label, a.raw_first_correct
    post = segs[segs.role.isin(["answer", "post_go"])]
    blocked = post.groupby(["config", "session", "attempt"]).cooldown_blocked.sum()
    a["cooldown_blocked_after_go"] = [int(blocked.get((c, s, float(i)), 0)) for c, s, i in zip(a.config, a.session, a.attempt)]
    attached = segs[segs.attempt.notna() & (segs.role != "early")].groupby(["config", "session", "attempt"]).segment_id.apply(lambda x: sorted(map(int, x)))
    a["matched_segments"] = [json.dumps(attached.get((c, s, float(i)), [])) for c, s, i in zip(a.config, a.session, a.attempt)]
    return {"format": "b1_parity", "segments": segs, "attempts": a, "provenance": prov,
            "derived": ["segment_id", "cooldown_condition", "emit_block_reason", "cooldown_blocked", "emitted_at_kind",
                        "outcome_coarse", "cooldown_blocked_after_go", "matched_segments"],
            "not_comparable": ["close_reason", "block_conditions", "outcome (missed_no_segment vs missed_pre_go_only)",
                               "not_emitted_reasons", "uncertainties", "first_frame_index", "last_frame_index"]}


# ---------------------------------------------------------------- comparison
def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _num_equal(a, b, tol):
    a, b = _norm(a), _norm(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def _equal(field, a, b, tol):
    if field in TIME_FIELDS or field == "emitted_at_s":
        return _num_equal(a, b, tol["time_s_abs"])
    if field == "confidence":
        return _num_equal(a, b, tol["confidence_abs"])
    if field == "top_k_confidences":
        x, y = json.loads(a), json.loads(b)
        return len(x) == len(y) and all(abs(p - q) <= tol["confidence_abs"] for p, q in zip(x, y))
    a, b = _norm(a), _norm(b)
    if field in ("segment_id", "attempt", "frames", "duplicate_emissions", "segments_after_go", "emitted_after_go",
                 "cooldown_condition_after_go", "cooldown_blocked_after_go") and a is not None and b is not None:
        return int(a) == int(b)
    if field in ("forced", "cooldown_condition", "cooldown_blocked", "answered", "correct", "raw_correct") \
            and a is not None and b is not None:
        return bool(a) == bool(b) if not isinstance(a, str) else str(a) == str(b)
    return a == b


def compare_tables(base: dict, cur: dict, tol: dict | None = None) -> dict:
    """Every difference between two results in the common schema. Returns {"segments": rows, "attempts": rows,
    "sessions": rows, "fields": {...}}. Segments are aligned by emission order per (config, session); a count
    difference is reported and the common prefix still compared."""
    tol = {**DEFAULT_TOL, **(tol or {})}
    bs, cs, ba, ca = base["segments"], cur["segments"], base["attempts"], cur["attempts"]
    seg_fields = [f for f in SEGMENT_FIELDS if f in bs.columns and f in cs.columns]
    att_fields = [f for f in ATTEMPT_FIELDS if f in ba.columns and f in ca.columns]
    if base["format"] != cur["format"] and "outcome" in att_fields:
        att_fields.remove("outcome")                         # B1 cannot split missed_no_segment / pre_go_only
    sessions, seg_rows, att_rows = [], [], []
    bkeys = set(zip(ba.config, ba.session))
    ckeys = set(zip(ca.config, ca.session))
    for k in sorted(bkeys - ckeys):
        sessions.append({"config": k[0], "session": k[1], "category": "session_missing", "detail": "in baseline only"})
    for k in sorted(ckeys - bkeys):
        sessions.append({"config": k[0], "session": k[1], "category": "session_extra", "detail": "in replay only"})
    for config, session in sorted(bkeys & ckeys):
        b = bs[(bs.config == config) & (bs.session == session)].sort_values("seg_index").to_dict("records")
        c = cs[(cs.config == config) & (cs.session == session)].sort_values("seg_index").to_dict("records")
        for x in b[len(c):]:
            seg_rows.append({"config": config, "session": session, "seg_index": x["seg_index"],
                             "category": "segment_missing", "field": "", "baseline": "present", "replay": "absent"})
        for y in c[len(b):]:
            seg_rows.append({"config": config, "session": session, "seg_index": y["seg_index"],
                             "category": "segment_extra", "field": "", "baseline": "absent", "replay": "present"})
        for x, y in zip(b, c):
            for f in seg_fields:
                if not _equal(f, x[f], y[f], tol):
                    seg_rows.append({"config": config, "session": session, "seg_index": x["seg_index"],
                                     "category": SEGMENT_FIELDS[f], "field": f, "baseline": _norm(x[f]),
                                     "replay": _norm(y[f])})
        eb = [x["emitted"] for x in b if isinstance(x["emitted"], str)]
        ec = [y["emitted"] for y in c if isinstance(y["emitted"], str)]
        if eb != ec and sorted(eb) == sorted(ec):
            seg_rows.append({"config": config, "session": session, "seg_index": "", "category": "emission_order",
                             "field": "emitted", "baseline": json.dumps(eb), "replay": json.dumps(ec)})
        bb = ba[(ba.config == config) & (ba.session == session)].set_index("attempt")
        cc = ca[(ca.config == config) & (ca.session == session)].set_index("attempt")
        for i in sorted(set(bb.index) | set(cc.index)):
            if i not in cc.index or i not in bb.index:
                att_rows.append({"config": config, "session": session, "attempt": i, "category": "attempt_missing"
                                 if i not in cc.index else "attempt_extra", "field": "", "baseline": "", "replay": ""})
                continue
            for f in att_fields:
                if not _equal(f, bb.loc[i, f], cc.loc[i, f], tol):
                    att_rows.append({"config": config, "session": session, "attempt": i,
                                     "category": ATTEMPT_FIELDS[f], "field": f, "baseline": _norm(bb.loc[i, f]),
                                     "replay": _norm(cc.loc[i, f])})
    return {"sessions": sessions, "segments": seg_rows, "attempts": att_rows,
            "fields": {"segment_fields_compared": seg_fields, "attempt_fields_compared": att_fields}}


def metrics_diff(mb: dict, mc: dict) -> tuple[dict, list]:
    rows, out = [], {}

    def walk(a, b, path):
        if isinstance(a, dict) or isinstance(b, dict):
            for k in sorted(set(a or {}) | set(b or {})):
                walk((a or {}).get(k), (b or {}).get(k), path + [k])
            return
        key = ".".join(path)
        delta = (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        out[key] = {"baseline": a, "replay": b, "delta": delta}
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-12)
        if not same:
            rows.append(key)
    walk(mb, mc, [])
    return out, rows


def _session_provenance_diffs(bprov: dict, cprov: dict) -> list:
    rows = []
    for key, v in (cprov.get("recordings") or {}).items():
        exp = (bprov.get("recordings") or {}).get(key, {}).get("landmarks_sha256")
        if exp is not None and exp != v.get("landmarks_sha256"):
            rows.append({"config": "*", "session": key, "category": "session_provenance_mismatch",
                         "detail": f"landmarks {v.get('landmarks_sha256')} != baseline {exp}"})
    bm, cm = (bprov.get("model") or {}).get("sha256"), (cprov.get("model") or {}).get("sha256")
    if bm and cm and bm != cm:
        rows.append({"config": "*", "session": "*", "category": "session_provenance_mismatch",
                     "detail": f"model {cm} != baseline {bm}"})
    for n, h in (cprov.get("config_sha256") or {}).items():
        e = (bprov.get("config_sha256") or {}).get(n)
        if e and h != e:
            rows.append({"config": "*", "session": "*", "category": "session_provenance_mismatch",
                         "detail": f"{n} {h} != baseline {e}"})
    return rows


def run_compare(baseline_dir: Path, replay_dir: Path, out: Path, tol: dict, overwrite: bool = False) -> int:
    check_out(out, overwrite, protected_roots([baseline_dir, replay_dir]))
    base, cur = load_result_dir(baseline_dir), load_result_dir(replay_dir)
    out = prepare_out(out, overwrite, protected=protected_roots([baseline_dir, replay_dir]))
    diff = compare_tables(base, cur, tol)
    prov_rows = _session_provenance_diffs(base["provenance"], cur["provenance"])
    diff["sessions"] += prov_rows
    mb = compute_metrics(base["segments"], base["attempts"])
    mc = compute_metrics(cur["segments"], cur["attempts"])
    mdiff, mchanged = metrics_diff(mb, mc)
    b1_check = None
    if base["format"] == "b1_parity":            # the normalised B1 metrics must agree with B1's own metrics.json
        b1m = json.loads((Path(baseline_dir) / "metrics.json").read_text())
        b1_check = {cfg: {"correct_emitted_core_valid": b1m[cfg]["core_valid_attempts"]["attempts"]["correct_emitted"],
                          "normalised": mb[cfg]["core_valid_attempts"]["correct"]} for cfg in b1m}
    replay_status = cur["provenance"].get("verification", {}).get("status", "missing")
    incomplete = [] if replay_status == "verified" else [f"replay provenance status: {replay_status}"]
    for k, v in (cur["provenance"].get("sessions_info") or {}).items():
        if v.get("reproduces_recorded_events") is False:
            diff["sessions"].append({"config": k.split("/")[0], "session": k.split("/")[1],
                                     "category": "recorded_events_not_reproduced", "detail": "recorded config"})
    counts = {}
    for level in ("sessions", "segments", "attempts"):
        for r in diff[level]:
            counts[f"{level}:{r['category']}"] = counts.get(f"{level}:{r['category']}", 0) + 1
    if mchanged:
        counts["metrics:changed"] = len(mchanged)
    if any(r["category"] == "session_provenance_mismatch" for r in diff["sessions"]):
        code, result = EXIT_PROVENANCE, "provenance_mismatch"
    elif counts:
        code, result = EXIT_DIFF, "differences"
    elif incomplete:
        code, result = EXIT_INCOMPLETE, "incomplete"
    else:
        code, result = EXIT_OK, "identical"
    pd.DataFrame(diff["segments"], columns=["config", "session", "seg_index", "category", "field", "baseline", "replay"]
                 ).to_csv(out / "segments_diff.csv", index=False)
    pd.DataFrame(diff["attempts"], columns=["config", "session", "attempt", "category", "field", "baseline", "replay"]
                 ).to_csv(out / "attempts_diff.csv", index=False)
    (out / "metrics_diff.json").write_text(json.dumps({"changed": mchanged, "metrics": mdiff}, indent=2, default=str) + "\n")
    comparison = {"result": result, "exit_code": code, "differences_by_category": counts,
                  "session_level": diff["sessions"], "incomplete_reasons": incomplete,
                  "baseline": {"path": str(baseline_dir), "format": base["format"],
                               "derived_fields": base["derived"], "fields_not_comparable": base["not_comparable"]},
                  "replay": {"path": str(replay_dir), "format": cur["format"], "provenance_status": replay_status},
                  "tolerances": tol, **diff["fields"], "b1_metrics_cross_check": b1_check,
                  "segments_compared": {"baseline": len(base["segments"]), "replay": len(cur["segments"])},
                  "attempts_compared": {"baseline": len(base["attempts"]), "replay": len(cur["attempts"])}}
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2, default=str) + "\n")
    (out / "provenance.json").write_text(json.dumps({
        "kind": "ev01 comparison (generated; not source data)", "created_utc": _now(), "harness_version": HARNESS_VERSION,
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
        "baseline_provenance": base["provenance"], "replay_provenance": cur["provenance"], "tolerances": tol},
        indent=2, default=str) + "\n")
    (out / "README.md").write_text(_comparison_readme(comparison))
    print(json.dumps({k: comparison[k] for k in ("result", "exit_code", "differences_by_category", "incomplete_reasons")}, indent=1))
    return code


def _comparison_readme(c: dict) -> str:
    verdict = {"identical": "**No differences** under the declared rules, and the replay provenance is verified.",
               "differences": "**Differences found**: see `segments_diff.csv`, `attempts_diff.csv` and `metrics_diff.json`.",
               "incomplete": "**Incomplete**: no differences were found, but the replay is not fully verified (see `incomplete_reasons`).",
               "provenance_mismatch": "**Provenance mismatch**: the inputs differ from the baseline's; the result is not a behaviour comparison."}[c["result"]]
    return "\n".join([
        "# Replay comparison (generated by scripts/ev_01_replay_compare.py)", "",
        "This folder is **generated output**, not source data, and contains no landmarks.", "",
        f"Result: `{c['result']}` (exit code {c['exit_code']}). {verdict}", "",
        "| File | Content |", "|---|---|",
        "| `comparison.json` | overall result, counts by category, compared and non-comparable fields, tolerances |",
        "| `segments_diff.csv` | one row per segment-level difference (config, session, seg_index, category, field, baseline, replay) |",
        "| `attempts_diff.csv` | one row per attempt-level difference |",
        "| `metrics_diff.json` | before/after metrics with deltas; `changed` lists every changed key |",
        "| `provenance.json` | baseline and replay provenance, verification results, code commit |", "",
        f"Baseline format: `{c['baseline']['format']}`. Fields derived from it: {', '.join(c['baseline']['derived_fields']) or 'none'}. "
        f"Not comparable (absent from the baseline): {', '.join(c['baseline']['fields_not_comparable']) or 'none'}.", "",
        f"Tolerances: confidence ±{c['tolerances']['confidence_abs']}, timestamps ±{c['tolerances']['time_s_abs']} s.", "",
        "Exit codes: 0 identical and verified, 1 differences, 2 provenance mismatch, 3 incomplete.", ""])


def run_replay(sessions: dict, out: Path, baseline_dir: Path, legacy_diagnostic: bool, overwrite: bool,
               replay_fn=None, verification: dict | None = None) -> tuple[int, Path | None]:
    protected = protected_roots([baseline_dir, *[f for f, _ in sessions.values()]])
    check_out(out, overwrite, protected)                      # refuse a bad --out before any other work
    bprov = json.loads((Path(baseline_dir) / "provenance.json").read_text()) if (Path(baseline_dir) / "provenance.json").exists() else None
    ver = verification or verify_provenance(sessions, bprov, legacy_diagnostic=legacy_diagnostic)
    if ver["status"] == "mismatch" or (ver["status"] == "incomplete" and not legacy_diagnostic):
        print(json.dumps({"status": ver["status"], "limitations": ver["limitations"]}, indent=1))
        return provenance_exit(ver["status"]), None
    out = prepare_out(out, overwrite, protected=protected)
    segs, atts, info = replay_tables(sessions, replay_fn=replay_fn, events_out=out / "events")
    segs.to_csv(out / "segments.csv", index=False)
    atts.to_csv(out / "attempts.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(compute_metrics(segs, atts), indent=2) + "\n")
    cfg = PROJECT_ROOT / "configs"
    prov = {"format": "ev01_replay", "kind": "ev01 replay of saved landmarks (generated; not source data)",
            "created_utc": _now(), "harness_version": HARNESS_VERSION, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "event_schema_version": EVENT_SCHEMA_VERSION,
            "scorer_version": SCORER_VERSION, "emitted_at_kind": "replay_closing_frame", "grace_s": GRACE_S,
            "configurations": {"recorded": "each session's recorded settings", **{k: v for k, v in CONFIGS.items() if v}},
            "model": {"sha256": _file_hash(PROJECT_ROOT / "models" / "best_model.pt")},
            "config_sha256": {n: _file_hash(cfg / n) for n in ("inference.yaml", "step2_landmarks.yaml", "step3_sequences.yaml")},
            "evaluation_set": {"manifest_sha256": _file_hash(REPLAY_SET / "manifest.csv")},
            "recordings": {k: {"folder": Path(f).name, "core": c, "landmarks_sha256": _file_hash(Path(f) / "landmarks.npz")}
                           for k, (f, c) in sessions.items()},
            "baseline_used_for_verification": str(baseline_dir), "verification": ver, "sessions_info": info}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    (out / "README.md").write_text("\n".join([
        "# Replay output (generated by scripts/ev_01_replay_compare.py)", "",
        "**Generated output, not source data.** Produced from the saved landmarks; the source session folders were only read.",
        f"Provenance status: `{ver['status']}`" + (" (diagnostic legacy mode: NOT fully verified)" if ver["status"] != "verified" else ""), "",
        "`segments.csv` (one row per segment per configuration), `attempts.csv` (canonical scorer v4 per attempt), "
        "`events/<config>/<session>.jsonl` (schema v4), `metrics.json`, `provenance.json`.", ""]))
    print(json.dumps({"out": str(out), "provenance_status": ver["status"], "segments": len(segs), "attempts": len(atts)}, indent=1))
    return provenance_exit(ver["status"]), out


def main() -> None:
    try:
        _main()
    except Refusal as r:
        print(f"ev_01: {r}", file=sys.stderr)
        sys.exit(EXIT_PROVENANCE)


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, out=True):
        p.add_argument("--sessions", help="comma-separated frozen session keys (default: all eight)")
        p.add_argument("--session-dir", help="a session folder outside the frozen set (needs --legacy-diagnostic)")
        p.add_argument("--baseline", default=str(B1_BASELINE.relative_to(PROJECT_ROOT)))
        p.add_argument("--legacy-diagnostic", action="store_true",
                       help="allow missing provenance; results are reported as unverified (exit 3 at best)")
        if out:
            p.add_argument("--out", required=True)
            p.add_argument("--overwrite", action="store_true",
                           help="replace an existing --out only if this harness created it")
    common(sub.add_parser("verify"), out=False)
    common(sub.add_parser("replay"))
    c = sub.add_parser("compare")
    c.add_argument("--baseline", default=str(B1_BASELINE.relative_to(PROJECT_ROOT)))
    c.add_argument("--replay", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--overwrite", action="store_true")
    r = sub.add_parser("run")
    common(r)
    for p in (c, r):
        p.add_argument("--confidence-tol", type=float, default=DEFAULT_TOL["confidence_abs"])
        p.add_argument("--time-tol", type=float, default=DEFAULT_TOL["time_s_abs"])
    args = ap.parse_args()
    root = lambda p: (PROJECT_ROOT / p).resolve()
    if args.cmd == "compare":
        sys.exit(run_compare(root(args.baseline), root(args.replay), root(args.out),
                             {"confidence_abs": args.confidence_tol, "time_s_abs": args.time_tol}, args.overwrite))
    sessions = select_sessions(args.sessions, args.session_dir)
    if args.cmd == "verify":
        bp = root(args.baseline) / "provenance.json"
        ver = verify_provenance(sessions, json.loads(bp.read_text()) if bp.exists() else None,
                                legacy_diagnostic=args.legacy_diagnostic)
        print(json.dumps(ver, indent=1, default=str))
        sys.exit(provenance_exit(ver["status"]))
    if args.cmd == "replay":
        code, _ = run_replay(sessions, root(args.out), root(args.baseline), args.legacy_diagnostic, args.overwrite)
        sys.exit(code)
    out = prepare_out(root(args.out), args.overwrite, protected=protected_roots([root(args.baseline)]))
    code, rdir = run_replay(sessions, out / "replay", root(args.baseline), args.legacy_diagnostic, False)
    if rdir is None:
        sys.exit(code)
    sys.exit(run_compare(root(args.baseline), rdir, out / "comparison",
                         {"confidence_abs": args.confidence_tol, "time_s_abs": args.time_tol}))


if __name__ == "__main__":
    main()
