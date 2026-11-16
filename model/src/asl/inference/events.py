"""Persisted inference events (`events.jsonl`): schema v4 writer and a reader for every schema.

One JSON object per closed segment. Schema v4 keeps every key of the earlier, unversioned files with the same
meaning and adds `schema_version` plus the SignEvent observation fields (see recognizer.SignEvent).

Earlier files carry no version. Their generation is recognised from the keys (never rewritten):
- v1: no `first_hand_s` (sessions up to 2026-10-19 075328, and the dataset-clip simulations);
- v2: `first_hand_s` / `run_start_s` but no `suppressed` (live s6_03 sessions from 2026-10-19 084115);
- v3: `suppressed` present (s6_05 `replay_*` outputs).
Reading a legacy record leaves every field it did not store as None ("not observed"); in particular
`suppressed` is None (unknown) unless the record has the key, and no v4 observation field is reconstructed.

Cooldown semantics (unchanged across schemas): `suppressed` = cooldown condition met (the segment started inside
the cooldown; evaluated for rejected segments too). `emit_block_reason == "cooldown_suppressed"` = the cooldown was
the decisive reason for not emitting. In `block_conditions` the token "cooldown_suppressed" means only "condition
met". SignEvent.cooldown_blocked / cooldown_condition_met expose the two meanings; both are derived, not stored.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from asl.inference.postprocess import Prediction
from asl.inference.recognizer import BLOCK_REASONS, CLOSE_REASONS, SignEvent

EVENT_SCHEMA_VERSION = 4
# what `emitted_at_s` measures: the live tool's wall clock after push() returned (includes classification), the
# closing frame's stream time in an offline replay, or the closing frame's stream time of a file/stream run
EMITTED_AT_KINDS = ("live_wall_clock", "replay_closing_frame", "stream_closing_frame")
LEGACY_KEYS = ("emitted_at_s", "start_s", "first_hand_s", "run_start_s", "end_s", "last_hand_s", "frames", "forced",
               "status", "label", "confidence", "reason", "emitted", "top_k")
OBSERVATION_KEYS = ("segment_id", "raw_status", "suppressed", "cooldown_gap_s", "emit_block_reason", "block_conditions",
                    "first_frame_index", "last_frame_index", "first_seq", "last_seq", "classify_ms", "close_reason")
V4_KEYS = ("schema_version", *LEGACY_KEYS, *OBSERVATION_KEYS, "emitted_at_kind")
BLOCKING = tuple(r for r in BLOCK_REASONS if r != "emitted")


def record_schema(rec: dict) -> int:
    """Schema of one record: its `schema_version`, else the legacy generation recognised from its keys."""
    if "schema_version" in rec:
        return int(rec["schema_version"])
    if "first_hand_s" not in rec:
        return 1
    return 3 if "suppressed" in rec else 2


def event_to_record(ev: SignEvent, emitted_at_s: float, emitted_at_kind: str) -> dict:
    """Schema v4 record of one event. Every observation field is written as the recognizer set it (None stays
    null, e.g. first_seq when no capture sequence number was passed to push())."""
    if emitted_at_kind not in EMITTED_AT_KINDS:
        raise ValueError(f"emitted_at_kind must be one of {EMITTED_AT_KINDS}")
    p = ev.prediction
    rec = {"schema_version": EVENT_SCHEMA_VERSION, "emitted_at_s": emitted_at_s, "start_s": ev.start_s,
           "first_hand_s": ev.first_hand_s, "run_start_s": ev.run_start_s, "end_s": ev.end_s,
           "last_hand_s": ev.last_hand_s, "frames": ev.frames, "forced": ev.forced, "status": p.status,
           "label": p.label, "confidence": p.confidence, "reason": p.reason, "emitted": ev.emitted,
           "top_k": [[l, c] for l, c in p.top_k]}
    for k in OBSERVATION_KEYS:
        v = getattr(ev, k)
        rec[k] = list(v) if isinstance(v, tuple) else v
    rec["emitted_at_kind"] = emitted_at_kind
    return rec


def validate_record(rec: dict) -> list[str]:
    """Problems with a schema v4 record (empty list = valid). Legacy records are not validated against v4."""
    if record_schema(rec) != EVENT_SCHEMA_VERSION:
        return [f"schema_version {rec.get('schema_version')!r} is not {EVENT_SCHEMA_VERSION}"]
    out = [f"missing key {k}" for k in V4_KEYS if k not in rec]
    out += [f"unknown key {k}" for k in rec if k not in V4_KEYS]
    if out:
        return out
    if rec["status"] not in ("ok", "low_confidence", "rejected"):
        out.append(f"status {rec['status']!r}")
    if rec["raw_status"] not in ("ok", "rejected", None):
        out.append(f"raw_status {rec['raw_status']!r}")
    if rec["raw_status"] is not None and (rec["raw_status"] == "rejected") != (rec["status"] == "rejected"):
        out.append("raw_status and status disagree on rejection")
    if not isinstance(rec["suppressed"], bool):
        out.append("suppressed must be true/false in v4")
    if rec["emit_block_reason"] not in BLOCK_REASONS:
        out.append(f"emit_block_reason {rec['emit_block_reason']!r}")
    conds = rec["block_conditions"]
    if not isinstance(conds, list) or any(c not in BLOCKING for c in conds):
        out.append(f"block_conditions {conds!r}")
    elif rec["emitted"] is not None:
        if rec["emit_block_reason"] != "emitted" or conds:
            out.append("an emitted event must have emit_block_reason 'emitted' and no block_conditions")
    elif not conds or rec["emit_block_reason"] != conds[0]:
        out.append("emit_block_reason must be the first of block_conditions for a non-emitted event")
    elif rec["suppressed"] != ("cooldown_suppressed" in conds):
        out.append("suppressed disagrees with block_conditions")
    if rec["close_reason"] not in CLOSE_REASONS:
        out.append(f"close_reason {rec['close_reason']!r}")
    elif (rec["close_reason"] == "forced_cut") != bool(rec["forced"]):
        out.append("close_reason and forced disagree")
    if rec["emitted_at_kind"] not in EMITTED_AT_KINDS:
        out.append(f"emitted_at_kind {rec['emitted_at_kind']!r}")
    fi, li = rec["first_frame_index"], rec["last_frame_index"]
    if not (isinstance(fi, int) and isinstance(li, int) and 0 <= fi <= li and li - fi + 1 >= rec["frames"]):
        out.append(f"frame indices {fi}..{li} do not cover {rec['frames']} frames")
    for k in ("cooldown_gap_s", "classify_ms", "emitted_at_s", "start_s", "end_s"):
        v = rec[k]
        if v is not None and not (isinstance(v, (int, float)) and math.isfinite(v)):
            out.append(f"{k} must be a finite number or null")
    return out


def record_to_event(rec: dict) -> tuple[SignEvent, float, dict]:
    """(SignEvent, emitted_at_s, info) from a record of any schema. info: {"schema", "emitted_at_kind",
    "observed"}: `observed` lists the observation keys the record actually stored. Fields a legacy record did
    not store are None; nothing is inferred."""
    schema = record_schema(rec)
    p = Prediction(rec["status"], rec.get("label"), None, rec.get("confidence"),
                   tuple((l, c) for l, c in rec.get("top_k") or ()), rec.get("reason") or "")
    obs = {k: rec[k] for k in OBSERVATION_KEYS if k in rec}
    if isinstance(obs.get("block_conditions"), list):
        obs["block_conditions"] = tuple(obs["block_conditions"])
    obs.setdefault("suppressed", None)                 # unknown unless stored
    ev = SignEvent(p, rec.get("emitted"), rec["start_s"], rec["end_s"], rec["frames"], bool(rec.get("forced")),
                   rec.get("last_hand_s"), rec.get("first_hand_s"), run_start_s=rec.get("run_start_s"), **obs)
    info = {"schema": schema, "emitted_at_kind": rec.get("emitted_at_kind"),
            "observed": sorted(k for k in OBSERVATION_KEYS if k in rec)}
    return ev, rec["emitted_at_s"], info


def write_events(path: Path, events: list[tuple], emitted_at_kind: str) -> None:
    """Write (SignEvent, emitted_at_s) pairs as schema v4 events.jsonl; every record is validated first."""
    lines = []
    for ev, at in events:
        rec = event_to_record(ev, at, emitted_at_kind)
        problems = validate_record(rec)
        if problems:
            raise ValueError(f"invalid event record (segment {ev.segment_id}): {problems}")
        lines.append(json.dumps(rec))
    Path(path).write_text("".join(l + "\n" for l in lines))


def read_events(path: Path) -> tuple[list[tuple], dict]:
    """(SignEvent, emitted_at_s) pairs from an events.jsonl of any schema, plus a summary
    {"schemas": sorted schemas found, "records": n, "observed": keys stored by every record}."""
    pairs, schemas, observed = [], set(), None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        ev, at, info = record_to_event(json.loads(line))
        pairs.append((ev, at))
        schemas.add(info["schema"])
        observed = set(info["observed"]) if observed is None else observed & set(info["observed"])
    return pairs, {"schemas": sorted(schemas), "records": len(pairs), "observed": sorted(observed or ())}
