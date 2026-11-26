"""Phase B3 follow-up: cooldown condition met vs actual cooldown suppression.

`SignEvent.suppressed` / `cooldown_condition_met`: the segment started inside the cooldown (evaluated for every
segment, rejected ones included). `cooldown_blocked`: the cooldown was the decisive reason it was not emitted
(`emit_block_reason == "cooldown_suppressed"`). Recognition and emission are unchanged."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from asl.config import PROJECT_ROOT
from asl.inference import SignRecognizer, StreamingRecognizer
from asl.inference.evaluation import Attempt, score_attempt, summarize_scored
from asl.inference.events import record_to_event

_spec = importlib.util.spec_from_file_location("ti", Path(__file__).with_name("test_inference.py"))
ti = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ti)
BASELINE = PROJECT_ROOT / "reports" / "evaluation_baselines" / "b1_parity_20261115"


@pytest.fixture()
def rec(tmp_path):
    p, c, _ = ti._export(tmp_path)
    return SignRecognizer.load(p, c, ti.C2, ti.C3)


def _attempt(events):
    a = Attempt(0, "alpha", 0.0, 100.0, ready_start_s=0.0)
    a.events = [(e, e.end_s) for e in events]
    return a


def test_rejected_segment_inside_cooldown_is_not_a_cooldown_suppression(rec):
    sr = StreamingRecognizer(rec, 640, 480, pre_roll_s=0.0, cooldown_s=0.5)
    sign, flicker = ti._stream(sr, [(0.5, False), (1.5, True), (16 / 32, False), (4 / 32, True), (16 / 32, False)],
                               fps=32.0)[0]
    assert flicker.prediction.status == "rejected" and flicker.cooldown_gap_s < 0.5
    assert flicker.suppressed is True and flicker.cooldown_condition_met is True       # condition met ...
    assert flicker.cooldown_blocked is False                                           # ... but not decisive
    assert flicker.emit_block_reason == "rejected"
    assert flicker.block_conditions == ("rejected", "cooldown_suppressed")             # still observable
    r = score_attempt(_attempt([sign, flicker]))
    assert (r["cooldown_condition_after_go"], r["cooldown_blocked_after_go"]) == (1, 0)
    assert r["not_emitted_reasons"] == {"rejected": 1}


def test_accepted_segment_suppressed_by_cooldown(rec):
    sr = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5)
    cut, cont = ti._stream(sr, [(0.5, False), (3.0, True), (1.0, False)])[0]
    assert cont.prediction.status == "ok" and cont.emitted is None
    assert cont.cooldown_condition_met and cont.cooldown_blocked and cont.emit_block_reason == "cooldown_suppressed"
    r = score_attempt(_attempt([cut, cont]))
    assert (r["cooldown_condition_after_go"], r["cooldown_blocked_after_go"]) == (1, 1)


def test_accepted_segment_outside_cooldown_is_emitted(rec):
    sr = StreamingRecognizer(rec, 640, 480, cooldown_s=0.5)
    a, b = ti._stream(sr, [(1.0, False), (1.2, True), (1.0, False), (1.2, True), (1.0, False)])[0]
    assert b.cooldown_gap_s >= 0.5 and b.emitted is not None
    assert b.cooldown_condition_met is False and b.cooldown_blocked is False and b.emit_block_reason == "emitted"


def test_multiple_conditions_low_confidence_inside_cooldown(rec):
    sr = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5, confidence_threshold=1.0)
    cont = ti._stream(sr, [(0.5, False), (3.0, True), (1.0, False)], fps=32.0)[0][1]
    assert cont.block_conditions == ("low_confidence", "cooldown_suppressed")
    assert cont.emit_block_reason == "low_confidence" and cont.cooldown_condition_met and not cont.cooldown_blocked
    s = summarize_scored([score_attempt(_attempt([cont]))])
    assert s["segments"]["cooldown_condition_after_go"] == 1 and s["segments"]["cooldown_blocked_after_go"] == 0
    assert s["not_emitted_reasons_after_go"] == {"low_confidence": 1}


@pytest.mark.parametrize("extra, blocked", [
    ({"suppressed": True, "status": "ok", "emitted": None}, True),              # v3: accepted + suppressed
    ({"suppressed": True, "status": "rejected", "label": None, "emitted": None}, False),
    ({"suppressed": False, "status": "ok", "emitted": None}, False),            # v3: smoother withheld
    ({"status": "ok", "emitted": None}, None),                                  # v2: not recorded -> unknown
    ({"status": "ok", "emitted": "alpha"}, False),                              # emitted
])
def test_legacy_records(extra, blocked):
    base = {"emitted_at_s": 2.0, "start_s": 0.5, "end_s": 1.9, "last_hand_s": 1.5, "first_hand_s": 1.0,
            "run_start_s": 1.0, "frames": 40, "forced": False, "label": "alpha", "confidence": 0.8, "reason": "",
            "top_k": [["alpha", 0.8]]}
    ev = record_to_event({**base, **extra})[0]
    assert ev.cooldown_blocked is blocked and ev.cooldown_condition_met == extra.get("suppressed")


def test_b1_counts_unchanged_and_split():
    """Source-only: the frozen B1 `suppressed` counts are the cooldown CONDITION (33 = 26 accepted + 7 rejected
    under live_default); actual suppressions are the accepted ones."""
    seg = pd.read_csv(BASELINE / "segments.csv")
    m = json.loads((BASELINE / "metrics.json").read_text())
    live = seg[seg.config == "live_default"]
    cond = live[live.suppressed]
    assert len(cond) == m["live_default"]["all_8_sessions"]["segments"]["suppressed"] == 33
    assert (cond.raw_status == "rejected").sum() == 7 and (cond.raw_status == "ok").sum() == 26
    assert (cond.emitted.isna()).all() and seg[seg.config == "recorded"].suppressed.sum() == 0
    assert m["live_default"]["core_valid_attempts"]["attempts"]["suppressed_segments_after_go"] == 16


def _artifacts_present():
    try:
        spec = importlib.util.spec_from_file_location("g", PROJECT_ROOT / "scripts" / "ev_00_parity_baseline.py")
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        return (PROJECT_ROOT / "models" / "best_model.pt").exists() and all(
            (f / "landmarks.npz").exists() for f, _ in g.recordings().values())
    except Exception:
        return False


@pytest.mark.skipif(not _artifacts_present(), reason="private real-signer landmarks.npz or model absent")
def test_replay_condition_vs_actual_suppression_counts():
    import pandas as pd  # noqa: F811

    spec = importlib.util.spec_from_file_location("g", PROJECT_ROOT / "scripts" / "ev_00_parity_baseline.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    rp = g._module(PROJECT_ROOT / "scripts" / "s6_05_replay_session.py", "rp")
    from asl.inference.evaluation import assign_events
    man = pd.read_csv(g.REPLAY_SET / "manifest.csv")
    seg_cond = seg_blocked = 0
    cv = [0, 0]
    for key, (folder, core) in g.recordings().items():
        ev, _, att = rp.replay(folder, g.CONFIGS["live_default"])
        seg_cond += sum(bool(e.cooldown_condition_met) for e, _ in ev)
        seg_blocked += sum(bool(e.cooldown_blocked) for e, _ in ev)
        assign_events(att, ev, g.GRACE_S)
        for a in att:
            excluded = man[(man.session == key) & (man.attempt == a.index)].iloc[0].excluded
            if core and not isinstance(excluded, str):
                r = score_attempt(a)
                cv[0] += r["cooldown_condition_after_go"]
                cv[1] += r["cooldown_blocked_after_go"]
    assert (seg_cond, seg_blocked) == (33, 26)
    assert cv == [16, 14]          # published "16 suppressed post-GO segments" = condition; actual = 14
