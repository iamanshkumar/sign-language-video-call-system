"""Phase B / B3: SignEvent observation fields and event schema v4 (asl.inference.events).

Synthetic checkpoint and landmark streams (helpers from test_inference.py); historical events.jsonl files are
read only."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from asl.config import PROJECT_ROOT
from asl.inference import SignRecognizer, StreamingRecognizer
from asl.inference.evaluation import Attempt, score_attempt
from asl.inference.events import (EVENT_SCHEMA_VERSION, OBSERVATION_KEYS, V4_KEYS, event_to_record, read_events,
                                  record_schema, record_to_event, validate_record, write_events)
from asl.inference.postprocess import Prediction
from asl.inference.recognizer import SignEvent

_spec = importlib.util.spec_from_file_location("ti", Path(__file__).with_name("test_inference.py"))
ti = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ti)
FPS32 = 32.0


@pytest.fixture()
def rec(tmp_path):
    p, c, _ = ti._export(tmp_path)
    return SignRecognizer.load(p, c, ti.C2, ti.C3)


def _push_all(sr, spans, fps=30.0, seq=None):
    """Like test_inference._stream, optionally passing a capture sequence number per frame."""
    evs, t, i = [], 0.0, 0
    for secs, hands in spans:
        for _ in range(int(round(secs * fps))):
            c, o, v = ti._frame(t, hands)
            ev = sr.push(t, c, o, v, seq=None if seq is None else seq(i))
            if ev:
                evs.append(ev)
            t += 1 / fps
            i += 1
    return evs, t


# ---------------------------------------------------------------- observation fields set by the recognizer
def test_recognizer_sets_every_observation_field(rec):
    sr = StreamingRecognizer(rec, 640, 480)
    evs, _ = _push_all(sr, [(1.0, False), (1.5, True), (1.0, False), (1.2, True), (1.0, False)])
    a, b = evs
    assert (a.segment_id, b.segment_id) == (0, 1)
    for e in evs:
        assert e.raw_status == "ok" and e.emit_block_reason == "emitted" and e.block_conditions == ()
        assert e.suppressed is False and e.close_reason == "rest"
        assert e.last_frame_index - e.first_frame_index + 1 == e.frames         # contiguous frames
        assert e.start_s == pytest.approx(e.first_frame_index / 30) and e.end_s == pytest.approx(e.last_frame_index / 30)
        assert isinstance(e.classify_ms, float) and e.classify_ms > 0
        assert e.first_seq is None and e.last_seq is None                      # not passed: not invented
    assert a.cooldown_gap_s is None
    assert b.cooldown_gap_s == pytest.approx(b.first_hand_s - a.end_s)        # gap computed even at cooldown 0
    assert b.first_frame_index > a.first_frame_index


def test_capture_sequence_numbers_are_recorded_only_when_given(rec):
    sr = StreamingRecognizer(rec, 640, 480)
    evs, _ = _push_all(sr, [(1.0, False), (1.5, True), (1.0, False)], seq=lambda i: 1000 + 2 * i)
    e = evs[0]
    assert (e.first_seq, e.last_seq) == (1000 + 2 * e.first_frame_index, 1000 + 2 * e.last_frame_index)
    plain, _ = _push_all(StreamingRecognizer(rec, 640, 480), [(1.0, False), (1.5, True), (1.0, False)])
    same = lambda x: (x.prediction, x.emitted, x.start_s, x.end_s, x.frames, x.segment_id, x.first_frame_index)
    assert same(plain[0]) == same(e)                                            # seq never changes recognition


def test_rejected_segment(rec):
    sr = StreamingRecognizer(rec, 640, 480, pre_roll_s=0.0)
    evs, _ = _push_all(sr, [(0.3, True), (0.5, False)])
    e = evs[0]
    assert (e.raw_status, e.prediction.status, e.emit_block_reason, e.block_conditions) == \
        ("rejected", "rejected", "rejected", ("rejected",))


def test_low_confidence(rec):
    sr = StreamingRecognizer(rec, 640, 480, confidence_threshold=1.0)
    e = _push_all(sr, [(0.5, False), (1.5, True), (0.6, False)])[0][0]
    assert (e.raw_status, e.prediction.status, e.emit_block_reason, e.block_conditions) == \
        ("ok", "low_confidence", "low_confidence", ("low_confidence",))


def test_smoother_withheld(rec):
    sr = StreamingRecognizer(rec, 640, 480, smoothing_window=3, smoothing_min_votes=2)
    e = _push_all(sr, [(0.5, False), (1.5, True), (0.6, False)])[0][0]           # 1 vote of the 2 needed
    assert e.prediction.status == "ok" and e.emitted is None and not e.suppressed
    assert (e.emit_block_reason, e.block_conditions) == ("smoother_withheld", ("smoother_withheld",))


def test_cooldown_suppressed_with_exact_gap(rec):
    sr = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5)
    cut, cont = _push_all(sr, [(0.5, False), (3.0, True), (1.0, False)], fps=FPS32)[0]
    assert cut.close_reason == "forced_cut" and cut.forced and cut.emit_block_reason == "emitted"
    assert cont.suppressed and cont.emit_block_reason == "cooldown_suppressed"
    assert cont.block_conditions == ("cooldown_suppressed",) and cont.emitted is None
    assert cont.cooldown_gap_s == 1 / 32 == cont.first_hand_s - cut.end_s


@pytest.mark.parametrize("threshold, spans, expect", [
    (1.0, [(0.5, False), (3.0, True), (1.0, False)], ("low_confidence", "cooldown_suppressed")),
])
def test_multiple_conditions_keep_all_and_report_precedence(rec, threshold, spans, expect):
    sr = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5, confidence_threshold=threshold)
    cont = _push_all(sr, spans, fps=FPS32)[0][1]
    assert cont.block_conditions == expect and cont.emit_block_reason == expect[0] and cont.suppressed


def test_rejected_and_suppressed_flicker(rec):
    """A rejected flicker right after an accepted sign: both conditions recorded, rejected takes precedence."""
    sr = StreamingRecognizer(rec, 640, 480, pre_roll_s=0.0, cooldown_s=0.5)
    sign, flicker = _push_all(sr, [(0.5, False), (1.5, True), (16 / 32, False), (4 / 32, True), (16 / 32, False)],
                              fps=FPS32)[0]
    assert sign.emit_block_reason == "emitted"
    assert flicker.block_conditions == ("rejected", "cooldown_suppressed") and flicker.emit_block_reason == "rejected"


def test_flush_close_reason(rec):
    sr = StreamingRecognizer(rec, 640, 480)
    _push_all(sr, [(0.5, False), (1.5, True)])
    e = sr.flush()
    assert e.close_reason == "flush" and not e.forced and e.segment_id == 0


# ---------------------------------------------------------------- schema v4 serialization
def _events(rec):
    sr = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5)
    evs, t = _push_all(sr, [(0.5, False), (3.0, True), (1.0, False), (0.3, True), (0.6, False)])
    return [(e, e.end_s + 0.04) for e in evs]


def test_v4_round_trip_and_validation(rec, tmp_path):
    pairs = _events(rec)
    path = tmp_path / "events.jsonl"
    write_events(path, pairs, "live_wall_clock")
    records = [json.loads(l) for l in path.read_text().splitlines()]
    assert all(r["schema_version"] == EVENT_SCHEMA_VERSION and list(r) == list(V4_KEYS) for r in records)
    assert all(validate_record(r) == [] for r in records)
    back, info = read_events(path)
    assert info == {"schemas": [4], "records": len(pairs), "observed": sorted(OBSERVATION_KEYS)}
    for (e, at), (f, at2) in zip(pairs, back):
        assert at == at2
        for k in ("emitted", "start_s", "end_s", "frames", "forced", "last_hand_s", "first_hand_s", "run_start_s",
                  *OBSERVATION_KEYS):
            assert getattr(e, k) == getattr(f, k), k
        assert (e.prediction.status, e.prediction.label, e.prediction.confidence, e.prediction.top_k) == \
            (f.prediction.status, f.prediction.label, f.prediction.confidence, f.prediction.top_k)
    for r in records:                                                          # record -> event -> same record
        ev, at, _ = record_to_event(r)
        assert event_to_record(ev, at, r["emitted_at_kind"]) == r
    assert {r["emit_block_reason"] for r in records} >= {"emitted", "cooldown_suppressed"}
    with pytest.raises(ValueError):
        event_to_record(pairs[0][0], 1.0, "wall")                              # unknown timestamp kind


def test_validation_rejects_inconsistent_records(rec):
    good = event_to_record(*_events(rec)[0], "replay_closing_frame")
    assert validate_record(good) == []
    bad = [dict(good, emit_block_reason="smoother_withheld"), dict(good, suppressed=None),
           dict(good, emitted_at_kind="clock"), dict(good, close_reason="rest"),
           {k: v for k, v in good.items() if k != "segment_id"}, dict(good, extra=1),
           dict(good, raw_status="rejected"), dict(good, last_frame_index=good["first_frame_index"])]
    assert all(validate_record(b) for b in bad)


def test_missing_optional_values_stay_null(rec, tmp_path):
    """first_seq/last_seq are null when not captured; a v4 file still validates."""
    path = tmp_path / "e.jsonl"
    write_events(path, _events(rec), "replay_closing_frame")
    r = json.loads(path.read_text().splitlines()[0])
    assert r["first_seq"] is None and r["last_seq"] is None and r["cooldown_gap_s"] is None
    assert validate_record(r) == []


# ---------------------------------------------------------------- legacy schemas v1-v3
V1 = {"emitted_at_s": 3.3, "start_s": 2.2, "end_s": 3.2, "last_hand_s": 2.8, "frames": 30, "forced": False,
      "status": "ok", "label": "egypt", "confidence": 0.57, "reason": "", "emitted": "egypt", "top_k": [["egypt", 0.57]]}
V2 = dict(V1, first_hand_s=2.3, run_start_s=2.3)
V3 = dict(V2, suppressed=True, emitted=None)


@pytest.mark.parametrize("rec_, schema, suppressed", [(V1, 1, None), (V2, 2, None), (V3, 3, True)])
def test_legacy_records_are_read_without_fabrication(rec_, schema, suppressed):
    ev, at, info = record_to_event(rec_)
    assert record_schema(rec_) == schema == info["schema"] and at == rec_["emitted_at_s"]
    assert ev.suppressed is suppressed and info["emitted_at_kind"] is None
    assert info["observed"] == (["suppressed"] if schema == 3 else [])
    for k in OBSERVATION_KEYS:
        if k != "suppressed":
            assert getattr(ev, k) is None, k                                    # never reconstructed
    assert validate_record(rec_) != []                                          # not a v4 record


HIST = PROJECT_ROOT / "reports" / "step6" / "webcam_eval"


@pytest.mark.skipif(not HIST.exists(), reason="historical webcam_eval reports not present")
def test_every_historical_events_file_is_readable():
    files = sorted(HIST.glob("*/events.jsonl")) + sorted(HIST.glob("*/replay_*/events.jsonl"))
    assert len(files) >= 21
    seen = set()
    for f in files:
        before = f.read_bytes()
        pairs, info = read_events(f)
        assert info["records"] == len(f.read_text().splitlines()) > 0
        assert set(info["schemas"]) <= {1, 2, 3}
        seen |= set(info["schemas"])
        for e, _ in pairs:
            assert e.segment_id is None and e.emit_block_reason is None and e.raw_status is None
            assert e.first_frame_index is None and e.classify_ms is None and e.close_reason is None
        assert f.read_bytes() == before                                         # read-only
    assert seen == {1, 2, 3}


# ---------------------------------------------------------------- canonical scorer on v4 and legacy events
def _attempt(events, expected="water"):
    a = Attempt(0, expected, 3.0, 8.0, ready_start_s=0.0)
    a.events = [(e, e.end_s) for e in events]
    return a


def _legacy(label, first, emitted, status="ok", suppressed=None, recorded_first=True):
    rec_ = {"emitted_at_s": first + 1.5, "start_s": first - 0.5, "end_s": first + 1.4, "last_hand_s": first + 1.0,
            "frames": 40, "forced": False, "status": status, "label": label, "confidence": 0.8, "reason": "",
            "emitted": emitted, "top_k": [[label, 0.8]]}
    if recorded_first:
        rec_.update(first_hand_s=first, run_start_s=first)
    if suppressed is not None:
        rec_["suppressed"] = suppressed
    return record_to_event(rec_)[0]


def test_scorer_uses_observed_reasons_on_v4_events(rec):
    smooth = StreamingRecognizer(rec, 640, 480, smoothing_window=3, smoothing_min_votes=2)
    withheld = _push_all(smooth, [(0.5, False), (1.5, True), (0.6, False)])[0][0]
    cool = StreamingRecognizer(rec, 640, 480, max_segment_s=2.0, cooldown_s=0.5)
    cont = _push_all(cool, [(0.5, False), (3.0, True), (1.0, False)])[0][1]
    shift = lambda e: SignEvent(e.prediction, e.emitted, 3.5, 5.0, e.frames, e.forced, 4.6, 4.0, e.suppressed, 4.0,
                                emit_block_reason=e.emit_block_reason, block_conditions=e.block_conditions)
    r = score_attempt(_attempt([shift(withheld), shift(cont)]))
    assert r["outcome"] == "missed_not_emitted" and r["uncertainties"] == []
    assert r["not_emitted_reasons"] == {"smoother_withheld": 1, "cooldown_suppressed": 1}


def test_scorer_marks_what_legacy_records_cannot_tell():
    r = score_attempt(_attempt([_legacy("water", 4.0, None)]))                  # ok, not emitted, v2: why?
    assert r["outcome"] == "missed_not_emitted" and r["not_emitted_reasons"] == {"unknown_legacy": 1}
    assert set(r["uncertainties"]) == {"not_emitted_reason_unknown", "suppression_not_recorded"}
    assert r["cooldown_condition_after_go"] == r["cooldown_blocked_after_go"] == 0 and r["suppression_unknown_after_go"] == 1
    r3 = score_attempt(_attempt([_legacy("water", 4.0, None, suppressed=True)]))   # v3: recorded
    assert r3["not_emitted_reasons"] == {"cooldown_suppressed": 1} and r3["uncertainties"] == []
    ok = score_attempt(_attempt([_legacy("water", 4.0, "water")]))             # emitted: outcome certain
    assert ok["outcome"] == "correct" and ok["uncertainties"] == ["suppression_not_recorded"]
    v1 = score_attempt(_attempt([_legacy("water", 4.0, "water", recorded_first=False)]))
    assert "signing_start_from_segment_start" in v1["uncertainties"]


def test_scoring_does_not_mutate_input_events(rec):
    pairs = _events(rec)
    a = _attempt([e for e, _ in pairs])
    snapshot = copy.deepcopy(a.events)
    score_attempt(a)
    assert a.events == snapshot and all(x[0] is y[0] for x, y in zip(a.events, [(e, 0) for e, _ in pairs]))
