"""Phase B / B2: canonical emission scorer (asl.inference.evaluation.score_attempt, scorer v4).

Synthetic SignEvents only (no model, no data). Each attempt: WAIT from ready_start_s, GO at start_s, window to
end_s. Signing start = first_hand_s (run_start_s when given)."""
import pytest

from asl.inference.evaluation import (OUTCOMES, Attempt, answer_event, assign_events, attempt_row, score_attempt,
                                      summarize_scored)
from asl.inference.postprocess import Prediction
from asl.inference.recognizer import SignEvent


def ev(label, first, last, *, status="ok", conf=0.8, emitted="same", suppressed=False, top=None, run=None):
    """status ok / low_confidence / rejected. emitted="same" emits the label when the recognizer would
    (ok and not suppressed); pass None or a string to force it (e.g. a smoother decision)."""
    rejected = status == "rejected"
    p = Prediction(status, None if rejected else label, None if rejected else 0, None if rejected else conf,
                   () if rejected else tuple(top or [(label, conf)]), "too_few_decoded_frames" if rejected else "")
    if emitted == "same":
        emitted = label if status == "ok" and not suppressed else None
    return SignEvent(p, emitted, first - 0.5, last + 0.4, 40, False, last, first, suppressed, run)


def attempt(events, expected="water", go=3.0, end=8.0, ready=0.0):
    a = Attempt(0, expected, go, end, ready_start_s=ready)
    a.events = [(e, e.end_s + 0.03) for e in events]
    return a


def test_correct_emitted_prediction():
    r = score_attempt(attempt([ev("water", 4.0, 5.0)]))
    assert (r["outcome"], r["answer"], r["correct"], r["answered"]) == ("correct", "water", True, True)
    assert r["duplicate_emissions"] == 0 and r["raw_answer"] == "water" and not r["raw_differs_from_answer"]
    assert r["delay_s"] == pytest.approx(0.43) and r["scorer_version"] == 4


def test_incorrect_emitted_prediction():
    r = score_attempt(attempt([ev("wet", 4.0, 5.0, top=[("wet", 0.6), ("water", 0.3)])]))
    assert (r["outcome"], r["answer"], r["correct"], r["answered"]) == ("incorrect", "wet", False, True)
    assert r["answer_in_top5"] and not r["raw_correct"] and r["raw_in_top5"]


def test_no_segment_produced():
    r = score_attempt(attempt([]))
    assert r["outcome"] == "missed_no_segment" and not r["answered"] and r["answer"] is None
    assert r["segments"] == 0 and r["no_segment_after_go"] and r["raw_answer"] is None
    assert r["legacy_v3_outcome"] == "missed"


def test_segment_rejected_before_emission():
    r = score_attempt(attempt([ev(None, 4.0, 4.2, status="rejected")]))
    assert r["outcome"] == "missed_not_emitted" and r["not_emitted_reasons"] == {"rejected": 1}
    assert r["rejected_after_go"] == 1 and r["rejection_reasons_after_go"] == ["too_few_decoded_frames"]
    assert r["raw_answer"] is None and r["raw_status_first_after_go"] == "rejected"
    assert r["legacy_v3_outcome"] == "rejected"          # v3 scored the rejected segment as the answer


def test_rejected_then_accepted_segment_answers_with_the_emission():
    r = score_attempt(attempt([ev(None, 3.5, 3.7, status="rejected"), ev("water", 4.5, 6.0)]))
    assert (r["outcome"], r["answer"], r["duplicate_emissions"]) == ("correct", "water", 0)
    assert r["not_emitted_reasons"] == {"rejected": 1}
    assert (r["legacy_v3_outcome"], r["legacy_v3_duplicates"]) == ("rejected", 1)   # the v3 inconsistency


def test_segment_suppressed_by_cooldown():
    r = score_attempt(attempt([ev("water", 4.0, 5.0, suppressed=True)]))
    assert r["outcome"] == "missed_not_emitted" and r["not_emitted_reasons"] == {"cooldown_suppressed": 1}
    assert r["cooldown_condition_after_go"] == r["cooldown_blocked_after_go"] == 1 and r["raw_answer"] == "water" and r["raw_correct"]
    assert r["raw_differs_from_answer"]                                    # raw correct, nothing emitted
    assert r["legacy_v3_outcome"] == "missed"                              # v3: "no segment detected"


def test_low_confidence_and_smoother_blocks_are_named():
    r = score_attempt(attempt([ev("water", 4.0, 4.8, status="low_confidence", conf=0.3),
                               ev("water", 5.0, 6.0, emitted=None)]))    # accepted, withheld by the smoother
    assert r["outcome"] == "missed_not_emitted"
    assert r["not_emitted_reasons"] == {"low_confidence": 1, "smoother_withheld": 1}
    assert r["raw_answer"] == "water" and r["raw_correct"] and r["legacy_v3_outcome"] == "low_confidence"


def test_multiple_segments_and_duplicate_emissions():
    """Forced-cut continuation and a second burst in the same window: the first emission answers, the
    others are duplicates; a suppressed continuation is not a duplicate."""
    r = score_attempt(attempt([ev("church", 3.5, 4.5), ev("water", 4.6, 5.5, suppressed=True),
                               ev("water", 6.0, 6.8), ev("wet", 7.0, 7.5)]))
    assert (r["outcome"], r["answer"]) == ("incorrect", "church")
    assert r["segments_after_go"] == 4 and r["emitted_after_go"] == 3 and r["duplicate_emissions"] == 2
    assert r["not_emitted_after_go"] == 1 and r["cooldown_condition_after_go"] == r["cooldown_blocked_after_go"] == 1


def test_raw_correct_but_nothing_emitted():
    r = score_attempt(attempt([ev("water", 4.0, 5.0, suppressed=True), ev(None, 6.0, 6.2, status="rejected")]))
    assert r["outcome"] == "missed_not_emitted" and r["raw_correct"] and r["answer"] is None
    assert r["not_emitted_reasons"] == {"cooldown_suppressed": 1, "rejected": 1}


def test_raw_incorrect_but_emitted_correct():
    """Possible with the event structure: the first accepted post-GO segment is suppressed (it followed a pre-GO
    segment inside the cooldown, as in session 2), a later segment is emitted and correct."""
    r = score_attempt(attempt([ev("bird", 2.0, 2.9), ev("wet", 3.2, 3.9, suppressed=True), ev("water", 5.0, 6.0)]))
    assert (r["outcome"], r["answer"], r["raw_answer"]) == ("correct", "water", "wet")
    assert not r["raw_correct"] and r["raw_differs_from_answer"]
    assert r["segments_pre_go"] == 1 and r["emitted_pre_go"] == 1 and r["pre_go_labels"] == ["bird"]


def test_pre_go_only_is_its_own_outcome():
    r = score_attempt(attempt([ev("water", 2.0, 4.0)]))          # hands up from WAIT; emitted, but not scorable
    assert r["outcome"] == "missed_pre_go_only" and not r["answered"] and r["emitted_pre_go"] == 1
    assert r["no_segment_after_go"] and r["legacy_v3_outcome"] == "pre_go_only"


def test_matching_attempts_without_and_with_several_candidates():
    """assign_events attaches each event to at most one attempt: an attempt with no matching segment is
    missed_no_segment, an attempt with several candidates is answered once, orphans are not scored."""
    a0, a1, a2 = (Attempt(0, "water", 3.0, 8.0, ready_start_s=0.0), Attempt(1, "red", 11.0, 16.0, ready_start_s=8.0),
                  Attempt(2, "blue", 19.0, 24.0, ready_start_s=16.0))
    evs = [ev("red", 12.0, 13.0), ev("red", 13.5, 14.5), ev("blue", 14.8, 15.5),   # three candidates for a1
           ev("x", 40.0, 41.0)]                                                     # outside every attempt
    orphans = assign_events([a0, a1, a2], [(e, e.end_s) for e in evs], 1.5)
    rows = [score_attempt(a) for a in (a0, a1, a2)]
    assert [r["outcome"] for r in rows] == ["missed_no_segment", "correct", "missed_no_segment"]
    assert rows[1]["duplicate_emissions"] == 2 and len(orphans) == 1
    assert sum(r["segments"] for r in rows) + len(orphans) == len(evs)            # nothing counted twice
    assert answer_event(a1)[0] is evs[0]


def test_summary_denominators_are_explicit_and_consistent():
    rows = [score_attempt(attempt(e)) for e in (
        [ev("water", 4.0, 5.0)], [ev("wet", 4.0, 5.0), ev("water", 6.0, 7.0)], [],
        [ev(None, 4.0, 4.2, status="rejected")], [ev("water", 4.0, 5.0, suppressed=True)], [ev("water", 2.0, 4.0)])]
    s = summarize_scored(rows)
    assert s["attempts"] == 6 and sum(s["outcomes"].values()) == 6 and set(s["outcomes"]) == set(OUTCOMES)
    assert s["outcomes"] == {"correct": 1, "incorrect": 1, "missed_no_segment": 1, "missed_not_emitted": 2,
                             "missed_pre_go_only": 1}
    assert s["accuracy"] == {"numerator": 1, "denominator": 6, "value": pytest.approx(1 / 6)}
    assert s["coverage"]["numerator"] == 2 and s["precision_when_answered"]["denominator"] == 2
    assert s["attempts_with_duplicates"] == 1 and s["duplicate_emissions"] == 1
    assert s["not_emitted_reasons_after_go"] == {"rejected": 1, "cooldown_suppressed": 1}
    assert s["raw_diagnostic"]["raw_accuracy"]["numerator"] == 2          # attempts 1 and 5 (suppressed, raw right)
    assert s["segments"]["after_go"] == 5 and s["segments"]["pre_go"] == 1
    with pytest.raises(ValueError):
        summarize_scored([dict(rows[0], outcome="other")])


def test_legacy_view_is_unchanged():
    """attempt_row keeps scorer v3 semantics for the frozen experiment scripts."""
    a = attempt([ev(None, 3.5, 3.7, status="rejected"), ev("water", 4.5, 6.0)])
    r = attempt_row(a)
    assert (r["outcome"], r["duplicates"]) == ("rejected", 1)


def test_canonical_attempts_csv_keeps_the_replay_contract(tmp_path):
    """A session attempts.csv written from score_attempt rows (as s6_03 does) keeps the columns s6_05.replay()
    reads back (attempt, expected, ready_start_s, start_s, end_s) and identifies itself with scorer_version."""
    import pandas as pd
    a1 = attempt([ev("water", 4.0, 5.0)], ready=0.5)
    a2 = Attempt(1, "wet", 13.0, 18.0, ready_start_s=10.0)          # missed: no segment, None-valued fields
    path = tmp_path / "attempts.csv"
    pd.DataFrame([score_attempt(a1), score_attempt(a2)]).to_csv(path, index=False)
    back = pd.read_csv(path)
    assert {"attempt", "expected", "ready_start_s", "start_s", "end_s", "scorer_version"} <= set(back.columns)
    rows = [(int(r.attempt), r.expected, float(r.ready_start_s), float(r.start_s), float(r.end_s))
            for r in back.itertuples()]                               # the same reads as s6_05.replay()
    assert rows == [(0, "water", 0.5, 3.0, 8.0), (1, "wet", 10.0, 13.0, 18.0)]
    assert list(back.scorer_version) == [4, 4]
