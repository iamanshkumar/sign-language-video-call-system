"""Phase B / B1: behaviour-parity gate.

The synthetic tests check that the comparator detects every kind of behaviour change (always runnable). The
consistency test checks the tracked baseline against the repository (source-only). The replay test re-runs the 8
real-signer recordings and requires parity with reports/evaluation_baselines/b1_parity_20261115; it skips when
the private landmarks or the model are absent.
"""
import importlib.util
import json

import pandas as pd
import pytest

from asl.config import PROJECT_ROOT, load_yaml

BASELINE = PROJECT_ROOT / "reports" / "evaluation_baselines" / "b1_parity_20261115"


def _gate():
    spec = importlib.util.spec_from_file_location("ev_00", PROJECT_ROOT / "scripts" / "ev_00_parity_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seg(i, **kw):
    row = {"config": "live_default", "session": "S3", "core_session": True, "seg_index": i,
           "start_s": 1.0 + 3 * i, "end_s": 2.5 + 3 * i, "first_hand_s": 1.5 + 3 * i, "run_start_s": 1.5 + 3 * i,
           "last_hand_s": 2.1 + 3 * i, "frames": 45, "forced": False, "raw_status": "ok", "status": "ok",
           "reason": "", "label": f"w{i}", "confidence": 0.8, "threshold": 0.0, "passes_threshold": True,
           "top_k_labels": json.dumps([f"w{i}", "x"]), "top_k_confidences": json.dumps([0.8, 0.1]),
           "cooldown_s": 0.5, "cooldown_gap_s": None, "suppressed": False, "emitted": f"w{i}",
           "emitted_at_s": 2.5 + 3 * i, "attempt": i, "role": "answer"}
    row.update(kw)
    return row


def _table(rows):
    return pd.DataFrame(rows)


BASE = [_seg(0), _seg(1), _seg(2, raw_status="rejected", status="rejected", reason="too_few_decoded_frames",
                         label=None, confidence=None, top_k_labels="[]", top_k_confidences="[]", emitted=None)]


def test_identical_tables_have_parity(tmp_path):
    g = _gate()
    base = _table(BASE)
    assert g.compare_segments(base, _table(BASE)) == []
    base.to_csv(tmp_path / "s.csv", index=False)                       # CSV round trip (None/"" -> NaN)
    assert g.compare_segments(pd.read_csv(tmp_path / "s.csv"), _table(BASE)) == []


@pytest.mark.parametrize("field, value, expect", [
    ("start_s", 1.0 + 1e-6, "start_s"),                 # segment boundary
    ("end_s", 2.6, "end_s"),
    ("last_hand_s", 2.2, "last_hand_s"),
    ("frames", 44, "frames"),
    ("forced", True, "forced"),
    ("raw_status", "rejected", "raw_status"),            # accepted -> rejected
    ("status", "low_confidence", "status"),              # threshold decision
    ("label", "other", "label"),                         # raw top-1 prediction
    ("confidence", 0.8 + 2e-5, "confidence"),            # beyond the 1e-5 tolerance
    ("top_k_labels", json.dumps(["x", "w0"]), "top_k_labels"),
    ("suppressed", True, "suppressed"),                  # cooldown decision
    ("emitted", None, "emitted"),                        # emission
    ("emitted_at_s", 2.6, "emitted_at_s"),               # emission timestamp
])
def test_each_behaviour_change_is_detected(field, value, expect):
    cur = [dict(r) for r in BASE]
    cur[0][field] = value
    diffs = _gate().compare_segments(_table(BASE), _table(cur))
    assert len(diffs) == 1 and expect in diffs[0] and "seg 0" in diffs[0]


def test_confidence_within_tolerance_is_parity():
    cur = [dict(r) for r in BASE]
    cur[0]["confidence"] = 0.8 + 5e-6
    cur[1]["top_k_confidences"] = json.dumps([0.8 + 5e-6, 0.1])
    assert _gate().compare_segments(_table(BASE), _table(cur)) == []


def test_count_order_and_missing_session_are_detected():
    g = _gate()
    assert any("segment count 3 -> 2" in d for d in g.compare_segments(_table(BASE), _table(BASE[:2])))
    swapped = [dict(BASE[1], seg_index=0), dict(BASE[0], seg_index=1), BASE[2]]
    diffs = g.compare_segments(_table(BASE), _table(swapped))
    assert any("seg 0: label 'w0' -> 'w1'" in d for d in diffs) and any("seg 1" in d for d in diffs)
    extra = _table(BASE + [_seg(0, session="S4")])
    assert any("S4: not in baseline" in d for d in g.compare_segments(_table(BASE), extra))
    assert any("segment count 3 -> 0" in d for d in g.compare_segments(_table(BASE), _table(BASE).iloc[0:0]))


def test_metric_changes_are_detected():
    g = _gate()
    m = {"live_default": {"core_valid_attempts": {"attempts": {"correct_emitted": 37, "attempts_with_duplicates": 0}}}}
    changed = json.loads(json.dumps(m))
    changed["live_default"]["core_valid_attempts"]["attempts"]["attempts_with_duplicates"] = 1
    assert g.compare_metrics(m, m) == []
    assert g.compare_metrics(m, changed) == [
        "metrics live_default.core_valid_attempts.attempts.attempts_with_duplicates: 0 -> 1"]


def test_baseline_is_consistent_with_the_repository():
    """Source-only: the tracked baseline matches the configs, contract and evaluation set it was built from."""
    g = _gate()
    prov = json.loads((BASELINE / "provenance.json").read_text())
    cfg = load_yaml(PROJECT_ROOT / "configs" / "inference.yaml")
    assert prov["configurations"]["live_default"] == g.CONFIGS["live_default"] == cfg["postprocess"]
    assert prov["configurations"]["live_default"]["cooldown_s"] == 0.5
    assert prov["configurations"]["live_default"]["smoothing_window"] == 1
    for n in ("step2_landmarks.yaml", "step3_sequences.yaml"):              # preprocessing contract unchanged
        assert g.sha256(PROJECT_ROOT / "configs" / n) == prov["config_sha256"][n]
    assert g.sha256(g.REPLAY_SET / "manifest.csv") == prov["evaluation_set"]["manifest_sha256"]
    assert set(prov["recordings"]) == set(g.recordings()) and len(prov["recordings"]) == 8
    assert all(v["folder"].endswith("_camera_S01") for v in prov["recordings"].values())
    for v in prov["recordings"].values():                                  # segmentation as recorded live
        assert {k: v["recorded_settings"][k] for k in cfg["segmentation"]} == cfg["segmentation"]
    m = json.loads((BASELINE / "metrics.json").read_text())
    for config, dups in (("recorded", 14), ("live_default", 0)):
        a = m[config]["core_valid_attempts"]["attempts"]
        assert (a["total"], a["correct_emitted"], a["attempts_with_duplicates"]) == (92, 37, dups)
    seg = pd.read_csv(BASELINE / "segments.csv")
    assert len(seg) == 388 and seg.groupby("config").size().to_dict() == {"live_default": 194, "recorded": 194}


def _artifacts_present() -> bool:
    try:
        g = _gate()
        return (PROJECT_ROOT / "models" / "best_model.pt").exists() and all(
            (f / "landmarks.npz").exists() for f, _ in g.recordings().values())
    except Exception:
        return False


@pytest.mark.skipif(not _artifacts_present(),
                    reason="private real-signer landmarks.npz or models/best_model.pt absent (source-only checkout)")
def test_replay_matches_parity_baseline():
    """Integration gate: re-replaying the 8 recordings reproduces every baseline segment, emission and metric."""
    g = _gate()
    prov = json.loads((BASELINE / "provenance.json").read_text())
    inputs = g.verify_inputs()                                             # landmark + model hashes
    assert all(v["model_sha256"] == prov["model"]["sha256"] for v in inputs.values())
    assert {k: v["landmarks_sha256"] for k, v in inputs.items()} == \
        {k: v["landmarks_sha256"] for k, v in prov["recordings"].items()}
    segs, _, metrics = g.build()
    diffs = g.compare_segments(pd.read_csv(BASELINE / "segments.csv"), segs,
                               prov["tolerances"]["confidence_abs"], prov["tolerances"]["time_s_abs"])
    diffs += g.compare_metrics(json.loads((BASELINE / "metrics.json").read_text()), metrics)
    assert diffs == [], "\n".join(diffs[:50])
