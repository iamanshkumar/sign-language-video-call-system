"""Phase B / B4: safe replay comparison harness (scripts/ev_01_replay_compare.py).

Unit tests use synthetic session folders, synthetic SignEvents (injected replay function) and synthetic result
directories. The integration test replays the 8 private recordings and skips when they are absent."""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from asl.config import PROJECT_ROOT
from asl.inference.evaluation import Attempt
from asl.inference.events import read_events
from asl.inference.postprocess import Prediction
from asl.inference.recognizer import SignEvent


def _h():
    spec = importlib.util.spec_from_file_location("ev01", PROJECT_ROOT / "scripts" / "ev_01_replay_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _h()


def _tree_hash(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


# ---------------------------------------------------------------- output safety
def test_out_is_created_new_with_marker(tmp_path):
    out = H.prepare_out(tmp_path / "run1", protected=[])
    assert out.is_dir() and (out / H.MARKER).exists()
    assert json.loads((out / H.MARKER).read_text())["generated_by"].endswith("ev_01_replay_compare.py")


def test_existing_out_is_refused_and_overwrite_needs_marker(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        H.prepare_out(tmp_path / "empty", protected=[])             # even an empty one is not reused
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x")
    with pytest.raises(SystemExit, match="not created by ev_01"):
        H.prepare_out(foreign, overwrite=True, protected=[])
    assert (foreign / "keep.txt").read_text() == "x"
    ours = H.prepare_out(tmp_path / "ours", protected=[])
    (ours / "old.csv").write_text("old")
    H.prepare_out(ours, overwrite=True, protected=[])
    assert not (ours / "old.csv").exists() and (ours / H.MARKER).exists()


@pytest.mark.parametrize("rel", ["src", "src/session_a", "src/session_a/inner", "."])
def test_out_overlapping_a_protected_source_is_refused(tmp_path, rel):
    (tmp_path / "src" / "session_a").mkdir(parents=True)
    with pytest.raises(SystemExit, match="protected"):
        H.prepare_out(tmp_path / rel, protected=[tmp_path / "src"])


def test_default_protection_covers_session_folders_and_baselines():
    for p in (H.WEBCAM_EVAL / "20261019T084115Z_camera_S01" / "x", H.B1_BASELINE, H.REPLAY_SET / "y"):
        with pytest.raises(SystemExit, match="protected"):
            H.prepare_out(p)


# ---------------------------------------------------------------- synthetic world for provenance and replay
LIVE = {"cooldown_s": 0.5, "confidence_threshold": 0.0, "smoothing_window": 1, "smoothing_min_votes": 1}


def _world(tmp_path):
    """A session folder, model, configs, manifest, replay-set summary and a matching baseline provenance."""
    sess = tmp_path / "sessions" / "SX"
    sess.mkdir(parents=True)
    (sess / "landmarks.npz").write_bytes(b"landmarks-v1")
    model = tmp_path / "model" / "best_model.pt"
    model.parent.mkdir()
    model.write_bytes(b"weights")
    (sess / "summary.json").write_text(json.dumps({"model_dir": str(model.parent), "mode": "camera"}))
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "inference.yaml").write_text("postprocess:\n" + "".join(f"  {k}: {v}\n" for k, v in LIVE.items()))
    (cfg / "step2_landmarks.yaml").write_text("a: 1\n")
    (cfg / "step3_sequences.yaml").write_text("b: 2\n")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("session,attempt,excluded\nSX,0,\n")
    sha = H.sha256
    rs = {"sessions": {"SX": {"landmarks_sha256": sha(sess / "landmarks.npz")}}}
    base = {"recordings": {"SX": {"landmarks_sha256": sha(sess / "landmarks.npz")}}, "model": {"sha256": sha(model)},
            "config_sha256": {n: sha(cfg / n) for n in ("inference.yaml", "step2_landmarks.yaml", "step3_sequences.yaml")},
            "evaluation_set": {"manifest_sha256": sha(manifest)}, "configurations": {"live_default": LIVE}}
    kw = dict(replay_set_summary=rs, model_path=model, config_dir=cfg, manifest_path=manifest)
    return {"sessions": {"SX": (sess, True)}, "base": base, "kw": kw, "sess": sess, "model": model, "cfg": cfg}


def test_verified_when_every_hash_matches(tmp_path):
    w = _world(tmp_path)
    v = H.verify_provenance(w["sessions"], w["base"], **w["kw"])
    assert v["status"] == "verified" and H.provenance_exit(v["status"]) == 0
    assert all(c["result"] == "match" for c in v["checks"] if c["required"])


@pytest.mark.parametrize("target", ["landmarks", "model", "config"])
def test_hash_mismatch_is_detected(tmp_path, target):
    w = _world(tmp_path)
    {"landmarks": lambda: (w["sess"] / "landmarks.npz").write_bytes(b"tampered"),
     "model": lambda: w["model"].write_bytes(b"other weights"),
     "config": lambda: (w["cfg"] / "step2_landmarks.yaml").write_text("a: 2\n")}[target]()
    v = H.verify_provenance(w["sessions"], w["base"], **w["kw"])
    assert v["status"] == "mismatch" and H.provenance_exit(v["status"]) == 2
    assert any(c["result"] == "mismatch" and target.split("s")[0] in c["item"] for c in v["checks"])


def test_missing_provenance_is_separate_from_mismatch_and_needs_diagnostic_mode(tmp_path):
    w = _world(tmp_path)
    del w["base"]["recordings"]["SX"]                                    # baseline never recorded this session
    v = H.verify_provenance(w["sessions"], w["base"], **w["kw"])
    assert v["status"] == "incomplete" and H.provenance_exit(v["status"]) == 3
    assert any(c["result"] == "missing_expected" for c in v["checks"])
    assert not any(c["result"] == "mismatch" for c in v["checks"])
    d = H.verify_provenance(w["sessions"], w["base"], legacy_diagnostic=True, **w["kw"])
    assert d["status"] == "unverified_diagnostic" and H.provenance_exit(d["status"]) == 3 and d["limitations"]
    (w["sess"] / "landmarks.npz").unlink()                               # missing input file
    m = H.verify_provenance(w["sessions"], w["base"], legacy_diagnostic=True, **w["kw"])
    assert any(c["result"] == "missing_input" for c in m["checks"])


def test_diagnostic_mode_never_hides_a_mismatch(tmp_path):
    w = _world(tmp_path)
    w["model"].write_bytes(b"other")
    assert H.verify_provenance(w["sessions"], w["base"], legacy_diagnostic=True, **w["kw"])["status"] == "mismatch"


# ---------------------------------------------------------------- replay with an injected replay function
def _ev(i, label, first, emitted="same", status="ok", suppressed=False, conf=0.8):
    rejected = status == "rejected"
    p = Prediction(status, None if rejected else label, None if rejected else 0, None if rejected else conf,
                   () if rejected else ((label, conf), ("other", 0.1)), "too_few_decoded_frames" if rejected else "")
    if emitted == "same":
        emitted = label if status == "ok" and not suppressed else None
    reason = ("emitted" if emitted is not None else "rejected" if rejected else
              "cooldown_suppressed" if suppressed else "smoother_withheld")
    conds = () if emitted is not None else tuple(c for c, on in (("rejected", rejected), ("cooldown_suppressed", suppressed),
                                                                  ("smoother_withheld", reason == "smoother_withheld")) if on)
    return SignEvent(p, emitted, first - 0.5, first + 1.4, 40, False, first + 1.0, first, suppressed, first,
                     segment_id=i, raw_status="rejected" if rejected else "ok", cooldown_gap_s=None,
                     emit_block_reason=reason, block_conditions=conds, first_frame_index=10 * i,
                     last_frame_index=10 * i + 39, classify_ms=1.0, close_reason="rest")


def _fake_replay(script):
    """replay_fn(folder, overrides) -> (events, settings, attempts) from a fixed script of events."""
    def fn(folder, overrides):
        events = [(e, e.end_s) for e in script(overrides)]
        attempts = [Attempt(0, "alpha", 3.0, 8.0, ready_start_s=0.0), Attempt(1, "beta", 11.0, 16.0, ready_start_s=8.0)]
        return events, {"confidence_threshold": 0.0, "cooldown_s": overrides.get("cooldown_s", 0.0)}, attempts
    return fn


def _script(overrides):
    live = overrides.get("cooldown_s", 0.0) > 0
    return [_ev(0, "alpha", 4.0), _ev(1, "alpha", 5.5, suppressed=live), _ev(2, None, 12.0, status="rejected",
                                                                            suppressed=live), _ev(3, "gamma", 13.0)]


VERIFIED = {"status": "verified", "legacy_diagnostic": False, "checks": [], "info": {}, "limitations": []}


def _legacy_records(script):
    out = []
    for e in script({}):
        p = e.prediction
        out.append({"emitted_at_s": e.end_s, "start_s": e.start_s, "first_hand_s": e.first_hand_s,
                    "run_start_s": e.run_start_s, "end_s": e.end_s, "last_hand_s": e.last_hand_s, "frames": e.frames,
                    "forced": e.forced, "status": p.status, "label": p.label, "confidence": p.confidence,
                    "reason": p.reason, "emitted": e.emitted, "top_k": [list(t) for t in p.top_k]})
    return out


def _replay_dir(tmp_path, name="rep", script=_script, verification=VERIFIED, legacy=None):
    w = _world(tmp_path / f"w_{name}")
    if legacy is not None:
        (w["sess"] / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in legacy))
    code, out = H.run_replay(w["sessions"], tmp_path / name, tmp_path / "nobaseline", False, False,
                             replay_fn=_fake_replay(script), verification=verification)
    return code, out, w


def test_replay_writes_only_to_out_and_never_touches_the_session(tmp_path):
    w = _world(tmp_path / "w")
    (w["sess"] / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _legacy_records(_script)))
    before = _tree_hash(w["sess"])
    code, out = H.run_replay(w["sessions"], tmp_path / "out", tmp_path / "nobaseline", False, False,
                             replay_fn=_fake_replay(_script), verification=VERIFIED)
    assert code == 0 and out == (tmp_path / "out").resolve()
    assert _tree_hash(w["sess"]) == before                                    # byte-identical source
    assert {p.name for p in out.iterdir()} == {H.MARKER, "segments.csv", "attempts.csv", "metrics.json",
                                               "provenance.json", "README.md", "events"}
    assert "Generated output, not source data" in (out / "README.md").read_text()
    with pytest.raises(SystemExit, match="already exists"):                    # a second run cannot reuse it
        H.run_replay(w["sessions"], tmp_path / "out", tmp_path / "nobaseline", False, False,
                     replay_fn=_fake_replay(_script), verification=VERIFIED)


def test_mismatched_provenance_replays_nothing(tmp_path):
    w = _world(tmp_path / "w")
    code, out = H.run_replay(w["sessions"], tmp_path / "out", tmp_path / "nb", False, False,
                             replay_fn=_fake_replay(_script), verification={**VERIFIED, "status": "mismatch"})
    assert (code, out) == (2, None) and not (tmp_path / "out").exists()


def test_legacy_schemas_and_v4_output(tmp_path):
    """The recorded configuration is checked against the session's legacy events.jsonl (v1-v3 readable); the
    replay writes schema v4 events."""
    legacy = _legacy_records(_script)
    for schema, recs in ((2, legacy), (1, [{k: v for k, v in r.items() if k not in ("first_hand_s", "run_start_s")}
                                           for r in legacy]),
                         (3, [dict(r, suppressed=False) for r in legacy])):
        code, out, _ = _replay_dir(tmp_path / f"s{schema}", legacy=recs)
        info = json.loads((out / "provenance.json").read_text())["sessions_info"]["recorded/SX"]
        assert info["recorded_events_schemas"] == [schema] and info["reproduces_recorded_events"] is True
        pairs, rinfo = read_events(out / "events" / "live_default" / "SX.jsonl")
        assert rinfo["schemas"] == [4] and len(pairs) == 4


def test_diagnostic_replay_is_marked_unverified(tmp_path):
    code, out, _ = _replay_dir(tmp_path, verification={**VERIFIED, "status": "unverified_diagnostic",
                                                       "legacy_diagnostic": True, "limitations": ["x: missing_expected"]})
    assert code == 3 and "NOT fully verified" in (out / "README.md").read_text()


# ---------------------------------------------------------------- comparison
def _compare(tmp_path, base, cur, name="cmp", tol=None):
    code = H.run_compare(base, cur, tmp_path / name, tol or H.DEFAULT_TOL)
    out = tmp_path / name
    return code, json.loads((out / "comparison.json").read_text()), out


def _mutate(src: Path, dst: Path, seg=None, att=None, prov=None):
    shutil.copytree(src, dst)
    if seg:
        s = pd.read_csv(dst / "segments.csv")
        s = seg(s)
        s.to_csv(dst / "segments.csv", index=False)
    if att:
        a = pd.read_csv(dst / "attempts.csv")
        a = att(a)
        a.to_csv(dst / "attempts.csv", index=False)
    if prov:
        p = json.loads((dst / "provenance.json").read_text())
        prov(p)
        (dst / "provenance.json").write_text(json.dumps(p))
    return dst


def test_identical_comparison_exits_zero_with_all_outputs(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    _, b, _ = _replay_dir(tmp_path, "b")
    code, c, out = _compare(tmp_path, a, b)
    assert code == 0 and c["result"] == "identical" and c["differences_by_category"] == {}
    assert {p.name for p in out.iterdir()} >= {"comparison.json", "segments_diff.csv", "attempts_diff.csv",
                                               "metrics_diff.json", "provenance.json", "README.md"}
    assert len(pd.read_csv(out / "segments_diff.csv")) == 0 and "No differences" in (out / "README.md").read_text()
    assert c["tolerances"] == H.DEFAULT_TOL and "outcome" in c["attempt_fields_compared"]


def _row(s, config="live_default", seg=1):
    return s[(s.config == config) & (s.seg_index == seg)].index[0]


@pytest.mark.parametrize("name, seg, category", [
    ("removed", lambda s: s.drop(_row(s, seg=3)), "segment_missing"),
    ("added", lambda s: pd.concat([s, s.loc[[_row(s, seg=3)]].assign(seg_index=4, segment_id=4)]), "segment_extra"),
    ("boundary", lambda s: s.assign(end_s=s.end_s.where(s.index != _row(s), s.end_s + 0.01)), "boundary"),
    ("prediction", lambda s: s.assign(label=s.label.where(s.index != _row(s, seg=3), "delta")), "raw_prediction"),
    ("confidence", lambda s: s.assign(confidence=s.confidence.where(s.index != _row(s, seg=0), s.confidence + 2e-5)), "confidence"),
    ("acceptance", lambda s: s.assign(status=s.status.where(s.index != _row(s, seg=3), "rejected")), "acceptance"),
    ("cooldown_condition", lambda s: s.assign(cooldown_condition=s.cooldown_condition.where(s.index != _row(s, seg=3), True)), "cooldown_condition"),
    ("cooldown_blocked", lambda s: s.assign(cooldown_blocked=s.cooldown_blocked.where(s.index != _row(s), False)), "cooldown_blocked"),
    ("emission", lambda s: s.assign(emitted=s.emitted.where(s.index != _row(s), "alpha")), "emission"),
])
def test_segment_level_changes_are_located(tmp_path, name, seg, category):
    _, a, _ = _replay_dir(tmp_path, "a")
    b = _mutate(a, tmp_path / "b", seg=seg)
    code, c, out = _compare(tmp_path, a, b)
    d = pd.read_csv(out / "segments_diff.csv")
    assert code == 1 and c["result"] == "differences"
    assert category in set(d.category) and set(d.session) == {"SX"}


def test_confidence_within_tolerance_is_not_a_difference(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    b = _mutate(a, tmp_path / "b", seg=lambda s: s.assign(confidence=s.confidence + 5e-6))
    assert _compare(tmp_path, a, b)[0] == 0
    assert _compare(tmp_path, a, b, "loose", {"confidence_abs": 1e-7, "time_s_abs": 1e-9})[0] == 1


def test_emission_order_change(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")

    def swap(s):
        i, j = _row(s, seg=0), _row(s, seg=3)
        s.loc[i, "emitted"], s.loc[j, "emitted"] = s.loc[j, "emitted"], s.loc[i, "emitted"]
        return s
    code, c, out = _compare(tmp_path, a, _mutate(a, tmp_path / "b", seg=swap))
    assert code == 1 and "emission_order" in set(pd.read_csv(out / "segments_diff.csv").category)


def test_attempt_outcome_and_metric_changes(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    flip = lambda x: x.assign(outcome=x.outcome.where(x.index != 0, "missed_not_emitted"),
                              outcome_coarse=x.outcome_coarse.where(x.index != 0, "missed_not_emitted"),
                              answered=x.answered.where(x.index != 0, False), correct=x.correct.where(x.index != 0, False))
    code, c, out = _compare(tmp_path, a, _mutate(a, tmp_path / "b", att=flip))
    d = pd.read_csv(out / "attempts_diff.csv")
    assert code == 1 and {"outcome", "answered"} <= set(d.category) and d.attempt.iloc[0] == 0
    m = json.loads((out / "metrics_diff.json").read_text())
    assert any(k.endswith("accuracy") for k in m["changed"]) and c["differences_by_category"]["metrics:changed"] > 0


def test_missing_and_extra_sessions(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    renamed = _mutate(a, tmp_path / "b", seg=lambda s: s.assign(session="SY"), att=lambda x: x.assign(session="SY"))
    code, c, _ = _compare(tmp_path, a, renamed)
    cats = {r["category"] for r in c["session_level"]}
    assert code == 1 and {"session_missing", "session_extra"} <= cats


def test_session_provenance_mismatch_exits_two(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    b = _mutate(a, tmp_path / "b", prov=lambda p: p["recordings"]["SX"].update(landmarks_sha256="0" * 64))
    code, c, _ = _compare(tmp_path, a, b)
    assert code == 2 and c["result"] == "provenance_mismatch"


def test_unverified_replay_is_reported_incomplete_not_identical(tmp_path):
    _, a, _ = _replay_dir(tmp_path, "a")
    b = _mutate(a, tmp_path / "b", prov=lambda p: p["verification"].update(status="unverified_diagnostic"))
    code, c, out = _compare(tmp_path, a, b)
    assert code == 3 and c["result"] == "incomplete" and c["incomplete_reasons"]
    assert "Incomplete" in (out / "README.md").read_text()


def test_b1_baseline_is_normalised_and_self_comparison_is_incomplete(tmp_path):
    """Source-only: the frozen B1 tables load in the common schema (derived fields named); comparing B1 with
    itself finds no differences but is incomplete, because B1 carries no ev_01 verification block."""
    before = _tree_hash(H.B1_BASELINE)
    b1 = H.load_result_dir(H.B1_BASELINE)
    s = b1["segments"]
    live = s[s.config == "live_default"]
    assert (live.cooldown_condition.sum(), live.cooldown_blocked.sum()) == (33, 26)
    assert "cooldown_blocked" in b1["derived"] and "uncertainties" in b1["not_comparable"]
    code, c, _ = _compare(tmp_path, H.B1_BASELINE, H.B1_BASELINE)
    assert code == 3 and c["differences_by_category"] == {} and c["result"] == "incomplete"
    assert _tree_hash(H.B1_BASELINE) == before


# ---------------------------------------------------------------- integration: the 8 private recordings
def _artifacts_present():
    try:
        return (PROJECT_ROOT / "models" / "best_model.pt").exists() and all(
            (f / "landmarks.npz").exists() for f, _ in H.EV00.recordings().values())
    except Exception:
        return False


@pytest.mark.skipif(not _artifacts_present(), reason="private real-signer landmarks.npz or model absent")
def test_eight_recordings_replay_identical_to_b1_and_sources_unchanged(tmp_path):
    sessions = H.EV00.recordings()
    watched = [f for f, _ in sessions.values()] + [H.B1_BASELINE, H.REPLAY_SET]
    before = {str(p): _tree_hash(p) for p in watched}
    ver = H.verify_provenance(sessions, json.loads((H.B1_BASELINE / "provenance.json").read_text()))
    assert ver["status"] == "verified" and len(sessions) == 8
    code, rdir = H.run_replay(sessions, tmp_path / "replay", H.B1_BASELINE, False, False)
    assert code == 0
    code, c, _ = _compare(tmp_path, H.B1_BASELINE, rdir)
    assert code == 0 and c["result"] == "identical"
    assert c["segments_compared"] == {"baseline": 388, "replay": 388}
    assert {str(p): _tree_hash(p) for p in watched} == before


# ---------------------------------------------------------------- CLI exit codes (source-only)
def _cli(*args):
    import os
    import subprocess
    import sys
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    return subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "ev_01_replay_compare.py"), *args],
                          cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)


def test_cli_refusal_exits_two_and_incomplete_exits_three(tmp_path):
    (tmp_path / "exists").mkdir()
    b1 = str(H.B1_BASELINE.relative_to(PROJECT_ROOT))
    r = _cli("compare", "--replay", b1, "--out", str(tmp_path / "exists"))
    assert r.returncode == 2 and "already exists" in r.stderr
    r = _cli("replay", "--out", str(H.B1_BASELINE / "inside"))
    assert r.returncode == 2 and "protected" in r.stderr and not (H.B1_BASELINE / "inside").exists()
    r = _cli("compare", "--replay", b1, "--out", str(tmp_path / "self"))   # B1 vs itself: no verification block
    assert r.returncode == 3 and json.loads((tmp_path / "self" / "comparison.json").read_text())["result"] == "incomplete"


def test_bad_out_is_refused_before_verification(tmp_path):
    w = _world(tmp_path / "w")
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match="already exists") as e:
        H.run_replay(w["sessions"], tmp_path / "out", tmp_path / "nb", False, False,
                     replay_fn=_fake_replay(_script), verification={**VERIFIED, "status": "mismatch"})
    assert e.value.code == 2
