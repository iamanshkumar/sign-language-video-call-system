"""Regression tests for the feature-ablation candidate (E2 seed 1, upper-body pose) and its inference path.

The candidate is models/candidates/hands_pose_w30_bilstm_e100_augtemp_upperpose_s1 (exported by
scripts/s4_04_export_model.py). Tests that need git-ignored artifacts (weights, recorded landmarks, replay
features) skip in source-only mode and fail with ASL_REQUIRE_MODEL_ARTIFACTS=1, like tests/test_default_model.py.

Parity: the saved E2 s1 webcam replay predictions (reports/e2/comparison/webcam_predictions_e2_s1.csv, made by
scripts/e2_01_compare.py from np.delete(features, DROP)) must be reproduced (a) from the replay features through
SignRecognizer.select_features/predict_features and (b) end to end from the recorded raw landmarks through
SignRecognizer.predict_raw, i.e. the same code the live service runs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from asl.config import PROJECT_ROOT, STEP2_CONFIG, load_yaml
from asl.inference.recognizer import InputError, ModelLoadError, SignRecognizer
from asl.landmarks.layout import feature_names
from asl.service.app import load_model_state

CANDIDATE = PROJECT_ROOT / "models" / "candidates" / "hands_pose_w30_bilstm_e100_augtemp_upperpose_s1"
E2_RUN = PROJECT_ROOT / "experiments" / "dev100_hp" / "hands_pose_w30_bilstm_e100_augtemp_upperpose_s1"
PRODUCTION = PROJECT_ROOT / "models" / "best_model.pt"
REPLAY = PROJECT_ROOT / "reports" / "e0" / "webcam_replay_set"
E2_PREDICTIONS = PROJECT_ROOT / "reports" / "e2" / "comparison" / "webcam_predictions_e2_s1.csv"
PROD_PREDICTIONS = REPLAY / "predictions_candidate_bilstm_s3.csv"
STEP3 = PROJECT_ROOT / "configs" / "step3_sequences.yaml"
REQUIRE_ENV = "ASL_REQUIRE_MODEL_ARTIFACTS"


def _need(*paths: Path) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        msg = f"missing git-ignored artifact(s): {[str(p.relative_to(PROJECT_ROOT)) for p in missing]}"
        if os.environ.get(REQUIRE_ENV, "") == "1":
            pytest.fail(msg)
        pytest.skip(f"{msg}; source-only mode (set {REQUIRE_ENV}=1 to require them)")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(model_dir: Path) -> SignRecognizer:
    return SignRecognizer.load(model_dir / "best_model.pt", model_dir / "class_mapping.json",
                               load_yaml(STEP2_CONFIG), load_yaml(STEP3))


@pytest.fixture(scope="module")
def e2() -> SignRecognizer:
    _need(CANDIDATE / "best_model.pt", CANDIDATE / "class_mapping.json")
    return _load(CANDIDATE)


@pytest.fixture(scope="module")
def e2_dropped() -> list[int]:
    """The columns E2 s1 was trained without, read from its own training metadata (not assumed)."""
    meta = json.loads((E2_RUN / "metadata.json").read_text())
    assert meta["feature_dim"] == 221 and len(meta["dropped_feature_columns"]) == 40
    return meta["dropped_feature_columns"]


@pytest.fixture(scope="module")
def replay():
    _need(REPLAY / "features.npz")
    man = pd.read_csv(REPLAY / "manifest.csv")
    X = np.load(REPLAY / "features.npz")["X"]
    return man, X


# ---------------------------------------------------------------- 1. candidate loads
def test_candidate_loads_with_its_recorded_ablation(e2, e2_dropped):
    assert e2.info["experiment_id"] == "hands_pose_w30_bilstm_e100_augtemp_upperpose_s1"
    assert e2.info["model"] == "bilstm" and e2.window == 30
    assert e2.full_feature_dim == 261 and e2.feature_dim == 221
    assert list(e2.drop_columns) == e2_dropped
    names = feature_names(e2.groups)
    assert e2.info["dropped_feature_names"] == [names[c] for c in e2_dropped]
    assert {n.rsplit("_", 1)[0] for n in e2.info["dropped_feature_names"]} == {f"pose_{i}" for i in range(23, 33)}
    report = json.loads((CANDIDATE / "export_report.json").read_text())
    assert report["all_checks_pass"] is True and report["dropped_feature_columns"] == e2_dropped


# ---------------------------------------------------------------- 2. exact column removal
def test_select_features_removes_exactly_the_recorded_columns(e2, e2_dropped):
    full = np.tile(np.arange(261, dtype=np.float32), (30, 1))  # column j holds the value j
    out = e2.select_features(full)
    assert out.shape == (30, 221)
    assert out[0].tolist() == [float(j) for j in range(261) if j not in set(e2_dropped)]
    with pytest.raises(InputError):
        e2.select_features(np.zeros((30, 221), np.float32))  # already-reduced input is refused


# ---------------------------------------------------------------- 3. replay parity
def test_replay_features_reproduce_saved_e2_predictions(e2, replay):
    _need(E2_PREDICTIONS)
    man, X = replay
    saved = pd.read_csv(E2_PREDICTIONS).set_index(["session", "attempt"])
    rows = man[man.feature_row >= 0]
    assert len(rows) > 0
    got = {(r.session, r.attempt): e2.predict_features(e2.select_features(X[r.feature_row])).label
           for r in rows.itertuples()}
    mismatches = {k: (v, saved.loc[k, "predicted"]) for k, v in got.items() if v != saved.loc[k, "predicted"]}
    assert not mismatches, mismatches


def test_raw_landmarks_reproduce_saved_e2_predictions_end_to_end(e2, replay):
    """Recorded session landmarks -> training preprocessing -> ablation -> model, as in the live service."""
    _need(E2_PREDICTIONS)
    man, _ = replay
    spec = importlib.util.spec_from_file_location("s606", PROJECT_ROOT / "scripts" / "s6_06_analyze_active_motion_crop.py")
    s606 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s606)
    saved = pd.read_csv(E2_PREDICTIONS).set_index(["session", "attempt"])
    rows = man[man.feature_row >= 0]
    folders = {f: PROJECT_ROOT / "reports" / "step6" / "webcam_eval" / f for f in rows.folder.unique()}
    _need(*[p / "landmarks.npz" for p in folders.values()])
    checked, mismatches = 0, {}
    for folder, grp in rows.groupby("folder"):
        with np.load(folders[folder] / "landmarks.npz") as npz:
            z = {k: npz[k] for k in npz.files}  # decompress once (NpzFile re-reads an array on every access)
        T = z["t"]
        for r in grp.itertuples():
            c, o, v = s606.segment_arrays(z, int(r.i0), int(r.i1))
            pred = e2.predict_raw(s606.make_raw(z, T[int(r.i0):int(r.i1) + 1], c, o, v))
            want = saved.loc[(r.session, r.attempt), "predicted"]
            checked += 1
            if pred.label != want:
                mismatches[(r.session, r.attempt)] = (pred.label, want)
    assert checked == len(rows) and not mismatches, mismatches


# ---------------------------------------------------------------- 4. production unchanged
def test_production_model_loads_and_predicts_unchanged(replay):
    _need(PRODUCTION, PROD_PREDICTIONS)
    prod = _load(PRODUCTION.parent)
    assert prod.info["experiment_id"] == "hands_pose_w30_bilstm_e100_s3"
    assert prod.drop_columns == () and prod.feature_dim == prod.full_feature_dim == 261
    man, X = replay
    saved = pd.read_csv(PROD_PREDICTIONS).set_index(["session", "attempt"])
    rows = man[man.feature_row >= 0]
    full = np.tile(np.arange(261, dtype=np.float32), (30, 1))
    assert np.array_equal(prod.select_features(full), full)  # no-op for a full-feature model
    mismatches = {}
    for r in rows.itertuples():
        label = prod.predict_features(prod.select_features(X[r.feature_row])).label
        if label != saved.loc[(r.session, r.attempt), "predicted"]:
            mismatches[(r.session, r.attempt)] = label
    assert not mismatches, mismatches


# ---------------------------------------------------------------- 5. invalid ablation metadata fails safely
def _tampered(tmp_path: Path, name: str, edit) -> Path:
    d = tmp_path / name
    d.mkdir()
    ck = torch.load(CANDIDATE / "best_model.pt", map_location="cpu", weights_only=True)
    edit(ck)
    torch.save(ck, d / "best_model.pt")
    shutil.copy(CANDIDATE / "class_mapping.json", d / "class_mapping.json")
    return d


@pytest.mark.parametrize("name,edit,match", [
    ("no_columns", lambda ck: (ck.pop("dropped_feature_columns"), ck.pop("dropped_feature_names")), "feature dimension"),
    ("names_only", lambda ck: ck.pop("dropped_feature_columns"), "without dropped_feature_columns"),
    ("no_names", lambda ck: ck.pop("dropped_feature_names"), "dropped_feature_names"),
    ("wrong_names", lambda ck: ck.update(dropped_feature_names=list(reversed(ck["dropped_feature_names"]))), "dropped_feature_names"),
    ("shifted_columns", lambda ck: ck.update(dropped_feature_columns=[c - 1 for c in ck["dropped_feature_columns"]]), "dropped_feature_names"),
    ("out_of_range", lambda ck: ck.update(dropped_feature_columns=ck["dropped_feature_columns"][:-1] + [261]), "within"),
    ("duplicates", lambda ck: ck.update(dropped_feature_columns=ck["dropped_feature_columns"][:-1] + [ck["dropped_feature_columns"][0]]), "unique"),
    ("not_integers", lambda ck: ck.update(dropped_feature_columns=[float(c) for c in ck["dropped_feature_columns"]]), "integer"),
    ("too_few_columns", lambda ck: (ck.update(dropped_feature_columns=ck["dropped_feature_columns"][:-1]),
                                    ck.update(dropped_feature_names=ck["dropped_feature_names"][:-1])), "feature dimension"),
])
def test_invalid_ablation_metadata_is_refused(e2, tmp_path, name, edit, match):
    d = _tampered(tmp_path, name, edit)
    with pytest.raises(ModelLoadError, match=match):
        _load(d)


# ---------------------------------------------------------------- 6. explicit selection, no fallback, no overwrite
def test_candidate_selection_is_explicit_and_never_touches_production(e2, monkeypatch, tmp_path):
    _need(PRODUCTION)
    before = _sha(PRODUCTION)
    monkeypatch.setenv("ASL_MODEL_DIR", str(CANDIDATE.relative_to(PROJECT_ROOT)))
    st = load_model_state()
    assert st.error is None and st.recognizer.info["experiment_id"] == e2.info["experiment_id"]
    assert st.model_dir == CANDIDATE
    monkeypatch.setenv("ASL_MODEL_DIR", "models/candidates/does_not_exist")
    missing = load_model_state()
    assert missing.recognizer is None and "not found" in missing.error  # no silent fallback to production
    monkeypatch.delenv("ASL_MODEL_DIR")
    default = load_model_state()
    assert default.recognizer.info["experiment_id"] == "hands_pose_w30_bilstm_e100_s3"
    assert _sha(PRODUCTION) == before
