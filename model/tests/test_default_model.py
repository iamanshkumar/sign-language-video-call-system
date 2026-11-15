"""Model-artifact integration tests: the checkpoint named by configs/inference.yaml (model_dir) must
load and match the current inference baseline.

The weights (`models/best_model.pt`) are git-ignored, so a source-only checkout does not have them.
Two modes, chosen with the environment variable ASL_REQUIRE_MODEL_ARTIFACTS:

* Source-only (variable unset or "0", the default): the two artifact-dependent tests SKIP only when
  `models/best_model.pt` is genuinely absent. If the file is present, every compatibility check runs
  and an incompatible checkpoint FAILS. `models/class_mapping.json` is tracked in git, so its absence
  always fails.
* Strict (ASL_REQUIRE_MODEL_ARTIFACTS=1): a missing default model FAILS; nothing is skipped.
  Any other value of the variable fails, so a typo cannot silently fall back to skipping.

Commands (run from model/):
  source-only suite            .venv/bin/python -m pytest
  strict model-artifact tests  ASL_REQUIRE_MODEL_ARTIFACTS=1 .venv/bin/python -m pytest tests/test_default_model.py
  complete suite with model    ASL_REQUIRE_MODEL_ARTIFACTS=1 .venv/bin/python -m pytest

The expected values below describe the *current* baseline: the BiLSTM candidate
`hands_pose_w30_bilstm_e100_s3`. It is the working inference baseline, not a production-validated
model (see reports/ML_MODEL_RECOVERY_REPORT.md). If a different checkpoint is promoted on purpose,
update EXPECTED in the same change."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from asl.config import PROJECT_ROOT, STEP2_CONFIG, load_yaml
from asl.inference import ModelLoadError, SignRecognizer
from asl.inference.spec import preprocessing_spec, spec_differences
from asl.landmarks.layout import feature_dim
from asl.sequences.labels import vocabulary_hash

C2 = load_yaml(STEP2_CONFIG)
C3 = load_yaml(PROJECT_ROOT / "configs" / "step3_sequences.yaml")
INFERENCE_CFG = load_yaml(PROJECT_ROOT / "configs" / "inference.yaml")
MODEL_DIR = PROJECT_ROOT / INFERENCE_CFG["model_dir"]
LABEL_MAPPING = PROJECT_ROOT / "data" / "sequences" / "label_mapping_dev_100.json"
REQUIRE_ENV = "ASL_REQUIRE_MODEL_ARTIFACTS"

EXPECTED = {
    "experiment_id": "hands_pose_w30_bilstm_e100_s3",
    "model": "bilstm",
    "hidden_size": 128,
    "num_layers": 2,
    "input_dim": 261,
    "num_classes": 100,
    "window": 30,
    "feature_config": "hands_pose",
    "groups": ["left_hand", "right_hand", "pose"],
    "storage_profile": "hands_pose_f32",
}


def _strict_mode() -> bool:
    value = os.environ.get(REQUIRE_ENV, "")
    if value not in ("", "0", "1"):
        pytest.fail(f"{REQUIRE_ENV} must be unset, '0' (source-only) or '1' (strict); got {value!r}")
    return value == "1"


def _rel(p: Path) -> str:
    return str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)


def _require_default_model(model_dir: Path) -> tuple[Path, Path]:
    """Paths of the default checkpoint and class mapping.

    Missing git-ignored weights: skip in source-only mode, fail in strict mode. A missing class
    mapping (tracked in git) always fails. Compatibility is checked by the caller in both modes."""
    strict = _strict_mode()
    model_path, mapping_path = model_dir / "best_model.pt", model_dir / "class_mapping.json"
    where = f"(model_dir={INFERENCE_CFG['model_dir']!r} in configs/inference.yaml)"
    if not mapping_path.is_file():
        pytest.fail(f"class mapping missing: {_rel(mapping_path)} {where}; it is tracked in git")
    if not model_path.is_file():
        msg = f"model artifact absent: {_rel(model_path)} {where}"
        if strict:
            pytest.fail(f"{msg}; {REQUIRE_ENV}=1 requires it (restore the model artifacts)")
        pytest.skip(f"{msg}; source-only mode (set {REQUIRE_ENV}=1 to require it)")
    return model_path, mapping_path


def _load(model_path: Path, mapping_path: Path) -> SignRecognizer:
    return SignRecognizer.load(model_path, mapping_path, C2, C3, top_k=int(INFERENCE_CFG["top_k"]))


def test_default_inference_model_loads_and_matches_baseline():
    model_path, mapping_path = _require_default_model(MODEL_DIR)
    rec = _load(model_path, mapping_path)  # raises ModelLoadError on any contract mismatch
    info = rec.info

    # architecture
    for key in ("experiment_id", "model", "hidden_size", "num_layers", "input_dim", "num_classes", "window",
                "feature_config"):
        assert info[key] == EXPECTED[key], f"{key}: {info[key]!r} != {EXPECTED[key]!r}"
    assert list(info["groups"]) == EXPECTED["groups"]
    n_params = sum(p.numel() for p in rec.model.parameters())
    assert n_params == 821_348  # 2-layer BiLSTM, hidden 128, 261 -> 100

    # feature dimensions agree across checkpoint, recorded preprocessing and the current layout
    pre = info["preprocessing"]
    assert pre["feature_dim"] == feature_dim(EXPECTED["groups"]) == info["input_dim"] == rec.feature_dim
    assert pre["window"] == info["window"] == rec.window
    assert pre["storage_profile"] == EXPECTED["storage_profile"]
    assert list(pre["groups"]) == EXPECTED["groups"]

    # recorded preprocessing equals the preprocessing the current configs would produce
    current = preprocessing_spec(C2, C3, pre["storage_profile"], info["feature_config"], int(info["window"]))
    assert spec_differences(pre, current) == []

    # vocabulary: dev_100 label mapping, same order and hash as training
    lm = json.loads(LABEL_MAPPING.read_text(encoding="utf-8"))
    words = sorted(lm["word_to_index"], key=lm["word_to_index"].get)
    assert lm["num_classes"] == len(words) == EXPECTED["num_classes"]
    assert rec.classes == words
    assert vocabulary_hash(rec.classes) == lm["vocabulary_sha256"] == info["label_mapping_sha256"]

    # one forward pass through the configured top-k
    pred = rec.predict_features(np.zeros((rec.window, rec.feature_dim), np.float32))
    assert pred.status == "ok" and pred.label in words
    assert len(pred.top_k) == int(INFERENCE_CFG["top_k"])
    assert 0.0 <= pred.confidence <= 1.0


def test_artifact_modes_skip_only_in_source_mode_and_never_in_strict_mode(tmp_path, monkeypatch):
    """Source-only test (no model artifact needed): documents and enforces both modes."""
    weights_absent = tmp_path / "weights_absent"
    weights_absent.mkdir()
    (weights_absent / "class_mapping.json").write_text("{}", encoding="utf-8")
    no_mapping = tmp_path / "no_mapping"
    no_mapping.mkdir()
    (no_mapping / "best_model.pt").write_bytes(b"x")

    for value in (None, "0"):  # source-only mode
        if value is None:
            monkeypatch.delenv(REQUIRE_ENV, raising=False)
        else:
            monkeypatch.setenv(REQUIRE_ENV, value)
        with pytest.raises(pytest.skip.Exception, match="source-only mode"):
            _require_default_model(weights_absent)
        with pytest.raises(pytest.fail.Exception, match="class mapping missing"):
            _require_default_model(no_mapping)

    monkeypatch.setenv(REQUIRE_ENV, "1")  # strict mode: never skips
    with pytest.raises(pytest.fail.Exception, match=f"{REQUIRE_ENV}=1 requires it"):
        _require_default_model(weights_absent)
    with pytest.raises(pytest.fail.Exception, match="class mapping missing"):
        _require_default_model(no_mapping)

    present = tmp_path / "present"
    present.mkdir()
    (present / "best_model.pt").write_bytes(b"x")
    (present / "class_mapping.json").write_text("{}", encoding="utf-8")
    assert _require_default_model(present) == (present / "best_model.pt", present / "class_mapping.json")

    monkeypatch.setenv(REQUIRE_ENV, "yes")  # a typo must not fall back to skipping
    with pytest.raises(pytest.fail.Exception, match="must be unset"):
        _require_default_model(weights_absent)


def test_incompatible_default_checkpoints_are_rejected(tmp_path):
    """The loader used for the default model refuses each kind of incompatible checkpoint."""
    model_path, mapping_path = _require_default_model(MODEL_DIR)
    ck = torch.load(model_path, map_location="cpu", weights_only=True)

    def variant(name: str, ck_variant: dict, mapping: dict | None = None) -> tuple[Path, Path]:
        d = tmp_path / name
        d.mkdir()
        torch.save(ck_variant, d / "best_model.pt")
        if mapping is None:
            shutil.copy2(mapping_path, d / "class_mapping.json")
        else:
            (d / "class_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
        return d / "best_model.pt", d / "class_mapping.json"

    # legacy export without the preprocessing contract (what models/best_model.pt held before promotion)
    with pytest.raises(ModelLoadError, match="missing \\['preprocessing'\\]"):
        _load(*variant("no_preprocessing", {k: v for k, v in ck.items() if k != "preprocessing"}))

    # recorded preprocessing differs from the current configs
    changed = dict(ck, preprocessing=dict(ck["preprocessing"], window=45))
    with pytest.raises(ModelLoadError, match="preprocessing differs"):
        _load(*variant("other_preprocessing", changed))

    # class mapping does not match the training vocabulary
    cm = json.loads(mapping_path.read_text(encoding="utf-8"))
    swapped = dict(cm, index_to_class=dict(cm["index_to_class"], **{"0": cm["index_to_class"]["1"],
                                                                     "1": cm["index_to_class"]["0"]}))
    with pytest.raises(ModelLoadError, match="does not match the label mapping"):
        _load(*variant("other_vocabulary", ck, swapped))

    # weights that do not fit the recorded architecture
    with pytest.raises(ModelLoadError, match="do not fit the recorded architecture"):
        _load(*variant("wrong_architecture", dict(ck, hidden_size=64)))

    # missing checkpoint file
    with pytest.raises(ModelLoadError, match="not found"):
        _load(tmp_path / "absent" / "best_model.pt", mapping_path)
