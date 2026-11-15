# ML Model Recovery Report

Real-Time Sign Language Recognition and Video Calling System, Python/MediaPipe/PyTorch pipeline (`model/`)

| | |
|---|---|
| Date | 2026-11-14 |
| Code audited | branch `chore/recover-october-work`, commit `775309f` |
| Scope | `model/` only. The Next.js/WebRTC app is out of scope. |
| Nature | **Audit of the existing system.** No model was trained, no configuration, hyperparameter or source file was changed, no checkpoint was promoted or replaced, and no experiment output was created or modified. |
| Evidence | Source code, configs, `experiments/*/metadata.json` / `history.csv` / `predictions_*.csv`, `reports/**`, checkpoints (read-only `torch.load`), and the test suite (run with `-p no:cacheprovider`, bytecode writing disabled, plus a fresh-clone simulation in a scratch directory outside the repository). The paper draft (`reports/paper/draft/*`) was **not** used as evidence; its numbers were checked against the source reports. |

All paths are relative to `model/` unless they start with `src/` at the repository root. Line numbers refer to commit `775309f`.

## How to read this report

Evidence labels (section-specific variants are defined at the top of each section):

- **[V] / VERIFIED / SUPPORTED / [E]**: established from code, a saved artifact, or a read-only command.
- **[H] / HYPOTHESIS**: an inference that the saved evidence does not prove.

Metric labels. These are never mixed in one column without a label:

- **DEV-TEST**: a test-split metric computed during development, in 13 runs, before the evaluation protocol was frozen (`docs/evaluation_protocol.md` §1). It was not used for any choice, but it is not a one-time held-out result.
- **FINAL-TEST**: the one-time E3 evaluation (`reports/paper/final_test/`). Its "baseline" rows reuse DEV-TEST predictions.
- **WEBCAM-DEV**: offline replay of saved landmarks from one signer (S01), using the 92 "core" attempts of the frozen replay set (`reports/e0/webcam_replay_set/`). It is development data, not a held-out test.
- **LIVE-CAMERA**: outcomes recorded live in the webcam sessions. Scoring rules changed between sessions.

## Contents

1. Current model architecture
2. Dataset and complete preprocessing pipeline
3. Complete experiment history
4. Model accuracy and overfitting analysis
5. Webcam and real-time inference analysis
6. Checkpoint and export problems
7. Current automated test coverage
8. Requirements for a reliable deployable model
9. Prioritised improvement roadmap
10. Final report and next steps

---

## Status update — 2026-11-14: baseline restoration completed

This block records work done **after** the audit. The audit sections below are kept as written and describe the state at commit `775309f`. Where a statement is now out of date, it carries an "Update 2026-11-14" note that points back here. No experiment result, dataset, configuration value or source file under `src/` was changed. No model was trained or evaluated.

| Item | Done | Evidence |
|---|---|---|
| External backup (P0-2, first half) | All recovery artifacts were copied to a backup folder **outside the repository** (`_backups/ml-baseline-restore_20261114T131913Z/`, next to the project folder). Scope: `model/models/`, `model/experiments/` (28 `best.pt`), `model/data/landmarks/dev100_hp/` (4,838 arrays), `model/data/sequences/`, `model/data/splits/`, `model/configs/`, `model/reports/` (9 `landmarks.npz`: 8 real-signer camera sessions + 1 dataset-clip simulation; `features.npz`; session metadata; training logs), `requirements.txt`, `pyproject.toml`, plus `pip freeze`. | SHA-256 checksums were taken from the originals and verified against the copies: **5,866 / 5,866 files OK, 0 failed**. Originals were not modified. |
| Default checkpoint (P0-1) | Promoted `models/candidates/hands_pose_w30_bilstm_e100_s3` with the supported script `scripts/s4_05_promote_model.py`, after a `--dry-run`. `models/best_model.pt` changed from SHA-256 `b52809eb…` (legacy LSTM `hands_pose_w30_lstm`, not loadable) to `49a50ac9…` (BiLSTM candidate). `models/class_mapping.json` is byte-identical before and after (`5d8b200a…`). | The script's own checksummed backup holds the previous LSTM and class mapping: `models/backups/20261114T132023393297Z/` (manifest hashes verified). Rollback: `scripts/s4_05_promote_model.py --restore models/backups/20261114T132023393297Z`. |
| Inference configuration | **No configuration change.** `configs/inference.yaml` still has `model_dir: models`, which now loads the promoted candidate through `SignRecognizer.load`. | The new regression test loads it (below). |
| Regression tests (P0-3, first half) | Added `tests/test_default_model.py`, with 3 tests: (1) the checkpoint named by `configs/inference.yaml` loads and matches the baseline: BiLSTM, 2 × 128, 821,348 parameters, 261 features, window 30, `hands_pose_f32`, preprocessing equal to the current configs, dev_100 vocabulary order and hash, one forward pass with top-5; (2) a source-only test of the artifact modes (see "Test workflow" below); (3) the loader refuses a checkpoint without `preprocessing`, with changed preprocessing, with a mismatched vocabulary, or with the wrong architecture, and refuses a missing file. | Pointed at the pre-promotion LSTM, test (1) fails with `ModelLoadError … missing ['preprocessing']`. Full suite: **208 passed, 0 skipped** (205 + 3). |

**Test workflow** (run from `model/`). The model weights are git-ignored, so the tests that need them are separated by an environment variable, `ASL_REQUIRE_MODEL_ARTIFACTS`, read in `tests/test_default_model.py`:

| Purpose | Command | Behaviour when `models/best_model.pt` is absent | Behaviour when present |
|---|---|---|---|
| 1. Source-only suite (no model download) | `.venv/bin/python -m pytest` | The 2 default-model artifact tests **skip** with the reason "model artifact absent … source-only mode". Every other test runs. | All checks run; an incompatible checkpoint **fails** |
| 2. Strict model-artifact tests | `ASL_REQUIRE_MODEL_ARTIFACTS=1 .venv/bin/python -m pytest tests/test_default_model.py` | **Fails**; nothing is skipped | All checks run; an incompatible checkpoint **fails** |
| 3. Complete suite after obtaining the model | `ASL_REQUIRE_MODEL_ARTIFACTS=1 .venv/bin/python -m pytest` | **Fails** for the default-model tests | Expected: all tests pass |

Rules:
- A missing `models/class_mapping.json` (tracked in git) always fails.
- Any value of the variable other than unset, `0` or `1` fails, so a typo cannot fall back to skipping.
- Compatibility checks are identical in both modes.
- The 3 older artifact-dependent tests in `tests/test_inference.py` keep their own `skipif` guards and are **not** controlled by this variable. They need the exported candidate, its source `best.pt` and the dev100 arrays, or the private webcam landmarks (`reports/MODEL_ARTIFACT_STORAGE_PROPOSAL.md` §2.2–2.3).

**Still the case:** the promoted model is a **working development inference baseline**: export-validated, loadable, and reproducing its source run exactly. It is **not a production-validated model**. Its live evidence is 40.2% top-1 on 92 replayed attempts from one signer and 10 signs, and signer-independent accuracy is unmeasured (§5, §8 R4, §9 P1-1).

**Still open from P0:**
- Versioned storage of the weights outside this machine (P0-2, second half; see `reports/MODEL_ARTIFACT_STORAGE_PROPOSAL.md`). The promoted weights and the rollback copy remain git-ignored, so a source-only clone skips the two artifact-dependent tests in `tests/test_default_model.py`, and fails them in strict mode until the model artifacts are restored.
- The fragile skip guards in `tests/test_inference.py` (P0-3, second half).
- The missing scratch analysis scripts (P0-4).

## Status update — 2026-11-15: Phase A live-inference cooldown fix (P1-3)

The statements about cooldown elsewhere in this report describe the state at commit `775309f` and the measurements made then. The live **settings** changed afterwards; the measurements did not. Details and the replay comparison are in `reports/LIVE_INFERENCE_RELIABILITY_AUDIT.md`, "Implementation update — 2026-11-15".

| Item | Before (historical; every recorded session and the §5.7 tables used this) | Now (current implementation, uncommitted at the time of writing) |
|---|---|---|
| Live default cooldown, `configs/inference.yaml` `postprocess.cooldown_s` | 0.0 (off) | **0.5 s** |
| Cooldown timer (`StreamingRecognizer._finalize`) | moved by every segment, including rejected ones | moved by accepted segments only (including suppressed continuations); **rejected segments never start or extend it** |
| Smoothing / confidence threshold | off / 0.0 | unchanged: off / 0.0 |
| `StreamingRecognizer(cooldown_s=...)` constructor default | 0.0 | unchanged 0.0; the live tools read the config |
| Model, preprocessing contract, segmentation settings, datasets, experiment outputs | — | unchanged; the inference config is not part of the checkpoint contract |

Replay on the 6 core sessions (92 core-valid attempts, signer S01, offline replay of the saved landmarks): **37/92 correct before and after, no first answer changed; attempts with duplicate emissions 14 → 0**. The recorded sessions keep `cooldown_s: 0.0` in their own `summary.json`, so `s6_05` replays them unchanged unless a cooldown override is passed. Non-core caveat: in session 2 (15 fps, hands up during WAIT) one wrong answer is suppressed, so 13 of 20 attempts are answered instead of 14; no correct answer is lost. Tests: 9 new test cases (8 functions) in `tests/test_inference.py`; full suite **217 passed**, strict default-model tests 3 passed. Section 8 R6 is met on the core replay set; confirmation on held-out-signer sessions (P1-1) is still open.

## Summary of findings

- The pipeline runs end to end on the 100-word `dev_100` vocabulary, from dataset indexing through streaming inference. It is well engineered:
  - frozen, checksummed split
  - leakage checks for byte-identical duplicates
  - one shared preprocessing path for training and inference
  - a preprocessing contract checked when a model loads
  - 205 passing tests
- **The default inference configuration does not work.** `configs/inference.yaml` points to `models/best_model.pt`, which is the oldest and weakest LSTM (DEV-TEST 53.7%). It predates the preprocessing contract and is refused by `SignRecognizer.load`. The exportable BiLSTM candidate `hands_pose_w30_bilstm_e100_s3` (DEV-TEST 64.0%) works but was deliberately not promoted. *(Update 2026-11-14: resolved; the candidate was promoted and the default now loads. See the status update at the top.)*
- **The best validated model, E2 (FINAL-TEST 67.8 ± 1.6%, macro-F1 0.675), cannot be deployed.** Export refuses feature-ablation runs, and the inference contract has no way to express removed columns.
- **Generalisation is the limiting problem, not capacity.** Every BiLSTM-family arm reaches ~99% training accuracy against 67–70% validation, a 28.6–32.5 point gap that no intervention closed by more than ~4 points.
- **Live accuracy is much lower than offline accuracy.** The candidate scores 40.2% top-1 on 92 WEBCAM-DEV attempts, against 64.0% DEV-TEST. Every webcam result comes from **one signer and 10 of the 100 signs**. The dataset has no signer IDs, so signer-independent accuracy has never been measured.
- **Reproducibility from a fresh GitHub clone is limited.** Checkpoints and landmark arrays are git-ignored and exist only on one machine, so a clone can check saved predictions but cannot re-run inference or training.


## Section 1 — Current model architecture

Labels: **[V]** verified, **[H]** hypothesis. Stage status: Completed / Partial / Not started.
### 1.1 Model input — Completed
- **Shape [B, T, F] with T = W.** The models take `[B, T, F]` and return `[B, num_classes]` logits (`src/asl/models/recurrent.py:1`). `_check` raises if `x.ndim != 3` or `x.shape[-1] != input_dim` (`recurrent.py:22-24`) [V]. Each dataset item is a `float32 [window, F]` tensor (`src/asl/sequences/dataset.py:37`, asserted at `dataset.py:28`) [V]. The deployed configuration uses W = 30, F = 261 (`models/candidates/hands_pose_w30_bilstm_e100_s3/best_model.pt`: `window 30`, `input_dim 261`) [V].
- **Batching.** batch_size 64, with fallback 32 only on OOM (`configs/step4_training.yaml:19-20`; OOM retry loop `src/asl/models/experiment.py:245-257`). Every run I checked recorded `batch_size_used 64` [V]. Training is shuffled with a seeded generator; val/test keep a fixed order (`dataset.py:88-98`) [V].

### 1.2 Features per configuration (`src/asl/landmarks/layout.py`) — Completed
- Groups and landmark counts: pose 33, face 468, left_hand 21, right_hand 21 (`layout.py:18`) [V].
- Width of one group = `n*3` (x, y, z) `+ 1` (presence flag) `+ n` visibility values, which only pose has (`layout.py:32-35`) [V]. `assemble_features` concatenates per group in order: coordinates `[T, n*3]`, then the presence column (`flags & PRESENT`), then for pose `pose_vis * present` (`layout.py:68-79`) [V].
- Configurations (`configs/step2_landmarks.yaml:24-27`) [V]:
  - **hands = [left_hand, right_hand]** → (21·3+1) + (21·3+1) = 64 + 64 = **128**.
  - **hands_pose = [left_hand, right_hand, pose]** → 64 + 64 + (33·3 + 1 + 33 = 133) = **261**. Column map: left 0-62 xyz, 63 present; right 64-126, 127; pose xyz 128-226, 227 present, 228-260 visibility (`reports/step2/dev100_verification.md:17-25`) [V].
  - **Upper-pose ablation (E2) = 221.** `pose_landmark_columns(groups, 23..32)` keeps each name `pose_{l}_{x,y,z,vis}` (`layout.py:53-61`). That is 10 landmarks × 4 = 40 columns: 197-226 (xyz) and 251-260 (vis). 261 − 40 = **221** [V] (E2 `metadata.json` `dropped_feature_columns`). The CLI flag is `--drop-pose-landmarks 23-32` (`scripts/s4_02_run_experiment.py:43-45, 61-66`). Columns are removed after assembly with `np.delete` (`dataset.py:29-30`) [V].
  - hands_pose_face would be 261 + 1405 = 1666. It is configured but unavailable in the dev100 store, because the `hands_pose_f32` profile stores no face (`step2_landmarks.yaml:60-63`; `storage.py:24,29-32`) [V].
- Absent groups are zeros with presence 0. Gaps of 5 frames or fewer are interpolated and marked present (`dev100_verification.md:102`) [V].

### 1.3 Temporal representation — Completed
- The stored 30 FPS clip keeps all frames plus an `active_interval [start,end]` (`layout.py:10-12`) [V].
- Only the active interval is resampled to exactly W frames. Positions are `p_k = start + k(L−1)/(W−1)` (`src/asl/sequences/resample.py:18-25`). Linear interpolation is used when the group is PRESENT at both neighbours, otherwise the nearest frame (`resample.py:34-54`). There is no padding or cropping [V].
- Windows configured: 30/45/60 (`configs/step3_sequences.yaml:4`). The deployed window is 30. Accepted dev100 active intervals have a median of 36 frames and a minimum of 3 (read-only from landmark metadata), so `max_stretch` = 10× for W = 30 (`data/sequences/dev100/index_summary.json`) [V].

### 1.4 LSTM / BiLSTM (`src/asl/models/recurrent.py`) — Completed
- **LSTM** (`recurrent.py:8-32`): `nn.LSTM(input_dim, hidden=128, num_layers=2, batch_first=True, dropout=0.3 between layers if num_layers>1)` (`:17-18`), then `nn.Dropout(0.3)` (`:19`) and `nn.Linear(hidden, num_classes)` (`:20`). The representation is the top-layer output at the last time step, `out[:, -1, :]` (`:26-29`). `forward = fc(dropout(encode(x)))` (`:31-32`) [V]. Hyperparameters come from `step4_training.yaml:12-14` via `build_model` (`:51-55`) [V].
- **Dropout placement:** (a) between LSTM layer 1 and layer 2 (PyTorch internal), and (b) before the classifier. There is none on the input [V].
- **BiLSTM** (`recurrent.py:35-45`): same class with `bidirectional=True`, so fc input = 256 (`:20`). The two directions are combined by concatenation: `[out[:, -1, :h] | out[:, 0, h:]]` (`:45`). That is the forward state after the last step plus the backward state after it has read back to step 0. Both are full-sequence summaries. This is more correct than taking `out[:, -1]` for both directions [V].
- **Output:** raw logits, with no softmax in the model (`recurrent.py:1`). Training uses `cross_entropy(logits, y)` (`train.py:103`). Softmax is applied only at inference, in `SignRecognizer.predict_features`: `torch.softmax(...)` then `topk` (`src/asl/inference/recognizer.py:108-111`) [V].
- **Parameter counts** (read-only `torch.load`, summed `numel`) [V]:

| checkpoint | arch | input | params |
|---|---|---|---|
| `models/best_model.pt` (legacy) | LSTM | 261 | **345,188** |
| `models/candidates/hands_pose_w30_bilstm_e100_s3/best_model.pt` | BiLSTM | 261 | **821,348** |
| `experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/best.pt` | BiLSTM | 261 | 821,348 |
| `experiments/dev100_hp/hands_pose_w30_bilstm_e100_augtemp_upperpose/best.pt` (E2) | BiLSTM | 221 | 780,388 |
| `experiments/dev100_hp/hands_w30_bilstm_e100/best.pt` | BiLSTM | 128 | 685,156 |

  Hand check for the LSTM: layer 0 = 4·128·(261+128) + 2·4·128 = 200,192; layer 1 = 4·128·256 + 1,024 = 132,096; fc = 128·100 + 100 = 12,900; total 345,188 ✓. In the BiLSTM, layer-1 input = 256 (`weight_ih_l1 (512, 256)`) [V].

### 1.5 Random Forest baseline (`src/asl/models/rf.py`) — Completed (code); dev100 RF runs not present
- Features: `[mean | std | min | max]` over the W frames, giving 4F features (`rf.py:8-14`). Nothing is fitted, so no statistic can leak (`rf.py:9`) [V].
- `RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight=None, n_jobs=1, random_state=42)` (`rf.py:17-21`; `step4_training.yaml:31-38`). The config flags n_estimators = 300 as "needs approval" [V].
- Training/evaluation: `experiment.py:208-240`. The model is saved with joblib and reloaded before evaluation (`:214-215`). There is no selection (`:218`). RF + augmentation is refused (`:187-188`) [V].
- No RF directory exists under `experiments/dev100_hp/` (listing). On dev100, RF is implemented but not run [V].

### 1.6 Loss, optimiser, scheduler, early stopping, epochs (`src/asl/models/train.py`) — Completed
- **Loss:** `nn.functional.cross_entropy` is hard-coded (`train.py:103`, eval `:88`) [V].
- **Optimiser:** AdamW, lr 1e-3, weight_decay 1e-4 (`train.py:34-37`; config `:15-17`) [V].
- **Scheduler:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` (`train.py:40-44`), stepped with **val macro-F1** (`train.py:139`) [V].
- **Early stopping:** `BestTracker`, strict improvement only, so ties keep the earlier epoch (`train.py:47-64`). Patience 7 (`config :22`). `best.pt` is saved on every strict val-F1 improvement (`train.py:140-142`) [V].
- **Epochs:** config `max_epochs: 50` (`:21`). The "e100" runs override this with `--max-epochs 100` (`s4_02_run_experiment.py:34`), recorded as `max_epochs_used: 100`. The candidate stopped early at epoch 63, with best epoch 56 [V]. The legacy LSTM ran the full 50 epochs (best 49, `stopped_early False`) [V].
- **Seeds:** `set_seed` covers random, numpy and torch (`train.py:18-21`). Runtime is CPU with 4 threads and `use_deterministic_algorithms(True, warn_only=True)` (`experiment.py:174-179`; config `:40-43`) [V].
- **Config keys the code ignores** [V]:
  - `neural.loss: cross_entropy` (`:18`): the loss is hard-coded at `train.py:103`.
  - `neural.scheduler.monitor` (`:25`): the code always steps on val F1 (`train.py:139`). Only `mode/factor/patience/name` are read (`train.py:41-44`).
  - `neural.selection_metric` (`:29`): selection is hard-coded to val macro-F1 (`train.py:137-142`).
  - `step3_sequences.yaml` `dataloader.batch_size/num_workers/seed/drop_last_train` (`:20-24`): `run_experiment` uses `neural.batch_size`, `num_workers=0` and `cfg["seed"]` (`experiment.py:243, 248-249`).
  - The `experiment_matrix` is only used for CLI choices. There is deliberately no "run the whole matrix" mode (`s4_02_run_experiment.py:1`).

### 1.7 Train / validation / test procedure (`src/asl/models/experiment.py`) — Completed
1. Refuses to overwrite an existing experiment directory (`:170-172`) and refuses to run without validation unless explicitly allowed (`:166-169`) [V].
2. Preflight check: every split must be float32 `[W, F]`, finite, with valid labels (`:328-357`; called from `s4_02:77-79`) [V].
3. Trains on train only. The test split is never passed to `fit` (`train.py:2`; `experiment.py:248-252`) [V].
4. Selects the checkpoint on **val macro-F1** (`train.py:137-142`) [V].
5. **Reloads `best.pt` from disk** into a fresh model (`experiment.py:267-271`). It recomputes val F1 and records `checkpoint_reload_reproduces_val_f1` (exact to 1e-12) (`:273-277`). This is true for the candidate, E1 and E2 [V].
6. Evaluates train (labelled "not generalization"), then val, then test last and once (`:278-285`) [V].
7. `--no-test-eval` (`s4_02:41-42, 59-60, 87`) gives `evaluate_test=False`: no test Dataset is built (`experiment.py:184-186`), no test inference runs, and the metadata has `test_evaluated: false` (`:200`). E1 and E2 used this flag (their directories hold no `*_test*` files) [V].
8. Results go to an append-only CSV (`:124-135`). Train−test gap is recorded (`:302-305`) [V].
- Metric: macro-F1 over the union of true and predicted labels, via sklearn (`src/asl/models/metrics.py:18-28`) [V].

### 1.8 Checkpoint formats — Completed
- **`best.pt` (training):** `{"state_dict", "epoch", "val_macro_f1"}` (`train.py:67-70`, `:142`). It is written atomically: tmp file, then replace. Read-only listing of `experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/best.pt` gives `state_dict` (18 tensors), `epoch 56`, `val_macro_f1 0.67309` [V].
- **Exported `best_model.pt`:** `state_dict` + `model, input_dim, num_classes, hidden_size, num_layers, dropout, window, feature_config, groups, epoch, val_macro_f1, label_mapping_sha256, source_experiment, store, seed, experiment_id` (`experiment.py:377-383`), plus an optional `preprocessing` spec (`:384-385`). A `class_mapping.json` with `index_to_class`/`class_to_index` is written next to it (`:387-390`) [V]. The candidate has every key, including `preprocessing` with 13 subkeys (`configuration, content_region, coord_dtype, feature_dim=261, feature_names_sha256, groups, mediapipe, preprocessing, rejection, resampling, storage_profile=hands_pose_f32, stored_groups, window`) [V].

### 1.9 Export and loading — Completed (pipeline); Partial (deployment, see §6)
- **`export_model`** (`experiment.py:360-391`) does the following [V]:
  - refuses RF or non-`best.pt` runs (`:366-367`);
  - refuses ablation runs (`:368-369`);
  - loads `best.pt` with `weights_only=True` (`:370`);
  - checks vocabulary size and hash (`:372-373`);
  - saves the dict.
- **`scripts/s4_04_export_model.py`** wraps `export_model` with these steps [V]:
  - Pre-export checks (`:77-98`): neural model, selected on val, reload reproduced, groups match, **`feature_dim == 261` hard-coded** (`:83`), class count and hash, configured window, strict weight load, checkpoint epoch = best epoch.
  - Builds the preprocessing spec (`:99`) and exports into a temp dir (`:102-105`).
  - Reloads the export through `SignRecognizer.load` (`:106`).
  - Requires bit-identical logits on 64 real test sequences and 8 random inputs. All 706 test predictions must equal the experiment's saved `predictions_test.csv`, and API predictions must match (`:107-128`).
  - Renames into place only if every check passed (`:141-147`). The candidate's `export_report.json` has `all_checks_pass: true` and `test_sequences_compared: 706`.
- **`preprocessing_spec`** (`src/asl/inference/spec.py:17-31`) records the MediaPipe settings, preprocessing, rejection, storage profile, stored groups, dtypes, configuration, groups, **`feature_dim(groups)`**, **SHA-256 of the newline-joined `feature_names(groups)`**, window, content region and resampling. `spec_differences` compares key by key (`:38-41`) [V].
- **`SignRecognizer.load`** (`recognizer.py:55-94`) [V]:
  - file existence (`:59-61`);
  - `torch.load(weights_only=True)` (`:63`);
  - `REQUIRED_KEYS` (`:31-32`, checked `:66-69`);
  - class mapping: count, then `vocabulary_hash` against `label_mapping_sha256` (`:70-78`);
  - rebuilds the current spec from today's `step2`/`step3` configs and refuses on any difference (`:79-83`);
  - requires `current.feature_dim == input_dim` and `groups` equal (`:84-85`);
  - strict `load_state_dict` (`:86-92`).
- **Inference preprocessing** reuses the training code: `preprocess_raw` → `resample_interval` → `assemble_features` (`recognizer.py:113-120`). Input is checked as `(window, feature_dim)`, numeric and finite (`:98-107`) [V].

---

## Section 2 — Dataset and complete preprocessing pipeline

Labels: **[V]** verified, **[H]** hypothesis. Stage status: Completed / Partial / Not started.
Overall flow: raw HF videos → repo index → manifest → duplicate/augmentation groups → label audit → frozen split v1 → dev_100 vocabulary → MediaPipe Holistic → 30 FPS preprocessing → `.npz` store → sequence index → Dataset (resample to W + assemble + optional train-only augmentation) → `[B, 30, 261]`.

### 2.1 Raw dataset and HF indexing — Completed
- **What:** HF dataset `akasheroor/American-Sign-Language-Dataset`, pinned to revision `e7979505c0dff7072ef36d45b3cddfffb50ba871`. CSV is `Aslense Dataset.csv`; video folders are `part_1..part_11` (`configs/step1_data.yaml:3-7`) [V].
- **Technique:** lists the raw repo tree with `HfApi.list_repo_tree(... recursive=True)`. This gives path, size and LFS SHA-256 without downloading. `datasets.load_dataset` is avoided because it misreads the repo (~47 rows) (`src/asl/data/hf_index.py:1-37`). A missing hash is recorded as None, never guessed (`:33-34`) [V].
- **Numbers** (`data/metadata/manifest_summary.json`) [V]:
  - 108,618 CSV rows; 2,207 unique words;
  - **108,616 mp4 files**; 10,000 per folder except part_11 with 8,616;
  - **54,293,681,516 bytes (≈54.3 GB)**;
  - 0 files missing SHA-256.

### 2.2 Manifest reconciliation and cleaning (`src/asl/data/manifest.py`) — Completed
- **What/why:** the CSV stores bare filenames, so each row is resolved against the repo index by filename. Nothing is silently fixed; each problem gets an issue code (`manifest.py:1-22`) [V].
- **Rules, in order** (`:56-81`): empty field → conflicting label for file → duplicate CSV row (first kept) → file missing → ambiguous filename → missing SHA. Unlabelled repo files become `repo_file_not_in_csv` (`:83-86`). The CSV is read with `keep_default_na=False` so labels like "null"/"nan" survive (`:42-53`) [V].
- **`source_proxy`:** a filename-convention heuristic (`numericid-WORD`, `word_timestamp_n`, `word_video_n`, `word_n`, `word_only`), explicitly "NOT signer IDs" (`:24-39`) [V].
- **Numbers:** 2 issue rows: `b_8.mp4` missing and `h_5.mp4` duplicate row. This leaves **108,616 eligible samples, 2,207 classes**. Source-proxy counts: 55,751 / 25,669 / 16,961 / 9,172 / 1,062 / 1 other (`manifest_summary.json`) [V].

### 2.3 Duplicate detection and split groups (`src/asl/data/groups.py`, `manifest.py:97-119`) — Completed
- **Technique:** union-find over (a) identical LFS SHA-256 and (b) augmentation families. A family is `<source>_<word>_aug_<n>.mp4` linked to `<source>.mp4`, even when the source file is absent. Merging is transitive, and each group is named by its smallest sample id (`groups.py:1-68`) [V].
- **Numbers** (`data/splits/split_v1.lock.json`; `manifest_summary.json`) [V]:
  - 102,808 distinct contents; **3,410 multi-file SHA groups holding 9,218 files** (5,808 redundant copies);
  - **2,810 cross-label groups holding 7,940 files**, i.e. the same bytes filed under different words;
  - 102,068 split units; 3,418 multi-file units; largest unit = 22 files; 1,025 augmented files.
- **Cross-label analysis** (`reports/step5/vocabulary_report.md:13-19`) [V]:
  - 968 classes share at least one clip with another label; 56 share at least 50%; 24 share 100%;
  - 1,415 label pairs share clips; 97 pairs are at least 95% identical both ways;
  - the largest sharing component links 566 labels;
  - the systematic source is the `word_video_n` collection (6,536 shared files), where synonym labels reuse one recording;
  - within-class duplicates: 1,466 files in 432 classes;
  - equal file size was rejected as a near-duplicate signal (`:19`).

### 2.4 Label audit (`src/asl/data/labels.py`) — Completed
- Report-only: "labels are never changed or merged" (`labels.py:1`) [V].
- **Checks:**
  - whitespace, uppercase, unusual characters, digits (`:30-37`);
  - `-cl` classifier suffix (`:38-39`);
  - repeated word (`:42-43`);
  - long unseparated label of 14+ characters (`:44-45`);
  - near-duplicate after stripping case, space, `-` and `_` (`:47-50`);
  - concatenation of two other labels (`:52-60`).
- **Counts:** concatenation 159, long_unseparated 13, repeated_word 6, contains_digit 5, near_duplicate 2, classifier 1, uppercase 1 (`manifest_summary.json`) [V].

### 2.5 Frozen split (`src/asl/data/split.py`) — Completed
- **Technique:** group-aware greedy stratification by word, with 70/15/15 targets per class by largest remainder. When a class has at least 3 units, every split gets at least one (`split.py:28-43`). Multi-file units are placed first, largest first, into the most under-filled split. Singletons then fill the remaining quotas (`:46-113`) [V]. Seed 42, ratios 0.70/0.15/0.15 (`step1_data.yaml:25-30`) [V].
- **Freezing:** writes the CSV, class counts, per-split CSVs and a lock JSON with SHA-256s, then sets every file to chmod 0444 (`split.py:127-184`). It refuses to regenerate an existing version (`:132-136`). `load_frozen_split` verifies the checksum before use (`:187-193`) [V].
- **Numbers** (lock) [V]:
  - 108,616 samples, 2,207 classes;
  - train **75,993** / val **16,272** / test **16,351** (0.6996 / 0.1498 / 0.1505);
  - all 2,207 classes appear in every split;
  - units per split 71,670 / 15,111 / 15,287;
  - split CSV sha256 `fd3b88f7…`.
- Landmark rejections never change this split (lock `note`) [V].

### 2.6 Vocabulary selection: dev_100 (`src/asl/data/vocabulary.py`, `configs/step5_vocabulary.yaml`) — Completed
- **Why:** 2,207 noisy classes are not a sound first target. The subset filters the frozen split by class and never re-splits it (`vocabulary.py:1-5`; config `:4`) [V].
- **Rules** (config `:6-16`; implemented `vocabulary.py:62-86`). A class is excluded if it has [V]:
  - any clip shared with another label (max 0);
  - any augmented clip (max 0);
  - a multiword label;
  - a label-audit anomaly;
  - fewer than 6 val units or fewer than 6 test units;
  - a per-class train share outside [0.60, 0.80];
  - more than 10% within-class duplicates;
  - more than 50% from one timestamp batch;
  - fewer than 2 source collections.
  
  7 homonyms are deferred manually (`sign, fly, lie, cold, charge, wave, major`) (config `:31-38`).
- **Ranking:** lexicographic descending on `min_eval_units`, then `source_patterns`, then `units`, with tie-break `sha256("42:<word>")` (config `:20-22`; `vocabulary.py:89-98`) [V].
- **Exclusion counts, any / primary** (`vocabulary_report.md:148-162`) [V]:
  - shares_clips 912/900;
  - too_few_val_units 552/371; too_few_test_units 546/31;
  - single_batch_dominated 308/161; single_source 240/0;
  - label_audit 178/133; heavily_shared 32; augmentation_dominated 26 (the letter classes); fully_shared 24;
  - multiword 21; deferred 7; imbalanced 1.
- **Pool:** 518 classes pass every rule (`:181`). **dev_100 = top 100** (`configs/vocabulary_100.json`):
  - **5,131 clips**, 5,089 unique, 5,089 units;
  - train/val/test clips 3,600 / 764 / 767;
  - 0 shared, 0 augmented, 84 within-class duplicate clips;
  - clips per class min/median/max 47 / 50 / 65 (imbalance 1.38);
  - at least 7 val and 7 test units per class (`vocabulary_report.md:185-187`) [V].
- A 300-class expanded superset exists (`config :26`) but was not used for training [V].
- Label mapping: classes sorted by code point; `vocabulary_sha256 = sha256("\n".join(words))` (`src/asl/sequences/labels.py:11-23`). dev_100 hash `9c2a943b…` matches both exported checkpoints [V].

### 2.7 MediaPipe Holistic extraction (`src/asl/landmarks/extract.py`) — Completed (dev100)
- **Technique:** PyAV decodes every frame as RGB. A fresh `mp.solutions.holistic.Holistic` instance per video means no tracking state carries over (`extract.py:1-5, 35-44, 70-95`). Settings: `static_image_mode=False`, `model_complexity=1`, `refine_face_landmarks=False`, detection/tracking confidence 0.5 (`configs/step2_landmarks.yaml:2-7`) [V].
- Version pinned at `"0.10.21"`, because 1.0.1 aborts on the M2 Mac (`:3`). The installed `.venv` reports `mediapipe 0.10.21` and `torch 2.14.1` [V].
- The per-frame conversion is shared by offline extraction and live inference (`holistic_result_to_frame`, `extract.py:47-67`). A group with the wrong count or NaN/Inf values is treated as missing and counted (`:60-62`) [V].
- **Scope:** only the 5,131 dev_100 videos were extracted (`dev100_verification.md:31-33`). Raw download was 2.30 GB and the `.npz` store is 0.43 GB (`dev100_verification.md:150-160`) [V]. The other ~103k videos were **Not started** (they were only probed).

### 2.8 Preprocessing (`src/asl/landmarks/process.py`, `preprocess.py`) — Completed
Order is in `process.py:60-136` [V]:
1. **Too-few-frames rule:** reject if fewer than 30 decoded frames (`:75-76`; `step2_landmarks.yaml:17`).
2. **Pixel space:** x·W, y·H, z·W to keep distances isotropic (`preprocess.py:139-142`).
3. **30 FPS resampling** to `t0 + k/30`. Linear interpolation when the group is present at both neighbours, otherwise the nearest frame. No zero-padding (`preprocess.py:24-56`; target_fps 30, `config :10`).
4. **Active signing interval:** from the first to the last run of at least **3** consecutive frames with either hand (`preprocess.py:156-171`; `config :18`).
5. **Rejection rules, applied inside the active interval only** (`preprocess.py:182-204`):
   - `no_active_signing_interval`;
   - both hands missing in more than **30%** of frames (`:19`);
   - a both-hands-missing run longer than **15** frames (`:20`).
   
   A short interval (under 30 frames) is a flag only (`:21`; `process.py:109`). The v1 whole-clip rule is recorded for comparison only (`preprocess.py:207-216`).
6. **Gap handling:** interior gaps of **5 frames or fewer** are interpolated linearly. Longer gaps and edge gaps are zero-filled with presence 0 (`preprocess.py:81-99`; `config :11`). Pose visibility is filled the same way (`process.py:123`).
7. **Shoulder normalisation:**
   - origin = midpoint of pose landmarks 11 and 12;
   - scale = 2-D shoulder distance;
   - a frame is valid if both shoulders have visibility of at least **0.5**; invalid frames carry the last valid frame forward (leading frames take the first valid one);
   - no valid frame at all → reject (`preprocess.py:111-136`; `process.py:125-129`; `config :12`).
   
   Measured: shoulder midpoint normalises to 0.0 and distance to 1 ± 3e-8; 975 frames were carried (`dev100_verification.md:110-115`).
8. **Storage:** format v2. `flags` uint8 bit field OBSERVED|PRESENT|INTERPOLATED; plus `center`, `scale`, `shoulder_measured`, `active_interval`, `version` (`process.py:40-57`). Profile **`hands_pose_f32`** stores pose, left_hand and right_hand, all float32 (`config :60-63`). The default profile would be mixed float16 (`:47-51`). Writes are atomic (`process.py:139-144`). The dev100 store mean is 89 KB per clip, ≈1,084 B per frame [V].
- **dev100 outcome** (landmark metadata parquet, read-only; matches `index_summary.json` and `dev100_verification.md:33-38`) [V]:
  - 5,131 candidates → **4,838 accepted (94.3%)** → **293 rejected**;
  - rejection reasons: `active_both_hands_missing_fraction` 150, `too_few_decoded_frames` 101, `active_both_hands_missing_run` 36, `no_active_signing_interval` 6;
  - rejected per split: train 193, val 39, test 61;
  - `excluded.csv` has 293 rows (294 lines with header).
  
  Accepted per split: **train 3,407 / val 725 / test 706**, 100 classes in each. Accepted clips with a short active interval: 982 / 218 / 213.

### 2.9 Feature construction — Completed
`assemble_features` (`layout.py:68-79`) produces float32 `[T, F]`. The presence flag is computed from `flags & PRESENT`, and pose visibility is multiplied by presence (`:74-78`). Coordinates are 0 wherever the group is not present (`layout.py:11`) [V].

### 2.10 Sequence generation (`src/asl/sequences/index.py`, `dataset.py`, `resample.py`) — Completed
- **`build_index`** (`index.py:25-67`) [V]:
  - fails if the landmark metadata disagrees with the frozen split (`:29-31`);
  - excludes rejected clips or clips with no array (`:35-38`);
  - takes the split from the frozen file (`:43`);
  - checks that every `.npz` active interval and length matches the metadata (`:49-54`);
  - requires an active interval of at least 2 frames (`:56-57`);
  - records stretch factors (`:60-61`);
  - runs the leakage checks (`:64-66`).
- **`load_sequence`** (`dataset.py:17-31`): reads only the needed groups, applies augment if training, resamples the active interval to W, assembles, asserts shape and finiteness, then drops ablation columns [V].
- The index stores no arrays; sequences are built lazily. Every config × window × split combination produced its full count with `unable_to_produce_window: 0`, `regeneration_identical: true` (`index_summary.json`) [V].

### 2.11 Augmentation (`src/asl/sequences/augment.py`) — Completed (E1/E2 only; candidate not augmented)
- **Where:** applied to the active-interval arrays *before* the unchanged resampling, so the input format is identical (`augment.py:1-6`; `dataset.py:24-26`) [V].
- **Parameters** (`augment.py:31-41`) [V]:
  - p = 0.5; one op chosen uniformly from {hold_start, hold_end, tempo, repeat_span};
  - hold: 10-50% of the interval length;
  - tempo: piecewise-linear monotone warp, 2 knots, local speed in [2/3, 3/2];
  - repeat_span: one extra cycle of a sub-span of at least max(6 frames, 25%), spliced only if the hand-centroid jump is at most min(0.15 shoulder widths, the largest step already in the clip) and the same hands are present (`:94-127, 130-157`). If no such span exists, the clip is left unchanged and counted.
  
  RNG seed = run seed (`:163-164`; `s4_02:55-58`).
- **Train-only guard:** `SequenceDataset` raises if `augment` is set and `split != "train"` or preload is on (`dataset.py:46-47`). Train-split *evaluation* uses the non-augmented dataset (`experiment.py:189-191`) [V].
- **E1 counts:** none 110,426; hold_start 27,776; hold_end 27,690; tempo 27,932; repeat_span 25,528; no-loop 2,103 (E1 `metadata.json`) [V].
- Labels never change, and there is no spatial augmentation (mirror, rotate) [V].

### 2.12 Leakage — Partial (exact-duplicate leakage handled; near-duplicate and signer leakage not)
**Checks that exist [V]:**
- `src/asl/data/leakage.py:11-67`:
  - unique ids;
  - each path in exactly one split;
  - no SHA-256 crossing splits;
  - no split group crossing splits;
  - only eligible samples, all assigned;
  - every expected class in every split;
  - ratio within ±0.01.
- `index.py:70-88`:
  - no duplicate sample;
  - no repo_path / SHA-256 / split_group in more than one split;
  - augmented copy in the same split as its source.
- `dev100_verification.md:138-143`: `leakage_problems: []`.

**What the checks cannot catch:**
- **Near-duplicates.** These are re-encodes, crops or trims of the same recording with different bytes. SHA-256 only catches byte-identical files, and file-size matching was tried and rejected (`vocabulary_report.md:19`) [V]. Whether near-duplicates exist is [H].
- **Same signer or same session across splits.** There are no signer IDs. The 25,669 `word_timestamp_n` files form 335 batches, and 332 of them span train/val/test (`vocabulary_report.md:142`) [V]. dev_100 caps any one batch at 50% of a class but does not remove cross-split batches [V]. Whether a batch = one signer is [H] and "requires manual inspection".

### 2.13 Signer-independent evaluation — Not possible with current data
- There are no signer IDs (`manifest.py:24-25`). `source_proxy` is a filename-collection heuristic. In dev100 only 4 collections remain (2,917 / 1,146 / 708 / 67 clips), all present in every split, which is too coarse to act as a signer proxy (`docs/evaluation_protocol.md:17-20`) [V].
- Test accuracy is therefore within-distribution, not unseen-signer. A true signer-independent test is planned only as a future recording of at least 5 new signers (`evaluation_protocol.md:59-63`). That stage is **Not started** [V].

### 2.14 Hands-only vs hands+pose — Completed (validation only)
- hands = 128 features and hands_pose = 261; both are available in the `dev100_hp` store (`index_summary.json` `configurations`) [V].
- Paired 5-seed BiLSTM comparison, validation only (`reports/paper/hands_only/comparison/summary.json`) [V]:
  - mean val macro-F1: **hands 0.685 vs hands_pose 0.662**;
  - difference +0.023, 95% CI [+0.007, +0.040];
  - hands better in 5/5 seeds (sign test p = 0.0625);
  - train−val gap 30.4 vs 32.5 points.
  
  Descriptive only; test was not evaluated.
- The deployed candidate nevertheless uses hands_pose, because the hands-only result came later. E2 instead reduced pose to the upper body.

---

## Section 3 — Complete experiment history

Common setup for all dev100 runs (from `config.json` / `metadata.json`): store `dev100_hp`, frozen split v1 (train 3,407 / val 725 / test 706 clips, 100 classes), 2 recurrent layers, hidden 128, AdamW lr 1e-3, weight decay 1e-4, batch 64, ReduceLROnPlateau on val macro-F1 (×0.5, patience 3), early stopping patience 7 on val macro-F1, checkpoint = best val macro-F1, CPU, deterministic. Metadata quirk: `neural_config.max_epochs` reads 50 in every run, while the actual budget is in `max_epochs_used` (50 for the first baseline, 100 for every `e100` run).

### 3.1 Pipeline checks (2026-10-01)

| run | started_utc | data | result | purpose |
|---|---|---|---|---|
| `smoke_synthetic_20261001T124810Z/hands_w30_lstm` | 12:48:12 | synthetic, 60/20/20 clips | val acc 0.20, test acc 0.20 | smoke test |
| `.../hands_pose_w45_bilstm` | 12:48:15 | synthetic | val/test acc 0.10 | smoke test |
| `.../hands_pose_face_w60_rf` | 12:48:24 | synthetic | val/test acc 1.00 | smoke test (RF; only run with face features, 1,666 dims) |
| `smoke_synthetic_..._repeat/hands_w30_lstm` | 12:48:29 | synthetic | identical to first run (0.20 / 0.0974 val F1) | reproducibility check |
| `benchmark_v2_mixed/hands_w30_lstm` | 12:51:18 | real, 374 train clips, 357 of 2,207 classes, no val/test | train-fit acc 0.171, macro-F1 0.117 | pipeline check on real data |

These have no generalisation meaning. `metadata.json` notes: "SMOKE TEST on synthetic data"; benchmark: "train-fit metrics are NOT generalization". The repeat run reproduces its original bit-for-bit at the metric level (SUPPORTED: both metadata files).

### 3.2 Initial LSTM baseline — `hands_pose_w30_lstm` (2026-10-03 09:47)

- Objective / hypothesis: "Step 5 baseline: dev_100 vocabulary, hands+pose, documented defaults, no tuning" (metadata notes). No hypothesis stated beyond establishing a baseline.
- Config: LSTM, `hands_pose` (261 features), window 30, dropout 0.3, max 50 epochs, seed 42.
- Results: train 84.7 % / 0.846; val 54.3 % / 0.539; DEV-TEST 53.7 % / 0.528.
- Finding: training ran to the cap (50 epochs, best epoch 49, `stopped_early: false`), no LR reduction (LR still 1e-3 at epoch 50, `history.csv`), final train loss 0.83. The model was still improving when stopped — undertrained (SUPPORTED: `experiments/dev100_hp/hands_pose_w30_lstm/history.csv`, `metadata.json`).
- Limitation: single seed; epoch cap.

### 3.3 Longer budget — `hands_pose_w30_lstm_e100` (2026-10-03 09:57)

- Objective: "Longer budget only: max_epochs 100 (baseline 50); everything else identical". Hypothesis not stated explicitly; implied by the 3.2 cap.
- Results: early stop at 78, best 71; train 97.1 % / 0.971; val 60.3 % / 0.600; DEV-TEST 61.2 % / 0.612.
- Finding: +0.062 val macro-F1 from more epochs alone. Train−val gap grew from 30.3 to 36.8 pts.
- Limitation: single seed. The seed study (3.7) later showed seed 42 was the best of five LSTM seeds on test.

### 3.4 Dropout 0.5 — `hands_pose_w30_lstm_e100_do05` (2026-10-03 10:35)

- Objective: "Dropout 0.5 only (vs e100 run with 0.3)". Hypothesis not stated; presumably regularisation against the 36.8-pt gap.
- Results: stop 83, best 76; train 90.9 %; val 60.4 % / 0.599; DEV-TEST 59.5 % / 0.586.
- Finding: the gap fell to 30.5 pts because train accuracy fell, not because val rose (val F1 −0.002). No gain. 5 LR reductions; final LR 3.1e-5.
- Limitation: single seed, within LSTM seed SD (0.033).

### 3.5 Window 45 — `hands_pose_w45_lstm_e100` (2026-10-03 11:00)

- Objective: "Window 45 only (vs w30 e100 dropout 0.3)". Hypothesis not stated.
- Results: stop 70, best 63; train 85.1 %; val 52.6 % / 0.518; DEV-TEST 50.7 % / 0.500.
- Finding: −0.083 val F1 compared with w30. Single seed, and the drop is about 2.5 × the LSTM seed SD, so it is likely real but not shown across seeds. The train loss stayed high (0.78 at the end), so the run is closer to under-fitting than over-fitting (`history.csv`).

### 3.6 BiLSTM — `hands_pose_w30_bilstm_e100` (2026-10-19 05:22)

- Objective: "BiLSTM only (vs hands_pose_w30_lstm_e100)". Stage 2B in `docs/step5_vocabulary.md` records the result and the conclusion that "the remaining problem is generalization ... not capacity". No hypothesis was written before the run.
- Results (seed 42): stop 57, best 50; train 99.85 %; val 66.8 % / 0.666; DEV-TEST 64.7 % / 0.645; 821,348 params (LSTM 345,188).
- Finding: +0.066 val F1 compared with the LSTM e100 run.

### 3.7 Seed study — LSTM s1–s4 and BiLSTM s1–s4 (2026-10-19 05:32–06:26)

- Objective: measure seed variance for both architectures (`reports/step5/seed_study.md`). Seeds 42, 1, 2, 3, 4. Only the seed changes.
- Results (recomputed; 5 runs each):

| arm | train acc | val acc | val F1 | DEV-TEST acc | DEV-TEST F1 | train−val gap |
|---|---|---|---|---|---|---|
| LSTM e100 | 92.4 ± 7.0 % (83.4–99.2) | 60.0 ± 3.2 % | 0.594 ± 0.033 | 57.5 ± 3.8 % (52.3–61.2) | 0.570 ± 0.043 | 32.4 ± 4.2 |
| BiLSTM e100 | 99.1 ± 1.3 % (96.8–99.97) | 66.6 ± 0.9 % | 0.662 ± 0.010 | 63.9 ± 1.0 % (62.2–64.7) | 0.634 ± 0.010 | 32.5 ± 1.1 |

- Match check: every value equals `reports/step5/seed_study.md` to the printed precision, and the `e0/README.md` table §1. **Match.**
- Finding: BiLSTM beats LSTM in all 5 seed pairs (+0.068 val F1, +6.3 pts DEV-TEST acc). The sign test p = 0.0625 is the smallest value possible with 5 pairs. LSTM is unstable across seeds: s1 and s3 end with train loss 0.78 / 0.67 and train acc 83 / 86 %, against 96–99 % for the other seeds (SUPPORTED: `history.csv`, metadata).
- Candidate: `hands_pose_w30_bilstm_e100_s3`, chosen by highest val F1 (0.673), exported but not promoted (`docs/step5_vocabulary.md`).
- Limitation: test was evaluated for all 10 runs (part of the 13 DEV-TEST runs).

### 3.8 E0 — evaluation baseline, no training (2026-10-23)

- Objective: freeze the protocol (`docs/evaluation_protocol.md`), add bootstrap CIs to the saved predictions, build a frozen webcam replay set, and run validation-only robustness perturbations (`reports/e0/README.md`).
- Bootstrap (`reports/e0/bootstrap/`): DEV-TEST BiLSTM 63.9 % (clip CI 61.1–66.6), LSTM 57.5 % (54.8–60.3). "Point estimates reproduce every saved metric exactly."
- Webcam replay (`reports/e0/webcam_replay_set/summary_by_model.csv`): 140 attempts, 92 core. Core top-1: LSTM 29.8 ± 6.5 % (23.9–39.1), BiLSTM 42.4 ± 3.5 % (39.1–46.7), candidate s3 40.2 % (37/92). These are my recomputation from the per-seed rows. The README reports the means and ranges only, and they match.
- Robustness: see Section 4.7.
- Decision: target temporal holds and repetition (E1).

### 3.9 E1 — temporal augmentation `..._bilstm_e100_augtemp[_s1.._s4]` (2026-10-23 12:13–12:48)

- Hypothesis (from E0 decision): reducing sensitivity to holds and repetition, which were measured as webcam mismatches, should help. Predeclared rule §3: ≥ +0.02 mean val F1, ≥ 4/5 seeds, no zero-F1 class.
- Change vs BiLSTM e100 (same seed): training-only temporal augmentation with p = 0.5 (holds 10–50 %, tempo 2/3–3/2, one extra loop). `evaluate_test: false` (`reports/e1/README.md`, `config_checks.csv`).
- Results (recomputed): train 99.6 ± 0.2 %; val 69.5 ± 1.0 %; val F1 0.691 ± 0.011; gap 30.1 ± 0.9 pts. Matches `reports/e1/comparison/summary.json` (train 0.99601, val 0.69545, gap 0.30056) and README (SD 0.011). **Match.**
- Decision rule: +0.028 (CI +0.017, +0.041), 5/5 seeds. All criteria met.
- FINAL-TEST (later, E3): 66.1 ± 1.8 %, F1 0.658 ± 0.019.
- WEBCAM-DEV: 43.9 ± 4.5 % (37.0–47.8) against 42.4 % for the reference. No seed significant (McNemar p 0.065–1.0, `reports/e1/comparison/webcam_replay_paired.csv`).
- Limitations: the hold/repeat perturbations resemble the augmentation operations, so the robustness gain is partly by construction (README). The webcam gain is not significant.

### 3.10 E2 — upper-body pose `..._augtemp_upperpose[_s1.._s4]` (2026-10-27 04:53–05:14)

- Hypothesis (README "Motivation"): lower-body landmarks 23–32 are non-linguistic and almost never visible. Shuffling them cost E1 5.4 pts, and they alone predicted class at 7.2 %. Judged by the non-inferiority rule §3a, which was added before the runs.
- Change vs E1: drop 40 columns (261 → 221 features).
- Results (recomputed): train 99.0 ± 0.8 % (98.1–99.9); val 70.5 ± 1.7 %; val F1 0.701 ± 0.017 (0.676–0.723); gap 28.6 ± 1.2 pts. Matches `reports/e2/comparison/summary.json`. **Match.**
- Rule: change +0.010 (CI −0.002, +0.023), 4/5 seeds. Non-inferiority met; improvement rule not met.
- FINAL-TEST: 67.8 ± 1.6 %, F1 0.675 ± 0.017.
- WEBCAM-DEV: 43.7 ± 6.6 % (35.9–51.1) against E1 43.9 %. No seed significant (`reports/e2/comparison/webcam_replay_paired.csv`).
- Limitation: "Not exportable" (README). The E2 model cannot run in the inference pipeline, so the deployed candidate is still the BiLSTM s3.

### 3.11 Hands-only BiLSTM `hands_w30_bilstm_e100[_s1.._s4]` (2026-10-27 05:48–06:02)

- Objective: "Paper Objective 1: hands-only representation". The plan was written before the runs (`reports/paper/hands_only/PLAN.md`). The plan is descriptive and records no hypothesis or adoption decision.
- Change vs BiLSTM e100 (no augmentation, same seeds): `feature_config` `hands` (128 features). Test not evaluated.
- Results (recomputed): train 99.4 ± 0.4 %; val 69.0 ± 1.5 %; val F1 0.685 ± 0.015; gap 30.4 ± 1.5. Matches `reports/paper/hands_only/comparison/summary.json` (0.68540 / 0.68966 / 0.30442). **Match.**
- Paired with hands+pose BiLSTM: +0.023 val F1 (CI +0.007, +0.040), hands-only better in 5/5 seeds (`paired_difference.csv`).
- Finding: removing all pose features did not hurt validation. It improved validation compared with the un-augmented reference. Early stopping came sooner (37–47 epochs).
- Limitations: no test, no webcam, not combined with E1 augmentation. It was compared only with the un-augmented reference.

### 3.12 E3 — one-time final test (`reports/paper/final_test/`)

- Arms: baseline BiLSTM (reused DEV-TEST predictions), E1 and E2 (new one-time inference), 5 seeds each, class-stratified bootstrap with 2,000 resamples. `validation_reproduced: true`.
- Paired (`paired.csv`): E1−baseline +2.3 pts (CI 1.1–3.6), 5/5 seeds; E2−E1 +1.6 pts (0.4–2.8), 5/5; E2−baseline +3.9 pts (2.5–5.3), 5/5.
- Note: on test, E2−E1 is positive in 5/5 seeds, while on validation it was 4/5 and only non-inferior. The test result must not revise the validation decision after the fact.
- `reports/paper/final_test_prf/` reconciles 100 precision/recall/F1 checks against the saved predictions (`all_match: true`) and adds the LSTM DEV-TEST rows. It runs no new inference.

### 3.13 Webcam-side experiments that are not training runs (`reports/step6/experiments/`, 2026-10-20)

`hold_repetition_20261020` (Section 4.8), `active_motion_crop_20261020` and `repetition_protocol_v1_20261020` use one signer, analyse the BiLSTM candidate only, and change no model. The E0 README sums them up: "raise/lower cropping did not help, and the repetition protocol was inconclusive".

### 3.14 Consolidated comparison table

All dev100 arms use the same frozen split (train 3,407 / val 725 / test 706). "1 run" means seed 42 unless stated. Values are accuracy / macro-F1.

| arm | runs / seeds | metric type | split | value |
|---|---|---|---|---|
| LSTM w30, 50 ep | 1 (42) | single run | train | 84.7 % / 0.846 |
| | | single run | val | 54.3 % / 0.539 |
| | | single run | DEV-TEST | 53.7 % / 0.528 |
| LSTM w30, 100 ep | 1 (42) | single run | val | 60.3 % / 0.600 |
| | | single run | DEV-TEST | 61.2 % / 0.612 |
| LSTM dropout 0.5 | 1 (42) | single run | val | 60.4 % / 0.599 |
| | | single run | DEV-TEST | 59.5 % / 0.586 |
| LSTM w45 | 1 (42) | single run | val | 52.6 % / 0.518 |
| | | single run | DEV-TEST | 50.7 % / 0.500 |
| BiLSTM w30 | 1 (42) | single run | val | 66.8 % / 0.666 |
| | | single run | DEV-TEST | 64.7 % / 0.645 |
| LSTM e100 | 5 (42,1–4) | mean ± SD | train | 92.4 ± 7.0 % / 0.924 ± 0.071 |
| | | mean ± SD | val | 60.0 ± 3.2 % / 0.594 ± 0.033 |
| | | mean ± SD | DEV-TEST | 57.5 ± 3.8 % / 0.570 ± 0.043 |
| | | mean ± SD | WEBCAM-DEV top-1 (92) | 29.8 ± 6.5 % |
| BiLSTM e100 (reference) | 5 | mean ± SD | train | 99.1 ± 1.3 % / 0.991 ± 0.013 |
| | | mean ± SD | val | 66.6 ± 0.9 % / 0.662 ± 0.010 |
| | | mean ± SD | DEV-TEST (reused as FINAL-TEST "baseline") | 63.9 ± 1.0 % / 0.634 ± 0.010 |
| | | mean ± SD | WEBCAM-DEV top-1 | 42.4 ± 3.5 % |
| BiLSTM s3 (candidate) | 1 (seed 3) | single run | val / DEV-TEST | 67.6 % / 0.673 ; 64.0 % / 0.634 |
| | | single run | WEBCAM-DEV top-1 | 40.2 % (37/92) |
| E1 augtemp | 5 | mean ± SD | train | 99.6 ± 0.2 % / 0.996 ± 0.002 |
| | | mean ± SD | val | 69.5 ± 1.0 % / 0.691 ± 0.011 |
| | | mean ± SD | **FINAL-TEST (one-time)** | 66.1 ± 1.8 % / 0.658 ± 0.019 |
| | | mean ± SD | WEBCAM-DEV top-1 | 43.9 ± 4.5 % |
| E2 augtemp + upper pose | 5 | mean ± SD | train | 99.0 ± 0.8 % / 0.990 ± 0.008 |
| | | mean ± SD | val | 70.5 ± 1.7 % / 0.701 ± 0.017 |
| | | mean ± SD | **FINAL-TEST (one-time)** | 67.8 ± 1.6 % / 0.675 ± 0.017 |
| | | mean ± SD | WEBCAM-DEV top-1 | 43.7 ± 6.6 % |
| Hands-only BiLSTM | 5 | mean ± SD | train | 99.4 ± 0.4 % / 0.994 ± 0.004 |
| | | mean ± SD | val | 69.0 ± 1.5 % / 0.685 ± 0.015 |
| | | — | test / webcam | not evaluated |

Recomputation status: all 5-seed means and SDs match the saved summaries (`reports/step5/seed_study.md`, `reports/e1|e2/comparison/summary.json`, `reports/paper/hands_only/comparison/summary.json`, `reports/paper/final_test/seed_mean.csv`). Webcam SDs are my own calculation; the saved files give means and ranges only. No mismatches were found.

---

## Section 4 — Model accuracy and overfitting analysis

### 4.1 Verification of claimed figures

| claim | source | exact saved value | verdict |
|---|---|---|---|
| E2 final test accuracy 67.8 % ± 1.6 % | `reports/paper/final_test/seed_mean.csv`, row `e2` | accuracy_mean 0.677904, accuracy_sd 0.015981 (sample SD; I recomputed the same from `per_run.csv`); bootstrap CI 0.6527–0.7057 | **VERIFIED** (FINAL-TEST, 5 seeds) |
| E2 test macro-F1 0.675 | same row | macro_f1_mean 0.674742, SD 0.017166 | **VERIFIED** (0.6747 rounds to 0.675) |
| BiLSTM candidate s3 test accuracy 64.0 % | `experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/metadata.json` → `evaluations.test.accuracy` | 0.640227 (macro-F1 0.633769) | **VERIFIED, but DEV-TEST**: evaluated during development, single run |
| Webcam replay top-1 40.2 % | `reports/e0/webcam_replay_set/summary_by_model.csv`, row `candidate_bilstm_s3,core_valid` | 37/92 = 0.402174 (all 140 attempts: 0.400) | **VERIFIED** for the 92-attempt core subset; one signer, development data |
| Training accuracy ~99–100 % | per-run `metadata.json` `evaluations.train.accuracy` | BiLSTM 96.8–99.97 %; E1 99.4–99.8 %; E2 98.1–99.9 %; hands-only 98.8–99.9 %; LSTM e100 83.4–99.2 %; LSTM 50-ep 84.7 % | **PARTLY**: true for BiLSTM-based arms (mean 99.0–99.6 %), false for LSTM arms |

### 4.2 Train–validation–test gap per arm (5-seed means unless noted)

| arm | train acc | val acc | train − val | test acc (type) | train − test | val − test |
|---|---|---|---|---|---|---|
| LSTM 50 ep (1 run) | 84.7 | 54.3 | 30.3 | 53.7 (DEV) | 31.0 | 0.6 |
| LSTM e100 | 92.4 | 60.0 | 32.4 ± 4.2 | 57.5 (DEV) | 34.9 | 2.5 |
| BiLSTM e100 | 99.1 | 66.6 | 32.5 ± 1.1 | 63.9 (DEV) | 35.3 | 2.7 |
| E1 | 99.6 | 69.5 | 30.1 ± 0.9 | 66.1 (FINAL) | 33.5 | 3.4 |
| E2 | 99.0 | 70.5 | 28.6 ± 1.2 | 67.8 (FINAL) | 31.2 | 2.7 |
| Hands-only | 99.4 | 69.0 | 30.4 ± 1.5 | — | — | — |

Findings:
- Every arm memorises the training set (BiLSTM family ≥ 98 % train accuracy) with a train−val gap of 28–33 pts. The interventions narrowed the gap by at most 4 pts, and they did it by raising validation accuracy, not by lowering train accuracy. SUPPORTED-BY-EVIDENCE (`reports/e1/comparison/summary.json`, `reports/e2/comparison/summary.json`, per-run metadata).
- Dropout 0.5 lowered train accuracy (97.1 → 90.9 %) with no val gain. Stronger regularisation of this kind did not convert into generalisation in the one run tried. SUPPORTED (single seed): `hands_pose_w30_lstm_e100_do05/metadata.json`.
- Test is 2.5–3.4 pts below validation in every multi-seed arm. SUPPORTED. The likely cause is optimism from selecting the checkpoint on validation (the README of E1 notes this). The cause itself is a HYPOTHESIS; a val/test difference in recording mix was not checked.
- Train accuracy is measured on clean (un-augmented) training clips in eval mode. For E1/E2 the training-loss column in `history.csv` is on augmented inputs. HYPOTHESIS, inferred from the augmentation design; I did not read the training loop to confirm.

### 4.3 Validation-loss behaviour, early stopping and LR schedule (`experiments/dev100_hp/*/history.csv`)

| arm (5 runs) | stop epoch (best) | epoch of min val loss vs best-F1 epoch | min val loss | val loss at best-F1 epoch | final train loss | LR reductions | final LR |
|---|---|---|---|---|---|---|---|
| BiLSTM | 43–63 (36–56) | min earlier in 4/5 (gap 1–12 ep), equal in 1 | 1.59–1.69 | +0.00 to +0.04 above min | 0.06–0.18 | 2–4 | 6.3e-5–2.5e-4 |
| E1 | 56–66 (49–59) | earlier in 4/5 (up to 20 ep: s42 38 vs 58), later in 1 | 1.47–1.53 | +0.005 to +0.025 | 0.06–0.15 | 2–4 | 6.3e-5–2.5e-4 |
| E2 | 44–65 (37–58) | earlier in 2/5, later in 3/5 | 1.36–1.46 | +0.01 to +0.03 | 0.10–0.21 | 2–4 | 6.3e-5–2.5e-4 |
| Hands-only | 37–47 (30–40) | earlier in 3/5, equal 1, later 1 | 1.47–1.56 | 0 to +0.05 | 0.05–0.14 | 2–3 | 1.25e-4–2.5e-4 |
| LSTM e100 | 55–92 (48–85) | mixed (2 earlier, 3 later) | 1.72–1.90 | +0.01 to +0.02 | 0.15–0.78 | 2–3 | 1.25e-4–2.5e-4 |
| LSTM 50 ep (1) | 50 cap (49) | equal (49) | 1.93 | 0 | 0.83 | 0 | 1e-3 |

Findings:
- All 27 e100 runs stopped early (37–92 of 100 epochs). The 50-epoch LSTM baseline hit its cap without one LR reduction, so it was under-trained. SUPPORTED (`metadata.json` `stopped_early`, `history.csv`).
- Validation loss does not diverge strongly. From its minimum to the last epoch it rises by at most ≈ 0.07 (e.g. BiLSTM s2 1.592 → 1.636; E1 s42 1.534 → 1.561). Early stopping on F1 with patience 7 ends training before a large loss rise. SUPPORTED.
- Selecting on macro-F1 often picks a checkpoint after the val-loss minimum. Val F1 kept improving for up to 20 epochs while val loss rose slightly: the model gets more clips right while becoming more confident on the ones it gets wrong. The pattern is SUPPORTED; the overconfidence reading is confirmed for the candidate by its calibration report (ECE 0.093 val / 0.119 test, `reports/step6/calibration_hands_pose_w30_bilstm_e100_s3.json`; see §5.7) and is a HYPOTHESIS for the other arms, which have no calibration report.
- The absolute val loss (1.36–1.93 nats) is about 10–30 × the final train loss (0.05–0.21) in BiLSTM-family runs. This is the same memorisation signal as the accuracy gap. SUPPORTED.
- Val loss falls with each intervention (BiLSTM ~1.65 → E1 ~1.50 → E2 ~1.42 at the minimum). This is consistent with the val-F1 ordering. SUPPORTED.

### 4.4 Class balance (`data/sequences/dev100/index.parquet`)

| split | clips | per class: min / median / mean / max |
|---|---|---|
| train | 3,407 | 26 / 33 / 34.1 / 45 |
| val | 725 | 4 / 7 / 7.25 / 10 |
| test | 706 | 4 / 7 / 7.06 / 10 |

- Classes are near-balanced. The lowest train counts are NOSE 26, BALD 27, BLIND 29; the highest are BROTHER 45, DAY 45, MINUTE 43. 4 classes have < 6 test clips; 3 classes have < 6 val clips (BALD has 4 val). SUPPORTED.
- With ~7 test clips per class, one clip moves per-class recall by ~14 pts. Per-class F1 values are therefore very noisy, and the validation and test "worst class" lists only partly agree (4.5). SUPPORTED (arithmetic on counts).
- Train count per class does not explain per-class FINAL-TEST F1 (Spearman ρ = −0.045 between train clips and E2 test F1, my computation from `index.parquet` and `reports/paper/final_test/per_class.csv`). SUPPORTED within this narrow 26–45 range.
- About 34 training clips per class is small for a 100-way classifier with 0.78 M parameters (E2 780,388; BiLSTM 821,348). HYPOTHESIS that this is the main driver of the gap: no learning-curve experiment exists.
- Active-interval length is matched across splits (median 36 frames ≈ 1.2 s; 29–30 % of clips are shorter than 30 frames and get upsampled). SUPPORTED.
- 41 duplicate groups (82 clips, `dup_group_size > 1`) never cross splits (my check on `split_group`). SUPPORTED: no duplicate leakage.

### 4.5 Weakest and best classes

FINAL-TEST per class (`reports/paper/final_test/per_class.csv`, seed-mean F1):

| weakest (E2) | baseline → E1 → E2 | best (E2) | E2 F1 |
|---|---|---|---|
| HOUR | 0.252 → 0.258 → 0.145 | GRANDFATHER | 0.962 |
| MINUTE | 0.309 → 0.261 → 0.289 | DAY | 0.920 |
| WHO | 0.322 → 0.323 → 0.293 | GRAY | 0.896 |
| COPY | 0.062 → 0.252 → 0.386 | TEA | 0.892 |
| GOSSIP | 0.445 → 0.459 → 0.402 | ONION | 0.886 |
| SUBTRACT | 0.502 → 0.470 → 0.408 | BEARD | 0.885 |
| NEW | 0.489 → 0.465 → 0.412 | WET | 0.872 |

E2: 4 classes below 0.4, 2 at or above 0.9, median 0.688.

Validation, mean of 5 seeds (`per_class_val.csv`):

| arm | weakest | best | classes < 0.4 / ≥ 0.9 |
|---|---|---|---|
| BiLSTM | NURSE 0.247, NO 0.310, DOUBLE 0.356, WHO 0.399, RED 0.429 | PLEASE 0.982, DAY 0.971, JEALOUS 0.929 | 4 / 3 |
| E2 | NO 0.309, BALD 0.447, REGISTER 0.464, PRINT 0.478, CHURCH 0.479 | DAY 0.969, DIRECTOR 0.958, FROG 0.951, PLEASE 0.951 | 1 / 8 |

- NO and WHO are weak on both splits. HOUR is the worst class on FINAL-TEST but does not appear in the validation bottom five. This fits the small-support noise in 4.4. SUPPORTED.
- E1/E2 lifted the floor on validation (classes < 0.4: 4 → 1) but not uniformly (E1: 72 classes up, 26 down; E2 vs E1: 58 up, 42 down; READMEs). SUPPORTED.

### 4.6 Most frequent confusions, pooled across 5 seeds

FINAL-TEST predictions (`reports/paper/final_test/predictions_test_all.csv`; 3,530 predictions per arm; symmetric pair counts):

| rank | BiLSTM baseline (1,276 errors) | E2 (1,137 errors) |
|---|---|---|
| 1 | HOUR↔MINUTE 18 | HOUR↔MINUTE 23 (HOUR→MINUTE 20) |
| 2 | COUSIN↔COW 14 | NURSE↔PRINT 13 |
| 3 | SHOWER↔SUN 12 | DIRECTOR↔STRONG 10 |
| 4 | COPY↔SUBTRACT 12 | CHOCOLATE↔CHURCH 10 |
| 5 | DIRECTOR↔STRONG 12 | SHOWER↔SUN 9 |
| 6 | BOAT↔MINUTE 11 | NO↔YES 9, NO↔WHERE 9 |
| 7 | CUP↔WINDOW 10 | CUP↔GRADUATE 9, BOAT↔MINUTE 9, RED↔WHO 9 |

E2 validation, pooled over 5 seeds (1,070 errors / 3,625 predictions): CHURCH→CHOCOLATE 14, BANK→NO 13, HOUR→MINUTE 9, SECRET→WHO 9, NO→YES 7, YES→NO 7.

- Errors concentrate in recurring pairs that survive across arms and splits: HOUR/MINUTE, DIRECTOR/STRONG, SHOWER/SUN, BOAT/MINUTE, CHURCH/CHOCOLATE, NO/YES. SUPPORTED.
- These pairs plausibly share location and movement and differ mainly in hand configuration or small finger detail (e.g. NO vs YES). HYPOTHESIS: the linguistic similarity was not verified against sign references, and no per-landmark attribution was run.
- E2 removed some baseline pairs (COUSIN/COW, COPY/SUBTRACT) and made HOUR→MINUTE worse (15 → 20). SUPPORTED.

### 4.7 Robustness perturbations (validation only; accuracy change vs clean, mean of 5 seeds, points)

| perturbation | LSTM | BiLSTM | E1 | E2 | webcam mismatch measured? (E0) |
|---|---|---|---|---|---|
| drop_minor_hand | −27.8 | −29.2 | −30.8 | −31.1 | no |
| mirror | −16.9 | −17.4 | −18.2 | −18.2 | no |
| hold_start | −17.4 | −17.1 | −6.8 | −7.3 | yes, in kind |
| hold_end | −17.4 | −16.9 | −7.6 | −7.6 | yes |
| repeat_x2 | −9.7 | −10.9 | −8.0 | −7.0 | partly |
| hand_dropout_20 | −10.2 | −8.9 | n/r | −6.5 | no |
| rotate_10 | −7.4 | −6.0 | −5.6 | −5.3 | no |
| hips_visible | −4.6 | −3.0 | −3.5 | 0.0 (by construction) | yes, one session |
| noise_002 | +0.1 | +0.1 | n/r | −0.1 | — |

Sources: `reports/e0/robustness/by_model.csv`, `reports/e1/README.md` (n/r = not reported there), `reports/e2/comparison/robustness_e2.csv`.

- All perturbations except noise and hips_hidden produce drops whose CI excludes 0 in 5/5 seeds for both baselines. SUPPORTED (`by_model.csv`, `seeds_drop_ci_excludes_0`).
- E1 cut the hold sensitivity by ~10 pts and repeat by ~3 pts. Hand loss and mirror are unchanged. SUPPORTED; this is partly by construction because the perturbations resemble the augmentation.
- Losing the less-observed hand is the largest sensitivity (−29 to −31 pts) in all arms. SUPPORTED. The E0 README states it is not a measured mismatch for the one webcam signer, so its real-world relevance is a HYPOTHESIS for other signers and cameras.
- Mirror at −17 pts shows the models are not handedness-invariant. SUPPORTED. A left-dominant signer would probably suffer that much: HYPOTHESIS, since no left-handed signer data exist.

### 4.8 Signer variation, sign variants, tempo and holds

- **Signer independence:** the split is not signer-independent. There are no signer IDs. The protocol identifies 4 filename collections (2,917 / 1,146 / 708 / 67), all present in every split (`docs/evaluation_protocol.md` §1). The index also shows 11 `part_N` directories, each in all three splits (my crosstab). All offline numbers therefore estimate accuracy for signers and recordings like the training ones. SUPPORTED.
- **Offline → webcam drop:** candidate 64.0 % DEV-TEST → 40.2 % WEBCAM-DEV; BiLSTM mean 63.9 → 42.4 %; E2 67.8 % FINAL-TEST → 43.7 % WEBCAM-DEV. That is a 21–24 pt drop on one signer. SUPPORTED as a number. The cause is a HYPOTHESIS, with signer, camera, protocol and sign variant all confounded.
- **Persistent webcam failures:** AFRICA, COMPUTER and FORBID stay at ~0 % top-1 in every arm on the OFFLINE REPLAY core-valid subset: AFRICA 0/180, COMPUTER 0/180, FORBID 1/240 model-attempts (`reports/paper/draft/webcam_details/per_sign_correct_20_models.csv`; E1 and E2 READMEs). LIVE-CAMERA outcomes for the candidate were AFRICA 2/20, COMPUTER 0/20 and FORBID 0/20 (§5.5). COMPUTER and FORBID are often predicted as CHURCH (`docs/step6_webcam_evaluation.md`). SUPPORTED. That these come from a sign-variant mismatch between the signer and the dataset is a HYPOTHESIS: the E2 README says "remain a signer/variant limitation", but no artifact compares the signer's production with the training clips' variant.
- **Tempo:** webcam active duration has a median of 4.03 s (S3) and 2.88 s (S4), against 1.23 s in training for the same 10 signs. Moving time alone is 2–3× longer (`reports/step6/experiments/hold_repetition_20261020/README.md`). SUPPORTED (one signer, 40 attempts). Because every clip is resampled to 30 frames (`docs/step3_methodology.md` §8), absolute duration is removed. A slower sign therefore becomes a compressed time-warp, not a longer input. That this explains errors is a HYPOTHESIS.
- **Holds:** holds ≥ 0.3 s are essentially absent in training (median hold fraction 0.00) but occupy 9–11 % of webcam segments (median). Yet correct answers had more holds than wrong ones (0.14 vs 0.10; within-sign permutation p = 0.11). SUPPORTED: holds were not shown to cause webcam errors. E1's large offline hold-robustness gain bought only +1.5 pts on the webcam, which was not significant. SUPPORTED.
- **Repetition:** extra bursts for HERE (4–6 vs 1) and COMPUTER (1–4 vs 0). The burst–error link vanishes within signs (permutation p = 0.44). SUPPORTED: the link is not demonstrated; it is confounded with sign identity.

### 4.9 Dataset limitations

| limitation | evidence | label |
|---|---|---|
| ~34 train / ~7 val / ~7 test clips per class | `index.parquet` counts | SUPPORTED |
| not signer-independent; collection proxies too coarse | `docs/evaluation_protocol.md` §1, `docs/step5_vocabulary.md` | SUPPORTED |
| 100-word curated subset of 2,207 classes; homonym labels deferred | `docs/step5_vocabulary.md` rules table | SUPPORTED |
| per-class metrics too noisy for class-level claims | 4.4–4.5 | SUPPORTED |
| webcam evaluation is one signer, development data, 92 core attempts | `docs/evaluation_protocol.md` §4 | SUPPORTED |
| sources may be ASL Citizen (would allow signer IDs) | `docs/step5_vocabulary.md` "a hypothesis to check" | HYPOTHESIS |

### 4.10 Feature representation limits

- **No face:** every dev100 run uses `hands_pose` or `hands`. Face (1,666-dim config) was used only in a synthetic smoke run. Non-manual markers (e.g. those that might separate YES/NO or WHO/WHERE in context) are absent by design. SUPPORTED that face is absent; their impact is a HYPOTHESIS.
- **No hand-shape-specific features:** a hand is 21 × (x, y, z) plus one presence flag, normalised by shoulder centre and shoulder distance (`docs/step2_methodology.md`, `docs/step3_methodology.md`). There are no wrist-relative, joint-angle or velocity features; finger configuration has to be learned from raw coordinates on ~34 clips per class. SUPPORTED as a description. That this limits the HOUR/MINUTE- and NO/YES-type confusions is a HYPOTHESIS.
- **Missing-hand handling:** inside active intervals the left hand is missing in 35.2 % of frames and the right in 9.0 % (`docs/step5_vocabulary.md`). Absent hands are zero-filled with presence 0, so the model depends heavily on hand presence (drop_minor_hand −29 pts). SUPPORTED.
- **Pose carried non-linguistic signal:** lower-body landmarks alone predicted the class at 7.2 % (chance 1 %), and E1 used them (−5.4 pts when shuffled) (`reports/e2/README.md`). Removing them was non-inferior (E2), and removing all pose did not hurt (hands-only +0.023 val F1 vs hands+pose, 5/5 seeds). SUPPORTED: pose as encoded gave no measurable validation benefit in these arms. That pose acted as a recording-specific shortcut is a HYPOTHESIS.
- **Time normalisation:** resampling the active interval to 30 frames discards absolute duration and makes the model depend on interval detection. Window 45 was worse than 30 in the single run tried. SUPPORTED as a description; the single-seed window result is weak evidence.

### 4.11 Summary of conclusions

| conclusion | label | key source |
|---|---|---|
| Final E2 FINAL-TEST 67.8 ± 1.6 % / 0.675 | SUPPORTED | `reports/paper/final_test/seed_mean.csv` |
| E2 > E1 > BiLSTM on FINAL-TEST in 5/5 paired seeds | SUPPORTED (one split, not signer-independent) | `reports/paper/final_test/paired.csv` |
| Severe overfitting persists (gap 28.6–32.5 pts in all arms) | SUPPORTED | per-run metadata |
| Val loss plateaus and rises slightly rather than diverging; early stopping ends runs at 37–92 epochs | SUPPORTED | `history.csv` |
| Class imbalance is not a driver | SUPPORTED (ρ = −0.045) | `index.parquet`, `per_class.csv` |
| Main error mass is in stable confusable pairs | SUPPORTED (pattern) / HYPOTHESIS (hand-shape cause) | `predictions_test_all.csv` |
| Webcam accuracy ~40–44 %, 21–24 pts below offline | SUPPORTED (one signer) | `summary_by_model.csv`, E1/E2 comparisons |
| Webcam failures caused by signer or sign variants | HYPOTHESIS | E2 README, step6 docs |
| Holds cause webcam errors | not supported (contrary evidence) | `hold_repetition_20261020/README.md` |
| Too few clips per class is the main driver of the gap | HYPOTHESIS | no learning-curve evidence |

---

## Section 5 — Webcam and real-time inference analysis

Labels: **LIVE-CAMERA** (real webcam session), **OFFLINE REPLAY** (saved landmarks pushed through the recogniser again), **DATASET-CLIP SIMULATION** (dataset video replayed as a stand-in camera); **[E]** evidence, **[H]** hypothesis.
### 5.1 Live pipeline, step by step

| Stage | Where | What it does |
|---|---|---|
| Frame acquisition (plain CLI) | `scripts/s6_01_run_inference.py:56-68` | `cv2.VideoCapture(index)` directly, **no width/height/fps requested**, **unthreaded**; timestamp = `time.monotonic() - t0` taken at push time (line 64), after the read. Video mode (`:44-54`) uses the container's `frame.time`. |
| Frame acquisition (evaluation tool) | `src/asl/inference/evaluation.py:16-107` (`CameraSource`) | Requests width/height/fps via `CAP_PROP_*` (`:38-42`). `s6_03` defaults: 640×480 @ 30 fps (`scripts/s6_03_webcam_eval.py:63-65`), `--threaded-capture` on by default (`:66-68`). Threaded: a reader thread timestamps each frame **on arrival** (`:69`), keeps only the newest, counts replaced frames in `dropped` (`:65-89`). Unthreaded: blocking `cap.read()`, timestamp after the read (`:94-97`), `dropped=None` because drops cannot be observed (`:45`). BGR→RGB at `:90`/`:98`. |
| Simulation source | `evaluation.py:110-156` (`VideoReplaySource`) | Replays a decoded clip on the wall clock, skipping frames that are already due (like a live camera). |
| MediaPipe per frame | `src/asl/landmarks/extract.py:35-44` (`make_holistic`), `:47-67` (`holistic_result_to_frame`) | Holistic with the training settings from `configs/step2_landmarks.yaml:2-7` (0.10.21, complexity 1, no refined face, detection/tracking 0.5, `static_image_mode=False`). The same function converts results for offline extraction and live use: coords [543,3], observed [4], pose visibility [33]; non-finite groups counted as missing. |
| Holistic lifetime | `recognizer.py:224-230`, `s6_03:95` | **One Holistic instance for the whole live session**, whereas offline extraction makes a fresh one per video (`extract.py:3-4, :75`). Tracking state therefore carries across signs live but not in training. |
| Segmentation | `src/asl/inference/recognizer.py:147-281` (`StreamingRecognizer`) | See 5.2. |
| Sequence construction | `recognizer.py:113-120, 261-269` | The segment's raw frames become a `RawLandmarks` (`codec="live"`, `:264-268`) and go through the **training** `preprocess_raw` (`src/asl/landmarks/process.py:60-113`: pixel space using the camera's own width and height, 30 fps resampling by timestamps, active interval, rejection rules, gap filling, shoulder normalisation, storage dtypes), then `resample_interval` (active interval → W=30 frames) and `assemble_features`. Nothing is re-implemented for live use. |
| Prediction | `recognizer.py:97-111` | Validates shape/dtype/finiteness, `softmax` (`:108`), `topk(top_k)` (`:109`, `top_k: 5` from `configs/inference.yaml:5`). Rejected segments return status `rejected` with the training reason (`:122-128`). |
| Model loading | `recognizer.py:55-94` | Requires an exported checkpoint (`REQUIRED_KEYS` `:31-32`), checks label-mapping hash (`:77-78`) and that the checkpoint's preprocessing spec equals the current config (`:79-85`). It refuses to load on any mismatch. |
| Post-processing | `src/asl/inference/postprocess.py:22-34` (`ConfidenceFilter`), `:37-72` (`Smoother`); defaults `configs/inference.yaml:12-16` | Threshold 0.0, window 1, min_votes 1, cooldown 0 → **pass-through**. *(Update 2026-11-15: the live default cooldown is now 0.5 s; threshold and smoothing are still pass-through. See the Phase A status update at the top.)* With window=1 every accepted prediction is emitted, **including repeats** (`:54-62`); the "no repeated emission" rule only applies when smoothing is on (`:65`). Cooldown is applied in the recognizer (`recognizer.py:270-272`): a suppressed segment is classified but not emitted. |

**Finding (default config cannot load) [E]:** `configs/inference.yaml:4` sets `model_dir: models`, but `models/best_model.pt` is an older **LSTM** checkpoint that has no `preprocessing` key. A read-only `SignRecognizer.load` on it raises `ModelLoadError ... missing ['preprocessing']`. So `s6_01_run_inference.py` and `s6_03_webcam_eval.py` **fail when run without `--model-dir`**. Every recorded session passed `--model-dir models/candidates/hands_pose_w30_bilstm_e100_s3`. No test covers the default path. Note also that `models/*.pt` is git-ignored, so in a fresh clone the default fails with "not found" instead. *(Update 2026-11-14: resolved; the candidate was promoted and the default now loads. See the status update at the top.)*

### 5.2 StreamingRecognizer segmentation (recognizer.py)

| Mechanism | Lines | Behaviour / default |
|---|---|---|
| Hand presence | `:203-206` | A frame "has a hand" if either hand group is observed. |
| Min hand run | `:168, :207-210` | A segment opens after `min_hand_run` consecutive hand frames, which defaults to the training `active_interval_min_hand_run = 3` (`step2_landmarks.yaml:18`). **Live, this counts raw camera frames; in training it counts 30 fps grid frames.** At 15 fps that is 0.2 s instead of 0.1 s [E code; effect H]. |
| Pre-roll | `:216, :255-259, :262` | While idle, frames older than `pre_roll_s` (0.5 s) are trimmed, but at least `min_hand_run` frames are always kept. The segment starts at `active_start - pre_roll_s`. |
| End rest | `:218-219` | The segment closes once `end_rest_s` (0.4 s) has passed with no hand. This sets the ~0.4–0.45 s label delay. |
| Forced cut | `:220-221` | Cut at `max_segment_s` (4.0 s) from the first hand frame. The event is marked `forced`. |
| run_start_s carry-over | `:211-214, :275` | After a forced cut, if the next hand run starts within `end_rest_s` of the last hand, the continuation keeps the original run start (`run_start_s`). Scoring uses this so the tail of a cut sign belongs to the same attempt (`evaluation.py:175-219`). |
| Cooldown | `:171-174, :270-272` | When >0, a segment whose start is within `cooldown_s` of the previous segment's last frame is `suppressed`. Default 0 (off). *(Update 2026-11-15: live default now 0.5 s in `configs/inference.yaml`, and rejected segments no longer move the cooldown timer; the constructor default stays 0. See the Phase A status update.)* |
| Pre-roll retention | `:277-279` | The last `pre_roll_s` of frames is kept for the next segment. |
| Rejection | via `process.py:75-76, :111-113`; `preprocess.py:182-204` | `too_few_decoded_frames` (<30 **raw** frames in the segment), `no_active_signing_interval`, `active_both_hands_missing_fraction` (>0.30), `active_both_hands_missing_run` (>15). |

**Duplicate emissions [E]:** with pass-through post-processing, every non-rejected segment is emitted. A sign held or repeated past 4 s is cut, and its continuation is a second emission. In the frozen replay of the 92 core attempts, 14 attempts had one duplicate each. 13 were continuations of a forced cut and 1 was a second movement burst 0.57 s later (`reports/paper/draft/webcam_details/summary.json`).

### 5.3 Latency and throughput (`reports/step6/latency_hands_pose_w30_bilstm_e100_s3.json`)

Measured on an M2 (8 GB, CPU, torch 4 threads) using 20 random dev100 **test clips** (DATASET-CLIP), not webcam frames:

| Component | Median | p95 |
|---|---|---|
| Model forward (batch 1) | 1.68 ms | 1.80 ms |
| `predict_features` (validation + softmax + top-k) | 1.75 ms | 1.86 ms |
| MediaPipe Holistic per frame | 28.5 ms | 29.7 ms (max 185.5) |
| `push` per frame, no segment close | 0.007 ms | 0.009 ms |
| Segment close (preprocess + model) | 4.08 ms | 4.89 ms |
| MediaPipe max fps, single process | 35.1 fps | — |

Parity on the same 20 clips: features bit-identical to training 20/20, offline prediction equals stored experiment 20/20, streaming first segment equals offline 20/20. MediaPipe takes about 85% of the 33.3 ms frame budget. In LIVE-CAMERA sessions with threaded capture, `read_wait` was about 0.08 ms (session 3, per `docs/step6_webcam_evaluation.md:257`), so any extra per-frame work (e.g. a video call running alongside) would drop frames [H]. Live label delay: about 0.43–0.45 s median for rest-closed segments and about 0.04 s for forced cuts (session 3 doc §3; per-session medians below).

### 5.4 Inventory of `reports/step6/webcam_eval/` (14 directories)

| Directory | Kind | Notes |
|---|---|---|
| `20261019T065328Z_video_replay_dataset-test-clip` | DATASET-CLIP SIMULATION | bottle, correct (0.999), 102 frames processed, 31 dropped |
| `20261019T065335Z_video_replay_dataset-test-clip` | DATASET-CLIP SIMULATION | fruit, correct, 154 processed, 18 dropped |
| `20261019T065339Z_video_replay_dataset-test-clip` | DATASET-CLIP SIMULATION | calm, correct (0.536), 45 processed, 18 dropped |
| `20261019T072645Z_video_replay_simcheck` | DATASET-CLIP SIMULATION | bottle, tool check after fixes, frames.csv ~30 fps; also holds a `landmarks.npz` (from a dataset clip, not a person on camera), so the repository holds **9** `landmarks.npz` files in total: 8 camera sessions plus this one |
| 10 × `*_camera_S01` | LIVE-CAMERA | detailed in 5.5 |
| `replay_*` subfolders (7) inside sessions 075328, 084115, 045903 | OFFLINE REPLAY | `replay_default`, `replay_firsthand`, `replay_cooldown1`, `replay_regcheck` |

**Claim check: "10 real camera session directories, 180 attempts, all signer S01" — VERIFIED EXACTLY [E].** Exactly 10 directories match `*_camera_S01`. Every one has `mode: camera`, `real_world: true`, `signer_id: S01`, and model `hands_pose_w30_bilstm_e100_s3` from `models/candidates/hands_pose_w30_bilstm_e100_s3`. Attempts: 20+20+20+20+20+16+16+16+16+16 = **180**. Recorded outcomes summed: **56 correct, 92 wrong, 30 missed, 2 rejected**. Caveat: these totals mix three scoring rules (sessions 1–2 legacy matching without prompt times, session 2 (075328) legacy first-event rule, sessions 3+ strict first-hand rule). `per-frame landmarks.npz` exists for 8 of the 10 sessions (not the first two) and is git-ignored (`model/.gitignore`: `reports/step6/webcam_eval/**/landmarks.npz`). `frames.csv` exists for the same 8 and is tracked.

### 5.5 Per-session LIVE-CAMERA results

Capture fps is the median processed fps from `frames.csv` timestamps where available; for the first two sessions it comes from `capture_fps_median` in `summary.json`, cross-checked with event frames/duration (≈14.7–15.0). Delay = median from end of signing to emission.

| # (doc name) | Folder (UTC) | Frame size | Capture fps | Threaded | Attempts | Correct | Wrong | Missed | Rejected | Rejection reasons (attempt level) | Hand-visible | Dup. attempts | Delay | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 (not analysed in docs) | 2026-10-19 07:15:44 | 1920×1080 | 15.0 | no | 20 | 0 | 4 | 16 | 0 | — (1 segment `too_few_decoded_frames`, 16 frames) | 0.128 | 0 | 0.31 s | no size/fps requested; no frames.csv/landmarks; 3 events outside attempts |
| "Session S01" | 2026-10-19 07:18:36 | 1920×1080 | 15.0 | no | 20 | 0 | 8 | 10 | 2 | 1 `too_few_decoded_frames`, 1 `active_both_hands_missing_fraction` | 0.233 | 4 | 0.44 s | 7 events outside attempts; no prompt times recorded |
| Session 2 | 2026-10-19 07:53:28 | 640×360 | 15.0 | no | 20 | 8 | 9 | 3 | 0 | — | 0.724 | 7 | 0.17 s | 640×480 requested, 16:9 delivered; legacy scoring; 14 answers started before GO |
| Session 3 | 2026-10-19 08:41:15 | 640×480 | 29.8 | yes | 20 | 13 | 6 | 1 | 0 | — | 0.710 | 1 | 0.04 s | gated GO; 28 dropped (0.5%); replay re-score 13/7/0 |
| Session 4 | 2026-10-20 04:59:03 | 640×480 | 29.9 | yes | 20 | 9 | 11 | 0 | 0 | — | 0.602 | 2 | 0.44 s | controlled: sign once, lower hands |
| 5a SINGLE | 2026-10-20 06:35:35 | 640×360 | 30.0 | yes | 16 | 8 | 8 | 0 | 0 | — | 0.601 | 1 | 0.45 s | repetition protocol v1, 8 signs |
| 5b REPEATED | 2026-10-20 06:38:12 | 640×360 | 30.0 | yes | 16 | 4 | 12 | 0 | 0 | — | 0.613 | 2 | 0.45 s | |
| 5c-1 REPEATED | 2026-10-20 06:41:02 | 640×360 | 30.0 | yes | 16 | 5 | 11 | 0 | 0 | — (1 segment too_few, 29 frames) | 0.634 | 3 | 0.44 s | unplanned repeat of 5c |
| 5c-2 REPEATED | 2026-10-20 06:43:53 | 640×480 | 29.8 | yes | 16 | 4 | 12 | 0 | 0 | — | 0.618 | 2 | 0.44 s | 2 events in framing check |
| 5d SINGLE | 2026-10-20 06:46:45 | 640×480 | 23.9 | yes | 16 | 5 | 11 | 0 | 0 | — | 0.588 | 1 | 0.45 s | camera delivered 24 fps → invalid by protocol |

Shoulder-width / frame-width (training median 0.371, IQR 0.257–0.421): 0.225 (S2), 0.255 (S3), 0.277 (S4), then 0.175–0.210 in all protocol-v1 blocks. All protocol-v1 blocks were below the training range [E].

**Signs evaluated [E]:** the default every-10th-class rule (`s6_03:42-44`) gives africa, blind, computer, director, forbid, here, more, please, shower, tuesday (sessions 1–4, 2 attempts each). Protocol v1 (5a–5d) used 8 of them (dropping blind, director). Pooled live outcomes per sign over 180 attempts:

| Sign | n | Correct | Wrong | Missed | Rejected | Offline test recall (candidate) |
|---|---|---|---|---|---|---|
| more | 20 | 15 | 1 | 4 | 0 | 0.71 |
| please | 20 | 15 | 2 | 2 | 1 | 0.86 |
| shower | 20 | 7 | 12 | 1 | 0 | 0.71 |
| tuesday | 20 | 7 | 9 | 4 | 0 | 0.83 |
| blind | 10 | 5 | 1 | 4 | 0 | 0.71 |
| here | 20 | 3 | 14 | 3 | 0 | 0.57 |
| africa | 20 | 2 | 15 | 3 | 0 | 0.71 |
| director | 10 | 2 | 6 | 1 | 1 | 0.43 |
| computer | 20 | 0 | 18 | 2 | 0 | 0.75 |
| forbid | 20 | 0 | 14 | 6 | 0 | 0.43 |

Most frequent wrong labels: church (11), sun (10), history (9), yes (6). The offline test recall of these 10 signs averages 0.67, close to the overall 0.640. **So the choice of signs does not explain the live gap [E].** This table is LIVE-CAMERA: AFRICA was correct 2/20 times, both in session 3. On the OFFLINE REPLAY core-valid subset, none of the 20 models recognised AFRICA or COMPUTER: 0/180 model-attempts each, and FORBID 1/240 (`reports/paper/draft/webcam_details/summary.json`). The two correct session-3 AFRICA attempts are outside that subset (`signed_during_wait`).

### 5.6 Does 15 fps capture cause rejection?

**Mechanism [E, code]:** `min_decoded_frames: 30` (`step2_landmarks.yaml:17`) is checked on the **raw** frame count of the segment *before* 30 fps resampling (`process.py:75-76`). A live segment is about pre-roll 0.5 s + signing + end-rest 0.4 s. At 30 fps, 30 frames means a segment of at least 1.0 s, which almost any real sign meets. At 15 fps it means at least 2.0 s, so signing has to last about 1.1 s or more. The training rule assumed ~30 fps dataset clips. At a lower fps it becomes a duration rule twice as strict. The active interval and resampling are on the 30 fps grid and do not cause rejections by themselves. The `min_hand_run=3` on raw frames (0.2 s at 15 fps) also delays the segment start.

**Measured at segment level (events.jsonl) [E]:**

| fps group | Sessions | Segments | `too_few_decoded_frames` | Rate | Frames in rejected segments |
|---|---|---|---|---|---|
| ~15 fps | 071544, 071836, 075328 | 68 | 11 | 16% | 16–29 (durations 1.0–1.9 s) |
| ~30 fps | 6 sessions | 138 | 2 | 1.4% | 28, 29 (≈0.9 s: brief hand blips) |
| 24 fps | 5d | 17 | 0 | 0% | — |

**At attempt level** only 2 of 180 attempts were scored `rejected`, both in 071836 (one `too_few_decoded_frames`, one hand-missing). Session 2's strict replay (`replay_default`) had 1 `too_few` attempt, which disappears in the corrected `replay_firsthand`. **Conclusion:** 15 fps caused most segment rejections, and at 30 fps they nearly vanish [E]. The effect on attempt scores was small, because longer segments of the same attempt were usually accepted. The 15 fps itself came from the unthreaded loop: 43.5 ms of work against a 33.3 ms period meant every second frame was skipped (`evaluation.py:20-23`; doc session 2 §1). Threaded capture fixed this from session 3 on [E].

### 5.7 Replay and simulation evidence

**OFFLINE REPLAY, `reports/e0/webcam_replay_set/` [E]:** 140 attempts = 8 recordings with `landmarks.npz` (S2, S3, S4, 5a, 5b, 5c-1, 5c-2, 5d). The first two sessions are excluded because no landmarks were saved. 134 attempts have a segment. **Core = 92**: sessions at ≥25 fps (S3, S4, 5a, 5b, 5c-1, 5c-2 = 104 attempts) minus 12 objective exclusions (11 signed during WAIT, 1 pre-GO). S2 (15 fps) and 5d (24 fps) are non-core. Features are frozen in the git-ignored `features.npz`; landmark SHA-256 values are in `summary.json`. The candidate reproduces every strict replay answer and every live answer of the strictly scored sessions.

| Model (5 seeds unless noted) | Core top-1 | Core top-5 | All-140 top-1 |
|---|---|---|---|
| Candidate (BiLSTM s3, the live model) | 40.2% (37/92) | 58.7% | 40.0% |
| BiLSTM mean (range) | 42.4% (39.1–46.7) | 63.0% | — |
| LSTM mean (range) | 29.8% (23.9–39.1) | 57.2% | — |
| E1 / E2 (claims file) | 43.9% / 43.7% | 66.5% / 69.6% | — |

Per-session candidate top-1 on the replay set: S3 0.65, S4 0.45, 5a 0.50, 5b 0.25, 5c-1 0.31, 5c-2 0.25, 5d 0.31, S2 0.40.

**Post-processing replay (`reports/paper/postprocessing/`, 92 core attempts, candidate) [E]:**

| cooldown | threshold | Correct | Coverage | Precision of answers | Dup. emissions | Suppressed / low-conf |
|---|---|---|---|---|---|---|
| 0 | 0 | 37 | 1.00 | 0.402 | 14 | 0 / 0 |
| 0.5 | 0 | 37 | 1.00 | 0.402 | 0 | 16 / 0 |
| 1.0 | 0 | 37 | 1.00 | 0.402 | 0 | 16 / 0 |
| 0 | 0.4 | 35 | 0.76 | 0.50 | 8 | 0 / 28 |
| 0 | 0.57 | 30 | 0.54 | 0.60 | 5 | 0 / 51 |
| 0 | 0.7 | 28 | 0.43 | 0.70 | 4 | 0 / 62 |

Cooldown removes all duplicates at no cost on the core set. On session 2 (hands in view, 15 fps), cooldown 1.0 s cost real answers (`replay_cooldown1`: correct 4→3, missed 3→6). The validation-derived threshold 0.57 reaches only 60% precision live, compared with 77.7% on the offline test. Smoothing was never evaluated.

**`reports/step6/experiments/` (all OFFLINE REPLAY on S01 landmarks; analysis scripts scratch-only and not in the repo, except s6_06):**

| Experiment | Established |
|---|---|
| `hold_repetition_20261020` (S3+S4, 40 answers) | Webcam active duration is 2.9–4.0 s against a 1.23 s training median. Moving time alone is 2–3× training. Holds ≥0.3 s occur live but are essentially absent in training. Extra bursts for HERE and COMPUTER. Holds were **not** associated with errors (p=0.30, slightly in the opposite direction). The burst/error link disappears within signs (perm. p=0.44). |
| `active_motion_crop_20261020` (method pre-written) | Cropping the raise/lower phases removes ≤0.35 s median. It turned no wrong answer into a correct one and changed 2 correct answers to wrong at θ 0.5. Sign tests gave p≥0.5. Recommendation: do not pursue. |
| `repetition_protocol_v1_20261020` (5a–5d) | 5d failed validity (24 fps). The manipulation check **failed** (REPEATED was not measurably longer: ratio 1.00–1.10). The SINGLE-vs-REPEATED comparison is **inconclusive**. MORE and PLEASE were nearly always correct, while AFRICA, COMPUTER and FORBID were always wrong. |

**Calibration (`reports/step6/calibration_hands_pose_w30_bilstm_e100_s3.json`), offline [E]:** val accuracy 67.6% and ECE 0.093, test 64.0% and ECE 0.119. Median confidence for correct/wrong answers is 0.95/0.55. 48 (val) and 36 (test) wrong answers had confidence ≥0.8. A threshold of 0.57 (val, 80% precision target) gives test coverage 74.9% at 77.7% precision. The model is over-confident. Live, precision at the same threshold was 0.60 (above).

**DATASET-CLIP SIMULATIONS [E]:** 4/4 correct (bottle, fruit, calm, bottle). These are pipeline checks on in-distribution test clips, not real-world evidence. They showed the 21–27 fps throughput risk before any live session.

### 5.8 Why offline test accuracy (64.0%) exceeds webcam accuracy (40.2% core replay; 56/180 = 31% live pooled)

| Factor | Status | Evidence |
|---|---|---|
| Not a code-path bug | **[E]** against | Bit-identical features on 20 dataset clips. Replay reproduces every live event (S2 39/39, S3 36/36; tests). Spec check at load. |
| Not the sign selection | **[E]** against | Offline test recall of the 10 signs is 0.67 ≈ overall. |
| Unseen signer vs non-signer-independent split | **[H]**, strongly suggested | The split is not signer-independent (`docs/step6_webcam_evaluation.md:112`). Train accuracy 99.97% against val 67.6% (export_report) shows strong memorisation. No signer IDs are available to quantify this. |
| Signing tempo, holds, repetition | **[E]** mismatch measured, causal **[H]** | Durations 2–3× training. Validation perturbations hold −17 pts and repeat_x2 −11 pts (`reports/e0/README.md`). Within-webcam, holds did not predict errors and cropping did not help. |
| Sign variants (dictionary style vs signer) | **[H]** | OFFLINE REPLAY, core-valid: AFRICA and COMPUTER 0/180 model-attempts across 20 models. LIVE-CAMERA: AFRICA 2/20, COMPUTER 0/20. Consistent confusions (computer→church). No video exists to check. |
| Framing / scale / 16:9 | **[E]** mismatch, effect **[H]** | Shoulder ratio 0.18–0.28 vs 0.371. 640×360 or 1080p in 6 of 10 sessions. Normalisation removes scale only in theory. |
| Frame rate | **[E]** | 15 fps in sessions 1–2 and 24 fps in 5d. Rejections at 15 fps (5.6). Resampling masks the fps for the model but not the segment rules. |
| Segmentation / protocol | **[E]** | Hands in view during WAIT (S2: 48% of WAIT frames). 39/134 replay segments were forced cuts. Sessions 1 and "S01" had 26 missed attempts from no hand detection (hand-visible 0.13/0.23). |
| Continuous Holistic tracking vs per-clip | **[H]**, untested | `extract.py:75` vs `s6_03:95`. |
| Small sample, one signer, sessions inspected during development | **[E]** | S3 13/20 has a Wilson 95% CI of about 45–81%. Per-block variance is large (5a vs 5d on SHOWER: 2/2 vs 0/2). |

### 5.9 Not tested

Other signers (n=1, S01, development data). The other 90 vocabulary signs (only 10 attempted). Lighting other than "daylight, frontal" (the planned dim/backlit and off-axis conditions were never run). Other cameras or devices: one Mac camera only; the Continuity iPhone camera is mentioned as present but unused. Other CPUs and machines; the latency figures are M2-only. Running during a video call (CPU contention, `read_wait` ~0.08 ms of slack). Browser-delivered frames: WebRTC/`getUserMedia`, JPEG/VP8 compression, scaling, variable fps. Mirrored front-camera frames: mirror perturbation costs −17 pts on validation, and the live camera orientation was not varied. Smoothing (`Smoother` window >1). Confidence threshold and cooldown as **live** settings (replay only). The 4 s `max_segment_s` and 0.4 s `end_rest_s` choices. Continuous or sentence signing (isolated words only). Non-baseline models live: E1 and E2 were evaluated only by replay and are not exported to `models/candidates`.

---

## Section 6 — Checkpoint and export problems

Labels: **[V]** verified, **[H]** hypothesis.
### 6A. Why E2 (`hands_pose_w30_bilstm_e100_augtemp_upperpose*`) cannot be exported — Not started (support), refusal Completed

**1. The exact refusal [V].** In `src/asl/models/experiment.py:368-369`:
```python
if meta.get("dropped_feature_columns"):
    raise ValueError("a feature-ablation run cannot be exported: inference does not support the reduced feature set")
```
The `run_experiment` docstring states this intent: "such a run cannot be exported until inference supports the reduced feature set" (`:160-161`). E2's `metadata.json` has 40 `dropped_feature_columns` (197-226, 251-260) and `feature_dim: 221` [V]. `reports/e2/README.md:8-9` records "Not exportable (refused by design)".

**2. A second, independent block in `s4_04` [V].** Even with the guard removed, `scripts/s4_04_export_model.py:83` requires `feature_dim(configs[fc]) == meta["feature_dim"] == 261`. For E2, `feature_dim(['left_hand','right_hand','pose'])` is 261 but `meta["feature_dim"]` is 221, so the pre-check fails. `:109` builds the check `SequenceDataset` without `drop_columns`, so it would feed 261-wide inputs to a 221-input model. `:115` makes random inputs with width `meta["feature_dim"]`.

**3. What the inference contract assumes [V].**
- `preprocessing_spec` derives the width only from groups: `"feature_dim": feature_dim(groups)` and the hash over `feature_names(groups)` (`spec.py:22-28`). There is no field for removed columns.
- `SignRecognizer.load` refuses when `current["feature_dim"] != ck["input_dim"]` (`recognizer.py:84-85`). For E2, current = 261 and input_dim = 221, so it fails.
- `features_from_raw` assembles the full group vector and never deletes columns (`recognizer.py:118-120`), and `predict_features` requires exactly `(window, input_dim)` (`:101-102`).

**4. Why 221 ≠ 261.** The ablation does not use a different *group* set: groups stay `[left_hand, right_hand, pose]`. It deletes 40 columns *after* `assemble_features` (`dataset.py:29-30`). A contract keyed on groups therefore always computes 261.

**5. Classification of the problem.** The architecture is not the problem: the BiLSTM accepts any `input_dim`. The weights are `(512, 221)` and would load into `build_model('bilstm', 221, 100, …)` [V]. The block is a **metadata/contract gap enforced as an intentional safety restriction**. Two pieces are missing:
- the column drop is not represented in the exported spec or in `build_model` inputs;
- the live path does not apply it.

Exporting anyway would either fail at load or, if someone bypassed the dimension check, put wrong columns into the model.

**6. Changes needed for safe support** (description only, not implemented):
1. **Record the drop in the checkpoint and the spec.** Add `dropped_feature_columns` (sorted ints) and `dropped_feature_names` to `model_info` in `export_model` (`experiment.py:377-385`) instead of refusing. Extend `preprocessing_spec` with a `drop_columns` argument. It should store the indices and set `feature_dim = feature_dim(groups) - len(drop)`. `feature_names_sha256` should be computed over the *kept* names, so a different drop (for example 25-32) cannot pass.
2. **Validate at load.** In `SignRecognizer.load` (`recognizer.py:79-85`), pass the recorded drop into `preprocessing_spec`. Check that the indices are in range and that the dropped names equal `feature_names(groups)[i]`. Keep `current.feature_dim == input_dim`.
3. **Apply the drop at inference.** Store `self.drop_columns` in `__init__` (`:47-52`). In `features_from_raw` (`:119`), apply the same `np.delete(seq, drop, axis=1)`. The cleanest route is to reuse a shared helper with `load_sequence` (`dataset.py:29-30`), so training and inference share one code path.
4. **Fix `s4_04`.** Replace the hard-coded `== 261` with `== feature_dim(groups) - len(drop)`. Pass `drop_columns=meta["dropped_feature_columns"]` to the check `SequenceDataset` (`:109`).
5. **Parity tests.** Add a unit test that exported-then-loaded logits equal the `best.pt` logits on real *val* sequences, and a test that `features_from_raw(raw)` equals `load_sequence(..., drop_columns=…)` on stored clips. The second is the same kind of check as the existing "bit-identical features on 20 real clips" (`docs/step6_webcam_evaluation.md:108`).
6. **Protocol issue.** `s4_04:117-125` runs inference on **all 706 test sequences** and compares against `predictions_test.csv`. E2 was trained with `--no-test-eval`, so that file does not exist (directory listing) [V]. Under `evaluation_protocol.md:14-16, 59-60`, test inference is reserved for final candidates. The parity check should therefore use validation, or `predictions_test.csv` should be produced by the sanctioned final-test step.

**7. Can E1 (`…_augtemp`, 261 features) be exported today?**
- `export_model()` itself would accept it: neural, `best.pt`, no dropped columns, same label hash [V].
- `scripts/s4_04_export_model.py` passes all of its *pre*-checks (261, groups, reload reproduced) but would **crash in the post-export phase**: `pd.read_csv(exp / "predictions_test.csv")` (`:119`) is missing because E1 ran with `--no-test-eval` [V]. The `except` deletes the temp dir (`:129-131`), so no candidate would be created [V]. This crash is inferred from the code [H]; the script was not run because it would create outputs and test-split inference.
- It also triggers fresh test inference (`:117-118`), which the E0 protocol forbids before development closes.
- Why E1 was not exported:
  - it is a development run, judged on validation only;
  - export/promotion was explicitly "Not done (by design)" (`reports/e1/README.md:79`);
  - E2 then superseded E1 as the reference representation (`reports/e2/README.md:51-55`).
  
  Test evaluation of E1/E2 was later done separately by `scripts/e3_01_final_test.py` (`reports/paper/final_test/summary.json` lists the baseline/E1 runs) [V], but no export followed.

### 6B. Why `models/best_model.pt` fails, and why it was never promoted — Partial *(Update 2026-11-14: candidate promoted; the legacy LSTM is in `models/backups/20261114T132023393297Z/`.)*

**1. Keys vs `REQUIRED_KEYS` [V].**
- `REQUIRED_KEYS = state_dict, model, input_dim, num_classes, hidden_size, num_layers, dropout, window, feature_config, groups, label_mapping_sha256, preprocessing` (`recognizer.py:31-32`).
- `models/best_model.pt` has: `state_dict, model='lstm', input_dim=261, num_classes=100, hidden_size=128, num_layers=2, dropout=0.3, window=30, feature_config='hands_pose', groups, epoch=49, val_macro_f1=0.5388, label_mapping_sha256, source_experiment='experiments/dev100_hp/hands_pose_w30_lstm', store`.
- **Missing: `preprocessing`**. Also absent but not required: `seed` and `experiment_id`, which today's `export_model` writes (`experiment.py:382-383`). This suggests the file came from an earlier `export_model` version [H].

**2. Loader result (read-only one-liner) [V].**
```
missing ['preprocessing']
FAIL models ModelLoadError models/best_model.pt is not an exported model (missing ['preprocessing']); export it with scripts/s4_04_export_model.py
OK models/candidates/hands_pose_w30_bilstm_e100_s3 30 261 ['left_hand', 'right_hand', 'pose'] hands_pose_f32
```
The refusal happens at `recognizer.py:66-69`, before any architecture or spec check.

**3. Root cause [V].**
- `export_model` has `preprocessing: dict | None = None` and only adds it when provided (`experiment.py:361, 384-385`).
- The `--export-dir` path in `scripts/s4_02_run_experiment.py:94-95` calls `export_model(...)` **without** `preprocessing`.
- The legacy file (dated Oct 3; source = the 50-epoch `hands_pose_w30_lstm` run: test acc 0.537, val F1 0.539) has keys matching that call. It is a "legacy" export, made before the preprocessing contract existed (`docs/step6_inference.md:6-9`).
- That it was produced through `s4_02 --export-dir` is [H] but consistent with every key. The weights themselves are valid: 345,188 params, a shape-consistent LSTM.

**4. Why the candidate works [V].**
- It was produced by `s4_04`, which builds `preprocessing_spec(c2, c3, profile='hands_pose_f32', 'hands_pose', 30)` (`s4_04:73, 99`) and passes it to `export_model` (`:105`).
- At load, `preprocessing_spec` is rebuilt from today's configs. `spec_differences` is empty because no config changed, so the recorded spec (sha `f8421eaf…`) matches.
- `feature_dim` 261 = `input_dim`, groups match, the class-mapping hash `9c2a943b…` matches, and the strict state_dict load succeeds.
- `export_report.json`: every pre- and post-check is true, and logits are bit-identical on 64 real and 8 random inputs.
- The candidate's `class_mapping.json` is identical to `models/class_mapping.json` (JSON diff empty) [V].

**5. Why it was never promoted [V].**
- `docs/step6_inference.md:6-11`: "candidate exported and validated; **not promoted**".
- `docs/step6_webcam_evaluation.md:106-115` (Readiness): the inference *path* is ready, but recognition quality outside the dataset is "Not established". Reasons given: 64% test accuracy on a split that is not signer-independent, a ~32-point train-val gap, over-confident errors, and webcam session S01 scoring 0/20 correct (`:117-119`). The conclusion is that "`models/best_model.pt` is left unchanged".
- Promotion was deliberately withheld pending real-signer webcam evidence. It was not a technical failure.

**6. What `s4_05_promote_model.py` does** (read, not run) [V]:
- `--candidate` requires `export_report.json` `all_checks_pass` (`:77-80`) and a successful `SignRecognizer.load` of the candidate (`:83-87`).
- `--dry-run` prints the plan with current and incoming SHA-256s (`:89-95`).
- Otherwise it copies the current `best_model.pt` + `class_mapping.json` to `models/backups/<UTC stamp>/` with a SHA-256 manifest, verifying each copy (`:35-49`). It then installs each file via tmp copy, checksum and atomic `replace` (`:52-62`), and prints a `--restore` command (`:100-102`).
- `--restore` re-installs a backup. It only warns if the backup does not load (`:85-88`).

**7. Making `configs/inference.yaml` `model_dir: models` work.** The setting is at `configs/inference.yaml:4`. `s6_01_run_inference.py:39-43` uses it when `--model-dir` is not given. Options:
- **(a) Promote** with `s4_05 --candidate models/candidates/hands_pose_w30_bilstm_e100_s3`, dry run first. The backup keeps the legacy LSTM restorable. Only the weights file actually changes, since the class mapping is byte-identical (`step6_inference.md:55-56`).
- **(b) Change config:** `model_dir: models/candidates/hands_pose_w30_bilstm_e100_s3`. No file moves, and it is trivially reversible.
- **(c) Re-export the legacy LSTM** through `s4_04`. This is not recommended because that model is weaker (val F1 0.539 vs 0.673).

**Risks:**
1. Promotion turns a model the project's own readiness assessment calls "experimental" into the default. Any consumer of `model_dir` (for example a Step 7 integration) would silently get it.
2. `/models/*` is git-ignored except `*.json` (`.gitignore:56-58`). The weights and backups are not versioned, so promotion and backups exist only on this machine [V].
3. The spec check ties the model to the *current* `step2`/`step3` configs. Any later edit to MediaPipe, rejection or resampling settings would make even the promoted model refuse to load. That is by design, but it is an operational hazard.
4. If E2 becomes the reference representation, the promoted 261-feature candidate is not the best-validated model, and E2 cannot replace it until §6A is implemented.
5. Option (b) bypasses the promote script's backup and audit trail, and leaves `models/best_model.pt` as a misleading artifact.

---

## Section 7 — Current automated test coverage

Labels: **[E]** evidence, **[H]** hypothesis.
### 7.1 Inventory (collected with `pytest --collect-only`)

| Module | Functions | Cases | What it verifies |
|---|---|---|---|
| test_ablation.py | 4 | 4 | Lower-body pose columns are exactly landmarks 23–32, removed identically per split, ablation preflight, default is the full vector |
| test_augment.py | 7 | 10 | Temporal augmentation keeps order, hold/tempo bounds, repetition only on looping movement, determinism, train-split-only, run without test inference |
| test_cloud.py | 4 | 4 | Extraction list limited to requested splits, deterministic disjoint shards, fingerprinting, HF token only sent to huggingface |
| test_e0.py | 6 | 11 | Macro-F1 equals the project metric, stratified bootstrap, clean perturbation equals loader, perturbations, refuse non-empty output, saved-metric reproduction (skips if runs absent) |
| test_inference.py | 32 | 39 | Load contract and failure modes, spec, predict validation, raw clip uses training preprocessing, rejections, streaming segmentation/forced cut/flush/invalid input, threshold, smoother, **real candidate parity** (local), promotion/backup, attempt scoring, replay source pacing, calibration helpers, grace window, **S01 re-score**, CameraSource RGB/drop count with fake captures, threaded capture, cooldown, first-hand time, strict scoring, framing advice, **session 2/3 replay parity** (local), run_start carry-over, assignment by start of signing, s6_06 crop rule |
| test_landmarks.py | 36 | 36 | Resampling, gap filling, shoulder normalisation, active interval, rejection rules, storage dtypes, benchmark selection, pipeline resume (writes synthetic mp4s and runs **real MediaPipe on blank frames**), metadata consistency |
| test_manifest.py | 4 | 4 | Manifest reconciliation, duplicate groups, source proxy, label audit |
| test_models.py | 27 | 36 | LSTM/BiLSTM shapes, RF stats, trainer (early stop, scheduler, checkpoint), metrics, experiment artifacts/no-overwrite, reproducibility, preflight, **export round-trip** (synthetic), seed/dropout overrides |
| test_paper_eval.py | 7 | 7 | Post-processing grid, first-emission answer and duplicates, coverage/precision, final-test intervals/pairs, final-test inputs equal the training pipeline (synthetic), refusal rules |
| test_paper_prf.py | 4 | 4 | Bootstrap macro-P/R vs sklearn, structure checks, saved PRF outputs reconcile with final-test reports (needs tracked report CSVs) |
| test_probe_validate.py | 3 | 3 | Probe counts decoded frames, corrupt file, exclusion reasons |
| test_sampling.py | 1 | 1 | EDA sample reproducible and balanced |
| test_sequences.py | 21 | 29 | Window resampling, label mapping, dataset/dataloader, leakage checks, mixed precision, regeneration identical |
| test_split.py | 8 | 8 | Deterministic leak-free split, frozen split tamper check, augmentation families grouped |
| test_vocabulary.py | 9 | 9 | Vocabulary rules, ranking, committed vocabularies consistent, subset mapping, storage profiles |
| **Total** | **173** | **205** | |

### 7.2 Results

| Run | Collected | Passed | Skipped | Time |
|---|---|---|---|---|
| Real checkout (`model/`) | 205 | **205** | 0 | 20.7 s |

*Update 2026-11-14: after `tests/test_default_model.py` was added (3 tests), the real checkout gives 208 passed, 0 skipped. In a source-only clone without model artifacts: 203 passed, 5 skipped (the 3 existing artifact skips plus the 2 artifact-dependent default-model tests). With `ASL_REQUIRE_MODEL_ARTIFACTS=1` in that clone, the 2 default-model tests fail. See "Test workflow" in the status update at the top.*
| Fresh-clone simulation (`git archive HEAD` → scratch, repo `.venv`) | 205 | **202** | **3** | 18.6 s |

Fresh-clone skips (verbatim reasons):
1. `tests/test_inference.py:248`: "candidate not exported in this checkout". `test_real_candidate_reproduces_source_checkpoint_on_test_sequences`.
2. `tests/test_inference.py:590`: "session 2 landmarks not present". `test_session2_replay_reproduces_live_events`.
3. `tests/test_inference.py:653`: "session 3 landmarks not present". `test_session3_replay_parity_and_rescoring`.

### 7.3 Tests depending on ignored local artifacts

| Test | Needs (git-ignored) | Guard | Clone behaviour |
|---|---|---|---|
| real candidate parity (`:248`) | `models/candidates/*/best_model.pt`, `experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/best.pt`, `data/landmarks/dev100_hp/arrays/` (4,838 files, 422 MB) | Skip checks **only** the candidate file | Skips. **Would error, not skip,** if the candidate exists but `best.pt` or the arrays do not. Also picks `_CANDS[0]` alphabetically, so a second candidate would change what is tested. |
| session 2 replay (`:590`) | `reports/step6/webcam_eval/20261019T075328Z_camera_S01/landmarks.npz` + candidate checkpoint | Skip checks only `landmarks.npz` | Skips. Would error if landmarks exist but the candidate does not. |
| session 3 replay (`:653`) | `.../20261019T084115Z_camera_S01/landmarks.npz` + candidate | as above | Skips |
| `test_bootstrap_run_reproduces_saved_metrics_if_present` (test_e0) | `experiments/.../predictions_val.csv` | `pytest.skip` | **Runs** (prediction CSVs are tracked) |
| `test_s01_session_rescored...` (`:404`) | S01 `events.jsonl` | skipif | **Runs** (tracked) |
| `test_saved_outputs_reconcile_with_final_test_reports` (test_paper_prf) | `reports/paper/final_test_prf/*.csv` | skipif | **Runs** (tracked) |

### 7.4 What is untested

| Area | Status |
|---|---|
| `scripts/s6_01_run_inference.py` | No test. Its unthreaded, no-size/fps camera path differs from `CameraSource`. **The default `model_dir` fails to load** and nothing detects it. |
| `s6_02_measure_latency.py` | No test |
| `s6_03_webcam_eval.py` main loop (prompts, GO gate, frame logging, summary writing) | Only the helpers in `evaluation.py` are tested |
| `s6_04` | Helpers only |
| `s6_05` | Only via the two local-artifact parity tests (skipped in a clone) |
| `s6_06` | Crop rule and no-overwrite only |
| hold/repetition and repetition-protocol analyses | Scripts are scratch-only and **not in the repo**, so they are untestable and not reproducible |
| Cloud path | Python helpers tested (`test_cloud.py`). `scripts/cloud/{setup,run_shard,make_bundle}.sh` and `s2_08_extract_shard.py` end-to-end are untested. |
| Real MediaPipe on a human | Never. MediaPipe runs only on blank synthetic 64×48 videos (rejected as `no_active_signing_interval`). Landmark parity on real clips exists only as a report (latency JSON), not a test. |
| E1/E2 export | Export is tested generically with synthetic models. No E1/E2 candidate is exported or tested. |
| End-to-end webcam | Not testable in CI. `CameraSource` is tested with fake capture objects only. |
| Default config integration | No test loads `configs/inference.yaml` + `models/` together |
| Holistic instance reuse across segments; `min_hand_run` on raw vs 30 fps frames | No test |

### 7.5 Can a fresh clone reproduce reported results?

**Present in git [E]:** code, configs, frozen split, manifests, sequence `index.parquet` files, label mappings, per-run `metrics_*.json`, `predictions_*.csv`, `per_class_*.csv`, confusion `.npz` (under `experiments/`), all reports, webcam `summary/attempts/events/frames` files, replay-set prediction CSVs.

**Absent (git-ignored) [E]:** landmark arrays `data/landmarks/**/arrays/` (dev100_hp alone: 422 MB); all checkpoints (`experiments/**/best.pt` ×28, `models/best_model.pt`, `models/candidates/*/best_model.pt`); webcam `landmarks.npz` (9 files: 8 camera sessions plus the dataset-clip simulation `20261019T072645Z_video_replay_simcheck`; the camera files are personal data, excluded on purpose); `reports/e0/webcam_replay_set/features.npz`; raw videos.

| Result | Reproducible from a clone? |
|---|---|
| Metrics, bootstrap CIs, PRF from saved predictions | **Yes** (CSV-level; tests cover this) |
| Webcam session tables, replay-set and post-processing tables (as numbers) | **Yes** as stored reports. **No** re-derivation: needs `landmarks.npz`/`features.npz` + checkpoint |
| Offline test accuracy by re-inference | No: needs checkpoint + arrays |
| Retraining | No: needs re-extraction of landmarks from the dataset videos (download + MediaPipe 0.10.21 per `step2_landmarks.yaml:3`; hours on CPU) or a copy of the arrays, then training. Bit-level reproducibility across machines is unverified; `test_experiment_reproducible` is synthetic only. |
| Live webcam evidence | Not reproducible by design: only S01 can produce it, and the landmarks are private |

To reproduce fully you would need an artifact bundle with hashes: dev100_hp arrays (or the extraction run with the pinned MediaPipe version), the 28 `best.pt` files or at least the candidate plus its source, the exported candidate, and, under consent, the S01 landmarks/`features.npz`. The SHA-256 values already recorded in `reports/e0/webcam_replay_set/summary.json` and the E0 README could be used to check such a bundle.

### 7.6 Risks

1. **Default inference config is broken** (`model_dir: models` → non-exported LSTM). Integrators following `configs/inference.yaml` get a load error, and no test catches it.
2. **Green suite overstates coverage in a clone:** 3 live-parity tests silently skip, so live/offline parity on real webcam data is unguarded in CI.
3. **Fragile skip guards:** tests check one artifact but use three, so a partial local setup errors instead of skipping. `_CANDS[0]` selection is order-dependent.
4. **Key analyses are not in the repo** (hold/repetition, repetition protocol, crop analysis scripts are "scratch-only"). Their published numbers cannot be regenerated or tested.
5. **No test runs MediaPipe on a person** or covers a MediaPipe version change, so an upgrade could shift landmarks unnoticed. The pinned 0.10.21 is recorded only in config.
6. **CLI entry points are untested** (`s6_01`, `s6_02`, `s6_03` main). Regressions in prompts, timing or file outputs would surface only in a live session.
7. **Frame-rate sensitivity is not guarded:** the 30-raw-frame rule makes low-fps devices (browsers, loaded CPUs) reject short signs. There is no test of the rule at 15/24 fps through the streaming path, and no config option to express it in seconds.
8. **Evidence base is narrow:** one signer, 10 signs, development data, mixed scoring rules across sessions. Live accuracy claims beyond "S01, these signs, this Mac" are not supported.

---

## Section 8 — Requirements for a reliable deployable model

This section turns the evidence in Sections 1–7 into requirements. Every criterion is tied either to a baseline already measured in this repository or to a target the project has already set itself (for example the 80% precision target in `reports/step6/calibration_hands_pose_w30_bilstm_e100_s3.json`, `target_precision: 0.8`, and the ≥ 5-signer plan in `docs/evaluation_protocol.md` §5). Where the evidence is not yet strong enough to set a number, the criterion is "measure and report", and the reason is given. This section does not set targets that have no stated rationale.

### 8.1 What "deployable" means for this project

| Level | Purpose | What the model must do |
|---|---|---|
| **Academic demonstration** | A viva or demo of a one-to-one call where the signer's isolated words appear as captions for the hearing participant | Load from the default configuration on the demo machine. Recognise a declared demo vocabulary for the demo signer(s) with stated, measured accuracy. Show confidence. Never emit duplicate words. Keep up with the camera in real time while the call runs. Results honestly scoped (signers, signs, conditions). |
| **Production system** | Real users who sign, unknown signers, devices and environments | Everything above, plus measured accuracy on signers not seen in development, calibrated confidence that holds on live data, robustness across cameras, lighting and handedness, reproducible artifacts, and monitoring. This project is far from this level, and the report does not claim otherwise. |

### 8.2 Requirements and acceptance criteria

| # | Requirement | Current state (evidence) | Acceptance criterion: demo | Acceptance criterion: production | Rationale |
|---|---|---|---|---|---|
| R1 | **Default model loads** | Fails: `models/best_model.pt` lacks `preprocessing` (§6B) | `SignRecognizer.load(cfg["model_dir"])` succeeds on the demo machine, and a test asserts this in a full checkout | Same, plus loading from a versioned artifact bundle verified by SHA-256 | A demo or integration cannot work otherwise. This is binary, so no threshold is needed. |
| R2 | **Checkpoint portability and reproducible preprocessing** | Contract checked at load (`spec.py`, `recognizer.py:79-85`). Weights and arrays exist on one disk only (§7.5) | The deployed checkpoint, its source `best.pt`, and the hashes of the data it was trained on are stored outside the laptop | Artifacts versioned (release, LFS or DVC). A fresh clone plus the bundle passes all tests with **0 skips**. MediaPipe version pinned and tested. | The live-parity tests skip silently in a clone (§7.2). Losing one disk would lose every model. |
| R3 | **Offline accuracy does not regress** | Candidate DEV-TEST 64.0%; E2 FINAL-TEST 67.8 ± 1.6% (§4.1) | Any model that replaces the candidate is at least as good on validation macro-F1, by the project's own rules (§3/§3a of `docs/evaluation_protocol.md`) | Same, with per-class reporting | Uses the project's existing predeclared decision rules. No new target is invented. |
| R4 | **Accuracy across signers** | Never measured: one signer, 10 signs (§5.5). The split is not signer-independent (§2.13) | Report per-sign top-1 for every demo sign on **at least one signer not used in development**, and restrict the demo vocabulary to signs with demonstrated live recognition | The protocol's own plan: ≥ 5 new signers, signer-level bootstrap intervals, per-signer results (`docs/evaluation_protocol.md` §5) | The 21–24 point offline-to-webcam drop (§4.8) is the largest measured gap. Its cause cannot be separated from signer identity until other signers are measured. A numeric accuracy target should be set only after this baseline exists. |
| R5 | **Emitted words are trustworthy** | Validation-chosen threshold 0.57 → 77.7% precision on test but **60%** on WEBCAM-DEV (§5.7). ECE test 0.119, overconfident | At the operating threshold, precision of emitted words is measured on live data from the demo signer(s), and the coverage/precision trade-off is reported | Precision ≥ the project's 0.80 target on held-out-signer live data, with ECE reported on that data | 0.80 is the target the project already used to choose the threshold. The webcam shortfall (0.60) shows that thresholds chosen offline do not transfer. |
| R6 | **No duplicate emissions; stable segmentation** | 14 duplicates in 92 core attempts at default settings. Cooldown 0.5 s → 0 duplicates with no loss (§5.7). 39/134 segments were forced 4 s cuts | 0 duplicate emissions on the frozen replay set with the chosen live settings. Settings recorded in `configs/inference.yaml` | Same on held-out-signer sessions, plus a missed-attempt rate reported | The cooldown result is already measured. A 1.0 s cooldown cost answers on session 2, so the value must be chosen on evidence. |
| R7 | **Works at realistic frame rates** | 16% of segments rejected at ~15 fps against 1.4% at ~30 fps (§5.6). The rule counts raw frames | Demo capture sustains ≥ 25 fps during the call (the protocol's core-set criterion), or segment rejection at the actual demo fps is measured and shown comparable to 30 fps | Segment rejection rate independent of fps in the range browsers deliver | The ≥ 25 fps threshold already defines the core replay set (`docs/evaluation_protocol.md` §4). Browser frames and CPU contention can lower the fps (§5.9). |
| R8 | **Real-time latency** | MediaPipe 28.5 ms median per frame (35 fps ceiling); model 1.7 ms; emission ~0.45 s after hands rest (M2, CPU) (§5.3) | On the demo machine **with the video call running**: per-frame processing within the 33.3 ms budget of 30 fps (or ≥ 25 fps per R7), and emission delay ≤ ~0.5 s | Same on the minimum supported device | 33.3 ms is the frame period at 30 fps. 0.45 s is what the system achieves today, so it is a no-regression bound, not an aspiration. MediaPipe already uses ~85% of the budget without a call running. |
| R9 | **Robust to missing landmarks and handedness** | drop_minor_hand −29 to −31 points; mirror −17 points on validation (§4.7) | Report these two perturbations for the deployed model, and state handedness limits in the demo | Measured on real left-handed signers and partial-occlusion recordings; degradation reported per condition | These are the largest measured sensitivities. Their real-world relevance is unmeasured (one right-handed signer). |
| R10 | **Devices and lighting** | One Mac camera, "daylight, frontal" only. The planned dim/backlit/off-axis conditions were never run (§5.9) | Demo conditions documented (camera, resolution, lighting, framing check) and matched to the evaluation | Test matrix of ≥ 2 cameras × ≥ 2 lighting conditions × framing, with per-condition results | The framing measurements (shoulder/frame width 0.18–0.28 vs training median 0.371) show that conditions differ from the training data. |

### 8.3 What is necessary vs desirable for the academic demonstration

- **Necessary:** R1, R2 (at least the external backup and hashes), R6, R7, R8, R5 (measured and reported), R4 (at least one new signer, demo vocabulary restricted to evidence).
- **Desirable:** a full R4 per the protocol (≥ 5 signers), R9 and R10 reporting.
- **Production only:** R5 at 0.80 on held-out signers, a full R9/R10 matrix, monitoring.

---

## Section 9 — Prioritised improvement roadmap

Priority classes: **P0** restores existing functionality. **P1** is a high-impact reliability improvement. **P2** improves accuracy or robustness further. **P3** is optional research. Investigation of the existing evidence comes before new architectures. **No recommendation here changes the architecture.**

### P0 — Restore existing functionality

| ID | Problem | Evidence | Proposed investigation / change | Expected outcome | Success measure | Dependencies | Risks |
|---|---|---|---|---|---|---|---|
| P0-1 | Default inference config cannot load a model | §6B: `best_model.pt` missing `preprocessing`; `configs/inference.yaml:4` | After P0-2's verified backup, promote the export-validated candidate (a working inference baseline, not a validated production model) with `scripts/s4_05_promote_model.py`. Run `--dry-run` first; the script backs up the legacy LSTM and prints a restore command. **Or** point `model_dir` at the candidate. This is a decision for you (Section 10, Q1). | `s6_01`/`s6_03` work without `--model-dir`. The weakest model stops being the default. | `SignRecognizer.load("models")` succeeds; R1 test passes | **P0-2 completed and checksums verified**; your approval | Turns a model the project calls "experimental" into the default. Weights in `models/` are git-ignored, so promotion and backups exist on one machine only. <br>**Status 2026-11-14: done** (promoted via `s4_05`; see top). |
| P0-2 | Models and landmark data exist on a single disk | §7.5: 28 `best.pt`, candidate, 422 MB of dev100 arrays all git-ignored | Create an artifact bundle with a SHA-256 manifest (candidate + source `best.pt` of the reference arms + dev100 arrays), stored outside git (GitHub Release asset, Git LFS, DVC or cloud drive; your choice, Q5). Keep real-signer landmarks private. | Every reported result can be re-derived after a disk loss | Bundle hashes match; a clone plus the bundle runs the 3 currently skipped tests | Storage decision | Accidentally publishing personal webcam data (`landmarks.npz`, `features.npz` must stay private) <br>**Status 2026-11-14: partly done** (verified external backup, 5,866/5,866; versioned storage still open). |
| P0-3 | Tests miss the broken default and have fragile skip guards | §7.4, §7.6: no test of `inference.yaml` + `models/`; guards check one of three required artifacts; `_CANDS[0]` is order-dependent | Add a test that the default config loads (skipped only when weights are absent, with an explicit reason). Make the skip guards check every artifact they use. | CI would have caught the broken default | New test fails on today's tree and passes after P0-1 | P0-1 | None significant <br>**Status 2026-11-14: partly done** (`tests/test_default_model.py` added; skip guards in `test_inference.py` unchanged). |
| P0-4 | Some published analyses cannot be regenerated | §7.4: hold/repetition and repetition-protocol analysis scripts were scratch-only and are not in the repo | Locate the scripts (Q6). If found, add them under `scripts/`. If not, mark those reports as "not reproducible" in their READMEs. | Paper and report numbers are traceable | Each report under `reports/step6/experiments/` names a script that exists | You know where the scratch scripts are | Scripts may be lost; numbers then stand without code |

### P1 — High-impact reliability improvements

| ID | Problem | Evidence | Proposed investigation / change | Expected outcome | Success measure | Dependencies | Risks |
|---|---|---|---|---|---|---|---|
| P1-1 | Accuracy for anyone other than S01 is unknown | §2.13, §4.8, §5.5: one signer, 10 signs; split not signer-independent | Run the protocol's planned held-out evaluation: ≥ 5 consenting signers not involved in development, fixed setup (≥ 25 fps, framing "OK"), protocol fixed before recording, signer-level bootstrap (`docs/evaluation_protocol.md` §5). Cover the demo vocabulary, not only the 10 signs. Use the current candidate; no model change. | The first real measure of generalisation. It decides whether data, model or protocol work matters most. | Per-signer, per-sign top-1/top-5 with CIs; precision at threshold; ECE | P0-1; consent and data-handling plan (Q3) | Recruiting effort; personal data; results may be sobering, which is still the correct baseline |
| P1-2 | Frame-rate-dependent rejection | §5.6: `min_decoded_frames: 30` counts raw frames; 16% vs 1.4% rejection | **Investigate first:** quantify the rule's effect at 15/24/30 fps by replaying saved sessions; review whether the training-time rule should be expressed in seconds for live use. Any change must keep training/inference parity and go through the preprocessing contract. | Browser- or CPU-limited frame rates no longer reject short signs | Rejection rate at 15 fps ≈ at 30 fps on replay; parity tests still pass | P0-3 | Changing a preprocessing rule changes the contract: it needs re-export and must not alter training features silently |
| P1-3 | Duplicate emissions at default settings *(Update 2026-11-15: cooldown 0.5 s adopted as the live default; replay-confirmed on the core set; new-signer confirmation still open)* | §5.7: 14 duplicates in 92; cooldown 0.5 s → 0 at no cost; 1.0 s hurt session 2 | Adopt a cooldown chosen on the replay evidence (0.5 s satisfies R6 on the core set), and confirm on the P1-1 data | R6 met | 0 duplicates on replay and on new-signer sessions; missed rate not increased | P1-1 for confirmation | Can suppress a genuinely repeated word (e.g. "more more") |
| P1-4 | Confidence does not transfer offline → live | §5.7: threshold 0.57 gives 77.7% test vs 60% webcam precision; ECE 0.093/0.119 | Re-estimate the threshold and calibration on held-out-signer data from P1-1 (not on S01 development data). Report the coverage/precision curve. Decide whether temperature scaling on validation is worth testing; measure before adopting. | Displayed confidence means something to the hearing user | Precision at the operating threshold measured live (R5) | P1-1 | Overfitting the threshold to a small live sample |
| P1-5 | The best-validated representation cannot be deployed | §6A: E2 refused by `experiment.py:368-369`, `s4_04:83` hard-codes 261; E1 export would require test inference forbidden by protocol | Design (then implement, after approval) contract support for dropped columns and a validation-based export parity check, exactly as listed in §6A.6. **Weigh against evidence first:** E1/E2 improved offline test (+2.3/+3.9 points) but neither improved WEBCAM-DEV significantly (§3.9–3.10). Decide after P1-1 whether the gain is worth the work. | Option to deploy E2 if P1-1 shows the offline gain carries over | E2 exported and loads; bit-identical parity on validation sequences | P1-1 result; your decision (Q2) | Contract change touches loading safety; it needs its own parity tests |

### P2 — Further accuracy and robustness work (investigation before change)

| ID | Problem | Evidence | Proposed investigation | Expected outcome | Success measure | Dependencies | Risks |
|---|---|---|---|---|---|---|---|
| P2-1 | Signs that almost always fail for S01. LIVE-CAMERA: AFRICA 2/20, COMPUTER 0/20, FORBID 0/20. OFFLINE REPLAY, core-valid, 20 models: AFRICA 0/180, COMPUTER 0/180, FORBID 1/240 model-attempts | §4.8, §5.5, §10.3 | Compare the signer's production with the training clips' sign variant for these signs (watch the dataset clips; consented recordings). Determine if it is a variant mismatch. | Either evidence of variant mismatch (data/vocabulary problem) or of a model failure | Documented per-sign finding | Access to training videos; P1-1 signers | Subjective judgement; needs an ASL-knowledgeable reviewer |
| P2-2 | Stable confusable pairs (HOUR/MINUTE, DIRECTOR/STRONG, NO/YES, CHURCH/CHOCOLATE) | §4.6 | Inspect what separates each pair (hand shape vs movement) using the saved predictions and the clips; optionally per-landmark attribution on validation. Only if hand shape is shown to be the separator, evaluate hand-centred features as a controlled experiment. | Know whether the representation or the data limits these pairs | Pair-level confusion counts on validation | — | Expensive; small per-class support (~7) makes pair-level conclusions noisy |
| P2-3 | Hands-only + augmentation never tested | §3.11: hands-only +0.023 val F1 vs hands+pose (5/5 seeds) but compared only with the un-augmented reference | One controlled 5-seed arm, hands-only + E1 augmentation, judged on validation by the predeclared rule | Simpler 128-feature model if non-inferior, and exportable without contract changes | Protocol §3/§3a rule on validation; WEBCAM-DEV secondary | Protocol re-opening for development (Q7) | Further use of the validation split; multiple-comparison risk |
| P2-4 | Sensitivity to losing the minor hand (−29 points) and mirroring (−17) | §4.7 | First measure how often the minor hand is missing live (from saved session landmarks) and whether target users include left-handed signers. Only then consider hand-dropout or mirror augmentation as a controlled arm. | A decision based on live frequency, not on the perturbation alone | Live missing-hand frequency; perturbation drop on validation | P1-1 data | Mirror augmentation can harm signs where hand identity matters |
| P2-5 | "Too few clips per class" is a hypothesis, not a finding | §4.4: ~34 train clips per class; no learning-curve evidence; ρ = −0.045 within 26–45 | Learning-curve study: train the reference arm on 25/50/75/100% of training clips (validation only) to see whether more data per class would help before collecting any | Evidence for or against investing in more data | Val macro-F1 vs training-set fraction | — | Compute time; still within-distribution |
| P2-6 | Near-duplicate and same-session leakage cannot be ruled out | §2.12: SHA-256 catches only byte-identical files; 332/335 timestamp batches span splits | Perceptual or landmark-trajectory similarity audit across splits on dev100 | Confidence that test numbers are not inflated | Count of cross-split near-duplicates | — | May reveal that published numbers need a caveat |

### P3 — Optional research

| ID | Idea | Evidence / reason | Condition before starting |
|---|---|---|---|
| P3-1 | Recover signer IDs from dataset provenance | `docs/step5_vocabulary.md` notes the sources may be ASL Citizen, which has signer IDs; this is a hypothesis | Would enable a signer-independent offline split. Only if provenance is confirmed and licences allow it. |
| P3-2 | Expanded 300-word vocabulary | Exists as a proposal (`configs/vocabulary_expanded.json`), never extracted | Only after the 100-word model is reliable (P1-1) |
| P3-3 | Face / non-manual features | Not extracted for dev100; impact unknown (§4.10) | Only if P2-2 shows non-manual cues separate confusable pairs |
| P3-4 | Alternative sequence architectures | **No evidence** in this repository that capacity is the bottleneck: the BiLSTM already memorises the training set, and the gap is generalisation (§4.2) | Not recommended until P1-1/P2-5 identify the bottleneck |
| P3-5 | Continuous signing / sentences | Out of scope of the current isolated-word design | Research extension only |

---

## Section 10 — Final report and next steps

### 10.1 Current ML implementation status

| Area | Status |
|---|---|
| Dataset indexing, cleaning, duplicate grouping, label audit, frozen split | **Implemented and tested** (§2.1–2.5) |
| dev_100 vocabulary selection, extraction, preprocessing, sequence generation | **Implemented and tested.** 4,838 of 5,131 clips accepted (§2.6–2.10). |
| LSTM / BiLSTM training, early stopping, checkpoint reload check | **Implemented and tested** (§1.4–1.7) |
| Random Forest baseline | **Implemented and tested; never run on dev100** (§1.5) |
| Temporal augmentation (E1), feature ablation (E2) | **Implemented and tested** (§2.11, §1.2) |
| Export with preprocessing contract; contract-checked loading | **Implemented and tested.** Ablation export **not supported** (§6A). |
| Promotion | **Implemented; never used** (§6B) |
| Streaming recogniser, segmentation, post-processing | **Implemented and unit-tested.** Smoothing never evaluated. Live defaults are pass-through (§5.1–5.2). *(Update 2026-11-15: this describes the historical configuration at the time of the original audit. Following the Phase A implementation on 2026-11-15, the current live cooldown default is 0.5 s; threshold and smoothing remain off. Historical experiment results and recorded session settings are unchanged. See the Phase A status update at the top.)* |
| Webcam evaluation tooling | **Implemented.** Helpers tested; main loops untested (§7.4). |
| Signer-independent evaluation | **Not started.** Planned in protocol §5. |
| Full-vocabulary (2,207) val/test extraction | **Prepared, not run** |
| Inference service / integration with the call app | **Not implemented** |

### 10.2 Current deployable model status

| Model | Offline result | Live result | Loads in inference? | Status |
|---|---|---|---|---|
| `models/best_model.pt` (LSTM, 50 epochs) | DEV-TEST 53.7% | — | **No** (missing `preprocessing`) | Current default, unusable |

*Update 2026-11-14: the table above shows the state at `775309f`. `models/best_model.pt` now holds the BiLSTM candidate (SHA-256 `49a50ac9…`) and loads from the default configuration. The legacy LSTM row now applies to `models/backups/20261114T132023393297Z/best_model.pt`. The candidate's status is unchanged: a working development inference baseline, not a production-validated model.*
| `models/candidates/hands_pose_w30_bilstm_e100_s3` (BiLSTM, seed 3) | DEV-TEST 64.0% / 0.634 | WEBCAM-DEV 40.2% (37/92) | **Yes** | Export-validated **working inference baseline**, **not promoted**, the only usable model. **Not a validated production model** (one signer, signer-independent accuracy unmeasured). |
| E1 `…_augtemp*` (5 seeds) | FINAL-TEST 66.1 ± 1.8% / 0.658 | WEBCAM-DEV 43.9% | Not exported (export would need forbidden test inference) | Not deployable today |
| E2 `…_augtemp_upperpose*` (5 seeds) | **FINAL-TEST 67.8 ± 1.6% / 0.675** | WEBCAM-DEV 43.7% | **No** (ablation export refused) | Best validated, not deployable |

### 10.3 Main accuracy bottlenecks (evidence level stated)

1. **Generalisation gap:** about 99% training vs 67–70% validation in every arm. SUPPORTED.
2. **Offline → live drop of 21–24 points** on one signer. The number is SUPPORTED. Its cause is not separated: signer, sign variant, tempo, framing and frame rate are confounded (HYPOTHESIS).
3. **Stable confusable sign pairs** (HOUR/MINUTE, DIRECTOR/STRONG, NO/YES, CHURCH/CHOCOLATE). The pattern is SUPPORTED; the cause is a HYPOTHESIS.
4. **Signs that almost always fail for signer S01** (AFRICA, COMPUTER, FORBID). SUPPORTED. Live-camera and replay results are kept separate below:
   - **LIVE-CAMERA**, candidate, outcomes as recorded in the 10 sessions (`*_camera_S01/attempts.csv`; scoring rules differ between sessions):
     - AFRICA 2/20 correct. Both correct answers were in session 3 (`20261019T084115Z`, attempts 0 and 1).
     - COMPUTER 0/20.
     - FORBID 0/20.
   - **OFFLINE REPLAY**, frozen replay set (`reports/e0/webcam_replay_set/`):
     - Candidate on all 140 attempts: AFRICA 3/16 (S2 attempt 0, which was "missed" live, and S3 attempts 0–1), COMPUTER 0/16, FORBID 0/16.
     - Candidate on the core-valid subset: AFRICA 0/9, COMPUTER 0/9, FORBID 0/12. The two correct S3 AFRICA attempts are excluded from the core-valid subset as `signed_during_wait`.
     - The 20 replay models (LSTM, BiLSTM, E1, E2 × 5 seeds) on the core-valid subset: AFRICA 0/180 and COMPUTER 0/180 model-attempts, FORBID 1/240, the 1 being a single E2 seed (`reports/paper/draft/webcam_details/per_sign_correct_20_models.csv`).

   Variant mismatch is a HYPOTHESIS.
5. **Small data per class** (~34 train clips) and a split that is not signer-independent. SUPPORTED as facts. That the data size limits accuracy is a HYPOTHESIS (no learning curve exists).

Ruled out or not supported by the evidence:
- class imbalance;
- the choice of the 10 webcam signs;
- a training/inference code-path mismatch (bit-identical parity);
- holds as a cause of webcam errors.

### 10.4 Main engineering bottlenecks

1. The default inference config points to a non-exported model (P0-1). *(Update 2026-11-14: resolved.)*
2. Artifacts exist only on one disk, and a fresh clone cannot re-run inference or training (P0-2).
3. The export contract cannot express feature ablations, and `s4_04` hard-codes 261 features and test-based parity (P1-5).
4. The segment rule counts raw frames, so rejection depends on the frame rate (P1-2).
5. CLI entry points and the default configuration are untested. Three parity tests skip in a clone (P0-3).
6. No inference service or integration path exists yet. That is the next phase, outside this audit.

### 10.5 Top five recommended actions

*Update 2026-11-14: actions 1 (P0-2) and 2 (P0-1) are done, except versioned storage. The test half of action 3 (P0-3) is done. Actions 4 and 5 are not started.*

1. **P0-2:** back up and version the model and landmark artifacts outside the laptop, and verify the copies against a SHA-256 manifest. This comes **before** any change to `models/` or the default configuration.
2. **P0-1:** after the verified backup, make the default inference configuration load the BiLSTM candidate (promotion with `s4_05`, or a config change). The candidate is a **working inference baseline**: export-validated, loads, and is bit-identical to its source run. It is **not a validated production model**: its live accuracy is 40.2% on one signer, and signer-independent accuracy is unmeasured (R4, P1-1).
3. **P0-3:** add a test for the default model path and fix the fragile skip guards.
4. **P1-1:** run the planned held-out-signer evaluation with the current candidate before changing any model.
5. **P1-2 + P1-3:** make live segmentation reliable: investigate the frame-rate-dependent rejection rule, and adopt an evidence-based cooldown.

### 10.6 Recommended order of implementation

1. P0-2 (back up artifacts and verify checksums), then P0-1 (default model, only after the backup is verified), then P0-3 (tests), then P0-4 (analysis scripts). These are small, low-risk and restore what already exists. This is the same order as the top actions in §10.5.
2. P1-3 (cooldown, already evidenced) and the investigation half of P1-2 (replay at different fps). Both use existing data only.
3. Integration work (next phase) can start in parallel against the candidate, because its inference contract is stable.
4. P1-1 (held-out signers). This needs recruitment and consent, so start planning early. It is the most important evidence gap.
5. P1-4 (threshold/calibration on P1-1 data), then decide P1-5 (E2 export) based on whether P1-1 shows offline gains carrying over.
6. P2 items in the order P2-1, then P2-5, then P2-2/P2-3/P2-4/P2-6, each only if earlier evidence motivates it.

### 10.7 Questions that require your decision

1. **Default model (P0-1):** promote the BiLSTM candidate into `models/` with `s4_05` (backup kept), or change `configs/inference.yaml` to point at the candidate directory? The project previously withheld promotion until real-signer evidence existed.
2. **Deployment target (P1-5):** keep the exportable baseline candidate for integration and the demo, or invest now in contract support to deploy E2 (better offline, no significant webcam gain so far)?
3. **Held-out signers (P1-1):** can you recruit ≥ 5 people who sign (or at least one for the demo) who were not involved in development? How will consent and storage of their landmark data be handled?
4. **Demo vocabulary:** demonstrate all 100 signs, or a subset restricted to signs with demonstrated live recognition? For S01, MORE and PLEASE were each correct in 15/20 live attempts. AFRICA was correct in 2/20, and COMPUTER and FORBID in 0/20.
5. **Artifact storage (P0-2):** GitHub Release assets, Git LFS, DVC, or a private cloud drive for checkpoints and landmark arrays (about 0.5 GB)? Personal webcam data must stay private in every option.
6. **Missing analysis scripts (P0-4):** do you still have the scratch scripts behind `reports/step6/experiments/hold_repetition_20261020` and `repetition_protocol_v1_20261020`?
7. **Re-opening development:** the evaluation protocol closed development after E3. Any new training arm (P2-3, P2-4, P2-5) re-opens it. Do you want to re-open, and should the paper's reported numbers stay frozen as they are?
8. **Target capture environment:** which device, browser and camera will the demo use? This decides whether the frame-rate issue (P1-2) and the latency budget (R8) are critical.

*End of report. This report is an audit of the existing system. No implementation has started.*
