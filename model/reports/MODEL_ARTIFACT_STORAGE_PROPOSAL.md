# Model artifact storage proposal

| | |
|---|---|
| Date | 2026-11-15 |
| Code | branch `chore/recover-october-work`, base commit `775309f`, plus the uncommitted baseline-restoration work described in `reports/ML_MODEL_RECOVERY_REPORT.md` ("Status update — 2026-11-14") |
| Status | **Proposal only.** Nothing has been uploaded. No repository, tag or release has been created, no weights have been published, and no dependency or download script has been added. |

All paths are relative to `model/`. SHA-256 values below were computed from the working tree on 2026-11-15.

*Update 2026-11-15 (Phase A, live-inference cooldown fix; see `reports/LIVE_INFERENCE_RELIABILITY_AUDIT.md`, "Implementation update"): only the `configs/inference.yaml` hash in §3 changed. Every other hash in this document was re-computed and still matches. No checkpoint, dataset, split, vocabulary or preprocessing configuration was changed. The inference configuration is not part of the checkpoint contract, so the change needs no re-export.*

## 1. Problem

The working inference baseline and everything needed to re-check it are git-ignored (`.gitignore`: `*.pt`, `/models/*` except `*.json`, `data/landmarks/**/arrays/`, webcam `landmarks.npz`, `reports/**/*.npz`). They exist on one laptop and in one external backup folder. As a result:

- A source-only clone has no model. In the default source-only test mode, the 2 artifact-dependent tests in `tests/test_default_model.py` skip. With `ASL_REQUIRE_MODEL_ARTIFACTS=1` they fail. The test workflow is documented in `reports/ML_MODEL_RECOVERY_REPORT.md`, status update.
- Three older parity tests in `tests/test_inference.py` skip without local artifacts.
- Losing the laptop and the backup disk would lose every trained model.

## 2. Two artifact sets: inference vs experiment reproduction

The artifacts serve two different purposes and should be published as two separate sets.

### 2.1 Inference-only set (needed to run the configured default model)

`configs/inference.yaml` sets `model_dir: models`. `SignRecognizer.load` reads `best_model.pt` and `class_mapping.json` from that folder, and refuses the checkpoint unless its recorded preprocessing equals what the current `configs/step2_landmarks.yaml` and `configs/step3_sequences.yaml` produce.

| File | Size | SHA-256 | In git? | Needed for |
|---|---|---|---|---|
| `models/best_model.pt` (promoted BiLSTM candidate `hands_pose_w30_bilstm_e100_s3`) | 3,293,301 B | `49a50ac9a40e15fcecbfb9d6a91974e33619de6880988f289f4a9ae2e67713dd` | **no** (ignored) | inference, `tests/test_default_model.py` |
| `models/class_mapping.json` | 3,452 B | `5d8b200a2c81ef76424834bc64c677048fcd49ff3668ce3500eafd17ea7abed4` | yes | inference |

**Only `models/best_model.pt` has to be distributed for inference.** Everything else it depends on (code, configs, class mapping) is already in git at the paired commit.

### 2.2 Experiment-reproduction set (additional; needed to re-check or reproduce training)

| Files | Size | Purpose |
|---|---|---|
| `models/candidates/hands_pose_w30_bilstm_e100_s3/{best_model.pt, class_mapping.json, export_report.json}` (export report SHA-256 `4e7b74a07088569cae163c161990683b694e89b979524394527b86246ab93a45`) | ~3.3 MB | Re-promotion through `s4_05`, which requires `export_report.json`; source of the default model |
| `experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/best.pt` (SHA-256 `0307648b7688a1877b4cba8d7808e3109902f1b78dd6efda1b1f19392c28982f`) | 3,290,597 B | Training checkpoint the candidate was exported from; used by the candidate-parity test |
| All 28 `experiments/**/best.pt` | ~70 MB | Re-check every reported experiment without retraining |
| `data/landmarks/dev100_hp/arrays/` (4,838 `.npz`) | ~422 MB | Model inputs for training, evaluation and parity tests, without re-running MediaPipe on the videos |

Reproducing training **from scratch** also needs the raw dataset videos. These are not redistributed by this project: they are downloaded from Hugging Face at the pinned revision (§3). The pipeline steps that produce the arrays are documented in `README.md` (Steps 1–3, Step 5).

### 2.3 Never public

| Files | Reason |
|---|---|
| 8 real-signer `reports/step6/webcam_eval/*_camera_S01/landmarks.npz`; `reports/e0/webcam_replay_set/features.npz` | Personal, biometric-like data of signer S01. They need private, access-controlled storage with recorded consent and a retention decision. Without them, the two session-replay tests in `tests/test_inference.py` keep skipping. This is expected. |

## 3. What every release must pin

A checkpoint is only valid together with the exact code and configuration it was exported with. Each release therefore records, in a committed metadata file, the following values (current values shown):

| Pin | Current value | Where it comes from |
|---|---|---|
| Dataset | `akasheroor/American-Sign-Language-Dataset`, revision `e7979505c0dff7072ef36d45b3cddfffb50ba871` | `configs/step1_data.yaml:3-5` |
| Frozen split | `split_v1`, SHA-256 `fd3b88f73496659a6d51b9f967edbdc3d1e37cfd85c14aae72b7e8494fba3d9d` | `data/splits/split_v1.lock.json` |
| Vocabulary | dev_100, `vocabulary_sha256` `9c2a943b28dc4c969665505b0fa4d372d3bbf981fbd0c6189551a48e1da5f743` | `data/sequences/label_mapping_dev_100.json` (file SHA-256 `9db232a7…`); recorded in the checkpoint as `label_mapping_sha256` |
| Code commit | the commit the release tag points to (not yet created) | git |
| Preprocessing configuration | `configs/step2_landmarks.yaml` SHA-256 `a8bcc94d8afd5b052db83fdf8a58db5c3cbefb80e0627c7d06c7fae9c6d157fb`; `configs/step3_sequences.yaml` SHA-256 `a15764687ffe4bc496eae1f091a20f6ed61a4f38cca3c543f72d52e99b3a89a4`; checkpoint `preprocessing.feature_names_sha256` `dedbfb8aed75ab0b163a463d1c2082e0bb9556cfb45c68b636bf04a4a2cd7c9e` | configs; checkpoint |
| Inference configuration | `configs/inference.yaml` SHA-256 `d8005ad0a983cd1feee5082b9305b138a24df18f324c4857013b464b86466f15` (refreshed 2026-11-15 after Phase A set `postprocess.cooldown_s: 0.5`; the earlier value `ee57646f558069de7ab5f4f87f30d6fa366417a40c136e18bedd59078cfc8f56` was the `cooldown_s: 0.0` file at commit `67e6841`) | config |
| Environment | Python 3.12.6; torch 2.14.1; mediapipe 0.10.21; numpy 1.26.4; av 18.1.0; opencv-contrib-python 4.11.0.86; scikit-learn 1.9.1; pandas 3.0.6; pyarrow 25.0.1; PyYAML 6.0.3 (macOS arm64, CPU) | `pip freeze` of `model/.venv` |
| Checkpoint hashes | SHA-256 of every file in the release (§2) | manifest (§5) |

MediaPipe is pinned at 0.10.21 on purpose (`configs/step2_landmarks.yaml:3`). The loader's spec check catches config drift, but not a MediaPipe version change, so the environment pin matters for live inference.

## 4. Options compared

Sources: GitHub Docs "About releases" and "Git LFS billing"; Hugging Face Hub "Storage limits"; Zenodo support and developer pages (read 2026-11-15). Limits change, so re-check them at implementation time.

| Criterion | GitHub Releases (this repo) | Hugging Face model repo | Zenodo (DOI archive) | Git LFS on GitHub (for contrast) |
|---|---|---|---|---|
| Storage / file-size limits | Each asset < 2 GiB; up to 1,000 assets per release; no stated limit on total size or bandwidth | Free public storage is "best-effort"; 100 GB private for free accounts; hard limit 500 GB per file | 50 GB per record, max 100 files | Free personal plan: 10 GiB storage + 10 GiB bandwidth per month |
| Fit (inference 3.3 MB; reproduction ~0.5 GB) | Comfortable | Comfortable | Comfortable (immutable snapshot) | Every clone spends the monthly bandwidth quota |
| Versioning | Tied to a git tag, so code and weights pair naturally. Assets can be replaced later, so checksums must be committed in git. | Git-versioned; a download can pin a model-repo commit, which is separate from the code repo | Immutable version per DOI | In code history |
| Fresh-clone download | `https://github.com/<owner>/<repo>/releases/download/<tag>/<asset>`; no token for a public repo | `…/resolve/<revision>/<file>`; no token for a public repo | HTTPS per file | Automatic with git-lfs installed; falls back to pointer files when over quota |
| Checksum verification | Committed SHA-256 manifest, verified locally | Files carry a SHA-256 ID; committed manifest still recommended | MD5 per file | SHA-256 in pointers |
| Python integration | Python stdlib (`urllib`, `hashlib`, `tarfile`); no new dependency | stdlib URL works; `huggingface_hub` would be a new dependency | stdlib | git-lfs binary |
| Credentials | None to download; the owner uploads manually (web UI or `gh`); no secret in the repo | None to download public files; an upload token kept outside the repo | None to download | Git credentials only to push |

## 5. Recommendation: GitHub Releases plus a committed SHA-256 manifest

**Use GitHub Releases on the existing public repository** (public: HTTP 200 without authentication, checked 2026-11-15).

1. Releases are tagged on the code commit, which gives exactly the code-checkpoint pairing the preprocessing contract requires.
2. Downloads need no new account, token or dependency, and the size limits are far above our needs.
3. Git LFS is rejected because of its bandwidth quota and permanent history growth.
4. Hugging Face remains a good alternative if a model card or discoverability becomes important.
5. Zenodo is worth adding later as an immutable, citable snapshot for the paper.

### 5.1 Release naming and versioning

| Item | Proposed scheme | Example |
|---|---|---|
| Tag (one per release) | `ml-<set>-v<MAJOR>.<MINOR>.<PATCH>`, on the code commit that contains the matching manifest | `ml-inference-v1.0.0`, `ml-repro-v1.0.0` |
| Sets | `inference` (§2.1) and `repro` (§2.2), released separately so the small inference download stays small | — |
| MAJOR | Incompatible input contract: preprocessing configs, feature layout, window or vocabulary changed. Old code cannot load the new checkpoint, and vice versa. | new vocabulary, different MediaPipe settings |
| MINOR | New checkpoint with the same input contract | another seed or a newly promoted candidate |
| PATCH | Same weights; metadata or packaging fixes only | corrected release notes |
| Assets | `inference-<version>.tar.gz`; `repro-checkpoints-<version>.tar.gz`; `repro-dev100-arrays-<version>.tar.gz` | `inference-1.0.0.tar.gz` |
| Rule | Never replace an asset under an existing tag; publish a new version instead | — |

### 5.2 SHA-256 manifest and download verification (requirement)

- Commit, before creating the tag, `model/artifacts/<tag>.sha256` (one `<sha256>  <relative path>` line per file, inside and outside each archive). Also commit `model/artifacts/<tag>.json` with the §3 pins.
- A future download step **must**:
  1. download the archive to a temporary location;
  2. verify the archive's SHA-256 against the committed manifest and **refuse on mismatch**;
  3. extract and verify every extracted file;
  4. never overwrite an existing file in `models/` without the same backup that `s4_05` makes;
  5. finally run `ASL_REQUIRE_MODEL_ARTIFACTS=1 .venv/bin/python -m pytest tests/test_default_model.py`.
- The manifest lives in git, so a replaced or corrupted release asset is detected even though release assets are mutable.

## 6. Licensing and attribution: needs confirmation before any public weight release

- The Hugging Face dataset card for `akasheroor/American-Sign-Language-Dataset` **declares the MIT licence** (`cardData.license: mit`, read through the public HF API on 2026-11-15).
- The dataset description also says the videos were **collected from multiple sources**. The MIT label on the dataset card does not by itself establish the rights of every underlying video. It also does not settle whether derived landmark arrays or trained model weights may be redistributed.
- **Attribution to the dataset is required** in any release, in the README and in the paper.
- **Supervisor confirmation is needed before any public distribution** of model weights or derived landmark arrays. Until then, a release could be kept as a draft, or the reproduction set could be stored privately.
- This document is not a legal opinion.

## 7. Other risks

- **Model maturity.** Any release must describe the model as a development inference baseline (one signer and 10 signs evaluated live; signer-independent accuracy unmeasured), not as a production model.
- **Config drift.** A change to the preprocessing configs invalidates the checkpoint by design and requires a new MAJOR release.
- **Private data.** It must never appear in a public tag, release, issue or log.

## 8. Proposed next steps (not started)

1. The owners decide on the storage location (this proposal: GitHub Releases) and on the private location for the §2.3 data, and obtain supervisor confirmation on licensing (§6).
2. Commit the manifest and pin file for `ml-inference-v1.0.0`.
3. Add a stdlib-only fetch-and-verify script, with tests that use a local file instead of the network.
4. Create the tag and release, upload the archive (owner credentials, never in the repo), and verify from a fresh clone with strict mode.
