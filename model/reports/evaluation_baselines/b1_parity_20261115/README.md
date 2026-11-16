# B1 behaviour-parity baseline (2026-11-15)

**What this is:** a regression baseline of the **current** streaming-recognizer behaviour. Future evaluation-system changes (Phase B2–B8) must reproduce it, unless they declare an intended behaviour change and regenerate it. It records **no new experimental result** and does **not** replace any historical evaluation in `reports/step6/`, `reports/e0/` or `reports/paper/`. Those folders were only read.

| | |
|---|---|
| Generated | 2026-11-15 by `scripts/ev_00_parity_baseline.py generate` (see `provenance.json: created_utc`) |
| Code | `be385dd`. `src/` and `configs/` were unmodified at generation (`inference_code_and_configs_clean: true`); the generator script itself was new and uncommitted. |
| Model | `models/best_model.pt` SHA-256 `49a50ac9…` (the same file as `models/candidates/hands_pose_w30_bilstm_e100_s3/best_model.pt`, which every recording names as its `model_dir`) |
| Evaluation set | the 8 real-signer camera recordings of `reports/e0/webcam_replay_set` (signer S01), manifest SHA-256 `81e6941c…`. All landmark hashes were verified against the replay-set summary before replay. The simulated dataset clips are not included. |
| Configurations | `recorded`: each session's recorded settings (historical: cooldown 0.0, threshold 0.0, smoothing off). It reproduced every recorded `events.jsonl` exactly. `live_default`: the same segmentation with the frozen live post-processing (cooldown 0.5 s, threshold 0.0, smoothing 1/1). |
| Determinism | Two independent generations were byte-identical. Tolerances used by the gate: confidence ±1e-5 (absolute), timestamps ±1e-9 s. |

## Files

| File | Content |
|---|---|
| `segments.csv` | One row per closed segment per configuration (388 = 2 × 194), in emission order. Columns: boundaries (`start_s`, `end_s`, `first_hand_s`, `run_start_s`, `last_hand_s`), `frames`, `forced`, `raw_status`, `status`, `reason`, top-1 `label` and `confidence`, `threshold`, `passes_threshold`, top-5 labels and confidences, `cooldown_s`, `cooldown_gap_s` (derived), `suppressed`, `emitted`, `emitted_at_s` (closing frame time), and the assigned `attempt` with its `role` (answer / post_go / pre_go / early / orphan) |
| `attempts.csv` | One row per attempt per configuration (280 = 2 × 140). User-facing emission scoring (`pp_01.score_attempt`: first emitted post-GO label) plus the raw first-segment diagnostic and `core_valid` |
| `metrics.json` | Exact counts per configuration for 3 scopes: all 8 sessions (140 attempts), the 6 core sessions (104), and core-valid attempts (92) |
| `provenance.json` | Hashes (model, class mapping, configs, manifest, landmarks), settings, code commit, environment, tolerances |

## Key numbers

| Scope | Config | Segments (accepted / rejected / suppressed / emitted) | Correct / incorrect emitted | Not answered | Attempts with duplicates |
|---|---|---|---|---|---|
| Core-valid (92) | recorded | — | 37 / 55 | 0 | 14 |
| Core-valid (92) | live_default | — | 37 / 55 | 0 | 0 |
| Core sessions (104) | recorded | 138 (136 / 2 / 0 / 136) | 43 / 61 | 0 | 17 |
| Core sessions (104) | live_default | 138 (136 / 2 / 20 / 118) | 43 / 61 | 0 | 0 |
| All 8 (140) | recorded | 194 (187 / 7 / 0 / 187) | 56 / 78 | 6 (no segment) | 19 |
| All 8 (140) | live_default | 194 (187 / 7 / 33 / 161) | 56 / 77 | 7 (6 no segment, 1 suppressed: S2 attempt 10) | 0 |

## Privacy

The private `landmarks.npz` files stay git-ignored and are not copied here. These tables hold only timestamps, labels and probabilities, the same kind of data as the tracked `events.jsonl` files.

## Re-check

```
PYTHONPATH=src .venv/bin/python scripts/ev_00_parity_baseline.py check --baseline reports/evaluation_baselines/b1_parity_20261115
```

`tests/test_parity_gate.py` runs the same comparison. It skips the replay part, with a reason, when the private landmarks or the model are absent.
