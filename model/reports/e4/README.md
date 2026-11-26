# E4 — spatial landmark augmentation on top of E2 (pre-registered 2026-11-25, before training)

**One change versus E2** (BiLSTM, hands_pose, w30, max 100 epochs, temporal augmentation, pose landmarks 23–32
removed, 221 features, seeds 42, 1, 2, 3, 4): a training-only spatial augmentation
(`src/asl/sequences/spatial_augment.py`, `--augment temporal_spatial`) applied after the unchanged E1/E2 temporal
augmentation. The temporal augmentation keeps its own RNG, so its draws are identical to E2 for the same seed.
Runs: `experiments/dev100_hp/hands_pose_w30_bilstm_e100_augtemp_spatial_upperpose[_s1.._s4]`; `--no-test-eval`.
Frozen split, label mapping, model, optimiser, budget, early stopping and selection metric unchanged.

## Existing augmentation (inspected)
- Only temporal (E1): hold_start / hold_end, tempo warp, repeat_span, p = 0.5, one op per clip. It indexes all
  groups with the same frame indices, so hands and pose stay synchronised; it never reorders frames (no direction
  reversal) and never changes coordinates. No spatial augmentation of any kind exists. The dataset contains no
  video-level augmented copies (`aug_source` empty for all 3,407 training clips).
- Temporal augmentation does not explain the weak pairs: hour→minute validation errors (5 seeds) were 5 without
  augmentation, 2 with E1, 9 with E2 (the change E1→E2 is the pose ablation, not augmentation).

## Design
Coordinates are shoulder-normalized per frame, so **global translation and global scale are already removed**;
augmenting them would place the shoulders off the origin / off unit width, which no real input does — excluded.
What survives normalization and varies between signers/cameras, one parameter set per clip (constant over frames):

| transform | range | evidence (training clips, 5th–95th pct) |
|---|---|---|
| in-plane rotation about the shoulder centre (x, y; all groups) | U(−5°, +5°) | shoulder-line angle −4.5° … +6.0° |
| hand size about each wrist, same s for both hands (+ pose finger points 17–22 about pose wrists) | U(0.9, 1.1) | wrist→middle-knuckle / shoulder width: median 0.30, IQR ±13 % |

p = 0.5 (both applied together). Both are similarity transforms: handshapes (all angles and proportions) and movement
direction are preserved; shoulder centre and width stay at their normalized values; non-present landmarks stay 0;
flags and visibility untouched (`tests/test_spatial_augment.py`).

Excluded and why: landmark noise (E0: σ = 0.02 changed 1 % of predictions, Δacc +0.1 — nothing to learn; per-frame
noise also distorts handshape); anisotropic stretch (distorts handshape); mirroring (changes the dominant hand);
hand-position shifts relative to the body (sign location is phonological).

Pre-training sensitivity of E2 (validation, 5 seeds, mean): rotate −5° −1.4 pts acc (11 % predictions change),
+5° −2.4 (11 %), hand ×0.9 −1.6 (9 %), ×1.1 −1.3 (9 %), +5° & ×1.1 −2.9 (14 %). The models are brittle to variation
that is inside the training distribution.

## Decision rule (docs/evaluation_protocol.md §3, against E2, paired seeds)
Accept only if: mean validation macro-F1 over 5 seeds ≥ E2 + 0.02; better in ≥ 4/5 paired seeds; no class with
seed-mean F1 = 0. Validation accuracy should be better or comparable (≥ −0.5 pt). Secondary, descriptive only:
per-class P/R/F1 (how many classes improve, regressions among E2's strong classes), confusion matrix and the named
pairs, train–val gap, robustness perturbations, webcam development replay set. Comparison with E2 seed 1 (the
exported candidate) is reported alongside. **No test inference; test is not used for any choice.**

---
# Results (2026-11-26) — rule NOT met; not a candidate

Runs completed (5 seeds, ~5 min each); `config_checks.csv`: every E4 config equals E2 apart from
`train_augmentation`, whose temporal part equals E2's; feature_dim 221; no test files, `test_evaluated = false`.
Clean validation inputs reproduce every saved E2/E4 prediction. Comparison: `scripts/e4_01_compare.py` → `comparison/`.
The append-only `reports/step4/results/experiment_results.csv` gained 5 rows (as in E1/E2).

| | E2 (mean ± SD) | E4 (mean ± SD) | paired change (95 % CI) |
|---|---|---|---|
| val macro-F1 | 0.701 ± 0.017 | 0.704 ± 0.010 | **+0.003 (−0.008, +0.015)**; better in 3/5 seeds |
| val accuracy | 70.5 ± 1.7 % | 70.8 ± 0.9 % | +0.4 pts (−0.7, +1.5) |
| train accuracy | 99.0 % | 99.2 % | |
| train − val gap | 28.6 pts | 28.3 pts | |
| seed 1 (exported E2 candidate) | F1 0.722, acc 72.7 % | F1 0.708, acc 71.2 % | −0.014 / −1.5 pts |

Per seed (F1 change): 42 +0.004, 1 −0.015, 2 +0.021, 3 −0.021, 4 +0.024.
§3: mean ≥ +0.02 **no**; ≥ 4/5 seeds **no** (3/5); no zero-F1 class yes. **Improvement rule not met.**

Breadth: 53 classes better / 46 worse (median +0.007; 22 up ≥ 0.05, 17 down ≥ 0.05); consistent in ≥ 4/5 seeds:
14 better (BALD, COMPUTER, VOMIT, RED, ISRAEL, JEALOUS, SCARED…), 11 worse (BELL, FISH, DELICIOUS, DIRECTOR…).
E2's 29 strong classes (F1 ≥ 0.8) lose 0.020 on average; ≥ 0.10 regressions: DIRECTOR 0.96→0.84, BAD 0.82→0.72,
FISH 0.81→0.68. Gains and losses largely cancel: a reshuffle, not a broad improvement.

Weak classes (seed-mean F1, E2→E4): copy 0.66→0.65, hour 0.53→0.53, minute 0.56→0.60, impossible 0.48→0.46,
who 0.54→0.52, history 0.63→0.64, three 0.62→0.69. Named pairs (errors summed over 5 seeds): hour→minute 9→7,
environment→diamond 3→1, print→nurse 4→6, religion→brother 5→5; copy→subtract and strong→director 0→0 (they never
occur on validation — they come from other data). Total validation errors 1,070→1,057; distinct confused pairs 506→488.

Secondary (descriptive, cannot rescue the rule):
- Robustness: the augmentation works as designed — rotate_10 −5.3→−3.0 pts, rot +5° −2.4→−1.0, predictions changed
  by rotation 11 %→8 %; hand-scale sensitivity ~unchanged (−1.3/−1.6 → −1.0/−1.8); temporal and hand-loss unchanged.
- Webcam development replay (92 core attempts, one signer S01): top-1 43.7→49.6 % (better in 4/5 seeds; exact McNemar
  p = 0.004 and 0.039 for seeds 2 and 4, others n.s.); top-5 69.6→67.4 %. Same signer, already-inspected data.

## Conclusion
E4 makes the models more rotation-invariant and halves the between-seed SD, but validation macro-F1 is unchanged
within noise (+0.003), seed 1 is worse than the exported E2 seed 1, and three strong classes regress. Not accepted;
nothing exported or promoted. The runs and code are kept as a documented negative result. The webcam top-1 gain is
the only encouraging signal and would need fresh, unseen signer data to mean anything.
