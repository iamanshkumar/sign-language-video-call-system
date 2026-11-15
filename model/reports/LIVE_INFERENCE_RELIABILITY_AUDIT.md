# Live Inference Reliability Audit

| | |
|---|---|
| Date | 2026-11-15 |
| Code audited | branch `chore/recover-october-work`, HEAD `67e6841` |
| Model | default `models/best_model.pt` = promoted BiLSTM candidate `hands_pose_w30_bilstm_e100_s3` (SHA-256 `49a50ac9…`). This is a working development inference baseline, **not** a production-validated model. |
| Nature | **Audit only.** No code, configuration, checkpoint, dataset, experiment output, webcam recording or landmark file was changed. No model was trained. |
| Question | Why is live webcam recognition (40.2% top-1) so much worse than offline evaluation (64.0%)? Is the cause the capture, segmentation, frame-rate or post-processing mechanics, or the classifier itself? |

All paths are relative to `model/`. Line references are to commit `67e6841`.

> **Update 2026-11-15:** recommendation R2 has since been implemented (Phase A). See §11, "Implementation update — 2026-11-15". Sections 1–10 are kept as written and describe the code and settings at `67e6841`, where the live default cooldown was 0.0.

## How the evidence was produced

**Evidence labels** used throughout:

- **LIVE-CAMERA**: outcomes the evaluation tool recorded during the sessions (`reports/step6/webcam_eval/*_camera_S01/{events.jsonl, attempts.csv, summary.json, frames.csv}`).
- **OFFLINE-REPLAY**: the saved per-frame landmarks (`landmarks.npz`) pushed again through `StreamingRecognizer` with the default model, in memory.
- **DECIMATED-REPLAY**: the same replay with frames removed to imitate 24, 20 or 15 fps capture. This is synthetic, see the caveats in §10.
- **MEASURED** means computed from saved files or a replay. **HYPOTHESIS** means a plausible explanation the evidence does not prove.

**Method:**

- The quantitative work was done with throw-away analysis scripts in a session scratch directory **outside the repository**. The scripts imported the repository's own replay and scoring functions; they did not re-implement them:
  - `asl.inference.evaluation.assign_events` / `attempt_row`
  - `scripts/s6_05_replay_session.py::matches_recorded`
  - `scripts/pp_01_postprocessing_replay.py::score_attempt` / `summarize`
- No repository script's `main()` was run, and nothing was written into the repository.
- The scratch scripts are not preserved in git. Recommendation R1 (§8) proposes adding equivalent scripts.
- **Replay fidelity:** OFFLINE-REPLAY at the recorded rate reproduces the recorded live events **exactly** in all 8 sessions that have landmarks (S3 36/36, S4 23/23, 5a 20/20, 5b 18/18, 5c-1 20/20, 5c-2 21/21, S2 39/39, 5d 17/17 events). It also reproduces `reports/paper/postprocessing/summary_by_setting.csv` and its per-attempt table (104/104 rows for each shared setting). Replay results on these recordings are therefore a faithful stand-in for the live pipeline, **given the same landmarks**.

**Denominators:**

- Unless stated otherwise, attempt-level figures use the frozen replay set's **6 core sessions** (S3 `084115`, S4 `045903`, 5a `063535`, 5b `063812`, 5c-1 `064102`, 5c-2 `064353`; all threaded capture at ≈30 fps). That is **104 attempts, of which 92 are core-valid** (`reports/e0/webcam_replay_set/manifest.csv`; 12 excluded for signing during WAIT or before GO).
- Every result comes from **one signer (S01)** and **10 signs** (8 per block in 5a–5d).

---

## 1. Current inference pipeline

| Stage | Implementation | Key settings |
|---|---|---|
| Capture (evaluation tool) | `CameraSource` (`src/asl/inference/evaluation.py:16-107`) used by `scripts/s6_03_webcam_eval.py` | Requests 640×480 @ 30 fps (`s6_03:63-65`). **Threaded by default** (`:66-68`): a reader thread timestamps each frame on arrival (`evaluation.py:68-69`) and keeps only the newest (`:76`); overwritten frames are counted in `dropped` (`:88`). |
| Capture (plain CLI) | `scripts/s6_01_run_inference.py:56-68` | **Unthreaded; no size or fps requested** (`:57`). The timestamp is `time.monotonic()` taken after `cap.read()` and the colour conversion (`:64`). `t0` is set after the model loads (`:58-62`). |
| Landmarks | `make_holistic` / `holistic_result_to_frame` (`src/asl/landmarks/extract.py:35-67`), shared with offline extraction | MediaPipe Holistic 0.10.21, complexity 1, `static_image_mode=False`. **One instance for the whole live session** (`s6_03:95`; `recognizer.py:226-227`), against a fresh instance per training clip (`extract.py:75`). No timestamps are passed to MediaPipe. |
| Segmentation | `StreamingRecognizer` (`src/asl/inference/recognizer.py:147-281`) | Opens after `min_hand_run=3` consecutive **raw** frames with a hand (`:204-210`). Pre-roll 0.5 s (effective 0.40–0.47 s, §3). Closes after `end_rest_s=0.4` s without a hand (`:218-219`). Forced cut at `max_segment_s=4.0` s after the first hand (`:220-221`); a continuation keeps the original `run_start_s` (`:211-214`). |
| Preprocessing | `preprocess_raw` (`src/asl/landmarks/process.py:60-136`), the **same code as training** | Checks `min_decoded_frames=30` on the **raw frame count before resampling** (`process.py:75`). Then: 30 fps resampling by timestamps (`preprocess.py:19-56`); active interval (≥3 grid frames with a hand); rejection rules (both hands missing in more than 30% of frames, or for a run of more than 15 grid frames); gap interpolation of up to 5 grid frames; shoulder normalisation. |
| Model input | `resample_interval` → W = 30 frames over the **active interval only** (`recognizer.py:118-119`; `sequences/resample.py`) | 261 features. The contract (MediaPipe, preprocessing, **rejection rules**, features, window) is checked when the model loads (`spec.py:17-41`; `recognizer.py:79-85`). |
| Classification | `predict_raw` → softmax → top-5 (`recognizer.py:97-128`) | BiLSTM 2 × 128 |
| Post-processing | `ConfidenceFilter`, `Smoother` (`src/asl/inference/postprocess.py:22-72`); cooldown in `_finalize` (`recognizer.py:269-276`) | `configs/inference.yaml`: threshold 0.0, window 1, min_votes 1, cooldown 0.0, i.e. **pass-through** |

Contract boundary (MEASURED from `spec.py:25`):

- The **rejection rules, including `min_decoded_frames`, are part of the checkpoint contract**. Changing them makes the current checkpoint refuse to load until it is re-exported under a new contract.
- **The segmentation and post-processing settings (`pre_roll_s`, `end_rest_s`, `max_segment_s`, threshold, smoothing, cooldown) are not part of the contract.** They can be changed and evaluated by replay without touching the model.

---

## 2. Frame-rate findings

### 2.1 How fps is measured and used (code)

- **Recorded fps fields are misleading.** `summary.json: capture_fps_median` is actually the **processed** fps, `1/median(diff(frame_times))` (`s6_03:241`). `camera_fps_measured = captured / frame_times[-1]` is biased (`s6_03:232-233`). `frames.csv` has no capture sequence number, so per-frame drops cannot be reconstructed.
- **The pipeline does not assume a fixed frame rate.** fps is derived from timestamps (`process.py:66-67`), and the 30 fps grid uses real time.
- **Two rules count raw frames:**
  - `min_decoded_frames=30`, which becomes a duration rule that depends on fps;
  - `min_hand_run=3`, which is 0.1 s at 30 fps and 0.2 s at 15 fps.
- **Dropped frames** with a hand on both sides are interpolated across the time gap. Nothing marks them as missing, so they are invisible to the gap and rejection rules (`preprocess.py:49-52`).

**Minimum visible-hand duration that survives the 30-frame rule.** Simulated through the real segmenter and preprocessing with synthetic landmarks (MEASURED in simulation; the analytic span is 29/fps):

| Capture fps | Shortest segment that passes (29/f) | Effective pre-roll | Minimum first→last hand time |
|---|---|---|---|
| 15 | 1.93 s | 0.40 s | **1.13 s** |
| 20 | 1.45 s | 0.45 s | 0.60 s |
| 24 | 1.21 s | 0.46 s | 0.33 s |
| 30 | 0.97 s | 0.47 s | 0.10 s |

For comparison, training active intervals (dev100 accepted clips, n = 4,838) have a median of 1.20 s, a 25th percentile of 0.93 s and a 5th percentile of 0.60 s. In training the rule ran on whole clips at about 30 fps (dev100 median source fps 29.97), which included rest frames.

### 2.2 Recorded capture rates (LIVE-CAMERA, `frames.csv`)

| Session | Capture mode | Processed fps, median (p10–p90) | Gaps > 50 ms | MediaPipe median ms/frame |
|---|---|---|---|---|
| `071544`, `071836` | unthreaded, 1920×1080, no size requested | ≈14.7 / 15.0 (estimated from segments; no `frames.csv`) | — | — |
| `075328` (S2) | unthreaded, 640×360 delivered | 15.01 (14.57–15.49) | all (normal gap at 15 fps is 66.7 ms) | 31.40 |
| S3, S4, 5a, 5b, 5c-1, 5c-2 | threaded, 640×480 or 640×360 | 29.76–30.00 (p10 27.15–29.26) | 2/4,051 to 109/4,024 | 27.72–28.57 |
| `064645` (5d) | threaded; camera delivered 24 fps | 23.87 (21.66–26.92) | 29/3,226 | 28.14 |

**The ~15 fps sessions were caused by the capture loop, not MediaPipe speed (MEASURED).** They ran the unthreaded loop: about 28–31 ms of MediaPipe plus capture and processing per frame, which exceeds the 33 ms frame period, so every second frame was missed. Once threaded capture was introduced, all sessions ran at ≈30 fps except 5d, where the camera itself delivered 24 fps.

### 2.3 Rejection by frame rate

**LIVE-CAMERA** (segment level, `events.jsonl`):

| Group | Segments | `too_few_decoded_frames` |
|---|---|---|
| ~15 fps (`071544`, `071836`, `075328`) | 68 | **11/68 = 16.2%** (16–29 frames; 0.99–1.93 s) |
| ~30 fps (6 core sessions) | 138 | **2/138 = 1.4%** (both 0.07 s tail fragments after a forced cut) |
| 24 fps (5d) | 17 | 0/17 |

**DECIMATED-REPLAY** isolates frame rate on the *same* recordings, removing the signer and protocol differences. Pooled over the 6 core sessions, 92 core-valid attempts:

| Run | Segments | `too_few` rejection | Core-valid correct (of 92) |
|---|---|---|---|
| Full rate (≈30 fps) | 138 | 2/138 = 1.4% | **37** |
| 24 fps (5 frame phases) | 677 pooled | 39/677 = 5.8% | 35–37 |
| 20 fps (3 phases) | 405 pooled | 45/405 = 11.1% | 35–36 |
| 15 fps (2 phases) | 267 pooled | 48/267 = 18.0% | 35 and 37 |

Compared with full rate, between 0 and 2 core-valid answers changed from correct to not correct in each decimated run. No core-valid attempt became `missed` in any run, and at most 1 per run became `rejected`.

**Finding (MEASURED, within the decimation caveat):**

- Lower frame rate raises segment rejection by more than 10×.
- It costs at most 2 of 92 answers. Answer segments are long (median 57–114 raw frames, about 3.7–3.8 s), so the 30-frame rule mostly removes short fragments: early WAIT-phase signing, forced-cut tails, second segments.
- Of the 48 rejections at 15 fps, 29 were post-GO segments. Re-classified without the rule, only 7 of those 29 had the expected label.
- **The worse results of the real ~15 fps sessions are therefore mainly explained by their protocol differences, not by the frame rate.** Those sessions had no gated GO, used 1920×1080 or 16:9 framing, and had hands visible in 48% of S2's WAIT frames.

### 2.4 Is the 30-frame minimum appropriate at low fps?

- Expressed as a duration rule ("segment ≥ 1.0 s"), about 90% of the low-fps rejections would pass:
  - DECIMATED: 44/48 at 15 fps, 38/45 at 20 fps, 29/39 at 24 fps;
  - LIVE ~15 fps: 10/11.
- At 30 fps the two rules almost coincide. One full-rate segment would be newly rejected.
- The segments a duration rule would rescue are mostly fragments, with a median active hand time of 0.2–0.47 s, whose label matched the expected sign in only 5/22 to 8/26 post-GO cases.
- **The evidence does not show that changing the rule would improve answer accuracy.** It would mainly matter for consistency if live capture runs below 30 fps, for example from a browser. The rule is part of the checkpoint contract, so changing it needs a contract change and a re-export (§8, R6).

---

## 3. Segmentation findings

| Finding | Evidence | Label |
|---|---|---|
| **Answer segments are 3× longer than training signs, and many hit the 4 s cap.** | Median segment duration ≈3.7–3.8 s in replay. Active signing time: S4 median 2.88 s (n = 20), S3 median 4.03 s (n = 20, at the `max_segment_s` cap, so a lower bound); training median for the same 10 signs is 1.23 s (n = 334) (`reports/step6/experiments/hold_repetition_20261020/`). **31/138 = 22.5%** of core-session segments were **forced cuts**. | MEASURED |
| **A forced cut splits one sign into two segments.** | In the REPEATED blocks, 5 of the 6 attempts with more than one post-GO segment were a 4.0 s forced cut followed by its continuation. Overall, 13 of the 14 duplicate emissions at default settings are continuations after a forced cut (`reports/paper/draft/webcam_details/summary.json`; reproduced). | MEASURED |
| The classifier sees the active interval resampled to 30 frames, so a 3–4 s live sign is compressed 2–3× more in time than a 1.2 s training sign. | `recognizer.py:118-119`. The effect on accuracy is untested. | Mechanism MEASURED; effect HYPOTHESIS |
| Effective pre-roll is shorter than configured (0.40–0.47 s, not 0.5 s). | `_trim` runs relative to the previous frame before the run reaches `min_hand_run` (`recognizer.py:216, 255-262`); simulated. | MEASURED; effect negligible (pre-roll frames are outside the active interval) |
| A gap with no hands of ≥ `end_rest_s` (0.4 s) splits a sign, so the training rule "both hands missing for more than 15 frames (0.5 s)" can never fire live. | `recognizer.py:218` vs `preprocess.py:202-203`; simulated. | MEASURED |
| 1–2 frame hand flickers extend `_last_hand_t` and can open short rejected segments. | `recognizer.py:205-206`. Both ~30 fps rejections were tiny fragments. | MEASURED (mechanism); frequency low at 30 fps |
| In the core sessions, no core-valid attempt was missed (no segment), and none was rejected at default settings. | 0/92 missed, 0/92 rejected. | MEASURED |

**Implication:** segmentation in its current form delivers a segment for every core-valid attempt. Its main measured side effects are the forced cut (duplicates, and possibly truncated signs) and the long, slow segments compared with training. Whether a longer `max_segment_s` would improve accuracy is **untested**, and it can be tested by replay without touching the model (§9, T4).

---

## 4. Cooldown, smoothing and duplicate-emission findings

### 4.1 Implementation (code)

- **Cooldown** (`recognizer.py:270-276`):
  - A new segment is suppressed if its first hand frame starts within `cooldown_s` of the previous segment's **last frame**, which already includes the ≥0.4 s rest tail.
  - A suppressed segment is still classified but is not emitted and does not update the smoother.
  - `_prev_end_t` is updated for **every** segment, including rejected and suppressed ones. A rejected flicker segment can therefore suppress the next real sign, and suppression can chain. **This behaviour is untested.**
- **Smoother** (`postprocess.py:37-72`):
  - With window > 1 it never emits the same label twice in a row, with no time limit, and `reset()` is never called.
  - With `min_votes` > 1, a sequence of different correct signs emits nothing, because the vote runs across different signs.
- **Evaluation scoring uses `ev.prediction`, not `ev.emitted`** (`evaluation.py:229, 264-267`). In `s6_03` metrics, the threshold and cooldown affect scores but smoothing does not. Its effect was measured here by scoring emissions separately.

### 4.2 Measurements (OFFLINE-REPLAY, 6 core sessions, 92 core-valid attempts)

| Cooldown (s) | Threshold | Smoothing (window, min_votes) | Correct first answers | Answered | Attempts with duplicates | Suppressed post-GO segments | Correct answers lost vs default |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 1,1 (default) | **37** | 92 | **14** | 0 | — |
| 0.25 | 0 | 1,1 | 37 | 92 | 1 | 15 | 0 |
| **0.5** | 0 | 1,1 | **37** | 92 | **0** | 16 | **0** |
| 0.75 / 1.0 | 0 | 1,1 | 37 | 92 | 0 | 16 | 0 |
| 0 | 0.57 | 1,1 | 30 | 50 (precision 30/50 = 0.60) | 5 | 0 | 7 |
| 0.25–1.0 | 0.57 | 1,1 | 30 | 46–47 | 0–1 | 15–16 | 7 |
| 0 | 0 | 3,2 | **8** | 11 | 0 | 0 | 29 |

**Does a 0.5 s cooldown prevent duplicates?**
- **Yes:** 14 → 0 attempts with duplicates.
- Of the 14 default duplicates, 5 repeated the answer's label and 9 were a different word.

**Does it suppress legitimate repeated signs?** No correct answer was lost:
- 0/92 first answers changed.
- 3–4 suppressed post-GO segments carried the expected label, but each was a repeat after the correct answer had already been emitted.
- In the REPEATED blocks (5b, 5c-1, 5c-2; 46 core-valid attempts), all 6 second segments were suppressed, and none was the expected word (0/6). Correct answers stayed at 13/46.
- **Caveat:** the protocol's intended repetitions mostly stayed inside one continuous hand run, not separate segments (the README records "manipulation not verified"). Suppression of a genuine, separately segmented repeated word was **not observable** in this data.

**Does it delay valid predictions?** No. Emission delay is set by `end_rest_s`:
- OFFLINE-REPLAY last hand → emission: median 0.401 s, p90 0.433 s, identical at every cooldown;
- LIVE-CAMERA: median 0.441 s, p90 0.473 s (n = 136 emitted events). The ~40 ms difference is live processing.

**Interaction with thresholds:** independent in this data. With threshold 0.57, cooldown still removes duplicates (5 → 0–1) without changing the 30 correct answers.

**Smoothing (3,2)** is unsuitable for prompt-by-prompt isolated signs: 8/92 correct, and 81 attempts produced no emission.

---

## 5. Training-versus-live preprocessing differences

| # | Difference | Training | Live | Status |
|---|---|---|---|---|
| 1 | Same preprocessing code, features and MediaPipe settings | `preprocess_raw` | `preprocess_raw` | MEASURED: identical, enforced at load; bit-identical features on 20 dataset clips (`reports/step6/latency_…json`) |
| 2 | Unit the rules run on | whole clip, with rest frames | each live segment | MEASURED |
| 3 | `min_decoded_frames` | about 1 s at about 30 fps | 0.97 s at 30 fps, 1.93 s at 15 fps | MEASURED |
| 4 | Segment-start hand run | 3 grid frames (0.1 s) | 3 raw frames (0.2 s at 15 fps) | MEASURED |
| 5 | Long gaps | active interval spans gaps up to 0.5 s | a gap ≥ 0.4 s splits the sign; forced cut at 4 s | MEASURED |
| 6 | Signing duration | median 1.23 s (same 10 signs) | 2.9–4.0 s+ | MEASURED (one signer) |
| 7 | MediaPipe instance | fresh per clip | persistent per session (tracking carries over) | MEASURED (code); effect HYPOTHESIS (untested) |
| 8 | Image size and aspect | 640×480 in 4,694/4,838 clips | 640×480, 640×360 or 1920×1080 | MEASURED. Scale is removed by shoulder normalisation; the effect on detection quality is HYPOTHESIS |
| 9 | Framing | — | shoulder/frame width 0.175–0.277 vs training median 0.371 | MEASURED (earlier report); effect HYPOTHESIS |
| 10 | Timestamps | container PTS | wall clock at arrival (threaded) or after read | MEASURED; jitter is small at 30 fps (p10 27–29 fps) |
| 11 | Mirroring | none | none | MEASURED; consistent |

---

## 6. Quantitative results with exact denominators

| Metric | Value | Denominator | Label |
|---|---|---|---|
| Offline candidate DEV-TEST accuracy | 0.640 | 452/706 clips | MEASURED (`experiments/dev100_hp/hands_pose_w30_bilstm_e100_s3/metadata.json`) |
| Webcam strict first-answer top-1 (core-valid) | **37/92 = 40.2%** | 92 attempts | LIVE-CAMERA = OFFLINE-REPLAY (identical) |
| Webcam top-5 (core-valid) | 54/92 = 58.7% | 92 | OFFLINE-REPLAY |
| Wrong first answers | 55/92 | 92 | both |
| Missed attempts (no segment) | 0/92 | 92 | both |
| Rejected answers | 0/92 | 92 | both |
| Raw per-segment top-1 (post-GO, status ok) | 41/106 | 106 ok of 108 post-GO segments | OFFLINE-REPLAY |
| Segments rejected `too_few_decoded_frames`, ~30 fps | 2/138 = 1.4% | segments | LIVE-CAMERA |
| Same, ~15 fps live | 11/68 = 16.2% | segments | LIVE-CAMERA |
| Same, decimated to 15 fps | 48/267 = 18.0% | segments (2 phases) | DECIMATED-REPLAY |
| Correct answers at 15 fps (decimated) | 35/92 and 37/92 | 92 | DECIMATED-REPLAY |
| Forced cuts | 31/138 = 22.5% | segments | LIVE-CAMERA |
| Attempts with duplicate emissions, default | 14/92 | 92 | OFFLINE-REPLAY (= live events) |
| Same, cooldown 0.5 s | 0/92, with 0 correct answers lost | 92 | OFFLINE-REPLAY |
| Precision at threshold 0.57 | 30/50 = 0.60 | answered attempts | OFFLINE-REPLAY |
| Emission delay, last hand → emission | median 0.441 s, p90 0.473 s | 136 events | LIVE-CAMERA |
| MediaPipe per frame | 27.7–28.6 ms median (≈30 fps sessions) | frames | LIVE-CAMERA |

**The central measured fact:** the 92 core-valid attempts break down as **0 missed + 0 rejected + 55 wrong + 37 correct**. In the 30 fps sessions, every attempt reached the classifier as a segment. The live gap is in **what the classifier predicts for those segments**, not in segments being lost.

---

## 7. Root causes ranked by confidence and impact

| Rank | Root cause | Confidence | Impact on live top-1 | Evidence |
|---|---|---|---|---|
| 1 | **The classifier misclassifies clean live segments.** 55/92 answers are wrong even though every attempt produced an accepted segment. Raw per-segment top-1 is 41/106. | **High** (MEASURED) | **High**: accounts for essentially the whole 64% → 40% gap | §6 |
| 1a | Contributing factors: unseen signing style or sign variants (AFRICA 2/20 and COMPUTER 0/20 live, 0/180 model-attempts on replay); tempo 2.5–3× slower than training; framing below the training range | Factors MEASURED; causal share **HYPOTHESIS** (one signer, confounded) | Unknown split | §5 rows 6, 9; recovery report §4.8 |
| 2 | **Forced 4 s cuts** split long live signs (22.5% of segments) and cause 13/14 duplicates; they may also truncate the sign the classifier sees | High for duplicates (MEASURED); **untested** for accuracy | Duplicates: high (fixed by cooldown). Accuracy: unknown | §3 |
| 3 | **The raw-frame minimum makes rejection depend on fps** (1.4% → 16–18% at 15 fps) | High (MEASURED live and decimated) | **Low** on answers (≤ 2/92); higher if browser capture runs at low fps | §2.3 |
| 4 | **The unthreaded capture path** (`s6_01`, and the first sessions) halves the frame rate | High (MEASURED) | Indirect, through rank 3. `s6_03` already defaults to threaded capture | §2.2 |
| 5 | **Cooldown timer updated by rejected segments**, which can chain suppressions | High (code) | Unmeasured; no instance observed in this data | §4.1 |
| 6 | **Smoothing design** (no-repeat with no time limit, cross-attempt voting) | High (MEASURED) | Severe if enabled (8/92); harmless at the default (off) | §4.2 |
| 7 | **Evaluation instrumentation gaps:** fps fields mislabelled or biased; no capture sequence numbers; scoring ignores `emitted`; analysis scripts not in the repo | High (code) | No direct accuracy impact; weakens future evidence | §2.1, §4.1 |
| 8 | Persistent MediaPipe instance vs fresh per clip | Low (HYPOTHESIS) | Unknown | §5 row 7 |

---

## 8. Recommended fixes, ordered by priority

**None of these is implemented. Each needs approval.** Fixes R2–R5 change only inference or evaluation settings and code outside the checkpoint contract. R6 changes the contract.

| Priority | Fix | Addresses | Expected outcome | Notes |
|---|---|---|---|---|
| **R1 (P1)** | Make the evaluation reproducible and honest: add the replay, decimation and post-processing analyses as repository scripts that write only to a chosen output folder; log a capture sequence number and drop count per frame; rename `capture_fps_median` to processed fps and fix the `camera_fps_measured` bias; report raw prediction **and** emitted output, rejected, duplicate, missed, wrong and latency separately (§9) | Rank 7 | Every later fix can be measured on identical recordings | No model or default behaviour change |
| **R2 (P1)** | Set `cooldown_s: 0.5` in `configs/inference.yaml`, and update `_prev_end_t` only for segments that were accepted and emitted, not for rejected ones | Ranks 2 (duplicates) and 5 | Duplicates 14 → 0 with 0 correct answers lost (measured); no chained suppression | 0.25 s already removes 13/14. 0.5 s matches the measured optimum without delay. Separately segmented genuine repeats remain untested (§10). |
| **R3 (P1)** | Use threaded `CameraSource` with a requested 640×480 @ 30 fps in `s6_01_run_inference.py`, the same as `s6_03` | Rank 4 | CLI capture at ≈30 fps instead of ≈15 | Mirrors existing, tested code |
| **R4 (P2)** | **Investigate first, then decide:** replay the same recordings with `max_segment_s` ∈ {4, 6, 8} s (and `end_rest_s` variations) to see whether truncation costs accuracy; also measure how the classifier treats long segments | Rank 2 (accuracy part), 1a (tempo) | Evidence on whether segmentation length limits accuracy | Settings outside the contract; replay only, no model change |
| **R5 (P2)** | Keep smoothing disabled for prompt-based use. If continuous captioning is later needed, redesign it with a time-based reset and a repeat window | Rank 6 | Avoids a measured 37 → 8 collapse | Documentation and config guard |
| **R6 (P3)** | Only if live capture will run below ~25 fps (for example browser frames): replace the raw-frame `min_decoded_frames` with a duration-equivalent live rule, as a **new contract version** with re-export and parity tests | Rank 3 | Rejection independent of fps; small or no accuracy change expected | Contract change → new checkpoint export (MAJOR version under the artifact proposal) |
| **R7 (P3)** | Experiment on fresh vs persistent MediaPipe instance per segment, using recorded raw video (requires new consented recordings that keep video) | Rank 8 | Settle the hypothesis | Needs new data |

The largest cause (rank 1) is **not a pipeline-mechanics problem**. It requires the evidence plan already in `reports/ML_MODEL_RECOVERY_REPORT.md` (held-out signers P1-1, sign-variant inspection P2-1) before any retraining decision.

---

## 9. Tests required before implementing each fix

| Fix | Tests to write first (they should fail or measure before the change) |
|---|---|
| R1 | Replay-parity test: replay of a fixture stream reproduces recorded events exactly. Metric-separation test: a synthetic session with a known mix of correct, wrong, rejected, duplicate and missed attempts yields exact counts for raw-top-1, emitted, rejected, duplicate, missed, wrong and latency. Frame-log test: a fake capture with known drops yields the right sequence numbers and drop counts. |
| R2 | (a) A rejected flicker segment just before a real sign must not suppress it (fails today, `recognizer.py:276`). (b) A forced-cut continuation within the cooldown is suppressed. (c) Two separately segmented repeats of the same word, separated by more than the cooldown, both emit. (d) Regression on the replay set: 0 duplicate attempts and 37/92 correct first answers. |
| R3 | Fake-capture test that `s6_01` requests width, height and fps and uses threaded capture; that timestamps are arrival times; and that `t0` is set before the first frame. |
| R4 | Replay harness parameterised by segmentation settings, with the current settings reproducing 37/92 exactly. Report per setting: forced-cut rate, duplicates, correct first answers, delay. |
| R5 | `Smoother` inside `StreamingRecognizer`: a sequence a, b, c of distinct signs with (3,2) currently emits nothing. Test the intended behaviour, and test that a time-based reset allows a repeated word. |
| R6 | Streaming tests at 15, 20, 24 and 30 fps (today **every streaming test runs at 30 fps**, `tests/test_inference.py:161`). The same sign at different fps should be accepted or rejected consistently; train/live feature parity at 30 fps must stay unchanged; the loader must refuse old and new checkpoints across contract versions. |
| R7 | Not a unit test; a recorded-video experiment protocol. |

---

## 10. Remaining unknowns

- **Signer generalisation.** All evidence is from one signer (S01), 10 signs (8 per block in 5a–5d), and development data that was already inspected. Attempt counts are small (92), and outcome is strongly tied to sign identity.
- **True low-fps capture.** Decimation keeps landmarks that MediaPipe tracked at 30 fps, so tracking continuity, hand-detection recall and motion blur are those of 30 fps capture. A real 15 fps camera may detect hands differently. The two 15 fps phases differ by 2 correct answers.
- **The real ~15 fps sessions** (`071544`, `071836`) have no `frames.csv` or landmarks; their fps is estimated from segment spans.
- **Genuine repeated words** that are separately segmented were not present in the data. Cooldown's effect on them is inferred from the code, not measured.
- **Whether the 4 s forced cut costs accuracy** is untested (R4).
- **Persistent vs fresh MediaPipe** is untested (R7).
- **Browser and WebRTC capture** (JPEG/VP8 compression, variable fps, mirroring) has never been measured. It is out of scope until integration.
- **Lighting, other cameras and other machines** are untested. Latency figures are from one M2 laptop.
- **The analysis scripts behind this report** live in a session scratch area and are not preserved. R1 proposes adding equivalent scripts to the repository.

---

## 11. Implementation update — 2026-11-15: Phase A (R2, cooldown)

This section records work done **after** the audit. Sections 1–10 are unchanged. Status at the time of writing: implemented and reviewed in the working tree on top of `67e6841`, **not yet committed**.

### 11.1 What changed

| Item | At `67e6841` (audited) | After Phase A |
|---|---|---|
| `configs/inference.yaml` `postprocess.cooldown_s` | 0.0 | **0.5** |
| Cooldown timer `_prev_end_t` (`StreamingRecognizer._finalize`) | updated by every segment | updated only when the segment's status is not `rejected` |
| Suppressed continuations (accepted, inside the cooldown) | advance the timer | **still advance the timer** (deliberate, see below) |
| Smoothing, confidence threshold | off (1, 1), 0.0 | unchanged |
| `StreamingRecognizer` constructor default `cooldown_s` | 0.0 | unchanged; the live tools (`s6_01`, `s6_02`, `s6_03`) take the value from the config |

Two choices differ from the literal wording of R2 ("only for segments that were accepted and emitted"):
- **Suppressed continuations still advance the timer.** Otherwise a sign longer than two `max_segment_s` cuts would emit again on its third piece. `test_suppressed_continuations_keep_extending_the_cooldown` covers this.
- **`low_confidence` segments still advance the timer.** They are real hand activity, not rejected fragments. This has no effect at the default threshold of 0.0.

**Not changed:** the model and checkpoint, the preprocessing contract (including `min_decoded_frames`), the segmentation settings (`pre_roll_s`, `end_rest_s`, `max_segment_s`), the training configuration, the datasets and the experiment outputs. The inference config is outside the checkpoint contract (§1), so no re-export is needed.

### 11.2 Tests added (`tests/test_inference.py`)

| R2 test from §9 | Test |
|---|---|
| (a) a rejected flicker must not suppress the next sign | `test_rejected_fragment_does_not_suppress_the_next_sign`, `test_rejected_fragment_does_not_chain_suppression` (both failed on `67e6841`) |
| (b) a forced-cut continuation inside the cooldown is suppressed | `test_live_config_suppresses_forced_cut_duplicate` (failed on `67e6841`, where the config had 0.0), `test_suppressed_continuations_keep_extending_the_cooldown` |
| (c) separately segmented repeats more than the cooldown apart both emit | `test_separately_segmented_repeat_of_the_same_sign_is_emitted` |
| cooldown timestamps | `test_cooldown_is_measured_from_previous_segment_end`: timestamps are multiples of 1/32 s, so gaps are exact. The gap runs from the previous segment's last frame, not its last hand frame. A gap of exactly 0.5 s emits, and 15/32 s is suppressed. |
| config default | `test_live_config_default_cooldown_is_half_a_second` (failed on `67e6841`) |
| (d) replay regression | `test_live_cooldown_on_core_replay_set_removes_duplicates_without_losing_answers`: 92 attempts, 37 correct before and after, duplicates 14 → 0, identical first answers. It skips without the private webcam landmarks (§2.3 of `reports/MODEL_ARTIFACT_STORAGE_PROPOSAL.md`). |

Results: the full suite gives **217 passed** (208 before plus 9 new test cases from 8 test functions; one is parametrised into 2 cases). The strict default-model tests (`ASL_REQUIRE_MODEL_ARTIFACTS=1 … tests/test_default_model.py`) give **3 passed**.

### 11.3 Replay comparison (OFFLINE-REPLAY, same saved recordings)

Method:
- All 8 sessions with landmarks were replayed three times through the repository's own `s6_05.replay`, `assign_events` and `pp_01.score_attempt` / `summarize`.
- The old code is `StreamingRecognizer` loaded from `git show 67e6841`; the new code is the working tree.
- The comparison script lived in a session scratch directory outside the repository, like the audit scripts (R1 still open).
- At cooldown 0.0 the old code reproduced the recorded live events exactly in all 8 sessions.

**Core (6 sessions, 92 core-valid attempts):**

| Run | Correct | Answered | Attempts with duplicates | Duplicate emissions | Suppressed post-GO segments | No segment |
|---|---|---|---|---|---|---|
| Old code, cooldown 0.0 (old default) | 37 | 92 | 14 | 14 | 0 | 0 |
| Old code, cooldown 0.5 | 37 | 92 | 0 | 0 | 16 | 0 |
| **New code, cooldown 0.5 (new default)** | **37** | **92** | **0** | **0** | 16 | 0 |

- **First answers:** no first answer changed in any core-valid attempt between the old default and the new default.
- **Excluded attempts:** the 17 core-session attempts whose duplicate count changed (14 core-valid) include 3 excluded attempts (signed during WAIT). Their first answers are also unchanged.
- **Effect of the timer change alone:** none observable. Old code at 0.5 and new code at 0.5 are identical, segment by segment, in all 8 sessions. No segment in any session starts within 0.5 s after a rejected segment, matching §4.1 and rank 5: no instance in this data. The fix is verified by the synthetic tests only.

**Non-core sessions (all attempts, not core-valid; for the caveat only):**

| Session | Run | Correct | Answered | Attempts with duplicates | No segment |
|---|---|---|---|---|---|
| S2 (`075328`, ≈15 fps, hands visible in WAIT) | old default (0.0) | 8/20 | 14 | 1 | 6 |
| S2 | new default (0.5) | 8/20 | **13** | 0 | 6 |
| 5d (`064645`, 24 fps) | old default (0.0) | 5/16 | 16 | 1 | 0 |
| 5d | new default (0.5) | 5/16 | 16 | 0 | 0 |

**S2 caveat:**
- In S2 attempt 10 (expected HERE), the first post-GO segment started 0.40 s after the end of a segment that had begun before GO, so the cooldown suppressed it. That segment's label (JAPAN) was wrong, so **no correct answer was lost**, but S2 coverage drops from 14 to 13 of 20.
- This is the failure mode R2 warned about: signers who keep their hands up between prompts, as in S2, can have a real attempt suppressed by the segment just before it. The recovery report saw the same with a 1.0 s cooldown on S2 (`replay_cooldown1`).
- The 0.5 s value is therefore confirmed only for the gated-GO, hands-down protocol of the core sessions and one signer. It still needs checking on held-out-signer sessions (recovery report P1-1) and on any protocol without a rest between signs.

### 11.4 Still open

- Genuine repeated words that are separately segmented and less than 0.5 s apart would be suppressed. None exist in the data (§10).
- The scoring in `s6_03` still uses `ev.prediction`, not `ev.emitted` (§4.1, R1). Under `s6_03` metrics the cooldown affects the score only through the "first non-suppressed event" rule.
- The other recommendations (R1, R3–R7) are not started.
