# Evaluation Reliability Audit (Phase B)

| | |
|---|---|
| Date | 2026-11-15 |
| Code audited | branch `chore/recover-october-work`, HEAD `be385dd` (Phase A cooldown fix included) |
| Nature | **Audit only.** No source code, configuration, checkpoint, dataset, recording, landmark file or historical evaluation output was changed. No model was trained or evaluated. Re-scoring and replays ran in memory or wrote to a session scratch directory outside the repository. |
| Question | Can the live evaluation tooling be trusted to measure frame rate, dropped frames and prediction outcomes, and can its results be reproduced on the same recordings after future changes? |

All paths are relative to `model/`. Line references are to `be385dd`.

**Evidence labels:**

| Label | Meaning |
|---|---|
| **CODE** | Confirmed by reading the code |
| **MEASURED** | Computed from saved session files or an in-memory replay of them |
| **HYPOTHESIS** | Plausible, but not proven by the evidence |
| **PROPOSED** | Recommended change, not implemented |

**Data used:**
- 14 folders in `reports/step6/webcam_eval/`: 9 camera sessions, 4 simulated replays and 7 `replay_*` subfolders.
- The frozen replay set `reports/e0/webcam_replay_set/`. All 8 `landmarks.npz` files still match the SHA-256 values recorded in its `summary.json` (MEASURED, 8/8).

---

## 1. Existing evaluation architecture

| Component | Role | Output |
|---|---|---|
| `CameraSource` (`src/asl/inference/evaluation.py:16-107`) | Webcam capture, unthreaded or threaded. `read()` returns `(ok, rgb, t)`. | In memory: `requested`, `reported_fps`, `captured`, `dropped` |
| `VideoReplaySource` (`evaluation.py:110-156`) | A recorded clip paced in real time (simulation only) | `dropped` (frames skipped because they were already due) |
| `StreamingRecognizer` (`src/asl/inference/recognizer.py:148-288`) | Segmentation, classification, confidence filter, cooldown, smoother | One `SignEvent` per closed segment (`:133-145`): `prediction`, `emitted`, `start_s`, `end_s`, `frames`, `forced`, `last_hand_s`, `first_hand_s`, `suppressed`, `run_start_s` |
| `ConfidenceFilter`, `Smoother` (`src/asl/inference/postprocess.py`) | Status `low_confidence`; majority vote (off by default) | — |
| `assign_events` (`evaluation.py:175-210`) | Attaches each event to an attempt (by start of signing, then by end of signing plus grace, then the READY phase) or marks it an orphan | Mutates `Attempt.events` and `early_events` |
| `attempt_row` / `summarize` (`evaluation.py:232-304`) | Live strict scoring | `attempts.csv`, most of `summary.json` |
| `frame_diagnostics` (`evaluation.py:308-338`) | Per-frame input statistics | `summary.json: input_diagnostics` |
| `scripts/s6_03_webcam_eval.py` | Guided session: framing check, WAIT, gated GO, attempts | `attempts.csv`, `events.jsonl`, `frames.csv`, optional `landmarks.npz`, `summary.json`, `summary.md` in a new timestamped folder |
| `scripts/s6_01_run_inference.py` | Plain CLI: one JSON line per segment to stdout | Nothing saved |
| `scripts/s6_05_replay_session.py` | Replays `landmarks.npz` with the session's recorded settings plus overrides; checks parity with `events.jsonl` | `<session>/replay_<tag>/` |
| `scripts/e0_02_webcam_replay_set.py` | Builds the frozen replay set: manifest, exclusions, landmark hashes, per-model predictions | `reports/e0/webcam_replay_set/` |
| `scripts/pp_01_postprocessing_replay.py` | Post-processing grid on the 6 core sessions, scored by **emission** (`score_attempt`) | `--out` (must be new or empty) |
| `scripts/paper_04_webcam_details.py` | Duplicate causes and per-sign counts | `--out` (new or empty) |

Data flow (CODE, `s6_03:112-154`): `source.read()` → MediaPipe → `frame_log` row → `sr.push(t, …)` → if an event closes, `events.append((ev, source.now()))`. After the session: `assign_events`, then `attempt_row`, then `summarize`, then the files are written.

**There are two scorers with different definitions** (CODE):
- **Live** `attempt_row` scores `ev.prediction` and drops suppressed events.
- **Emission** `pp_01.score_attempt` scores `ev.emitted`.

Only the second matches what a user sees.

---

## 2. FPS measurement problems

### 2.1 How the frame rate is requested and measured

| Item | Finding | Label |
|---|---|---|
| Request | `s6_03` requests 640×480 @ 30 fps through `cv2.CAP_PROP_*` (`evaluation.py:39-42`, `s6_03:63-65`). `camera_reported_fps` is `cap.get(CAP_PROP_FPS)`: the value OpenCV reports, which is neither the request nor a measurement. It was 30.0 in every session, including 5d, which delivered 24 fps. *(Wording corrected 2026-11-16: this previously said the value echoes the request; the real-camera diagnostic in §15.11 showed it stays at 30 when 15 or 24 fps is requested.)* | CODE; MEASURED |
| `s6_01` | No size or fps requested, unthreaded, and `t0` is set after the first frame and model load (`s6_01:57-64`). Nothing about the rate is recorded. | CODE |
| Timestamps | `t = time.monotonic() - t0` taken **after** `cap.read()` returns: in the reader thread when threaded (`:68-69`), in the processing loop when not (`:97`). This is arrival time at the application, not the camera's capture time. `CAP_PROP_POS_MSEC` and driver timestamps are not read. | CODE |
| Monotonic | The clock is monotonic and `StreamingRecognizer.push` refuses non-increasing `t`. All 8 sessions with `frames.csv` have strictly increasing `t`. | CODE; MEASURED |
| `processed_fps_median` and `capture_fps_median` | Both are `1/median(diff(frame_times))` over the **processed** frames (`s6_03:241-242`). `capture_fps_median` is mislabelled (the code comment admits it). | CODE |
| `input_diagnostics.loop_ms_median` | `median(diff(t))` of capture timestamps (`s6_03:217`). This is the processed-frame interval, **not** the loop or processing time. | CODE |
| `camera_fps_measured` | `captured / frame_times[-1]` (`s6_03:232-233`), threaded only. | CODE |

### 2.2 Bias in `camera_fps_measured` (MEASURED)

The formula has three systematic errors:
1. The denominator starts at `t0`, before the camera has warmed up. The first frame arrives 0.53–1.23 s after `t0`.
2. The numerator includes 1–2 frames captured after the last processed frame (`captured − frames − dropped` = 1–2 in every threaded session).
3. It is `n / t`, not `(n − 1) / span`.

| Session | Recorded `camera_fps_measured` | (captured − 1) / processed span | (processed − 1) / span | 1 / median gap | First frame `t` |
|---|---|---|---|---|---|
| S3 `084115` | 30.003 | 30.100 | 29.930 | 29.807 | 0.604 s |
| S4 `045903` | 29.974 | 30.093 | 29.866 | 29.900 | 0.699 s |
| 5a `063535` | 29.676 | 29.801 | 29.432 | 29.972 | 0.604 s |
| 5b `063812` | 30.005 | 30.133 | 29.850 | 29.960 | 0.608 s |
| 5c-1 `064102` | 29.852 | 30.117 | 29.901 | 30.002 | **1.228 s** |
| 5c-2 `064353` | 30.003 | 30.113 | 29.958 | 29.762 | 0.531 s |
| 5d `064645` | 24.007 | 24.103 | 23.970 | 23.873 | 0.581 s |
| S2 `075328` (unthreaded) | — | — | 14.923 | 15.009 | 0.011 s |

**Findings:**
- **Bias size:** small, but up to −0.9% (5c-1). It grows with camera warm-up time, so it is not constant across sessions.
- **Mean vs median:** `camera_fps_measured` is a session **mean** and `processed_fps_median` a **median**. They are not comparable. In 5a, "camera" 29.68 is below "processed" 29.97, which is impossible for the true rates and comes only from mixing statistics.
- **Hidden capture gaps:** neither field shows gaps in camera delivery. A mean over 135 s hides 1–3% of missing frames (§3).
- **Unthreaded sessions:** there is no capture-rate estimate (`captured` is never incremented on the unthreaded path: CODE, `evaluation.py:46`, `:91-98`). Today's `s6_03` would therefore record `camera_frames_captured: 0` for an unthreaded session. The only saved unthreaded sessions predate that field (S2 has no `camera_frames_captured` key: MEASURED).

### 2.3 Are capture and processing conflated?

- **Threaded:** the two rates are separable in principle: reader-thread arrivals vs frames returned. But only the aggregate `captured` count is kept. Per-frame arrival times of **skipped** frames are discarded (`evaluation.py:76` overwrites `_latest`). CODE.
- **Unthreaded:** the two rates are the same thing by construction: the loop blocks in `cap.read()`. CODE.
- **Hypothesis:** at 30 fps with 28 ms MediaPipe, the processed rate equals the camera rate within about 1% (MEASURED: `(processed − 1)/span` vs `(captured − 1)/span`, differences of 0.17–0.37 fps), so the conflation has not distorted the published numbers much. It will matter for slower devices or browser capture.

---

## 3. Dropped-frame observability problems

| # | Finding | Label |
|---|---|---|
| D1 | **Frames carry no sequence number in any saved file.** The threaded reader keeps a sequence number internally (`_latest = (frame, t, seq)`, `evaluation.py:60, 76`), but `read()` returns only `(ok, rgb, t)`. `frames.csv` columns: `t, read_wait_ms, mediapipe_ms, pose, left_hand, right_hand, shoulder_dx, phase`. | CODE; MEASURED (schema) |
| D2 | **`dropped_frames` counts only processing-induced overwrites**: a frame replaced by a newer one before the loop read it. Frames the **camera never delivered** (driver or exposure gaps) cannot be seen in this count. | CODE |
| D3 | **The two kinds of loss disagree, in both directions.** Timestamp-gap analysis (a gap of k × median interval implies k − 1 missing frames) against `dropped_frames`: S3 16 vs 28, S4 19 vs 36, 5a 86 vs 48, 5b **105 vs 36**, 5c-1 **112 vs 28**, 5c-2 5 vs 19, 5d 6 vs 17. | MEASURED |
| D4 | **Interpretation of D3:** large gap totals with few overwrites (5b, 5c-1: 101–109 gaps over 50 ms) suggest the camera itself stalled; more overwrites than gaps (S3, S4, 5c-2) suggest frames arriving in bursts that the reader collapsed without a visible gap. Either way, one aggregate counter cannot tell drops from processing delay. | HYPOTHESIS (no per-frame data to confirm) |
| D5 | **Unthreaded capture makes drops unobservable.** S2 records `dropped_frames: null`. The two older unthreaded sessions (`071544`, `071836`) record **`0`** where unobservable was meant (an earlier code version), which reads as "no drops". | CODE; MEASURED |
| D6 | **Drops are invisible to preprocessing.** Frames with a hand on both sides of a gap are interpolated across the time gap (see the live inference audit §2.1). A per-frame sequence number would be the only way to mark them. | CODE (from the earlier audit) |
| D7 | **`read_wait_ms`** (time blocked waiting for a new frame) is the only per-frame signal that separates "processing-bound" (≈0 ms) from "camera-bound" (> 0) loops. It is logged but not summarised beyond the median. | CODE |
| D8 | **`VideoReplaySource.dropped`** counts frames skipped because they were already due. It is reported under the same `dropped_frames` key as the camera count, with a different meaning. | CODE |

**How to record drops without affecting inference** (PROPOSED): keep everything on the capture side, without touching `StreamingRecognizer`.
- `read()` gains an optional richer return (or a `last_frame_info` attribute) with `seq`, `t_arrival`, `skipped_before` (seq gaps since the last returned frame) and `queue_wait_ms`.
- `s6_03` writes these per frame into `frames.csv`.
- The recognizer still receives exactly `(t, coords, observed, pose_vis)`, so the events are unchanged. A replay-parity test proves it (§8).

---

## 4. Prediction-event and scoring problems

### 4.1 Where each event category originates and how it is persisted

| Category | Origin (CODE) | Persisted live (`events.jsonl` / `attempts.csv`) | Persisted in `s6_05` replay |
|---|---|---|---|
| Raw model prediction | `rec.predict_raw` (`recognizer.py:270`) → `Prediction(status ok\|rejected, label, confidence, top_k)` | `status`, `label`, `confidence`, `top_k` (after the filter: an `ok` that fails the threshold becomes `low_confidence`, and the raw `ok` status is lost) | same |
| Accepted segment | `pred.status == "ok"` | `status: ok` | same |
| Rejected segment | `predict_raw` returns `rejected` with the training reason | `status: rejected`, `reason` | same |
| Low-confidence | `ConfidenceFilter` | `status: low_confidence`, `reason` | same |
| **Suppressed** (cooldown) | `_finalize` `suppressed = …` (`:272-274`) | **Not written to live `events.jsonl`** (no `suppressed` key in any of the 14 live sessions). It can be inferred only from `status == ok` with `emitted == null` when smoothing is off. | `suppressed` written |
| Emitted | `emitted = None if suppressed else smoother.update(pred)` (`:274`) | `emitted` | same |
| Correct / incorrect emitted | Not computed live. `attempt_row` compares `prediction.label` (`evaluation.py:228-229, 264-266`) | `outcome` (from the prediction, not the emission) | same |
| Missed sign | `attempt_row`: no post-GO non-suppressed event → `"missed"`, reason `"no segment detected"` | `outcome: missed` | same |
| Orphan / early (WAIT) / pre-GO | `assign_events`, `attempt_row` | counts, plus `early_labels` and `pre_go_labels` | same |

**Each `SignEvent` lacks:**
- a segment or event id;
- the frame range (first and last frame index or sequence number);
- the processing time of the segment;
- the threshold, cooldown gap and smoother state that decided `emitted`;
- whether `emitted` is None because of suppression, low confidence or the smoother.

CODE.

### 4.2 Scoring problems

| # | Finding | Label |
|---|---|---|
| S1 | **Live scoring uses the prediction, not the emission.** With smoothing on, a "correct" live outcome can be an answer the user never saw (the earlier audit measured smoothing 3,2 at 8/92 by emission). With the defaults, the two agree only because the smoother is pass-through. | CODE |
| S2 | **`duplicates` counts rejected and low-confidence segments.** `duplicates = len(post) − 1` over every non-suppressed post-GO event (`evaluation.py:241-245`), whatever its status. The emission scorer counts emitted labels only. On 5c-1 (rescored now, cooldown 0): **3 attempts with duplicates by `attempt_row` vs 2 by emission**. | CODE; MEASURED |
| S3 | **The answer is the first post-GO segment even if it was rejected or low-confidence.** A later accepted, emitted segment in the same attempt is not used, and the attempt is scored `rejected` or `low_confidence`. The emission scorer takes the first *emitted* label. They agree on the core set today (0 live answers with status rejected; 2 rejected events in the 6 core sessions, neither first post-GO). | CODE; MEASURED |
| S4 | **"Missed" conflates two cases:** "no segment at all" and "every post-GO segment was suppressed". Both get `reason: "no segment detected"`. With the 0.5 s cooldown live, a suppressed attempt (like S2 attempt 10 in the Phase A replay) would be reported as no segment. | CODE; MEASURED (Phase A replay) |
| S5 | **Stored `attempts.csv` depends on the scorer version, and the version is not recorded.** S3's stored file was scored before `run_start_s` existed: **1 attempt with duplicates as stored vs 9 when rescored with today's `attempt_row`, and 1 answer differs**. The other 5 core sessions agree. | MEASURED |
| S6 | **Live and replay emission times are defined differently.** Live `emitted_at_s = source.now()` after `push` returns, so it includes inference. Replay uses the closing frame's `t`. Delay metrics differ by about 40 ms (live audit §4.2); `s6_05` notes this in its summary. | CODE; MEASURED |
| S7 | **Summary fields mix scopes.** `accuracy_all_attempts` divides by all attempts, including excluded ones (signed during WAIT), while the published figures use core-valid attempts from the manifest. Exclusion is decided later by `e0_02`, not at scoring time. | CODE |
| S8 | **Schema drift without a version field.** Live sessions have three event schemas (no `first_hand_s`, then `first_hand_s` and `run_start_s` from S4), `attempts.csv` has 15, 23 or 31 columns, and `summary.json` has 28, 34 or 43 keys. No `schema_version`, git commit, config hash or model hash is recorded. The model is identified by `model_dir` only, and that path is mutable (`models/` was re-promoted on 2026-11-14). All recorded camera sessions used `models/candidates/…_s3`, which was not changed. | MEASURED |
| S9 | **`summary.md` interpolates the description in its header** from `real_world`. A replayed session is clearly marked `SIMULATION`, which is correct. | CODE (no problem) |

### 4.3 Target definitions (PROPOSED)

The **segment** is the unit of evaluation:

| Term | Definition |
|---|---|
| Raw prediction | `predict_raw` output before any filter: `raw_status ∈ {ok, rejected}`, `raw_label`, `raw_confidence`, `top_k` |
| Accepted segment | `raw_status == ok` |
| Rejected segment | `raw_status == rejected`, with `reject_reason` |
| Low-confidence | accepted, and `confidence < threshold` |
| Suppressed | accepted or low-confidence, and inside the cooldown (`cooldown_gap_s < cooldown_s`) |
| Emitted | `emitted is not None`, with `emit_block_reason ∈ {null, rejected, low_confidence, suppressed, smoother}` explaining a None |

Then, per **attempt** (strict GO rule):

| Term | Definition |
|---|---|
| Answer | The first **emitted** label among segments whose signing started at or after GO |
| Correct emitted | answer == expected |
| Incorrect emitted | answer ≠ expected |
| Duplicate emissions | further emitted labels in the attempt |
| Missed, no segment | no post-GO segment at all |
| Missed, not emitted | post-GO segments exist, but none was emitted; broken down by block reason |
| Raw correct | first post-GO accepted raw label == expected (a diagnostic, kept separate from what the user sees) |

---

## 5. Replay reproducibility gaps

| # | Gap | Label |
|---|---|---|
| R1 | The audit and Phase A analyses lived in session scratch directories and are not in the repository: decimation replay, per-segment tables, old-vs-new code comparison, the fps and drop analyses in this report. | CODE (repository content) |
| R2 | **`s6_05` writes inside the historical session folder** (`<session>/replay_<tag>/`, `mkdir(exist_ok=True)`), so it can overwrite an earlier replay with the same tag. 7 such subfolders exist. | CODE; MEASURED |
| R3 | **Replays do not verify their inputs.** `s6_05.replay` loads `landmarks.npz` and the model at the recorded `model_dir` without checking the hashes recorded in `reports/e0/webcam_replay_set/summary.json` or a model hash. | CODE |
| R4 | **The replay outputs record no code version** (git commit, dirty flag), config hash or model hash. | CODE |
| R5 | **The grace window differs between tools.** `s6_03`: `min(ready_s/2, 1.5)`. `s6_05`: `min(median(start − ready_start)/2, 1.5)`. `pp_01` and `paper_04`: a fixed 1.5. They are equal on the recorded sessions (ready 3 s plus gate), but a different `--ready-s` would make them differ. | CODE |
| R6 | **Two scorers** (`attempt_row` and `pp_01.score_attempt`) with different duplicate and answer rules (§4.2 S2, S3). Published numbers come from the emission scorer; live `summary.json` comes from the other. | CODE; MEASURED |
| R7 | **Core membership and exclusions are spread across files:** core sessions in `e0_02.SESSIONS`, attempt exclusions in `manifest.csv`. There is no single loader, and each analysis re-implements the join. | CODE |
| R8 | **What is reproducible today:** at the recorded settings, all 8 sessions with landmarks reproduce their live events exactly (the live audit, Phase A §11.3; tests `test_session2_replay_reproduces_live_events` and `test_session3_replay_parity_and_rescoring`). The landmarks are intact (8/8 hashes match). The recorded settings are in each `summary.json`. | MEASURED |

**Scripts worth preserving** (PROPOSED), as repository scripts that write only to a new `--out` folder:

| Script | Content | Source |
|---|---|---|
| `ev_01_replay_compare.py` | Replays the frozen set under named configurations (settings overrides, and optionally a recognizer from another git revision). Writes per-segment and per-attempt tables and a summary per configuration, plus a diff between configurations. This generalises the Phase A comparison and `pp_01`. | Phase A scratch `compare_cooldown.py` |
| `ev_02_decimation_replay.py` | Removes frames to imitate 24, 20 and 15 fps capture (all phases) and reports rejection and answer changes | Live inference audit §2.3 (scratch) |
| `ev_03_capture_diagnostics.py` | Per-session capture statistics from `frames.csv` (and from the new fields, once they exist): unbiased rates, gap histogram, implied missing frames, overwrite counts, `read_wait` distribution | This audit §2–3 (scratch) |

---

## 6. Recommended instrumentation design (PROPOSED)

**Principle:** observe, do not alter. The recognizer's inputs and outputs stay bit-identical. Every new field is written by the capture loop or the evaluation layer, and a replay-parity test guards this.

1. **Capture layer** (`CameraSource`, `VideoReplaySource`):
   - Each returned frame carries a `FrameInfo`:
     - `seq`: the camera's sequence number (threaded: the reader counter; unthreaded: a local counter);
     - `t_arrival`: what is today's `t`;
     - `skipped_before = seq − prev_seq − 1`: overwrites;
     - `queue_wait_ms`;
     - `t_driver_ms`: optional `CAP_PROP_POS_MSEC`, recorded raw for later validation; whether it is meaningful on macOS AVFoundation is a HYPOTHESIS.
   - `read()` keeps its 3-tuple; `FrameInfo` comes from a new `read_info()` method, or from an attribute updated on each `read()`, so existing callers and tests are unaffected.
   - Unthreaded `captured` is counted, and `dropped` stays `None` (unobservable). It is never `0`.
2. **Loop timing** (`s6_03.step`): per frame, record `t_proc_start` and `t_proc_end` (monotonic, same origin), `mediapipe_ms`, `recognizer_ms` (the `push` duration) and `preview_ms`. This separates processing delay (loop time > camera period) from camera gaps.
3. **Session-level rates**, each named for exactly what it measures:
   - `camera_arrival_fps = (captured − 1) / (t_arrival_last_captured − t_arrival_first)`, counting only up to the last *processed* frame's seq;
   - `processed_fps = (n − 1) / span`, with the median-interval value kept as `processed_fps_median_interval`;
   - `camera_gap_frames_implied` (from arrival gaps);
   - `overwritten_frames` (sum of `skipped_before`).
   - Deprecated fields are still written for one schema version, with a `deprecated_fields` list: `capture_fps_median`, `camera_fps_measured`, `loop_ms_median`.
4. **Recognizer observation without behaviour change:** add read-only fields to `SignEvent`, computed from values `_finalize` already has:
   - `segment_id` (a running counter);
   - `raw_status` (before the filter);
   - `cooldown_gap_s`;
   - `emit_block_reason`;
   - `first_frame_index` and `last_frame_index` (positions in the pushed stream);
   - `classify_ms`.

   No decision logic changes. A frozen-replay parity test asserts identical `prediction` and `emitted` sequences before and after.
5. **One scorer:** move `pp_01.score_attempt` semantics into `evaluation.py` as `score_attempt_emitted`, used by `s6_03`, `s6_05` and all analyses. Keep `attempt_row` output columns as `raw_*` diagnostics, and keep the old columns under a `legacy_v3_*` prefix for one version.
6. **Provenance block** in every `summary.json`, replay output and analysis output:
   - `schema_version`;
   - `git_commit` and `git_dirty`;
   - SHA-256 of `configs/inference.yaml`, step2 and step3 configs;
   - model checkpoint SHA-256 and `experiment_id`;
   - input `landmarks.npz` SHA-256 (replays);
   - `scorer_version`;
   - `grace_s`;
   - `created_utc`.
7. **Replay harness rules:** replays never write inside a session folder; `--out` must be new or empty, as `pp_01` already enforces. They verify landmark hashes against the replay-set summary and refuse on mismatch. They load core and exclusion membership from one function (`evaluation.load_replay_set()`).

---

## 7. Proposed event schema and metadata fields (PROPOSED, `schema_version: 4`)

Versions 1–3 are the existing, unversioned generations (§4.2 S8). Readers treat a missing `schema_version` as ≤ 3.

### 7.1 `frames.csv` (one row per processed frame)

| Column | Type | Meaning |
|---|---|---|
| `frame_index` | int | position in the processed stream (0…n−1) |
| `seq` | int | camera sequence number (threaded: reader counter; unthreaded: local counter) |
| `skipped_before` | int \| empty | frames overwritten since the previous processed frame; empty if unobservable |
| `t` | float s | arrival time (unchanged meaning; this is what the recognizer receives) |
| `t_driver_ms` | float \| empty | `CAP_PROP_POS_MSEC` as reported (unvalidated) |
| `t_proc_start`, `t_proc_end` | float s | loop timing on the same clock |
| `read_wait_ms`, `mediapipe_ms`, `recognizer_ms`, `preview_ms` | float | stage times |
| `pose`, `left_hand`, `right_hand`, `shoulder_dx`, `phase` | — | unchanged |
| `segment_id` | int \| empty | id of the open segment this frame belongs to, if any |

### 7.2 `events.jsonl` (one line per closed segment)

Existing keys are kept with unchanged meaning: `emitted_at_s`, `start_s`, `first_hand_s`, `run_start_s`, `end_s`, `last_hand_s`, `frames`, `forced`, `status`, `label`, `confidence`, `reason`, `emitted`, `top_k`.

Added keys:

| Key | Meaning |
|---|---|
| `schema_version` | 4 |
| `segment_id` | running counter, unique in the session |
| `raw_status` | `ok` \| `rejected` before the confidence filter |
| `suppressed` | bool (today written only by `s6_05`) |
| `cooldown_gap_s` | `first_hand − previous accepted segment end`, or null |
| `emit_block_reason` | null \| `rejected` \| `low_confidence` \| `suppressed` \| `smoother` |
| `first_frame_index`, `last_frame_index` (and `first_seq`, `last_seq` when live) | link to `frames.csv` |
| `classify_ms` | time spent in `predict_raw` |
| `emitted_at_kind` | `live_wall_clock` \| `replay_closing_frame` |

### 7.3 `attempts.csv` (one row per attempt)

| Group | Columns |
|---|---|
| Identity | `attempt`, `expected`, `ready_start_s`, `start_s`, `end_s`, `go_gate_wait_s`, `hands_down_at_go`, `hand_visible_fraction`, `excluded` (reason or empty, decided by objective rules at scoring time with the same rules as `e0_02`) |
| User-facing (emission) | `answer`, `answer_segment_id`, `outcome ∈ {correct, wrong, missed_no_segment, missed_not_emitted, pre_go_only}`, `not_emitted_reasons` (counts by block reason), `duplicate_emissions`, `delay_s`, `answer_confidence`, `answer_in_top5` |
| Raw diagnostic | `raw_answer`, `raw_status`, `raw_outcome`, `raw_in_top5`, `segments_after_go`, `rejected_after_go`, `low_confidence_after_go`, `suppressed_after_go`, `forced_cut` |
| Context | `pre_go_events`, `pre_go_labels`, `early_events`, `early_labels` |
| Legacy (one version only) | `legacy_v3_outcome`, `legacy_v3_predicted`, `legacy_v3_duplicates` |

### 7.4 `summary.json` additions

| Key | Content |
|---|---|
| `schema_version`, `scorer_version` | — |
| `provenance` | §6 item 6 |
| `capture` | `requested`, `reported_fps`, `threaded`, `captured`, `camera_arrival_fps`, `processed_fps`, `processed_fps_median_interval`, `overwritten_frames` (null when unobservable), `camera_gap_frames_implied`, `gaps_over_1_5x_period`, `read_wait_ms` {median, p95, share > 1 ms}, `loop_ms` {median, p95} from `t_proc_end − t_proc_start`, `warmup_s` (first arrival − t0) |
| `scoring` | `grace_s`, `rule`, `denominators` {attempts, core_valid}, and the user-facing and raw metrics side by side |
| `deprecated_fields` | `["capture_fps_median", "camera_fps_measured", "input_diagnostics.loop_ms_median"]` |

---

## 8. Tests required for each proposed change

| Change | Tests (write first; each should fail or be absent today) |
|---|---|
| FrameInfo, sequence numbers (§6.1) | Fake threaded capture with a known delivery schedule and a slow consumer: `seq` strictly increasing; `skipped_before` sums to `dropped`; `captured − 1 − Σ(skipped_before) − (frames − 1) ≥ 0` and equals the frames read after the last return. Fake unthreaded capture: `captured` equals frames read, `dropped is None`, `skipped_before` empty. `read()` still returns a 3-tuple (existing tests unchanged). |
| Unbiased rates (§6.3) | Synthetic arrival times with a 1 s warm-up and known 30 fps and 24 fps: `camera_arrival_fps` within 0.1% of the truth; old `camera_fps_measured` shows the warm-up bias (documents the bug). Known gaps produce the exact `camera_gap_frames_implied`. |
| Loop timing (§6.2) | With an injected clock, `t_proc_start ≤ t_proc_end`, the stage times add up within tolerance, and `loop_ms` is not derived from `t`. |
| Recognizer observation fields (§6.4) | **Behaviour parity (gate):** replay of all 8 sessions gives `prediction` and `emitted` sequences identical to `be385dd` at recorded settings and at cooldown 0.5. Unit tests: `segment_id` increments; `raw_status` is `ok` for a low-confidence event; `emit_block_reason` is correct for rejected, low-confidence, suppressed (cooldown) and smoother cases; `cooldown_gap_s` matches the Phase A timestamp test's exact gaps; the frame indices cover exactly `frames` positions. |
| Unified emission scorer (§6.5) | A synthetic attempt table with a known mix: correct, wrong, rejected-then-accepted, suppressed-only, smoother-blocked, pre-GO-only, a duplicate emission and a rejected "duplicate". Exact counts for every §4.3 category. A regression test reproduces `reports/paper/postprocessing/summary_by_setting.csv` (37/92, 14 → 0). Legacy columns equal today's `attempt_row` output on the same input. |
| Provenance (§6.6) | A summary contains the git commit, dirty flag and all hashes; the hash of a known file matches; a missing git binary yields null, not a crash. |
| Replay harness (§6.7, §5) | Refuses a non-empty `--out`; refuses when a `landmarks.npz` hash differs from the replay-set summary; never writes under `reports/step6/webcam_eval/`; with no overrides reproduces recorded events for every session; the Phase A comparison (old vs new) reproduces 37/92, 14 → 0 duplicates and the S2 13/20 answered. |
| Schema reading | Readers load v1–v3 files (no `schema_version`, missing keys) and v4 files; tests use fixture copies of real headers, not the private data. |

---

## 9. Compatibility risks for existing session data

| Risk | Mitigation |
|---|---|
| Existing sessions cannot be back-filled with sequence numbers, loop timing or `raw_status`. | Mark them `schema_version ≤ 3`; analyses report those fields as unavailable. Never synthesise them. |
| Changing `attempt_row` would make today's stored `attempts.csv` disagree with re-scoring (already true for S3, §4.2 S5). | Keep the stored files unchanged. A rescoring tool writes to a new folder with `scorer_version`. Published figures keep citing the emission scorer, whose numbers do not change. |
| Renaming `capture_fps_median` / `camera_fps_measured` breaks readers (`paper_*`, `e0_02`, `s6_03` summary.md). | Write the old and new fields for one schema version, and list them under `deprecated_fields`. |
| New `SignEvent` fields could change equality or serialisation used in tests (`matches_recorded` compares selected keys only). | Add fields with defaults at the end of the dataclass. Parity tests stay key-selective. |
| `frames.csv` with a new column order breaks positional readers. | All current readers use column names (CODE: pandas). Append the new columns at the end. |
| Moving `s6_05` outputs out of session folders changes the paths that reports cite (`replay_default`, `replay_cooldown1`). | Leave the 7 existing subfolders in place as historical outputs; only new replays go to `--out`. |
| Private data: richer `frames.csv` still has no images or landmarks. `landmarks.npz` stays opt-in. | No new personal data. The storage proposal §2.3 still applies. |
| Overhead of per-frame timing in the 33 ms loop | A few `perf_counter` calls (microseconds each). Measure `loop_ms` before and after on a replay source. HYPOTHESIS: negligible. |

---

## 10. Prioritised implementation plan (PROPOSED; each step needs approval)

| Step | Work | Depends on | Behaviour change | Exit criterion |
|---|---|---|---|---|
| **B1 (P1)** | Behaviour-parity gate: a test that replays the 8 sessions and pins the `prediction` and `emitted` sequences at recorded settings and at the 0.5 s cooldown (skips without private data), plus a source-only fixture version | — | none | Passes on `be385dd`; used by every later step |
| **B2 (P1)** | Unified emission scorer in `evaluation.py` with the §4.3 categories and `excluded` at scoring time; `pp_01` and `s6_05` use it; legacy columns kept | B1 | Scoring only (recognition unchanged) | Reproduces `summary_by_setting.csv` exactly; synthetic category test passes |
| **B3 (P1)** | Read-only `SignEvent` observation fields and `events.jsonl` v4 (`suppressed`, `raw_status`, `emit_block_reason`, `segment_id`, `cooldown_gap_s`, frame indices, `classify_ms`) | B1 | none (B1 parity) | B1 parity and new unit tests pass |
| **B4 (P1)** | Replay harness `ev_01_replay_compare.py` with hash verification, the provenance block, `--out` only, and config/revision comparison. Re-run the Phase A comparison through it | B2, B3 | none | Reproduces 37/92, 14 → 0, S2 13/20 |
| **B5 (P2)** | Capture instrumentation: `FrameInfo`, sequence numbers, loop timing, unbiased rate fields, deprecated aliases (`CameraSource`, `VideoReplaySource`, `s6_03`) | B1 | none (fake-capture tests; replay parity) | Fake-capture tests pass; one short simulated session (`--video`) shows the v4 schema |
| **B6 (P2)** | `ev_03_capture_diagnostics.py` (works on v1–v4 `frames.csv`) and `ev_02_decimation_replay.py` | B4, B5 | none | Reproduces the §2–3 tables of this report and the decimation table of the live audit §2.3 |
| **B7 (P3)** | `s6_01`: optional session log using the same schema (threaded capture itself is R3 of the live audit, kept separate) | B5 | none | Fake-capture test |
| **B8 (P3)** | Docs: an evaluation README with the schema, metric definitions and the replay workflow | B2–B6 | none | — |

**Not in Phase B:** capture-behaviour changes (threaded `s6_01`, R3), segmentation changes (R4), contract changes (R6), retraining, FastAPI and WebRTC.

**Reproducible workflow after B4** (PROPOSED):
1. Freeze the evaluation set: `reports/e0/webcam_replay_set/` with its landmark hashes; core and exclusions from one loader.
2. For any change: `ev_01_replay_compare.py --config baseline --config candidate --out reports/<phase>/replay_<date>/` (a new folder). It verifies hashes, records provenance and writes per-segment, per-attempt and summary tables with a diff.
3. The parity gate (B1) must pass for changes that claim no behaviour change. Behaviour changes report the full §4.3 table: user-facing and raw, core and non-core separately.
4. New live sessions are recorded with `--save-landmarks` and schema v4, and added to the replay set only through `e0_02`-style rules, with the hashes recorded.

---

## 11. Implementation update — 2026-11-15: B2 canonical emission scorer

Status: implemented in the working tree on top of `be385dd`, **not committed**. Recognition behaviour is unchanged: the B1 gate passes, and B1 and `pp_01` outputs regenerate byte-identically.

### 11.1 Where the previous scorers diverged

| Scorer | Used by | Answer | Duplicates | "No answer" |
|---|---|---|---|---|
| `attempt_row` + `summarize` (v3) | `s6_03`, `s6_05`, `e0_02`, `s6_06` | first non-suppressed post-GO segment, **any status**; scored on `prediction.label` | every further non-suppressed post-GO segment, **including rejected** | `missed` (no segment *or* all suppressed), `pre_go_only`, `rejected`, `low_confidence` |
| `pp_01.score_attempt` | `pp_01`, B1 `ev_00`, the Phase A replay test | first **emitted** post-GO label | further emitted labels | `no_segment` = no *post-GO* segment (includes pre-GO-only) |
| inline emission rule | `paper_04`, `ev_00` segment roles | first emitted post-GO label | — | — |

### 11.2 Canonical rules (`asl.inference.evaluation`, `SCORER_VERSION = 4`)

- **Matching:** `assign_events`, unchanged. Each event goes to at most one attempt, or is an orphan or a WAIT-phase (early) event, so no prediction is counted twice.
- **Candidates:** an attempt's events whose signing started at or after GO (strict rule), in emission order.
- **Answer** (`answer_event`): the first candidate with `emitted is not None`.
- **Outcome**, exactly one per attempt (`OUTCOMES`):

| Outcome | Condition |
|---|---|
| `correct` | answer == expected |
| `incorrect` | answer ≠ expected |
| `missed_not_emitted` | candidates exist but none was emitted. `not_emitted_reasons` counts `rejected`, `low_confidence`, `suppressed` and `smoother`, in the recognizer's decision order. |
| `missed_pre_go_only` | the attempt's only segments started before GO (scored as not answered under the strict rule) |
| `missed_no_segment` | no segment attached to the attempt |

- **Further fields:**
  - `duplicate_emissions` = emitted candidates − 1. Rejected, low-confidence, suppressed and smoother-blocked segments never count as duplicates.
  - **Raw diagnostic, separate from the score:** `raw_answer` (first candidate accepted by the training rules, emitted or not), `raw_correct`, `raw_in_top5`, `raw_status_first_after_go`, `raw_differs_from_answer`.
  - **Legacy:** `legacy_v3_outcome`, `legacy_v3_predicted`, `legacy_v3_duplicates`.
- **`summarize_scored`:** every rate is given as `{numerator, denominator, value}`:
  - `accuracy` = correct / attempts;
  - `coverage` = answered / attempts;
  - `precision_when_answered` = correct / answered;
  - `top5_when_answered`;
  - raw accuracy and top-5 over all attempts.

  The outcome counts must add up to the number of attempts, or it raises an error.

**Call sites:**
- `s6_03` and `s6_05` now write `score_attempt` rows and `summarize_scored` summaries.
- `pp_01.score_attempt` and `ev_00` delegate to the canonical scorer, keeping their historical column names and values.
- `attempt_row` and `summarize` stay unchanged as the documented legacy v3 view, because the frozen experiment generators `e0_02` and `s6_06` select the answer segment's landmarks through them.
- `paper_*` scripts were not changed.

**Changed definitions:**
- `outcome` values renamed: `wrong` → `incorrect`, `pre_go_only` → `missed_pre_go_only`.
- `missed` is split into `missed_no_segment` and `missed_not_emitted`.
- `rejected` and `low_confidence` are no longer outcomes; they are `not_emitted_reasons`, or the answer comes from a later emitted segment.
- `duplicates` → `duplicate_emissions` (emitted only).
- The summary's `accuracy_all_attempts` → `accuracy`, and `accuracy_when_answered` → `precision_when_answered`.

### 11.3 Before / after on the 8 recordings (offline replay)

Correct and incorrect answers are **identical** under v3 and v4 in every scope and configuration:

| Scope | Recorded settings | Live default |
|---|---|---|
| Core-valid | 37/92 and 55/92 | 37/92 and 55/92 |
| Core sessions | 43/104 and 61/104 | 43/104 and 61/104 |
| All 8 | 56/140 and 78/140 | 56/140 and 77/140 |

| Configuration, scope | Attempts with duplicates v3 → v4 | Other differences |
|---|---|---|
| recorded, core-valid (92) | 16 → **14** | none |
| recorded, core sessions (104) | 19 → **17** | none |
| recorded, all 8 (140) | 25 → **19** | 6 `pre_go_only` → `missed_pre_go_only` (rename; S2 attempts 4–8 and 15) |
| live_default, core-valid / core | 0 → 0 | none |
| live_default, all 8 | 0 → 0 | S2 attempt 10: v3 `pre_go_only` → v4 **`missed_not_emitted` (suppressed)**; 6 renames as above |

**Causes:**
1. **The 6 attempts with fewer duplicates** (S2 2, 9, 12, 17; S3 14; 5c-1 13) each had a *rejected* segment after the emitted answer. v3 counted it as a duplicate; nothing was shown to the user. 14/92 is the number published from `pp_01`; the 16/92 that v3 would give was never published.
2. **S2 attempt 10:** its only post-GO segment was suppressed by the 0.5 s cooldown (the Phase A caveat). v3 drops suppressed events before scoring and then saw only the pre-GO segment. v4 reports the post-GO segment and the reason it was not shown.

**Naming caveat in the frozen B1 baseline (not changed):** `metrics.json: …attempts.not_answered_no_segment` and the README's "6 (no segment)" use the `pp_01` meaning (no *post-GO* segment). Under the canonical outcomes all 6 are `missed_pre_go_only`, and `missed_no_segment` is 0 in all 8 recordings. The B1 numbers themselves are correct and unchanged.

### 11.4 Limitations that B3 must address

- **Live `events.jsonl` has no `suppressed` key.** Scoring inside `s6_03` uses the in-memory events and is correct. But rescoring a post-Phase-A live session (cooldown 0.5) **from `events.jsonl` alone** would classify a suppressed segment as `smoother`, since both have `status: ok, emitted: null`. Sessions recorded before Phase A had cooldown 0, so they are unaffected. B3 must write `suppressed`, `raw_status` and `emit_block_reason`.
- **One reason per segment.** A low-confidence segment that was also inside the cooldown is reported as `low_confidence`. Suppression is not recorded separately unless `suppressed` is read directly (`suppressed_after_go` counts it). B3's `emit_block_reason` and `cooldown_gap_s` would make this explicit.
- **`raw_status` is inferred** (`low_confidence` implies raw `ok`). B3 records it directly.
- **Exclusions are not decided at scoring time.** Core-valid membership still comes from the replay-set manifest (`e0_02`), not from `score_attempt`.
- **Compatibility:** `e0_02` (`live_outcome`, `predicted`) and `paper_01` / `paper_03` (`outcomes["missed"]`, `attempts_with_duplicates`) read **historical v3** `attempts.csv` / `summary.json` files. Pointed at a future v4 session, they would need the `legacy_v3_*` columns or a reader update. Every row and summary now carries `scorer_version`.

---

## 12. Implementation update — 2026-11-15: B3 SignEvent observation fields and event schema v4

Status: implemented in the working tree on top of `be385dd`, **not committed**. This is an instrumentation and schema change only: B1 passes, and the regenerated B1 baseline is byte-identical.

### 12.1 Where each field is captured

Every decision is made once, in `StreamingRecognizer._finalize`, and the new fields are recorded there, at the point of decision:

| Field | Meaning |
|---|---|
| `segment_id` | 0-based count of segments closed by this recognizer; equals the B1 `seg_index` on all 388 baseline segments |
| `raw_status` | `predict_raw` status **before** the confidence filter: `ok` or `rejected` |
| `cooldown_gap_s` | `first_hand_s` minus the last frame of the previous non-rejected segment: exactly the value the cooldown rule compares. Computed even when cooldown is 0; null for the first segment. |
| `suppressed` | the cooldown decision, as before. It can be **null only for events read from legacy records** that did not store it. |
| `emit_block_reason` | `emitted`, `rejected`, `low_confidence`, `cooldown_suppressed` or `smoother_withheld` |
| `block_conditions` | every condition that held (empty when emitted) |
| `first_frame_index`, `last_frame_index` | 0-based `push()` positions of the segment's first and last frame. The frames are contiguous, so `last − first + 1 = frames`. |
| `first_seq`, `last_seq` | capture sequence numbers, **only** if the caller passes `seq` to `push()` / `push_rgb()`; otherwise null. No caller passes them yet (B5). |
| `classify_ms` | wall time of `predict_raw` (preprocessing and model) |
| `close_reason` | `rest`, `forced_cut` or `flush` |

**Emission-block precedence** follows the recognizer's decision order:
1. the training rules (`rejected`);
2. the confidence filter (`low_confidence`);
3. the cooldown (`cooldown_suppressed`);
4. the smoother (`smoother_withheld`).

`emit_block_reason` is the first condition that held; `block_conditions` keeps all of them. The smoother is not consulted for a suppressed segment, so `smoother_withheld` can only hold for an accepted, unsuppressed one.

### 12.2 Event schema v4 (`src/asl/inference/events.py`)

- **Format:** one JSON object per segment.
  - All earlier keys keep their meaning: `emitted_at_s`, `start_s`, `first_hand_s`, `run_start_s`, `end_s`, `last_hand_s`, `frames`, `forced`, `status`, `label`, `confidence`, `reason`, `emitted`, `top_k`.
  - Added: `schema_version: 4`, the 12 observation keys above, and `emitted_at_kind`. Its values are `live_wall_clock` (s6_03: wall clock after `push` returned), `replay_closing_frame` (s6_05) or `stream_closing_frame`.
- **Writing:** `write_events` validates every record (`validate_record`), checking:
  - enumerations and the presence of every key;
  - an emitted event has reason `emitted` and no conditions;
  - a non-emitted event's reason is the first of its conditions;
  - `suppressed` agrees with `cooldown_suppressed`;
  - `close_reason` agrees with `forced`;
  - frame indices cover `frames`;
  - finite numbers.
- **Call sites:** `s6_03` and `s6_05` now write v4 and record `event_schema_version` and `emitted_at_kind` in `summary.json`. `s6_01` persists nothing and is unchanged.

**Reading:** `read_events` / `record_to_event` read every schema. Legacy generations are recognised from their keys:

| Generation | Recognised by | Where it occurs |
|---|---|---|
| v1 | no `first_hand_s` | sessions up to `075328`, `084115`, the simulations |
| v2 | `first_hand_s`, no `suppressed` | live sessions from `045903` |
| v3 | `suppressed` present | `s6_05` `replay_*` outputs |

Fields a legacy record did not store stay **null**, including `suppressed` (unknown) unless the record has the key. No v4 field is reconstructed, and historical files are never rewritten. All 21 historical `events.jsonl` files read successfully (schemas 1, 2 and 3 all present) with every v4 observation field null (test).

### 12.3 Canonical scorer (still one implementation: `evaluation.score_attempt`)

- **v4 events:** `not_emitted_reasons` uses the recognizer's `emit_block_reason` directly.
- **Legacy events:** only certain facts are used: the status (`rejected`, `low_confidence`) and an explicitly stored `suppressed`. An accepted, non-emitted event without a stored `suppressed` is **`unknown_legacy`**, never guessed as cooldown or smoother.
- **Reason vocabulary:** renamed to match the recognizer: `suppressed` → `cooldown_suppressed`, `smoother` → `smoother_withheld`.
- **New per-attempt fields:**
  - `uncertainties`: `signing_start_from_segment_start` (v1: the GO split uses `start_s`, which includes the pre-roll), `not_emitted_reason_unknown` and `suppression_not_recorded`;
  - `suppression_unknown_after_go`;
  - `suppressed_after_go` now counts only recorded `True` values.
- **Summary:** `attempts_with_uncertainty`.
- **Unchanged:** outcomes and correctness. Replay events are always fully observed, so B1 and `pp_01` outputs are unchanged.
- **Measured:** none of the 14 historical live sessions has an accepted, non-emitted event (all ran with cooldown 0 and smoothing off), so `unknown_legacy` does not occur in practice.

### 12.4 Validation

| Check | Result |
|---|---|
| `tests/test_events.py` (new) | 19 passed: every field on recognizer events; capture `seq` recorded only when given and never changing recognition; rejected, low-confidence, smoother-withheld, cooldown-suppressed and emitted cases; low_confidence + cooldown and rejected + cooldown combinations; flush; v4 round trip (record → event → identical record); validation rejecting 8 kinds of inconsistent record; null optional fields; legacy v1/v2/v3 records with no fabricated fields; all historical files read-only and readable; scorer on v4 and legacy events; no mutation of input events |
| `tests/test_scoring.py` (B2) | 14 passed (4 assertions renamed to the new reason vocabulary) |
| `tests/test_parity_gate.py` and `ev_00 check` | 19 passed; CLI exit 0, "no differences"; regenerated B1 `segments.csv`, `attempts.csv` and `metrics.json` byte-identical to the frozen baseline |
| Direct vs B1-derived fields, 388 segments (8 recordings × 2 configurations) | `raw_status`, `cooldown_gap_s` (±1e-9 s), `suppressed` and `segment_id` all identical: **0 mismatches** |
| v4 writing of all 388 replayed segments | 388 valid records; read back as schema 4 |
| `s6_03` smoke (synthetic blank clip, output in scratch) | `summary.json` records `event_schema_version: 4`, `emitted_at_kind: live_wall_clock`, `scorer_version: 4` |
| Full suite / strict default-model tests | **269 passed** / 3 passed |

**Revealed, not changed:** under the live default, all 7 rejected segments in the 8 recordings are also inside the cooldown (`block_conditions: [rejected, cooldown_suppressed]`). B1's `suppressed: 33` (all 8 sessions) is therefore 26 accepted continuations plus 7 rejected fragments. Since Phase A, rejected segments never move the cooldown timer, but they are still *marked* suppressed when they fall inside it. Whether reports should count them as "suppressed" is a reporting choice; recognition is unaffected.

### 12.5 Remaining observability limitations

- **No capture sequence numbers yet:** `first_seq` / `last_seq` stay null until B5 passes `seq`, and drops remain unobservable.
- **`classify_ms` is wall time** and varies between runs. It is excluded from parity comparisons.
- **Timestamp kinds differ:** `emitted_at_s` measures different things live and in replay; `emitted_at_kind` now says which. Live per-stage loop timing is B5.
- **`prediction.index` is not persisted** (nor was it before). Reading a record gives `index: None`; the label is authoritative.
- **Summary schema:** `summary.json` keys are not yet a validated schema, and the provenance block (git commit, hashes) is still B4's replay-harness scope.

---

## 13. Implementation update — 2026-11-15: B3 follow-up, cooldown condition vs actual suppression

Status: working tree on top of `be385dd`, **not committed**. Recognition and emission are unchanged, B1 passes, and the B1 and `pp_01` outputs regenerate byte-identically. No schema change was needed.

### 13.1 The problem

`StreamingRecognizer._finalize` evaluates the cooldown rule for **every** segment, rejected ones included (`suppressed = cooldown_s > 0 and gap < cooldown_s`). The flag `suppressed` therefore means *cooldown condition met*. A rejected segment inside the cooldown has `suppressed = true`, even though it could never have been emitted. Under the live default, all 7 rejected segments in the 8 recordings are like this.

### 13.2 Semantics

| Concept | Where | Meaning |
|---|---|---|
| Cooldown condition met | `suppressed` (stored, all schemas), `SignEvent.cooldown_condition_met`, the token `cooldown_suppressed` inside `block_conditions` | the segment started within `cooldown_s` of the previous non-rejected segment |
| Actual cooldown suppression | `emit_block_reason == "cooldown_suppressed"`, `SignEvent.cooldown_blocked` | the cooldown was the **decisive** reason for not emitting: the segment passed the training rules and the confidence filter and fell inside the cooldown |
| Rejected for another reason | `emit_block_reason` = `rejected` or `low_confidence` | that earlier decision blocked it; `block_conditions` still lists `cooldown_suppressed` when the condition also held |

- **Precedence (unchanged):** training rules (`rejected`) > confidence filter (`low_confidence`) > cooldown (`cooldown_suppressed`) > smoother (`smoother_withheld`). This is the recognizer's decision order.
- **`cooldown_blocked`** is a derived property, not a stored field:
  - v4: `emit_block_reason == "cooldown_suppressed"`;
  - legacy v3: `suppressed` and status `ok` and not emitted. This is certain, because the smoother is not consulted for a suppressed segment;
  - legacy v1/v2: unknown (None).
- **No schema change:** renaming the `block_conditions` token would require a schema bump, and v4 already persists every field needed.

### 13.3 Scorer and reporting

- **Scorer:** `suppressed_after_go` is replaced by two counts:
  - `cooldown_condition_after_go`: the old value;
  - `cooldown_blocked_after_go`: actual suppressions.

  `summarize_scored` reports both under `segments`. `not_emitted_reasons` was already decisive-reason based and is unchanged.
- **`pp_01` (paper) and `ev_00` (B1):** they keep their historical columns, now explicitly mapped to the *condition* count, so the published and frozen numbers are reproduced exactly.

**Before and after (live_default, 8 recordings, offline replay):**

| Scope | Condition met (old "suppressed") | Actual cooldown suppression | Difference = rejected segments inside the cooldown |
|---|---|---|---|
| Segments, all 8 sessions | 33 (B1 `segments.suppressed`) | **26** | 7 (S2 ×5, S3 #28, 5c-1 #17) |
| Post-GO segments, all 8 | 26 | **20** | 6 |
| Post-GO segments, core sessions | 19 | **17** | 2 |
| Post-GO segments, core-valid attempts | 16 (B1 `suppressed_segments_after_go`; the published "16 suppressed") | **14** | 2 (S3 attempt 14, 5c-1 attempt 13) |

The recorded configuration (cooldown 0) has 0 of both. Correct, incorrect, answered and duplicate counts are unchanged. The published paper figure of 16 is not wrong; it counts segments that started inside the cooldown.

### 13.4 Validation

| Check | Result |
|---|---|
| `tests/test_cooldown_semantics.py` (new) | 11 passed: rejected segment with the condition met (not blocked; both conditions kept); accepted segment suppressed; accepted segment emitted outside the cooldown; low_confidence + cooldown; 5 legacy record cases; frozen B1 counts (33 = 26 + 7, 16 core-valid); replay counts 33/26 and 16/14 |
| B3 / B2 / B1 tests | 19 / 14 / 19 passed (3 assertions moved to the new count names) |
| `ev_00 check` | exit 0. Regenerated B1 and `pp_01` outputs are byte-identical to the frozen and published files. |
| Full suite / strict default-model tests | **280 passed** / 3 passed |

---

## 14. Implementation update — 2026-11-15: B4 safe replay comparison harness

Status: working tree on top of `be385dd` (branch `chore/recover-october-work`), **not committed**. No recognition, scoring or configuration code was changed for B4: it adds `scripts/ev_01_replay_compare.py` and `tests/test_replay_compare.py`.

### 14.1 Architecture

| Stage | Function | Notes |
|---|---|---|
| Session selection | `select_sessions` | the 8 frozen recordings from `e0_02.SESSIONS` (via `ev_00.recordings()`), a subset (`--sessions S3,S4`), or one folder outside the set (`--session-dir`, diagnostic only) |
| Provenance | `verify_provenance` | runs before anything else (§14.3) |
| Replay | `replay_tables` | `s6_05.replay`: saved landmarks → the existing `StreamingRecognizer` and preprocessing, with each session's recorded settings (`recorded`) and the frozen live defaults (`live_default`: cooldown 0.5, threshold 0, smoothing 1/1). The recorded configuration is also checked against the session's own `events.jsonl` (v1–v3, read with `events.read_events`). Matching uses `assign_events`; scoring uses the canonical `score_attempt` (scorer v4). |
| Replay output | `run_replay` | `segments.csv`, `attempts.csv`, `events/<config>/<session>.jsonl` (schema v4), `metrics.json`, `provenance.json` (`format: ev01_replay`, with the verification block), `README.md`, and the marker `.ev01_generated.json` |
| Baseline loading | `load_result_dir` | reads an `ev01_replay` directory as is, or **normalises the frozen B1 baseline** into the common schema: `segment_id` = `seg_index`; `cooldown_condition` = `suppressed`; `emit_block_reason` and `cooldown_blocked` derived from status/emitted/suppressed with the recognizer's fixed decision order; coarse outcome; matched segments. Derived fields are listed; fields B1 never recorded are listed as not comparable (close_reason, block_conditions, the missed_no_segment vs missed_pre_go_only split, not_emitted_reasons, uncertainties, frame indices). |
| Comparison | `compare_tables`, `metrics_diff`, `run_compare` | §14.4 |

Segment rows keep the raw prediction (`raw_status`, `label`, `confidence`, `top_k_*`), the emission (`emitted`, `emitted_at_s`, `emitted_at_kind = replay_closing_frame`) and the B3 cooldown distinction (`cooldown_condition`, `cooldown_blocked`, `emit_block_reason`, `block_conditions`) as separate columns. Attempt rows carry the canonical outcome, coarse outcome, answer, duplicates, matched segment ids, cooldown counts, not-emitted reasons, uncertainties and the raw diagnostic.

### 14.2 Safety guarantees

- **`--out` is required** and must not exist. An existing directory, even an empty one, is refused; it is never reused or cleaned.
- **`--overwrite`** replaces a directory only if it contains the harness's marker file (that is, it was generated by `ev_01`). Any other directory is refused untouched.
- **Protected paths:** any `--out` that is, contains or lies inside a protected path is refused. Protected: `reports/step6/webcam_eval/` (all session folders), `reports/e0/webcam_replay_set/`, the B1 baseline, the selected baseline, the replay directory being compared, and each selected session folder.
- **Order of checks:** the output path is checked **before** provenance verification and replay. A refused output exits 2 and creates nothing.
- **Read-only sources:** session folders are only read; replay outputs never go to `<session>/replay_*` (unlike `s6_05`).
- **Measured:** SHA-256 of all 117 files under `reports/step6/webcam_eval/`, `reports/e0/webcam_replay_set/` and `reports/evaluation_baselines/` was taken before B4 and after every CLI run and test: **identical**. The model checkpoint is still `49a50ac9…`.

### 14.3 Provenance verification

**Required checks** (31 for the 8 recordings):
- per session: `landmarks.npz` vs the replay-set summary; vs the baseline's recorded hash; and the session's recorded `model_dir` checkpoint vs the default model;
- model checkpoint vs baseline;
- `inference.yaml`, `step2_landmarks.yaml` and `step3_sequences.yaml` vs baseline;
- replay manifest vs baseline;
- the harness's `live_default` settings vs the baseline's, and vs `configs/inference.yaml` postprocess.

**Informational** (recorded, never decisive): git commit and dirty flag (current and baseline), event schema version, scorer version, harness version, grace window. The B1 baseline predates the schema and scorer version fields; this is recorded as a limitation, never invented.

| Result per check | Status |
|---|---|
| Every required check `match` | `verified` |
| Any required `mismatch` | `mismatch`: nothing is replayed (exit 2), even in diagnostic mode |
| `missing_expected` or `missing_input` | `incomplete`: refused (exit 3) unless `--legacy-diagnostic`, which proceeds as `unverified_diagnostic`, writes the limitations into `provenance.json` and the README ("NOT fully verified"), and can never exit 0 |

### 14.4 Comparison rules and tolerances

- **Session level:** `session_missing`, `session_extra`, `session_provenance_mismatch` (landmark, model or config hash differs between baseline and replay provenance), and `recorded_events_not_reproduced`.
- **Segment level:** aligned by emission order per configuration and session. Count differences are reported as `segment_missing` / `segment_extra`, and the common prefix is still compared field by field.

  | Category | Fields |
  |---|---|
  | `segment_id` | `segment_id` |
  | `boundary` | `start_s`, `end_s`, `first_hand_s`, `run_start_s`, `last_hand_s` |
  | `frame_count` | `frames` |
  | `forced_cut` | `forced` |
  | `close_reason` | `close_reason` |
  | `raw_status` | `raw_status` |
  | `acceptance` | `status` |
  | `rejection_reason` | `reason` |
  | `raw_prediction` | `label` |
  | `confidence` | `confidence` |
  | `top5`, `top5_confidence` | top-5 labels and confidences |
  | `emit_block_reason` | `emit_block_reason` |
  | `block_conditions` | `block_conditions` |
  | `cooldown_condition` | `cooldown_condition` |
  | `cooldown_blocked` | `cooldown_blocked` |
  | `emission` | `emitted` |
  | `emission_time` | `emitted_at_s` |
  | `attempt_matching` | `attempt`, `role` |
  | `emission_order` | the per-session sequence of emitted labels: same labels in a different order |

- **Attempt level:**
  - `outcome` (the fine outcome when both sides are ev01; otherwise the coarse outcome), `answer`, `answered`, `correct`;
  - `duplicates`, `attempt_matching` (matched segment ids, segments after GO);
  - `cooldown_condition`, `cooldown_blocked`, `not_emitted_reasons`, `legacy_uncertainty`, `raw_prediction`;
  - `attempt_missing` / `attempt_extra`.
- **Aggregate level** (the same `compute_metrics` runs on both sides; any changed value is a difference). Per configuration and scope (all sessions, core sessions, core-valid attempts):
  - attempts, answered/unanswered, correct/incorrect, accuracy, precision when answered;
  - macro precision, recall and F1 (over expected classes; unanswered counts as a miss);
  - duplicate attempts and emissions, cooldown condition and blocked counts, coarse outcome counts;
  - segment totals (accepted, rejected, emitted, condition, blocked).
- **Tolerances** (configurable: `--confidence-tol`, `--time-tol`): confidence and top-5 probabilities ±1e-5 absolute; timestamps ±1e-9 s. Everything else is exact. `classify_ms` is never compared (wall time).
- **Exit codes:** 0 identical and verified; 1 differences; 2 provenance mismatch / invalid input / refused output; 3 incomplete (unverified diagnostic replay, or a baseline without an ev01 verification block). Precedence 2 > 1 > 3 > 0. A segment-level difference always gives 1, even if every aggregate is unchanged.

### 14.5 CLI

```
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py verify                       # provenance only
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py replay --sessions S3 --out reports/evaluation_runs/s3_<date>
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py replay --out reports/evaluation_runs/all8_<date>
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py compare --replay reports/evaluation_runs/all8_<date> --out reports/evaluation_runs/all8_<date>_vs_b1
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py run --out reports/evaluation_runs/<name>      # replay + compare
PYTHONPATH=src .venv/bin/python scripts/ev_01_replay_compare.py replay --session-dir reports/step6/webcam_eval/<folder> --legacy-diagnostic --out <dir>
```

`--baseline` defaults to the B1 baseline. The machine-readable result is `<out>/comparison.json`, or `<out>/comparison/comparison.json` for `run`.

### 14.6 Validation

| Check | Result |
|---|---|
| `tests/test_replay_compare.py` (new) | **37 passed**: output isolation; existing-directory protection (empty, foreign, marker-only overwrite); protected-path overlap (4 cases, plus the default protected roots); source immutability (byte-identical session tree); landmark, model and config hash mismatch; missing provenance separate from mismatch; diagnostic mode (never hides a mismatch, never verified); legacy v1/v2/v3 recorded events read and reproduced; v4 output; identical comparison (exit 0, all 6 files); segment removal and addition; boundary, prediction, confidence (beyond and within tolerance, configurable), acceptance, cooldown condition, cooldown blocking, emission and emission order; attempt outcome and metric changes; missing and extra sessions; session provenance mismatch (exit 2); incomplete reporting (exit 3); B1 normalisation (33 condition / 26 blocked) and B1 self-comparison (incomplete, unchanged); CLI exit codes 2 and 3 (subprocess); refusal before verification; integration replay of the 8 recordings |
| `verify` (8 recordings) | exit 0, `verified`, 31/31 required checks `match` |
| `run` (8 recordings vs B1) | exit 0, **`identical`**: 0 session, 0 segment (388 vs 388) and 0 attempt (280 vs 280) differences, 0 changed metrics. The recorded configuration reproduced each session's `events.jsonl` (S2 and S3 schema v1; the other 6 schema v2). B1 cross-check: core-valid correct 37 = 37 for both configurations. |
| Single session, diagnostic and refusal paths | `replay --sessions S3` exit 0. Reusing its `--out` exits 2. `--out` inside a session folder or the B1 baseline exits 2 and nothing is created. A non-frozen session (`072645` simulation) gives `verify` exit 3 (`incomplete`); `replay` without `--legacy-diagnostic` exits 3 with no output; with it, exit 3 and "NOT fully verified". `compare` of the S3-only replay vs B1 exits 1 (14 `session_missing`, 105 changed metrics): a partial replay is never reported as a match. |
| Detection on real data | A copy of the 8-recording replay with 6 injected changes (label, confidence +3e-5, boundary +0.01 s, cooldown_blocked + emission, one removed segment, one flipped outcome) was compared: exit 1, every change found in its category. |
| Earlier gates | B1 tests 19, `ev_00 check` exit 0; B3 events 19; cooldown semantics 11; B2 scoring 14 — all passed |
| Full suite / strict default-model tests | **317 passed** / 3 passed |

**Measured metrics on the 8 recordings** (offline replay):

| Configuration | Scope | Correct / incorrect / unanswered | Macro-F1 | Attempts with duplicates | Post-GO cooldown condition / blocked |
|---|---|---|---|---|---|
| live_default | core-valid (92) | 37 / 55 / 0 | 0.449 | 0 | 16 / 14 |
| live_default | all 8 (140) | 56 / 77 / 7 | 0.497 | 0 | 26 / 20 |
| recorded | core-valid (92) | 37 / 55 / 0 | 0.449 | 14 | 0 / 0 |

Macro-F1 is new in B4. It is a development figure from one signer, not comparable to the dataset-test macro-F1.

### 14.7 Remaining limitations (B5 and later)

- **No capture sequence numbers:** `first_seq` / `last_seq` stay null; dropped frames and per-stage loop timing are B5 (capture instrumentation).
- **Coverage against B1 is partial:** comparisons against B1 cannot cover the B1-absent fields (§14.1). A B4 replay directory can itself serve as a richer baseline for future changes.
- **Positional alignment:** segment alignment is by emission order. An inserted segment early in a session shifts all later comparisons (reported as many differences plus `segment_extra`), which is conservative but verbose.
- **Paired provenance:** the provenance comparison between two result directories uses the hashes each one recorded. A replay directory edited by hand is not re-hashed against the source files.
- **`s6_05` unchanged:** it still writes `replay_<tag>` inside session folders (historical tool). `ev_01` is the safe path; changing `s6_05` was out of scope.

---

## 15. Implementation update — 2026-11-15: B5 capture instrumentation, frame accounting and FPS

Status: working tree on top of `be385dd` (branch `chore/recover-october-work`), **not committed**. Measurement only:
- the B1 gate passes;
- the B4 replay of the 8 recordings is identical to B1;
- all 117 historical and baseline files are byte-identical.

No frame is dropped on purpose, and the threading architecture is unchanged.

### 15.1 What was inaccurate before

- **`camera_fps_measured`:** captured / last processed `t`, biased low by camera warm-up.
- **`capture_fps_median`:** actually the processed-frame median interval.
- **`loop_ms_median`:** the processed-frame interval, not loop execution time.
- **`dropped_frames`:** only reader overwrites, with no per-frame record.
- **No sequence numbers;** the reader's counter was never exposed.
- **Unthreaded path:** `captured` was never incremented.
- **`mediapipe_ms`:** included landmark extraction.
- **No other stages were timed,** and warm-up was included in every statistic.

### 15.2 Frame metadata (`asl.inference.capture_metrics.FrameInfo`)

Fields: `seq`, `t_arrival`, `timestamp_source`, `skipped_before`, `read_wait_ms`, `convert_ms`, `driver_pos_msec`.

- **`seq`:** 1-based and strictly increasing within one source instance; a new `CameraSource` starts again at 1.

  | Source | Meaning of `seq` |
  |---|---|
  | Threaded camera | every frame the reader thread received from the driver |
  | Unthreaded camera | every blocking read |
  | Video replay | the frame's position in the clip |

- **`t_arrival`:** seconds on `time.monotonic()` since the source started (`timestamp_source = app_arrival_monotonic`), or the clip's time (`video_pts`). It is the application's arrival time, **not** a camera capture time.
- **`driver_pos_msec`:** `cv2.CAP_PROP_POS_MSEC`, recorded only when the driver reports a positive finite value, and never interpreted. Otherwise null; never invented.
- **`skipped_before`:** frames received and replaced before this one was read (threaded overwrites, or replay frames already due). 0 on the unthreaded path, which cannot skip at application level.
- **`read_wait_ms` / `convert_ms`:** how long `read()` blocked, and the BGR→RGB conversion time.
- **Compatibility:** `CameraSource.read()` keeps its 3-value return and sets `last_info`; `read_info()` returns `(ok, rgb, t, info)`. `close()` is now idempotent. `s6_03` is the only caller and uses `read_info()`. The threaded reader also keeps `arrivals` (the arrival time of every received frame), which `s6_03` writes to `arrivals.csv` (`seq, t_arrival`).

### 15.3 Frame accounting (`frame_accounting`)

| Counter | Exact meaning | Kind |
|---|---|---|
| `frames_received` | frames the application received from the driver (threaded: reader reads; unthreaded: reads; replay: clip frames consumed) | observed |
| `frames_processed` | frames returned by `read()` and processed by the loop | observed |
| `frames_skipped_before_processing` | Σ `skipped_before` over processed frames | observed |
| `frames_overwritten` | the same frames, for a threaded camera (0 unthreaded; null for replay). It is the same count under its camera-specific name, not an addition. | observed |
| `frames_unconsumed_at_end` | received after the last processed sequence number (pending at shutdown) | observed |
| `driver_drops` | always **null**: OpenCV `VideoCapture` does not expose frames the driver never delivered | not measurable |
| `inferred_timestamp_gaps.gap_frames` | Σ (round(gap / median gap) − 1) over arrival intervals in the window | **inferred** (a camera stall or driver drop, not proven) |

- **Identity**, checked with no double counting: `received = processed + skipped + unconsumed`.
- **Other checks:** sequence numbers strictly increasing; `skipped_before` equals each sequence gap; no negative counts; `received ≥ processed`; `received ≥ last seq`. Any failure sets `consistent = false` and lists the problem.
- **Legacy fields** are kept for one compatibility period, each with its exact meaning, in `summary.json: deprecated_fields`:
  - `dropped_frames` = frames overwritten when threaded;
  - `camera_frames_captured` = frames received; this changes the unthreaded value from 0 to the real count, and for replay it is now the number of clip frames consumed;
  - `camera_fps_measured`, `capture_fps_median`, `processed_fps_median`, `input_diagnostics.loop_ms_median`.

### 15.4 Stage timing (per frame, `frames.csv`; per segment, the summary)

**Per frame, in milliseconds (`perf_counter` differences):**

| Column | Stage |
|---|---|
| `source_wait_ms` | time `read()` blocked |
| `read_wait_ms` | the whole `read()` call (kept) |
| `convert_ms` | BGR→RGB conversion |
| `mediapipe_ms` | `Holistic.process` only |
| `landmarks_ms` | `holistic_result_to_frame` |
| `push_ms` | `StreamingRecognizer.push`: segmentation, plus classification on the frame that closes a segment |
| `preview_ms` | preview drawing |
| `loop_ms` | the whole iteration, from before `read()` to the end |

`t_loop_start` and `t_loop_end` are stream times on the same monotonic base as `t`. The MediaPipe call and landmark extraction, which were one nested call, are now two consecutive calls in the same order.

**Per segment:**
- `classify_ms` (the event's `predict_raw` time);
- `preprocess_ms` and `model_ms` (`SignRecognizer.predict_raw` now records `last_timing`; its return value and control flow are unchanged);
- `finalize_overhead_ms` = `push_ms` − `classify_ms` on the closing frame.

**Statistics:** `timing_summary` gives n, missing (None/NaN counted, never zero), mean, median, min, max, and p90/p95 only with ≥ 20 samples. Per-frame statistics exclude the warm-up.

### 15.5 FPS definitions (`capture_report`, the `summary.json` key `capture`)

- **Measurement window:** first processed frame + `--warmup-s` (default 1.0 s) .. last processed frame. Capture and processing rates use **the same window**.
- **`capture_fps.fps_mean`:** (n − 1) / span over the arrival times of every *received* frame inside the window. It measures frames delivered to the application, not a driver capture rate. On an unthreaded camera it is **unavailable** (every read blocks, so received = processed); this is said explicitly.
- **`processing_fps.fps_mean`:** (n − 1) / span over processed-frame timestamps in the window.
- **Median intervals:** both also report `fps_median_interval` (1 / median interval). Mean and median are named separately, so they are never compared as if they were the same statistic.
- **Insufficient data:** fewer than 10 frames, or a span under 1 s, gives null with a reason.
- **Three different FPS quantities, never interchangeable** *(corrected 2026-11-16; this previously described `driver_reported_fps` as the driver's echo of the request)*:
  - **Requested FPS** (`requested.fps`): the value passed to `cap.set(CAP_PROP_FPS, …)`. A `True` return means only that OpenCV accepted the property-setting call, not that the camera applied the requested FPS.
  - **OpenCV-reported FPS** (`driver_reported_fps`, from `cap.get(CAP_PROP_FPS)`): what the backend reports. It is not an echo of the request and not a measurement. On the tested camera it stayed at 30 for requests of 15, 24 and 30 (§15.11), and session 5d reported 30 while delivering 24. The key name is kept for schema compatibility.
  - **Measured application capture FPS** (`capture_fps`, `processing_fps`): computed from arrival and processed-frame timestamps. These are the only measured rates.
- **Loop interval vs loop time:** the interval between processed frames is `1 / processing fps`; the time spent executing the loop is `stage_timing_per_frame.loop_ms`.

### 15.6 Session integration

- **`s6_03` passes `seq` to `StreamingRecognizer.push`,** so schema v4 events from live sessions now carry real `first_seq` / `last_seq` (capture sequence numbers, with gaps preserved). Frame indices were already recorded in B3. Event semantics and schema are unchanged.
- **`summary.json` gains `capture`:**
  - `instrumentation_version`, `capture_implementation` (`threaded_reader` / `blocking_read` / `video_replay`);
  - timestamp source and clocks, requested and reported values, the measurement window;
  - `capture_fps`, `processing_fps`, `frame_accounting`, inferred gaps;
  - `stage_timing_per_frame` and `stage_timing_per_segment`.
- **New files:** `frames.csv` gains the columns above (appended); `arrivals.csv` is written when the source logs arrivals.
- **Legacy sessions** are read unchanged and nothing is added to them.

### 15.7 Diagnostics tool (`scripts/ev_02_capture_diagnostics.py`)

```
PYTHONPATH=src .venv/bin/python scripts/ev_02_capture_diagnostics.py --session reports/step6/webcam_eval/<folder>
PYTHONPATH=src .venv/bin/python scripts/ev_02_capture_diagnostics.py --all-historical [--out <new dir>]
```

- **Read-only.** `--out` uses the B4 `prepare_out`: a new directory only, and session folders are protected.
- **B5 sessions:** frame accounting is recomputed from `frames.csv`, and capture FPS and inferred gaps from `arrivals.csv`.
- **Legacy sessions:** sequence numbers, overwrite counts, arrival times and per-stage timing are reported as **unavailable**. Processing FPS and inferred gaps come from processed timestamps, and the legacy summary values are shown with their meanings.
- Observed and inferred quantities live under separate keys.

**Historical sessions under the B5 definitions** (window = 1 s warm-up excluded; legacy values unchanged in their files):

| Session | Processing FPS mean (new) | Median-interval FPS | Legacy `camera_fps_measured` | Legacy `dropped_frames` (overwrites) | Inferred gap frames (processed timestamps) |
|---|---|---|---|---|---|
| S2 `075328` | 15.022 | 15.009 | — (unthreaded) | null | 5 |
| S3 `084115` | 29.986 | 29.808 | 30.003 | 28 | 6 |
| S4 `045903` | 29.933 | 29.900 | 29.974 | 36 | 8 |
| 5a `063535` | 29.601 | 29.972 | 29.676 | 48 | 62 |
| 5b `063812` | 29.892 | 29.960 | 30.005 | 36 | 99 |
| 5c-1 `064102` | 29.946 | 30.000 | 29.852 | 28 | 105 |
| 5c-2 `064353` | 29.997 | 29.764 | 30.003 | 19 | 0 |
| 5d `064645` | 24.003 | 23.875 | 24.007 | 17 | 2 |

`071544` and `071836` have no `frames.csv` (unavailable). These are the same recordings measured with corrected definitions; they show **no performance change**. Capture FPS for these sessions cannot be recomputed, because their arrival times were never logged.

### 15.8 Validation

| Check | Result |
|---|---|
| `tests/test_capture_instrumentation.py` (new) | **16 passed**. **Capture:** unthreaded sequence/counts; 3-value `read()` kept; driver timestamps only when reported; threaded overwrites counted exactly (deterministic queue-driven fake: seq 4 with 2 overwritten, 1 unconsumed); paced threaded invariants; shutdown/idempotent close/restart at seq 1; video-replay info. **Accounting:** no drops, known overwrites, unexplained gap, non-monotonic, impossible counts, unknown driver drops, no double counting. **Timing:** missing samples, percentile threshold, warm-up exclusion, short sessions. **FPS:** warm-up bias of the legacy formula, unequal windows, irregular intervals and inferred gaps, requested ≠ measured, unthreaded unavailable. **Integration:** capture seq → SignEvent → v4 round trip; diagnostics on a legacy session fabricate nothing and change nothing; diagnostics on a synthetic B5 session. |
| B3 / B2 / cooldown / B1 / B4 tests | 19 / 14 / 11 / 19 / 37 passed |
| `ev_00 check`; `ev_01 run` (8 recordings vs B1) | exit 0; exit 0, identical (388/388 segments, 0 differences): predictions, boundaries, suppression and emissions unchanged |
| Full suite / strict default-model tests | **333 passed** / 3 passed |
| Historical and baseline files | 117/117 SHA-256 identical before and after; model `49a50ac9…` |
| `s6_03` smoke (synthetic blank clip, scratch output) | all files written. Accounting consistent: 90 received = 58 processed + 32 skipped + 0. It revealed that the replay source skipped the first 29 frames while MediaPipe initialised (previously invisible). |
| **Hardware** | **Not performed:** this process is not authorised to use the camera (macOS privacy setting). The timing-only probe stopped at the authorisation error; no system setting was changed. |
| Synthetic controlled capture (simulated camera, 0.6 s warm-up, 28 ms simulated processing) | requested 15/24/30 → capture FPS 14.998 / 23.997 / 30.020; legacy formula 13.759 / 21.936 / 27.403 (warm-up bias in 6 s sessions); accounting consistent. **Synthetic validation, not hardware.** |

### 15.9 Remaining limitations

- **No hardware validation yet.** Run the probe or a short `s6_03 --camera` session from an authorised terminal to confirm capture FPS, overwrite counts and `driver_pos_msec` behaviour on the real camera.
- **Driver-level drops** remain unobservable through OpenCV. Arrival gaps are reported only as inferred.
- **Arrival time is application time,** not exposure time; driver-to-application latency is not measured.
- **`s6_01`** (the plain CLI) is still unthreaded and uninstrumented (live audit R3, out of scope).
- **Historical sessions** keep their legacy fields; capture FPS and overwrite timing cannot be recovered for them.
- **`s6_03` prints with `relative_to`** at the end, which fails for an `--out` outside the repository after all files are written (pre-existing).

### 15.10 Follow-up — 2026-11-15: output-path fix and hardware validation status

**Output-path fix (`scripts/s6_03_webcam_eval.py`)**

- **Bug:** the last line, `print(f"saved to {out.relative_to(PROJECT_ROOT)}")`, raised `ValueError` for an `--out` outside `model/`. Every output file had already been written, but the run ended with a traceback and **exit code 1**. Reproduced with the `be385dd` script: exit 1, all 5 files present.
- **Fix:** two helpers. Output format, file names and inference are unchanged.
  - `resolve_out_dir(out_arg, session)`: a relative `--out` is still taken from the project root `model/` (the existing convention); absolute and `~` paths are used as given; the timestamped session folder is appended. It is the same location as before for every path that worked before.
  - `display_path(path)`: prints the path relative to `model/` when inside it (identical text to before), and otherwise the resolved absolute path.
- **Tests:** `tests/test_s6_03_output_path.py`, **6 passed**:
  - unit tests for the relative convention, absolute and `~` paths, and display inside, outside and via `..`;
  - end-to-end `s6_03 --video` runs on a synthetic blank clip with an **absolute** external `--out`, a **relative path resolving outside** the repository, and a **repository-relative** path (inside the git-ignored `.pytest_cache`, removed afterwards). Each exits 0, writes the 5 standard files and prints the real location. These skip without the local model.
- **Not changed:** the summary's `model_dir` field still uses `relative_to(PROJECT_ROOT)`, so a `--model-dir` outside `model/` would fail the same way. That is outside this fix's scope and is noted for later.

**Hardware validation: still pending**

- **Access:** checked once with `cv2.VideoCapture(0)`. Result: "not authorized to capture video", `isOpened() = False`. Hardware testing was stopped: no retry, and no macOS privacy setting changed. **No real-camera measurement exists yet**, and no synthetic result is presented as one.
- **Prepared method** (a timing-only probe, kept outside the repository in the session scratch area; to be run from a terminal with camera access):
  - requested 640×480 at **15, 24 and 30 fps**, threaded `CameraSource`, **15 s per rate**;
  - no frames or images saved; no MediaPipe or model;
  - a 28 ms sleep per frame stands in for processing (`--load-ms 0` for none).
- **Recorded per rate:**
  - device index, requested settings and the driver's reported FPS;
  - delivered frame size;
  - start-up warm-up (first arrival after opening);
  - capture FPS (every received frame) and processing FPS over the same warm-up-excluded window;
  - the legacy formula, for comparison;
  - frame accounting (received / processed / overwritten / unconsumed, consistency);
  - sequence continuity and inferred timestamp gaps;
  - arrival-interval median, standard deviation and p95;
  - whether the driver reports `CAP_PROP_POS_MSEC`.

**Synthetic results (simulated camera, not hardware)** — unchanged from §15.8:

| Requested fps | Capture FPS | Legacy formula | Accounting |
|---|---|---|---|
| 15 | 14.998 | 13.759 | consistent |
| 24 | 23.997 | 21.936 | consistent |
| 30 | 30.020 | 27.403 | consistent |

Setup: 0.6 s warm-up, 28 ms simulated processing, 6 s per rate. These validate the arithmetic and accounting, not camera behaviour. A real camera may deliver another rate than requested (5d delivered 24 fps at a 30 fps request), add start-up latency, jitter or stalls, or report no driver timestamps. Such differences would appear as inferred gaps or rate differences, **not** as observed driver drops, which remain unmeasurable.

**Regression validation after the fix**

| Check | Result |
|---|---|
| Output-path tests | 6 passed |
| B5 capture / B3 events / B2 scoring / cooldown semantics | 16 / 19 / 14 / 11 passed |
| B1 parity tests / `ev_00 check` | 19 passed / exit 0 |
| B4 tests / `ev_01 run` (8 recordings vs B1) | 37 passed / exit 0, identical (388/388 segments, 280/280 attempts, 0 differences) |
| Strict default-model tests / full suite | 3 passed / **339 passed** |
| Historical and B1 baseline files | 117/117 SHA-256 identical; model `49a50ac9…` |

### 15.11 Follow-up — 2026-11-16: real-camera FPS diagnostic

§15.8 (the "Hardware" row), §15.9 (first bullet) and §15.10 ("Hardware validation: still pending") record the status on 2026-11-15 and are kept unchanged. This section records the first real-camera FPS measurements.

**Setup** (MEASURED; run by the user from macOS Terminal.app with camera permission)

- macOS 27.0.1 arm64, Python 3.12.6, OpenCV 4.11.0 (AVFoundation: YES), camera device 0.
- A probe kept outside the repository (session scratch area). No repository code imported, no frames saved, no MediaPipe or model.
- 5 configurations × requested 15 / 24 / 30 fps = **15 runs**, each with a **fresh `VideoCapture`**. 2 s warm-up discarded, then a 10 s measurement window, reading frames as fast as they arrive (no simulated processing load).
  - C1: default backend, set width → height → FPS (the `CameraSource` order)
  - C2: explicit `cv2.CAP_AVFOUNDATION`, same order
  - C3: FPS set before width and height
  - C4: width and height set, first frame read, then FPS set
  - C5: FPS only (no width or height)

**Results**

| Config | `set()` returns (W / H / FPS) | OpenCV-reported FPS: before config → after config → after 1st frame | Measured arrival FPS at 15 / 24 / 30 requested |
|---|---|---|---|
| C1 | True / True / True | 30 → 30 → 30 | 29.920 / 29.915 / 29.975 |
| C2 | True / True / True | 30 → 30 → 30 | 29.984 / 29.975 / 29.983 |
| C3 | True / True / True | 30 → 30 → 30 | 29.979 / 29.977 / 29.978 |
| C4 | True / True / True | 30 → 30 → 30; still 30 right after the late FPS set | 29.977 / 29.917 / 29.914 |
| C5 | — / — / True | 30 → 30 → 30 | 29.934 / 29.993 / 29.985 |

Backend `AVFOUNDATION` in all 15 runs; 0 read failures; median inter-arrival interval 33.3–33.6 ms.

**Findings**

- **OpenCV accepted every FPS setting call** (`set()` returned `True` in all 15 runs), **but actual delivery stayed at about 30 fps** (29.91–29.99) at every requested rate and in every configuration. A `True` return means OpenCV accepted the property-setting call, not that the camera applied the requested FPS.
- **OpenCV-reported FPS was 30.0** before configuration, after configuration and after the first frame, in every run. It did not change even immediately after the FPS was set.
- **Resolution requests were applied.** The default 1920×1080 became 640×480, both as reported and as delivered (C1–C4). C5, with no resolution set, stayed at 1920×1080 and still delivered about 30 fps.
- **Backend choice and setting order made no observable difference.** The default and explicit choices both resolved to AVFoundation.
- **Not established:** why the FPS setting has no effect (OpenCV's AVFoundation backend vs the camera's available formats). This was not investigated.

**Consequences and scope**

- On this Mac and camera, requesting 15 or 24 fps through `cv2.CAP_PROP_FPS` does not produce 15 or 24 fps capture. A lower effective rate would need another mechanism; none is implemented.
- Requested FPS and OpenCV-reported FPS must not be reported as the capture rate. Only the measured application capture FPS (`capture_fps`, `processing_fps`) are measurements (§15.5).
- One Mac, one camera and one test session. Lighting conditions were not instrumented, so results should not be generalised beyond this setup. Historical session 5d delivered 24 fps on this tooling, so delivery below 30 fps is possible under other conditions; its cause is not established.
- Raw output (`fps_backend_probe_20261116T051227Z.json`) is in the session scratch area, not in the repository, and may be cleared.

### 15.12 Note — 2026-11-16: `attempts.csv` layouts and their consumers

- **Two layouts.** Sessions recorded before B2 have the legacy `attempt_row` layout (itself 15, 23 or 31 columns depending on the recording date; 31 from S3 `084115` onward). Sessions recorded by `s6_03` from B2 onward have the canonical `score_attempt` layout, identified by `scorer_version = 4`. Historical files are unchanged.
- **Shared names with different meanings:** `outcome` (legacy: first post-GO prediction, `correct` / `wrong` / `rejected` / `low_confidence` / `missed` / `pre_go_only`; canonical: first emission, `correct` / `incorrect` / `missed_*`) and `delay_s` (legacy: first unsuppressed post-GO segment; canonical: the emitted answer). For this reason the legacy columns are **not** restored under their old names; `legacy_v3_outcome`, `legacy_v3_predicted` and `legacy_v3_duplicates` remain.
- **Legacy-only consumers, pinned to historical sessions:** `scripts/e0_02_webcam_replay_set.py` (`build()` reads `outcome` and `predicted`; sessions hard-coded in `SESSIONS`), `scripts/paper_01_tables.py` and `scripts/paper_03_verify_claims.py` (read `forced_cut` and `delay_s` of S3 and S4, hard-coded). They cannot read a canonical-layout file and must not be pointed at a post-B2 session without being adapted.
- **Layout-independent consumer:** `scripts/s6_05_replay_session.py` (`replay()` reads only `attempt`, `expected`, `ready_start_s`, `start_s`, `end_s`). The five columns are present in the 23- and 31-column legacy layouts and the canonical layout. The five earliest 15-column files lack `ready_start_s`, `start_s` and `end_s`; those sessions also lack `landmarks.npz` and therefore cannot be replayed by `s6_05`. This contract is tested in `tests/test_scoring.py::test_canonical_attempts_csv_keeps_the_replay_contract`.
