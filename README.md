# Signcall — Real-Time ASL Recognition and Video Calling System

Signcall is a one-to-one browser video-calling application with live captions in both directions. A Deaf or
hard-of-hearing participant can sign isolated American Sign Language (ASL) words, which a locally running
recognition service turns into text captions; a hearing participant's speech is transcribed into captions by the
browser. Captions travel to the other participant over the same peer-to-peer WebRTC connection as the call.

> **Scope.** ASL recognition classifies **isolated signs** (one word per signing segment, 100-word development
> vocabulary). It is **not** continuous ASL sentence translation. Only signs that passed a live validation test
> are sent as captions (currently **"please"**); all other predictions are shown to the signer only.

## Contents
- [Problem and objectives](#problem-and-objectives)
- [Implemented features](#implemented-features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Setup and running](#setup-and-running)
- [Configuration](#configuration)
- [API and WebSocket endpoints](#api-and-websocket-endpoints)
- [Testing](#testing)
- [Model experiments and results](#model-experiments-and-results)
- [Known limitations and future work](#known-limitations-and-future-work)

## Problem and objectives

Video calls between signers and non-signers usually need a human interpreter. The project's objectives were to:

1. build a working one-to-one video call with no third-party calling provider (browser WebRTC, own signalling);
2. train and evaluate an isolated-sign recogniser from body and hand landmarks, with a reproducible, leakage-safe
   evaluation protocol;
3. run that recogniser in real time on the signer's computer and deliver its results as captions inside the call;
4. offer speech-to-text captions for the hearing participant on a separate path;
5. report results honestly, separating offline accuracy from live behaviour.

## Implemented features

| Area | Feature |
|---|---|
| Accounts | Register, sign in, sign out; bcrypt password hashes; HMAC-SHA256-signed, HTTP-only session cookie (7 days) |
| Rooms | Create a room or join by room ID / invite link; calls and signalling require a signed-in user |
| Video call | One-to-one WebRTC audio/video, mute/camera toggles, call timer, STUN plus optional TURN relay with short-lived credentials |
| Signalling | Offer/answer/ICE/leave exchanged through Next.js API routes backed by MongoDB (HTTP polling every 1 s; TTL-expired documents) |
| Captions | `captions` RTCDataChannel carrying speech and ASL captions; local and remote caption panels |
| Speech captions | Browser Web Speech API (`en-US`, interim + final results) for a participant who chooses **I speak** |
| ASL captions | Participant chooses **I sign**; camera frames are streamed to the local FastAPI service, which returns sign events; only validated signs become captions |
| Signer feedback | Service status, frames per second, hand visibility, framing hints ("move closer / back"), and why a sign was not sent |
| ML pipeline | Dataset manifest, frozen group-aware split, MediaPipe Holistic landmarks, sequence preparation, LSTM/BiLSTM/Random Forest training, export/promotion with contract checks, streaming inference, evaluation scripts |

## Architecture

```
 Signer's computer                                                       Other participant
┌──────────────────────────────────────────────┐                     ┌──────────────────────────┐
│ Browser (Next.js page, "I sign")             │  WebRTC audio/video │ Browser (Next.js page)   │
│  • camera track ── JPEG frames (30 fps) ──┐  │◄═══════════════════►│                          │
│  • captions RTCDataChannel ◄── text ──┐   │  │  "captions" channel │  • shows captions        │
└───────────────────────────────────────┼───┼──┘◄═══════════════════►│  • speech → captions     │
          sign events (JSON)            │   ▼ ws://127.0.0.1:8000    └────────────┬─────────────┘
┌───────────────────────────────────────┴──────────────────┐                      │
│ Local ASL service (FastAPI, Python)                      │                      │
│  MediaPipe Holistic → shoulder normalisation → segment → │                      │
│  resample to 30 frames → BiLSTM → threshold / cooldown   │                      │
└──────────────────────────────────────────────────────────┘                      │
                 both browsers ── HTTPS ──► Next.js server (API routes) ◄──────────┘
                                              │ auth, room presence, signalling, TURN credentials
                                              ▼
                                           MongoDB (users, presence, signals)
```

| Component | Responsibility |
|---|---|
| Next.js app (`src/`) | UI, WebRTC peer connection and caption channel, speech recognition, ASL frame capture and caption gate |
| Next.js API routes (`src/app/api/`) | Authentication, room presence and signalling, ICE/TURN configuration |
| MongoDB | User accounts; short-lived room presence and signalling messages (TTL indexes). No media is stored |
| ASL service (`model/src/asl/service/`) | Runs on the signer's machine, bound to `127.0.0.1`; landmarks, preprocessing identical to training, model inference, post-processing |
| ML pipeline (`model/`) | Data, training, evaluation, export and promotion of the recognition model |
| coturn (optional, `docker-compose.turn.yml`) | TURN relay for networks where a direct peer-to-peer path is blocked |

## Technology stack

- **Frontend:** Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4
- **Web backend:** Next.js route handlers (Node.js), Mongoose 9, MongoDB
- **Real-time:** WebRTC (media + `RTCDataChannel`), HTTP-polling signalling, STUN, optional coturn TURN
- **Authentication:** HMAC-SHA256-signed session tokens (`node:crypto`), bcryptjs password hashing
- **Speech:** Web Speech API (Chrome / Edge)
- **ASL service:** Python 3.12, FastAPI, Uvicorn, WebSockets
- **ML:** PyTorch 2 (LSTM / BiLSTM), MediaPipe Holistic 0.10.21, NumPy, pandas, scikit-learn

## How it works

### ASL recognition pipeline
1. **Capture (browser, `src/lib/signStream.ts`).** When the participant selects **I sign** and the camera is on,
   frames from the call's own camera track are scaled to 640 px wide, JPEG-encoded and sent with a timestamp over
   a WebSocket to `ws://127.0.0.1:8000/v1/sign-stream` (≈30 fps, skipping frames when the socket is busy).
2. **Landmarks (service).** MediaPipe Holistic extracts pose and hand landmarks with the same settings as training.
3. **Normalisation.** Coordinates are centred on the shoulder midpoint and divided by shoulder width per frame.
4. **Segmentation.** A segment starts when hands appear (0.5 s pre-roll), ends after 0.4 s without hands, and is cut
   at 4 s. Each segment is one isolated sign.
5. **Classification.** The segment is resampled to 30 frames and classified by the BiLSTM into one of 100 words.
6. **Post-processing.** Predictions below the confidence threshold (0.57, set by the app) are not emitted; a segment
   starting within 0.5 s of the previous emitted sign is suppressed (cooldown).
7. **Caption gate (browser, `src/lib/aslVocabulary.ts`).** An emitted sign becomes a caption only if it is in the
   approved vocabulary and above the threshold. Everything else is shown to the signer as "not sent".

The service refuses to load a checkpoint whose recorded preprocessing differs from the current pipeline.

### Speech captions
A participant who selects **I speak** uses the browser's Web Speech API (`src/lib/speech.ts`). Interim and final
transcripts are sent as `source: "speech"` captions. Chrome and Edge send audio to the browser vendor's online speech
service, so this needs an internet connection. Speech and ASL captions are independent paths that share only the
caption channel and message format (`src/lib/captions.ts`).

### Video calling and signalling
Each browser polls `GET /api/signaling/[roomId]` every second to refresh its presence (30 s TTL) and receive queued
offer, answer, ICE and leave messages; it sends its own with `POST`. Once both peers are present, a standard
offer/answer exchange establishes the `RTCPeerConnection`. Media flows peer-to-peer and never passes through the
server or MongoDB. A pre-negotiated data channel (`captions`, id 0) is created by both peers before negotiation.

## Repository structure

```
├── src/
│   ├── app/                 # pages (/, /channel/[channel-name]) and API routes (auth, signaling, rtc/turn)
│   ├── components/          # Call.tsx (call UI, WebRTC, captions) and UI primitives
│   ├── lib/                 # auth, dbConnect, captions, speech, signStream, aslVocabulary
│   └── models/              # Mongoose models: User, RoomPresence, RoomSignal
├── tests/                   # Node test runner tests (ASL caption gate)
├── docker-compose.turn.yml  # optional local coturn relay
├── .env.example             # web app environment template (.env.local.example: TURN test values)
└── model/                   # ML pipeline and ASL inference service (see model/README.md)
    ├── src/asl/             # data, landmarks, sequences, models, inference, service
    ├── scripts/             # numbered pipeline, experiment and evaluation scripts
    ├── configs/             # YAML configs, vocabularies, inference settings
    ├── docs/                # methodology, evaluation protocol, integration design
    ├── experiments/         # metrics and predictions of training runs (weights are git-ignored)
    ├── reports/             # evaluation reports (E0–E4), paper draft and figures
    ├── models/              # class_mapping.json (tracked); checkpoints are git-ignored
    └── tests/               # pytest suite
```

## Setup and running

### Prerequisites
- Node.js 20.9 or newer and npm
- MongoDB (local or hosted)
- Python **3.12** (MediaPipe 0.10.21 has no wheels for newer Python) — only needed for ASL recognition
- Chrome or Edge with camera and microphone access (camera access works on `localhost` or HTTPS)
- Optional: Docker, for the local TURN relay

### Web application
```bash
npm install
cp .env.example .env.local      # then set MONGODB_URI and SESSION_SECRET
npm run dev                     # http://localhost:3000
```
Start MongoDB first. Open `http://localhost:3000`, create an account, choose **Create a room** and share the invite
link. A `localhost` link only works on the same computer; another device needs HTTPS (`npm run dev:https` for a
self-signed development certificate, or a deployed/tunnelled HTTPS URL). Production build: `npm run build && npm start`.

### ASL inference service (signer's computer)
```bash
cd model
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-service.txt
.venv/bin/pip install -e .
PYTHONPATH=src .venv/bin/python -m asl.service          # http://127.0.0.1:8000 (port: --port 8001)
curl -s http://127.0.0.1:8000/v1/health                  # status "ok" and the loaded experiment_id
```
In the call, choose **I sign**. The page connects to the service automatically and retries every 3 s if it is not
running. The trained checkpoint (`model/models/best_model.pt`) is **not in Git**: copy it into `model/models/`, or
re-create it with the pipeline in `model/README.md` (training data must be downloaded and extracted first).

### Optional TURN relay
STUN alone cannot connect every network. For local relay testing:
```bash
openssl rand -hex 32            # use as TURN_SHARED_SECRET in .env.local (see .env.local.example)
docker compose --env-file .env.local -f docker-compose.turn.yml up -d
```
Restart Next.js after changing `.env.local`. With `NEXT_PUBLIC_FORCE_TURN_RELAY=true`, two tabs on the same computer
must connect through a `relay` candidate (check `chrome://webrtc-internals`). The local container only serves
browsers on the same computer; for remote participants coturn must run on a publicly reachable address with UDP/TCP
3478 and UDP 49160–49200 open. Never share `/api/turn` responses: they contain temporary credentials.

## Configuration

### Environment variables
Templates: [`.env.example`](.env.example) (web app) and [`.env.local.example`](.env.local.example) (local TURN
test values). Copy to `.env.local`, which is git-ignored. Never commit real values.

| Variable | Used by | Required | Purpose |
|---|---|---|---|
| `MONGODB_URI` | `src/lib/dbConnect.ts` | yes | MongoDB connection string |
| `SESSION_SECRET` | `src/lib/auth.ts` | yes | HMAC key for session tokens (≥ 32 random characters) |
| `TURN_URLS` | `/api/rtc/ice-servers` | no | Comma-separated TURN URLs |
| `TURN_SHARED_SECRET` | `/api/rtc/ice-servers`, coturn | no | coturn `static-auth-secret` (server-side only) |
| `TURN_CREDENTIAL_TTL_SECONDS` | `/api/rtc/ice-servers` | no | TURN credential lifetime (60–86400, default 3600) |
| `TURN_EXTERNAL_IP` | `docker-compose.turn.yml` | no | Address coturn advertises (default `127.0.0.1`) |
| `NEXT_PUBLIC_FORCE_TURN_RELAY` | `Call.tsx` | no | `true` forces relay-only ICE (testing) |
| `NEXT_PUBLIC_ASL_SERVICE_URL` | `signStream.ts` | no | ASL WebSocket URL (default `ws://127.0.0.1:8000/v1/sign-stream`) |
| `ASL_MODEL_DIR` | ASL service | no | Checkpoint folder relative to `model/` (default `models`) |
| `ASL_SERVICE_ALLOWED_ORIGINS` | ASL service | no | Extra comma-separated WebSocket origins (local origins are always allowed) |

`NEXT_PUBLIC_*` values are compiled into the browser bundle; restart `npm run dev` after changing them.

### MongoDB
Set `MONGODB_URI`, e.g. `mongodb://127.0.0.1:27017/signcall`. Collections are created automatically by Mongoose:
`users`, `roompresences` and `roomsignals`. Presence and signal documents carry `expiresAt` TTL indexes, so MongoDB
removes them automatically.

### Model and checkpoint
| Path | Status |
|---|---|
| `model/models/best_model.pt` | **Production.** BiLSTM, hands + pose (261 features), window 30, experiment `hands_pose_w30_bilstm_e100_s3`; promoted 2026-11-14 (previous file backed up in `model/models/backups/`) |
| `model/models/class_mapping.json` | 100-class label mapping (tracked) |
| `model/models/candidates/hands_pose_w30_bilstm_e100_augtemp_upperpose_s1/` | **Experimental candidate (E2 s1)**, 221 features; exported and verified, **not promoted** |

Inference settings (segmentation, cooldown, default threshold) are in `model/configs/inference.yaml`; the app sends
its own confidence threshold (0.57) when a session starts. To try the candidate without changing production:
```bash
cd model && ASL_MODEL_DIR=models/candidates/hands_pose_w30_bilstm_e100_augtemp_upperpose_s1 PYTHONPATH=src .venv/bin/python -m asl.service
```
`/v1/health` then reports `experiment_id` `…augtemp_upperpose_s1` and `feature_dim` 221. A path that does not exist
gives HTTP 503 (no silent fallback); an unset variable loads production.

## API and WebSocket endpoints

**Next.js (port 3000)**

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/auth/register` | Create an account |
| `POST` | `/api/auth/login` | Verify credentials and set the session cookie |
| `GET` | `/api/auth/me` | Current user (or `null`) |
| `POST` | `/api/auth/logout` | Clear the session cookie |
| `GET` | `/api/rtc/ice-servers`, `/api/turn` | STUN servers, plus short-lived TURN credentials for signed-in users when configured |
| `GET` / `POST` / `DELETE` | `/api/signaling/[roomId]` | Refresh presence and receive messages / send a message / leave (sign-in required) |

**ASL service (`127.0.0.1:8000`)**

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/health` | `ok` with model info (`experiment_id`, `feature_dim`, vocabulary hash) and settings, or 503 `model_unavailable` |
| `GET` | `/v1/labels` | Class index → word |
| `WS` | `/v1/sign-stream` | One session: `start` message, then binary frames (8-byte timestamp + JPEG); server sends `ready`, `sign`, `stats` and `error` messages |

## Testing

```bash
npm test                 # Node test runner: ASL caption gate
npm run lint
npx tsc --noEmit
npm run build
cd model && PYTHONPATH=src .venv/bin/python -m pytest -q
```

Results on 2026-11-26 (this commit): `npm test` 6/6 passed; lint, type check and production build succeeded;
`pytest` 379 passed (with the local checkpoints present). Some model tests need git-ignored local artifacts (checkpoints, recordings) and are skipped
on a fresh clone. There are no automated end-to-end tests of a two-browser call; calls and live captions were
tested manually.

## Model experiments and results

Dataset: 100-word development vocabulary (`dev_100`) from a public ASL video dataset; 3,407 train / 725 validation
/ 706 test clips in a frozen, group-aware split (duplicate and augmented copies kept together). The split is
**not signer-independent** (the dataset has no signer IDs). Models were selected on validation macro-F1; the test
split was evaluated once, after development choices were fixed (`model/docs/evaluation_protocol.md`).

| Model | Change | Validation (5 seeds) | Test (5 seeds) | Status |
|---|---|---|---|---|
| BiLSTM baseline | hands + pose, 261 features | acc 66.6 % | acc 63.9 %, macro-F1 0.634 | Seed 3 is **production** |
| E1 | + temporal augmentation | macro-F1 0.691 | acc 66.1 % | Met the improvement rule (+0.029 macro-F1, 5/5 seeds) |
| E2 | E1 + lower-body pose removed (221 features) | macro-F1 0.701 | acc 67.8 % | Non-inferior; seed 1 exported as **candidate**, not promoted |
| E4 | E2 + spatial augmentation (±5° rotation, ±10 % hand size) | macro-F1 0.704 (+0.003, CI −0.008…+0.015) | not evaluated | **Not adopted** (negative result) |

- **E4** did not meet the predefined rule (≥ +0.02 macro-F1 and better in ≥ 4/5 seeds): it was better in 3/5 seeds,
  regressed some strong classes, and its seed 1 was worse than E2 seed 1. It made the model more robust to rotation.
  Details: `model/reports/e4/README.md`.
- **Offline ≠ real-world.** On a frozen webcam replay set from one signer (10 of the 100 signs, 92 attempts), top-1
  was 40.2 % for production and 51.1 % for E2 s1, about 20 points below offline test accuracy. These numbers come
  from a single, already-inspected development signer and are not a real-world accuracy estimate.
- Sources: `model/reports/paper/final_test/`, `model/reports/e0/`–`e4/`, `model/models/candidates/*/export_report.json`.

## Known limitations and future work

**Limitations**
- Isolated signs only; no continuous signing, grammar or fingerspelling.
- Only "please" is approved for captions; other signs did not meet the live validation rule (≥ 8/10 correct, ≤ 1 wrong).
- Live evidence comes from one signer; accuracy for other signers, cameras and lighting is unknown.
- Large train–validation gap (≈ 99 % vs ≈ 70 %); offline test accuracy ≈ 64–70 % on 100 classes.
- The ASL service runs locally on the signer's computer (CPU) and must be started separately; it is not deployed.
- Speech captions depend on the browser vendor's online service (Chrome/Edge, English only).
- One-to-one calls only; room links are unlisted rather than invitation-controlled; no rate limiting.
- Signalling uses 1 s HTTP polling, which adds connection-setup latency.
- No automated end-to-end call tests.

**Future work**
- Signer-independent data and evaluation with new signers; larger vocabulary.
- Augmentation for hand loss (the largest measured sensitivity) and continuous-signing models.
- WebSocket signalling, room membership checks and rate limits; packaged deployment of the ASL service.

## Further documentation
- [`model/README.md`](model/README.md) — ML pipeline, scripts and current model status
- [`model/docs/evaluation_protocol.md`](model/docs/evaluation_protocol.md) — evaluation and decision rules
- [`model/docs/step7_integration_design.md`](model/docs/step7_integration_design.md) — service/app integration contract
- [`model/reports/`](model/reports) — experiment reports (E0–E4) and paper draft
