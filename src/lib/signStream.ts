// Live ASL recognition for the signing participant.
//
// Frames are taken from the call's own camera track (no second camera request), scaled to 640 px wide,
// JPEG-encoded and sent to the local ASL inference service (model/src/asl/service, FastAPI WebSocket on
// this computer). The service runs MediaPipe + the training preprocessing + the trained model and returns
// one event per signing segment; `emitted` events become captions. Nothing here blocks the call: capture
// skips a frame whenever the previous one is still being encoded/sent or the socket is backed up.

import { useEffect, useRef, useState } from "react";
import { aslCaptionDecision } from "@/lib/aslVocabulary";

export const ASL_SERVICE_URL = process.env.NEXT_PUBLIC_ASL_SERVICE_URL || "ws://127.0.0.1:8000/v1/sign-stream";
// Validation-calibrated threshold for ~80 % precision of accepted predictions
// (model/reports/step6/calibration_hands_pose_w30_bilstm_e100_s3.json). Lower-confidence signs are shown to
// the signer as "not sent" but never captioned. Cooldown and smoothing come from configs/inference.yaml.
export const ASL_CONFIDENCE_THRESHOLD = 0.57;
// The recognizer was trained and evaluated at ~30 fps; lower rates make it reject far more segments
// (model/reports/LIVE_INFERENCE_RELIABILITY_AUDIT.md §2.3), so frames are offered at the camera rate.
const TARGET_FPS = 30;
const FRAME_WIDTH = 640;
const JPEG_QUALITY = 0.8;
const MAX_BUFFERED_BYTES = 512 * 1024;
const RECONNECT_MS = 3000;

export type SignServiceStatus = "connecting" | "ready" | "unavailable" | "error";

export interface SignResult {
  type: "sign";
  status: "ok" | "low_confidence" | "rejected";
  label: string | null;
  confidence: number | null;
  top_k: [string, number][];
  emitted: string | null;
  reason: string;
  emit_block_reason: string | null;
}

export interface SignStats {
  fps_processed: number;
  frames_dropped: number;
  hands_visible: number;
  segment_open: boolean;
  shoulder_width_ratio: number | null;
  training_shoulder_width_ratio: number;
}

interface SignState {
  status: SignServiceStatus;
  message: string | null;
  stats: SignStats | null;
  last: SignResult | null;
  model: string | null;
}

const INITIAL_STATE: SignState = { status: "connecting", message: null, stats: null, last: null, model: null };

function parseServerMessage(data: unknown): Record<string, unknown> | null {
  if (typeof data !== "string") return null;
  try {
    const value: unknown = JSON.parse(data);
    return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : null;
  } catch {
    return null;
  }
}

function isSignResult(msg: Record<string, unknown>): msg is Record<string, unknown> & SignResult {
  return msg.type === "sign" && typeof msg.status === "string"
    && (msg.emitted === null || typeof msg.emitted === "string")
    && (msg.confidence === null || typeof msg.confidence === "number");
}

/**
 * Streams the local camera to the ASL service while `enabled` (the participant chose "I sign" and the camera
 * is on). `onSign` is called only for emitted signs in the validated vocabulary (see aslVocabulary.ts). Disabling, unmounting or losing the stream
 * stops capture and closes the connection; an unreachable service is retried every few seconds.
 */
export function useSignRecognition({ stream, enabled, onSign }: {
  stream: MediaStream | null;
  enabled: boolean;
  onSign: (result: SignResult) => void;
}) {
  const [state, setState] = useState<SignState>(INITIAL_STATE);
  const onSignRef = useRef(onSign);

  useEffect(() => {
    onSignRef.current = onSign;
  }, [onSign]);

  useEffect(() => {
    const track = stream?.getVideoTracks()[0];
    if (!enabled || !track) return;

    let disposed = false;
    let socket: WebSocket | null = null;
    let captureTimer: number | null = null;
    let retryTimer: number | null = null;
    let busy = false;
    let lastTs = 0;

    // A private, detached <video> on the call's existing track: independent of the visible preview.
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = new MediaStream([track]);
    void video.play().catch(() => undefined);
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");

    const stopCapture = () => {
      if (captureTimer !== null) window.clearInterval(captureTimer);
      captureTimer = null;
    };

    const retryLater = () => {
      stopCapture();
      if (!disposed && retryTimer === null) retryTimer = window.setTimeout(() => { retryTimer = null; connect(); }, RECONNECT_MS);
    };

    const captureFrame = () => {
      const ws = socket;
      if (busy || disposed || !context || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (ws.bufferedAmount > MAX_BUFFERED_BYTES || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
      const ts = performance.now() / 1000;
      if (ts <= lastTs) return;
      lastTs = ts;
      busy = true;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => {
        if (!blob || disposed || ws.readyState !== WebSocket.OPEN) {
          busy = false;
          return;
        }
        void blob.arrayBuffer().then((jpeg) => {
          if (!disposed && ws.readyState === WebSocket.OPEN) {
            const frame = new Uint8Array(8 + jpeg.byteLength);
            new DataView(frame.buffer).setFloat64(0, ts, true);
            frame.set(new Uint8Array(jpeg), 8);
            ws.send(frame);
          }
        }).catch(() => undefined).finally(() => { busy = false; });
      }, "image/jpeg", JPEG_QUALITY);
    };

    function connect() {
      if (disposed) return;
      if (track!.readyState !== "live") {
        setState((previous) => ({ ...previous, status: "error", message: "The camera stopped. Turn it back on or rejoin the call." }));
        return;
      }
      if (!video.videoWidth || !video.videoHeight) {
        retryTimer = window.setTimeout(() => { retryTimer = null; connect(); }, 200);
        return;
      }
      const width = Math.min(FRAME_WIDTH, video.videoWidth);
      const height = Math.round((width * video.videoHeight) / video.videoWidth / 2) * 2;
      canvas.width = width;
      canvas.height = height;
      setState((previous) => ({ ...previous, status: "connecting", message: null }));

      let ws: WebSocket;
      try {
        ws = new WebSocket(ASL_SERVICE_URL);
      } catch (connectError) {
        const detail = connectError instanceof Error ? connectError.message : "unknown error";
        setState((previous) => ({ ...previous, status: "error", message: `Invalid ASL service address ${ASL_SERVICE_URL}: ${detail}` }));
        return;
      }
      ws.binaryType = "arraybuffer";
      socket = ws;
      ws.onopen = () => {
        ws.send(JSON.stringify({
          type: "start", frame_width: width, frame_height: height,
          settings: { confidence_threshold: ASL_CONFIDENCE_THRESHOLD },
        }));
      };
      ws.onmessage = (event: MessageEvent) => {
        if (disposed || socket !== ws) return;
        const msg = parseServerMessage(event.data);
        if (!msg) return;
        if (msg.type === "ready") {
          const model = msg.model && typeof msg.model === "object" ? (msg.model as { experiment_id?: unknown }).experiment_id : null;
          setState((previous) => ({ ...previous, status: "ready", message: null, model: typeof model === "string" ? model : null }));
          stopCapture();
          captureTimer = window.setInterval(captureFrame, 1000 / TARGET_FPS);
        } else if (isSignResult(msg)) {
          const result = msg as SignResult;
          setState((previous) => ({ ...previous, last: result }));
          // Only validated signs become captions; everything else stays local (shown as "not sent").
          if (aslCaptionDecision(result, ASL_CONFIDENCE_THRESHOLD) === "caption") {
            try {
              onSignRef.current(result);
            } catch (callbackError) {
              console.warn("[Signcall] ASL caption handler failed.", callbackError);
            }
          }
        } else if (msg.type === "stats") {
          setState((previous) => ({ ...previous, stats: msg as unknown as SignStats }));
        } else if (msg.type === "error") {
          const text = typeof msg.message === "string" ? msg.message : "unknown error";
          if (msg.fatal === true) {
            setState((previous) => ({ ...previous, status: "error", message: `ASL service error (${String(msg.code)}): ${text}` }));
          } else if (process.env.NODE_ENV === "development") {
            console.warn(`[Signcall] ASL service skipped a frame (${String(msg.code)}): ${text}`);
          }
        }
      };
      ws.onerror = () => undefined; // onclose follows with the useful state
      ws.onclose = () => {
        if (disposed || socket !== ws) return;
        socket = null;
        // A fatal service error (e.g. model_unavailable) keeps its own message; otherwise the service is down.
        setState((previous) => previous.status === "error" && previous.message
          ? previous
          : {
              ...previous,
              status: "unavailable",
              message: `The ASL recognition service is not reachable at ${ASL_SERVICE_URL}. Start it on this computer (cd model && PYTHONPATH=src .venv/bin/python -m asl.service). Retrying…`,
            });
        retryLater();
      };
    }

    // First connection attempt runs outside the effect body (state updates happen in callbacks only).
    retryTimer = window.setTimeout(() => { retryTimer = null; connect(); }, 0);

    return () => {
      disposed = true;
      stopCapture();
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      const ws = socket;
      socket = null;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) ws.close(1000, "stopped");
      video.pause();
      video.srcObject = null; // the call's camera track itself keeps running
    };
  }, [enabled, stream]);

  return state;
}
