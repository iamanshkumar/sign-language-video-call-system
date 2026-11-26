"use client";

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { readApiJson } from "@/lib/client-api";
import {
  CAPTION_CHANNEL_INIT,
  CAPTION_CHANNEL_LABEL,
  parseCaptionMessage,
  upsertCaption,
  type CaptionEntry,
  type CaptionMessage,
} from "@/lib/captions";
import { useSpeechRecognition, type SpeechTranscript } from "@/lib/speech";
import { ASL_CONFIDENCE_THRESHOLD, useSignRecognition, type SignResult } from "@/lib/signStream";
import { APPROVED_ASL_SIGNS, aslCaptionDecision } from "@/lib/aslVocabulary";

// TEMPORARY (Day 1 caption transport test): shows a "Send test caption" button.
// Remove this flag, sendTestCaption() and the button once speech/ASL captions are wired in.
const SHOW_TEST_CAPTION_CONTROL = false;

type CaptionChannelState = "none" | "connecting" | "open" | "closed" | "error";
// "speak": this participant's speech is transcribed and sent as captions.
// "sign": reserved for the ASL recognition integration (no speech recognition).
type ParticipantRole = "speak" | "sign" | null;

// Chrome slows timers in a hidden or covered tab (live tests: ASL capture fell to ~1 fps), so ASL capture is
// paused while the page is hidden instead of feeding the recognizer degraded frames.
function subscribeToVisibility(onChange: () => void) {
  document.addEventListener("visibilitychange", onChange);
  return () => document.removeEventListener("visibilitychange", onChange);
}
const BACKGROUND_NOTICE_MS = 8000;
// Shoulder width / frame width: training clips 0.26-0.42; successful live "please" captions 0.305-0.366.
const FRAMING_TOO_FAR = 0.26;
const FRAMING_TOO_CLOSE = 0.42;

type SignalType = "offer" | "answer" | "ice" | "leave";
interface SignalMessage {
  id: string;
  fromClientId: string;
  type: SignalType;
  payload: unknown;
}
interface PresenceResponse {
  participants: string[];
  messages: SignalMessage[];
  error?: string;
}

const forceTurnRelay = process.env.NODE_ENV === "development"
  && process.env.NEXT_PUBLIC_FORCE_TURN_RELAY === "true";

function hasTurnServer(servers: RTCIceServer[]) {
  return servers.some((server) => {
    const urls = Array.isArray(server.urls) ? server.urls : [server.urls];
    return urls.some((url) => /^turns?:/i.test(url));
  });
}

function Icon({ name, className = "" }: React.SVGProps<SVGSVGElement> & { name: "mic" | "micOff" | "camera" | "cameraOff" | "phone" | "copy" | "users" | "spinner" }) {
  const paths: Record<typeof name, React.ReactNode> = {
    mic: <><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10v2a7 7 0 0 0 14 0v-2M12 19v3m-4 0h8"/></>,
    micOff: <><path d="m3 3 18 18M9 9v3a3 3 0 0 0 5.1 2.1M15 9V5a3 3 0 0 0-5.9-.7M5 10v2a7 7 0 0 0 11.8 5M19 10v2m-7 7v3m-4 0h8"/></>,
    camera: <><rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3z"/></>,
    cameraOff: <><path d="m3 3 18 18M10 6h4a2 2 0 0 1 2 2v2l5-3v10l-5-3v2M3 8a2 2 0 0 1 2-2h1m-3 4v6a2 2 0 0 0 2 2h9"/></>,
    phone: <><path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.4 19.4 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7l.5 3.1a2 2 0 0 1-.6 1.7L7.1 10.4a16 16 0 0 0 6 6l1.9-1.9a2 2 0 0 1 1.7-.6l3.1.5a2 2 0 0 1 2.2 2.5z"/></>,
    copy: <><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></>,
    users: <><path d="M16 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2m6-10a4 4 0 1 0 0-8 4 4 0 0 0 0 8zm10 10v-2a4 4 0 0 0-3-3.9m-1-12.1a4 4 0 0 1 0 7.8"/></>,
    spinner: <><path d="M21 12a9 9 0 1 1-6.2-8.6"/></>,
  };
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">{paths[name]}</svg>;
}

function CaptionList({ captions, emptyText }: { captions: CaptionEntry[]; emptyText: string }) {
  return (
    <div className="min-h-[72px] rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm" aria-live="polite">
      {captions.length === 0
        ? <p className="text-slate-400">{emptyText}</p>
        : <ul className="space-y-1.5">
            {captions.map((caption) => (
              <li key={caption.id} className="flex items-start gap-2">
                <span className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${caption.source === "asl" ? "bg-amber-100 text-amber-800" : "bg-sky-100 text-sky-800"}`}>
                  {caption.source === "asl" ? "ASL" : "Speech"}
                </span>
                <span className={caption.final ? "text-slate-900" : "italic text-slate-500"}>{caption.text}</span>
                {caption.confidence !== undefined && <span className="ml-auto shrink-0 text-xs text-slate-400">{Math.round(caption.confidence * 100)}%</span>}
              </li>
            ))}
          </ul>}
    </div>
  );
}

export default function Call({ channelName }: { channelName: string }) {
  const router = useRouter();
  const [clientId] = useState(() => crypto.randomUUID());
  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
  const [remoteStream, setRemoteStream] = useState<MediaStream | null>(null);
  const [participants, setParticipants] = useState<string[]>([]);
  const [callStatus, setCallStatus] = useState("Starting camera…");
  const [error, setError] = useState("");
  const [micOn, setMicOn] = useState(true);
  const [cameraOn, setCameraOn] = useState(true);
  const [copied, setCopied] = useState(false);
  const [audioBlocked, setAudioBlocked] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const localVideoRef = useRef<HTMLVideoElement>(null);
  const remoteVideoRef = useRef<HTMLVideoElement>(null);
  const remoteAudioRef = useRef<HTMLAudioElement>(null);
  const remoteStreamRef = useRef<MediaStream | null>(null);
  const iceServersRef = useRef<RTCIceServer[]>([
    { urls: "stun:stun.l.google.com:19302" },
    { urls: "stun:stun1.l.google.com:19302" },
  ]);
  const iceConfigurationPromiseRef = useRef<Promise<void>>(Promise.resolve());
  const iceConfigurationErrorRef = useRef<string | null>(null);
  const iceCheckTimeoutRef = useRef<number | null>(null);
  const iceServerErrorRef = useRef<string | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const peerRef = useRef<{ clientId: string; connection: RTCPeerConnection } | null>(null);
  const pendingIceRef = useRef<RTCIceCandidateInit[]>([]);
  const cursorRef = useRef("");
  const pollBusyRef = useRef(false);
  const offerSentToRef = useRef("");
  // Set once, by whichever connection-state handler reports "connected" first; never reset.
  const [callStartedAt, setCallStartedAt] = useState<number | null>(null);
  const leaveSentRef = useRef(false);
  const pollErrorRef = useRef<string | null>(null);
  const leavingRef = useRef(false);
  const captionChannelRef = useRef<RTCDataChannel | null>(null);
  const testCaptionCountRef = useRef(0);
  const [captionChannelState, setCaptionChannelState] = useState<CaptionChannelState>("none");
  const [localCaptions, setLocalCaptions] = useState<CaptionEntry[]>([]);
  const [remoteCaptions, setRemoteCaptions] = useState<CaptionEntry[]>([]);
  const signalingUrl = useMemo(() => `/api/signaling/${encodeURIComponent(channelName)}`, [channelName]);

  useEffect(() => {
    let cancelled = false;
    iceConfigurationPromiseRef.current = fetch("/api/turn", { cache: "no-store" })
      .then(async (response) => {
        const data = await readApiJson<{ iceServers?: RTCIceServer[]; error?: string }>(response, "ICE server configuration");
        if (!response.ok) throw new Error(data.error || "Could not load ICE server configuration.");
        const iceServers = data.iceServers ?? [];
        if (forceTurnRelay && !hasTurnServer(iceServers)) {
          throw new Error("Relay-only testing is enabled, but /api/turn returned no TURN server. Configure TURN_URLS and TURN_SHARED_SECRET, then restart Next.js.");
        }
        if (iceServers.length && !cancelled) iceServersRef.current = iceServers;
      })
      .catch((configError: unknown) => {
        if (cancelled) return;
        const message = configError instanceof Error
          ? configError.message
          : "Could not load ICE server configuration.";
        iceConfigurationErrorRef.current = message;
        console.warn("[Signcall] ICE server configuration unavailable:", message);
        if (forceTurnRelay) {
          setCallStatus("TURN configuration unavailable");
          setError(message);
        }
      });

    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const mediaRequest = !window.isSecureContext
      ? Promise.reject(new Error("This page is not secure enough to use your camera. Use http://localhost:3000 on this computer or open the app over HTTPS; a LAN address such as 192.168.x.x needs HTTPS."))
      : navigator.mediaDevices?.getUserMedia
      ? navigator.mediaDevices.getUserMedia({
          audio: true,
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        })
      : Promise.reject(new Error("This browser cannot access a camera. Open the app on localhost or over HTTPS."));

    mediaRequest.then((stream) => {
      if (cancelled) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      localStreamRef.current = stream;
      setLocalStream(stream);
      setError("");
      setCallStatus("Waiting for someone to join");
    }).catch((mediaError: unknown) => {
      const message = mediaError instanceof Error ? mediaError.message : "Camera or microphone permission was denied.";
      setError(`Could not access your camera or microphone: ${message}`);
      setCallStatus("Camera unavailable");
    });

    return () => {
      cancelled = true;
      localStreamRef.current?.getTracks().forEach((track) => track.stop());
      localStreamRef.current = null;
    };
  }, []);

  // Callback refs re-attach the current stream whenever a <video>/<audio> element is (re)mounted,
  // e.g. after the camera is switched off and on, or after the remote tile re-renders.
  const attachLocalVideo = useCallback((element: HTMLVideoElement | null) => {
    localVideoRef.current = element;
    if (element && element.srcObject !== localStreamRef.current) element.srcObject = localStreamRef.current;
  }, []);
  const attachRemoteVideo = useCallback((element: HTMLVideoElement | null) => {
    remoteVideoRef.current = element;
    const stream = remoteStreamRef.current;
    if (element && stream && element.srcObject !== stream) {
      element.srcObject = stream;
      void element.play().catch(() => undefined);
    }
  }, []);
  const attachRemoteAudio = useCallback((element: HTMLAudioElement | null) => {
    remoteAudioRef.current = element;
    const stream = remoteStreamRef.current;
    if (element && stream && element.srcObject !== stream) {
      element.srcObject = stream;
      void element.play()
        .then(() => setAudioBlocked(false))
        .catch(() => setAudioBlocked(true));
    }
  }, []);

  useEffect(() => {
    if (localVideoRef.current) localVideoRef.current.srcObject = localStream;
  }, [localStream]);
  useEffect(() => {
    if (remoteVideoRef.current) {
      remoteVideoRef.current.srcObject = remoteStream;
      if (remoteStream) void remoteVideoRef.current.play().catch(() => undefined);
    }
    if (remoteAudioRef.current) {
      remoteAudioRef.current.srcObject = remoteStream;
      if (remoteStream) {
        void remoteAudioRef.current.play()
          .then(() => setAudioBlocked(false))
          .catch(() => setAudioBlocked(true));
      }
    }
  }, [remoteStream]);

  const sendSignal = useCallback(async (type: SignalType, toClientId: string, payload: object = {}) => {
    if (!clientId) return;
    const response = await fetch(signalingUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fromClientId: clientId, toClientId, type, payload }),
    });
    const data = await readApiJson<{ error?: string }>(response, "Room signaling");
    if (!response.ok) {
      throw new Error(data.error || "Could not send a call signal.");
    }
  }, [clientId, signalingUrl]);

  // RTCPeerConnection.close() does not fire "close" on its data channels, so every place that
  // tears down the peer also drops the caption channel explicitly.
  const closeCaptionChannel = useCallback(() => {
    const channel = captionChannelRef.current;
    captionChannelRef.current = null;
    channel?.close();
    setCaptionChannelState("closed");
  }, []);

  const ensurePeer = useCallback((remoteClientId: string) => {
    if (peerRef.current?.clientId === remoteClientId && peerRef.current.connection.signalingState !== "closed") {
      return peerRef.current.connection;
    }

    peerRef.current?.connection.close();
    pendingIceRef.current = [];
    iceServerErrorRef.current = null;
    if (process.env.NODE_ENV === "development") {
      console.info("[Signcall] Creating peer connection", {
        forceTurnRelay,
        iceServers: iceServersRef.current.map((server) => server.urls),
      });
    }
    const connection = new RTCPeerConnection({
      iceServers: iceServersRef.current,
      ...(forceTurnRelay ? { iceTransportPolicy: "relay" as RTCIceTransportPolicy } : {}),
    });
    localStreamRef.current?.getTracks().forEach((track) => connection.addTrack(track, localStreamRef.current!));
    connection.ontrack = (event) => {
      if (peerRef.current?.connection !== connection) return;
      const stream = remoteStreamRef.current ?? new MediaStream();
      remoteStreamRef.current = stream;
      if (!stream.getTracks().some((track) => track.id === event.track.id)) {
        stream.addTrack(event.track);
      }
      setRemoteStream(stream);
    };
    connection.onicecandidate = (event) => {
      if (!event.candidate || peerRef.current?.connection !== connection || connection.signalingState === "closed") return;
      void sendSignal("ice", remoteClientId, { ...event.candidate.toJSON() }).catch((signalError: unknown) => {
        setError(signalError instanceof Error ? signalError.message : "Could not send network connection details.");
      });
    };
    connection.onicecandidateerror = (event) => {
      if (peerRef.current?.connection !== connection) return;
      const serverUrl = typeof event.url === "string" && event.url ? event.url : "unknown ICE server";
      const errorCode = typeof event.errorCode === "number" ? String(event.errorCode) : "unknown";
      const errorText = typeof event.errorText === "string" && event.errorText.trim()
        ? event.errorText.trim()
        : "The browser did not provide additional details.";
      const diagnostic = `${serverUrl} (ICE error ${errorCode}): ${errorText}`;
      if (process.env.NODE_ENV === "development") {
        // console.error opens Next.js's full-screen error overlay during development.
        // ICE server failures are recoverable diagnostics, so report them as warnings.
        console.warn(`[Signcall] ICE server request failed: ${diagnostic}`);
      }
      if (forceTurnRelay && /^turns?:/i.test(event.url ?? "")) {
        iceServerErrorRef.current = diagnostic;
        setCallStatus("TURN server unavailable");
        setError(`The browser could not reach ${serverUrl} (ICE error ${errorCode}). ${errorText} Check that coturn is running and reachable from both browsers. If they are on different computers, localhost/127.0.0.1 cannot be used as the TURN host.`);
      }
    };
    connection.onicegatheringstatechange = () => {
      if (connection.iceGatheringState !== "complete" || peerRef.current?.connection !== connection) return;
      void connection.getStats().then((stats) => {
        const hasRelayCandidate = [...stats.values()].some((stat) =>
          stat.type === "local-candidate" && stat.candidateType === "relay",
        );
        if (process.env.NODE_ENV === "development") {
          console.info("[Signcall] ICE gathering complete", { hasRelayCandidate, forceTurnRelay });
        }
        if (forceTurnRelay && !hasRelayCandidate) {
          setCallStatus("No TURN relay candidate");
          const lastError = iceServerErrorRef.current ?? iceConfigurationErrorRef.current;
          const detail = lastError ? ` Last error: ${lastError}` : " The browser did not expose a TURN request error.";
          setError(`The browser finished ICE gathering without a TURN relay candidate.${detail} Check that coturn is running, the TURN host and ports are reachable from both browsers, and both services use the same shared secret. localhost/127.0.0.1 only works when both browsers are on the coturn computer.`);
        }
      }).catch((statsError: unknown) => {
        if (process.env.NODE_ENV === "development") {
          console.debug("[Signcall] Could not inspect gathered ICE candidates.", statsError);
        }
      });
    };
    connection.onconnectionstatechange = () => {
      if (peerRef.current?.connection !== connection) return;
      if (connection.connectionState === "connected") {
        if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
        iceCheckTimeoutRef.current = null;
        setError("");
        setCallStatus("Connected");
        setCallStartedAt((previous) => previous ?? Date.now());
        if (process.env.NODE_ENV === "development") {
          void connection.getStats().then((stats) => {
            let selectedPair: RTCIceCandidatePairStats | undefined;
            stats.forEach((stat) => {
              if (stat.type === "transport" && "selectedCandidatePairId" in stat && stat.selectedCandidatePairId) {
                const pair = stats.get(stat.selectedCandidatePairId);
                if (pair?.type === "candidate-pair") selectedPair = pair as RTCIceCandidatePairStats;
              }
            });
            if (!selectedPair) {
              selectedPair = [...stats.values()].find((stat): stat is RTCIceCandidatePairStats =>
                stat.type === "candidate-pair" && stat.state === "succeeded" && stat.nominated,
              );
            }
            const local = selectedPair && stats.get(selectedPair.localCandidateId);
            const remote = selectedPair && stats.get(selectedPair.remoteCandidateId);
            console.log("[Signcall] Selected ICE candidate pair", {
              localType: local?.type === "local-candidate" ? local.candidateType : "unknown",
              remoteType: remote?.type === "remote-candidate" ? remote.candidateType : "unknown",
              relayUsed: local?.type === "local-candidate" && local.candidateType === "relay"
                || remote?.type === "remote-candidate" && remote.candidateType === "relay",
            });
          }).catch((statsError: unknown) => {
            console.debug("[Signcall] Could not inspect selected ICE candidate pair.", statsError);
          });
        }
      } else if (connection.connectionState === "failed") {
        if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
        iceCheckTimeoutRef.current = null;
        setCallStatus("Could not connect");
        const iceFailure = iceServerErrorRef.current ?? iceConfigurationErrorRef.current;
        setError(iceFailure
          ? `WebRTC could not establish a media path. ICE server error: ${iceFailure}. Check that TURN_URLS points to a host and ports both browsers can reach, and that coturn uses the same TURN_SHARED_SECRET.`
          : forceTurnRelay
            ? "Relay-only testing could not establish a media path. Check coturn's relay IP mapping and UDP port range, then rejoin. A localhost TURN address only works for browsers on the coturn computer."
            : "WebRTC could not establish a media path. This network may require TURN; verify TURN_URLS, coturn's relay IP and UDP port range, then rejoin. localhost only works for browsers on the coturn computer.");
      } else if (connection.connectionState === "connecting") {
        setCallStatus("Connecting to participant…");
      } else if (connection.connectionState === "disconnected") {
        setCallStatus("Reconnecting…");
      }
    };
    connection.oniceconnectionstatechange = () => {
      if (peerRef.current?.connection !== connection) return;
      if (connection.iceConnectionState === "checking") {
        setCallStatus("Checking network path…");
        if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
        iceCheckTimeoutRef.current = window.setTimeout(() => {
          if (connection.iceConnectionState === "checking") {
            setCallStatus("Still checking network path");
            setError("WebRTC has not found a working media route yet. If this continues, configure a TURN relay with TURN_URLS and TURN_SHARED_SECRET.");
          }
        }, 15_000);
      } else if (connection.iceConnectionState === "failed") {
        if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
        iceCheckTimeoutRef.current = null;
        setCallStatus("Network relay required");
        setError("Direct connectivity failed. This network needs a TURN relay; configure TURN_URLS and TURN_SHARED_SECRET on the server, then rejoin.");
      } else if (connection.iceConnectionState === "connected" || connection.iceConnectionState === "completed") {
        if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
        iceCheckTimeoutRef.current = null;
        setCallStatus("Connected");
        setCallStartedAt((previous) => previous ?? Date.now());
        setError("");
      }
    };
    // Captions travel on a pre-negotiated data channel. Both peers create it with the same
    // label/id here, before any offer or answer is created or applied, so it is part of the
    // first negotiation and needs no ondatachannel handler.
    const channel = connection.createDataChannel(CAPTION_CHANNEL_LABEL, CAPTION_CHANNEL_INIT);
    const isCurrentChannel = () => captionChannelRef.current === channel;
    channel.onopen = () => {
      if (isCurrentChannel()) setCaptionChannelState("open");
    };
    channel.onclose = () => {
      if (!isCurrentChannel()) return;
      captionChannelRef.current = null;
      setCaptionChannelState("closed");
    };
    channel.onerror = (event) => {
      if (!isCurrentChannel()) return;
      const detail = "error" in event && event.error instanceof Error ? event.error.message : "unknown error";
      console.warn(`[Signcall] Caption channel error: ${detail}`);
      setCaptionChannelState("error");
    };
    channel.onmessage = (event: MessageEvent) => {
      if (!isCurrentChannel()) return;
      const caption = parseCaptionMessage(event.data);
      if (!caption) {
        if (process.env.NODE_ENV === "development") console.warn("[Signcall] Ignored malformed caption message.");
        return;
      }
      setRemoteCaptions((previous) => upsertCaption(previous, caption));
    };
    captionChannelRef.current = channel;
    setCaptionChannelState("connecting");
    setRemoteCaptions([]);

    peerRef.current = { clientId: remoteClientId, connection };
    setCallStatus("Connecting to participant…");
    return connection;
  }, [sendSignal]);

  const applySignal = useCallback(async (message: SignalMessage) => {
    if (message.type === "leave") {
      if (peerRef.current?.clientId === message.fromClientId) {
        peerRef.current.connection.close();
        peerRef.current = null;
        closeCaptionChannel();
        pendingIceRef.current = [];
        offerSentToRef.current = "";
        remoteStreamRef.current = null;
        setAudioBlocked(false);
        setRemoteStream(null);
        setCallStatus("Waiting for someone to join");
      }
      return;
    }

    const connection = ensurePeer(message.fromClientId);
    const isCurrentConnection = () => peerRef.current?.connection === connection && connection.signalingState !== "closed";
    if (message.type === "ice") {
      if (!isCurrentConnection()) return;
      const candidate = message.payload as RTCIceCandidateInit;
      if (connection.remoteDescription) await connection.addIceCandidate(candidate);
      else pendingIceRef.current.push(candidate);
      return;
    }

    if (message.type === "offer") {
      // If storing the first answer failed transiently, the same offer is replayed.
      // Re-send the already-created answer instead of applying the offer twice.
      if (connection.remoteDescription?.type === "offer" && connection.localDescription?.type === "answer") {
        await sendSignal("answer", message.fromClientId, { ...connection.localDescription.toJSON() });
        return;
      }
      await connection.setRemoteDescription(message.payload as unknown as RTCSessionDescriptionInit);
      if (!isCurrentConnection()) return;
      for (const candidate of pendingIceRef.current.splice(0)) await connection.addIceCandidate(candidate);
      const answer = await connection.createAnswer();
      if (!isCurrentConnection()) return;
      await connection.setLocalDescription(answer);
      if (!isCurrentConnection()) return;
      if (connection.localDescription) {
        await sendSignal("answer", message.fromClientId, { ...connection.localDescription.toJSON() });
        setCallStatus("Finding media route…");
      }
      return;
    }

    if (message.type === "answer" && !connection.remoteDescription) {
      await connection.setRemoteDescription(message.payload as unknown as RTCSessionDescriptionInit);
      if (!isCurrentConnection()) return;
      setCallStatus("Finding media route…");
      for (const candidate of pendingIceRef.current.splice(0)) await connection.addIceCandidate(candidate);
    }
  }, [closeCaptionChannel, ensurePeer, sendSignal]);

  useEffect(() => {
    if (!clientId || !localStream) return;
    let stopped = false;
    const poll = async () => {
      if (stopped || leavingRef.current || pollBusyRef.current) return;
      pollBusyRef.current = true;
      try {
        await iceConfigurationPromiseRef.current;
        const query = new URLSearchParams({ clientId });
        if (cursorRef.current) query.set("after", cursorRef.current);
        const response = await fetch(`${signalingUrl}?${query}`, { cache: "no-store" });
        const data = await readApiJson<PresenceResponse>(response, "Room signaling");
        if (!response.ok) throw new Error(data.error || "Could not connect to room signaling.");
        if (stopped) return;

        // Signaling recovered: clear the polling error (only that one) and restore a status
        // that reflects the peer connection instead of "Room signaling unavailable".
        if (pollErrorRef.current !== null) {
          const staleError = pollErrorRef.current;
          pollErrorRef.current = null;
          setError((current) => (current === staleError ? "" : current));
          const state = peerRef.current?.connection.connectionState;
          setCallStatus(state === "connected" ? "Connected" : peerRef.current ? "Connecting to participant…" : "Waiting for someone to join");
        }

        setParticipants(data.participants);
        const otherPeers = data.participants.filter((participantId) => participantId !== clientId);
        const remoteClientId = otherPeers.sort()[0];
        if (otherPeers.length > 1) {
          setError("This free peer-to-peer room supports one other participant at a time.");
        }

        if (peerRef.current && !otherPeers.includes(peerRef.current.clientId)) {
          peerRef.current.connection.close();
          peerRef.current = null;
          closeCaptionChannel();
          pendingIceRef.current = [];
          offerSentToRef.current = "";
          remoteStreamRef.current = null;
          setAudioBlocked(false);
          setRemoteStream(null);
          setCallStatus("Waiting for someone to join");
        }

        if (remoteClientId) {
          const connection = ensurePeer(remoteClientId);
          if (clientId.localeCompare(remoteClientId) < 0 && offerSentToRef.current !== remoteClientId) {
            if (connection.signalingState === "stable") {
              const offer = await connection.createOffer();
              if (stopped || peerRef.current?.connection !== connection) return;
              await connection.setLocalDescription(offer);
              if (stopped || peerRef.current?.connection !== connection) return;
            }

            // Keep retrying the same offer until the signaling API confirms delivery.
            if (connection.signalingState === "have-local-offer" && connection.localDescription) {
              setCallStatus("Calling participant…");
              await sendSignal("offer", remoteClientId, { ...connection.localDescription.toJSON() });
              offerSentToRef.current = remoteClientId;
            }
          }
        } else if (!peerRef.current) {
          setCallStatus("Waiting for someone to join");
        }

        for (const message of data.messages) {
          if (stopped) break;
          await applySignal(message);
          cursorRef.current = message.id;
        }
      } catch (pollError) {
        if (!stopped) {
          const message = pollError instanceof Error ? pollError.message : "Room signaling is unavailable.";
          pollErrorRef.current = message;
          setCallStatus("Room signaling unavailable");
          setError(message);
        }
      } finally {
        pollBusyRef.current = false;
      }
    };

    void poll();
    const timer = window.setInterval(() => void poll(), 1000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
      const peer = peerRef.current;
      peer?.connection.close();
      if (iceCheckTimeoutRef.current !== null) window.clearTimeout(iceCheckTimeoutRef.current);
      iceCheckTimeoutRef.current = null;
      peerRef.current = null;
      closeCaptionChannel();
    };
  }, [applySignal, clientId, closeCaptionChannel, ensurePeer, localStream, sendSignal, signalingUrl]);

  useEffect(() => {
    if (callStartedAt === null) return;
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - callStartedAt) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [callStartedAt]);

  // Leave the room exactly once, from "Leave call" or when the page is closed/reloaded.
  // keepalive lets the request finish while the page unloads; without it the other participant
  // keeps a stale presence entry for up to 30 s.
  const sendLeave = useCallback((keepalive: boolean) => {
    if (leaveSentRef.current || !clientId) return Promise.resolve();
    leaveSentRef.current = true;
    return fetch(`${signalingUrl}?clientId=${encodeURIComponent(clientId)}`, { method: "DELETE", keepalive })
      .then(() => undefined, () => undefined);
  }, [clientId, signalingUrl]);

  useEffect(() => {
    const handlePageHide = () => {
      leavingRef.current = true; // no new polls (a later poll would re-register this client)
      void sendLeave(true);
    };
    window.addEventListener("pagehide", handlePageHide);
    return () => window.removeEventListener("pagehide", handlePageHide);
  }, [sendLeave]);

  async function endCall() {
    setRole(null); // stops ASL frame capture immediately (speech is stopped below)
    // Stop polling and let an in-flight poll finish first: a GET that lands after the DELETE
    // would re-register this client's presence and leave a 30 s "ghost" for the other peer.
    leavingRef.current = true;
    for (let waited = 0; pollBusyRef.current && waited < 3000; waited += 50) {
      await new Promise((resolve) => window.setTimeout(resolve, 50));
    }
    await sendLeave(false);
    peerRef.current?.connection.close();
    peerRef.current = null;
    closeCaptionChannel();
    resumeSpeechOnUnmuteRef.current = false;
    speech.stop();
    localStreamRef.current?.getTracks().forEach((track) => track.stop());
    router.push("/");
  }

  /** Send a caption to the other participant and show it under the local video. Returns true if delivered to an open channel. */
  const sendCaption = useCallback((caption: Omit<CaptionMessage, "type">) => {
    const message: CaptionMessage = { type: "caption", ...caption };
    setLocalCaptions((previous) => upsertCaption(previous, message));
    const channel = captionChannelRef.current;
    if (!channel || channel.readyState !== "open") return false;
    try {
      channel.send(JSON.stringify(message));
      return true;
    } catch (sendError) {
      console.warn("[Signcall] Could not send caption.", sendError);
      return false;
    }
  }, []);

  // ------------------------------------------------------------ speech captions (Web Speech API)
  const [role, setRole] = useState<ParticipantRole>(null);
  // Set when listening was paused by muting the microphone, so unmuting resumes it.
  const resumeSpeechOnUnmuteRef = useRef(false);
  const handleSpeechTranscript = useCallback((transcript: SpeechTranscript) => {
    const text = transcript.text.trim();
    if (!text) return;
    // sendCaption shows it locally and only sends when the caption channel is open.
    sendCaption({ source: "speech", text, final: transcript.final, t: Date.now() });
  }, [sendCaption]);
  const speech = useSpeechRecognition(handleSpeechTranscript);
  const speechActive = speech.status === "listening" || speech.status === "starting";

  // ------------------------------------------------------------ ASL captions (local inference service)
  // Frames are captured only while this participant has chosen "I sign" and the camera is on.
  const handleSign = useCallback((result: SignResult) => {
    // Second gate (the hook already filters): unvalidated signs must never reach sendCaption.
    if (!result.emitted || aslCaptionDecision(result, ASL_CONFIDENCE_THRESHOLD) !== "caption") return;
    sendCaption({
      source: "asl",
      text: result.emitted,
      ...(result.confidence !== null ? { confidence: result.confidence } : {}),
      final: true,
      t: Date.now(),
    });
  }, [sendCaption]);
  const pageVisible = useSyncExternalStore(
    subscribeToVisibility,
    () => document.visibilityState === "visible",
    () => true,
  );
  // Shown after returning to the tab, so the signer knows recognition was paused meanwhile.
  const [backgroundPauseNotice, setBackgroundPauseNotice] = useState(false);
  useEffect(() => {
    let timer: number | null = null;
    const handleVisibility = () => {
      if (timer !== null) window.clearTimeout(timer);
      timer = null;
      if (document.visibilityState === "hidden") {
        setBackgroundPauseNotice(true);
      } else {
        timer = window.setTimeout(() => setBackgroundPauseNotice(false), BACKGROUND_NOTICE_MS);
      }
    };
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibility);
      if (timer !== null) window.clearTimeout(timer);
    };
  }, []);
  const signActive = role === "sign" && cameraOn && localStream !== null && pageVisible;
  const sign = useSignRecognition({ stream: localStream, enabled: signActive, onSign: handleSign });

  function selectRole(next: Exclude<ParticipantRole, null>) {
    setRole(next);
    if (next === "sign") {
      resumeSpeechOnUnmuteRef.current = false;
      speech.stop();
      return;
    }
    if (speechActive) return;
    if (!micOn) {
      resumeSpeechOnUnmuteRef.current = true; // starts when the microphone is turned on
      return;
    }
    speech.start();
  }

  function toggleListening() {
    if (speechActive) {
      resumeSpeechOnUnmuteRef.current = false;
      speech.stop();
    } else if (!micOn) {
      resumeSpeechOnUnmuteRef.current = true;
    } else {
      speech.start();
    }
  }

  // TEMPORARY (Day 1): alternates ASL/speech test captions; the speech one sends an interim
  // result first and its final version 700 ms later to exercise interim -> final replacement.
  function sendTestCaption() {
    testCaptionCountRef.current += 1;
    const n = testCaptionCountRef.current;
    const time = new Date().toLocaleTimeString();
    if (n % 2 === 1) {
      sendCaption({ source: "asl", text: `please (test ${n}, ${time})`, confidence: 0.95, final: true, t: Date.now() });
      return;
    }
    sendCaption({ source: "speech", text: `Test caption ${n}…`, final: false, t: Date.now() });
    window.setTimeout(() => {
      sendCaption({ source: "speech", text: `Test caption ${n} final (${time})`, final: true, t: Date.now() });
    }, 700);
  }

  async function copyInvite() {
    try {
      await navigator.clipboard.writeText(`${window.location.origin}/channel/${encodeURIComponent(channelName)}`);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Clipboard access is unavailable. Copy the room URL from the address bar.");
    }
  }

  function toggleMicrophone() {
    const next = !micOn;
    localStreamRef.current?.getAudioTracks().forEach((track) => { track.enabled = next; });
    setMicOn(next);
    // Speech recognition captures the microphone separately from the call's audio track,
    // so muting the call must pause it explicitly (and unmuting resumes it).
    if (!next && speechActive) {
      resumeSpeechOnUnmuteRef.current = true;
      speech.stop();
    } else if (next && resumeSpeechOnUnmuteRef.current && role === "speak") {
      resumeSpeechOnUnmuteRef.current = false;
      speech.start();
    }
  }

  function toggleCamera() {
    const next = !cameraOn;
    localStreamRef.current?.getVideoTracks().forEach((track) => { track.enabled = next; });
    setCameraOn(next);
  }

  const duration = useMemo(() => `${String(Math.floor(elapsed / 60)).padStart(2, "0")}:${String(elapsed % 60).padStart(2, "0")}`, [elapsed]);
  const otherParticipants = participants.filter((participantId) => participantId !== clientId);
  // Keep the remote tile mounted while a remote stream exists, so a transient participant-list
  // update does not unmount the <video>/<audio> elements.
  const showRemoteTile = otherParticipants.length > 0 || remoteStream !== null;

  return (
    <main className="flex min-h-screen flex-col bg-[#f4f7f6] text-slate-900">
      <header className="flex h-[76px] items-center justify-between border-b border-slate-200/80 bg-white px-5 sm:px-8">
        <Link href="/" className="flex items-center gap-3"><div className="flex h-10 w-10 items-center justify-center rounded-[14px] bg-teal-700 text-white"><span className="text-lg">↗</span></div><span className="text-lg font-bold tracking-tight">signcall<span className="text-teal-700">.</span></span></Link>
        <div className="flex items-center gap-3"><div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600 sm:flex"><span className={`h-2 w-2 rounded-full ${callStatus === "Connected" ? "bg-emerald-500" : error ? "bg-rose-500" : "animate-pulse bg-amber-400"}`} />{callStatus}</div><span className="font-mono text-sm font-medium text-slate-500">{duration}</span></div>
      </header>

      <section className="mx-auto flex w-full max-w-[1500px] flex-1 flex-col px-4 py-5 sm:px-7 sm:py-7">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div><div className="flex items-center gap-2"><h1 className="text-xl font-semibold tracking-tight">{channelName}</h1><span className="rounded-full bg-teal-50 px-2.5 py-1 text-[11px] font-semibold text-teal-800">ROOM</span></div><p className="mt-1 text-sm text-slate-500">A quiet space for a clear conversation.</p></div>
          <div className="flex items-center gap-2"><div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-600"><Icon name="users" className="h-4 w-4"/><span>{otherParticipants.length + 1}</span></div><Button variant="outline" onClick={copyInvite}><Icon name="copy" className="h-4 w-4"/>{copied ? "Copied" : "Invite"}</Button></div>
        </div>

        {error && <div role="alert" className="mb-4 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm leading-6 text-rose-800">{error}</div>}

        <div className={`grid flex-1 content-center gap-4 ${showRemoteTile ? "grid-cols-1 xl:grid-cols-2" : "grid-cols-1"}`}>
          <div className="flex flex-col gap-2">
          <div className={`group relative overflow-hidden rounded-[26px] bg-[#dfe8e3] shadow-sm ${showRemoteTile ? "min-h-[320px]" : "min-h-[390px] sm:min-h-[520px]"}`}>
            {cameraOn && localStream ? <video ref={attachLocalVideo} autoPlay muted playsInline className="absolute inset-0 h-full w-full object-contain" /> : <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-br from-[#e5eee9] to-[#cbdcd3]"><div className="flex h-24 w-24 items-center justify-center rounded-full bg-white text-3xl font-semibold text-teal-800 shadow-sm">Y</div><p className="mt-4 text-sm font-medium text-slate-600">{localStream ? "Your camera is off" : "Waiting for camera permission…"}</p></div>}
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/45 via-transparent to-slate-950/10"/><div className="absolute left-4 top-4 rounded-full border border-white/20 bg-black/25 px-3 py-1.5 text-xs font-medium text-white backdrop-blur-md">You</div><div className="absolute bottom-4 left-4 flex items-center gap-2 text-sm font-medium text-white"><span className="h-2 w-2 rounded-full bg-emerald-400"/>You</div>
            {!micOn && <div className="absolute bottom-3 right-3 rounded-full bg-black/35 p-2 text-white"><Icon name="micOff" className="h-4 w-4"/></div>}
          </div>
          <CaptionList captions={localCaptions} emptyText="Your captions will appear here." />
          </div>

          {showRemoteTile && <div className="flex flex-col gap-2">
          <div className="relative min-h-[320px] overflow-hidden rounded-[26px] bg-[#dfe8e3] shadow-sm">
            {remoteStream ? <><video ref={attachRemoteVideo} autoPlay muted playsInline className="absolute inset-0 h-full w-full object-contain" /><audio ref={attachRemoteAudio} autoPlay playsInline className="hidden" />{audioBlocked && <button type="button" onClick={() => { const audio = remoteAudioRef.current; if (audio) void audio.play().then(() => setAudioBlocked(false)).catch(() => setError("Your browser blocked playback. Check the tab's audio permission and try again.")); }} className="absolute right-4 top-4 rounded-full bg-white px-4 py-2 text-sm font-semibold text-slate-800 shadow-md">Enable sound</button>}</> : <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-br from-[#e8e9f0] to-[#d5d9e7]"><div className="flex h-24 w-24 items-center justify-center rounded-full bg-white text-3xl font-semibold text-indigo-800 shadow-sm">G</div><p className="mt-4 text-sm font-medium text-slate-600">Connecting video…</p></div>}
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/45 via-transparent to-slate-950/10"/><div className="absolute left-4 top-4 rounded-full border border-white/20 bg-black/25 px-3 py-1.5 text-xs font-medium text-white backdrop-blur-md">Guest</div><div className="absolute bottom-4 left-4 flex items-center gap-2 text-sm font-medium text-white"><span className="h-2 w-2 rounded-full bg-emerald-400"/>Participant</div>
          </div>
          <CaptionList captions={remoteCaptions} emptyText="The other participant's captions will appear here." />
          </div>}

          {!showRemoteTile && <div className="absolute bottom-28 left-1/2 hidden -translate-x-1/2 items-center gap-2 rounded-full border border-white/60 bg-white/80 px-4 py-2 text-xs text-slate-500 shadow-sm backdrop-blur-md sm:flex"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-teal-50 text-teal-700">✳</span>{callStatus === "Waiting for someone to join" ? "Share the room link when you’re ready" : callStatus}</div>}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-center gap-3 pb-1">
          <Button variant={micOn ? "outline" : "danger"} size="icon" aria-label={micOn ? "Mute microphone" : "Turn microphone on"} aria-pressed={!micOn} onClick={toggleMicrophone}><Icon name={micOn ? "mic" : "micOff"} className="h-5 w-5"/></Button>
          <Button variant={cameraOn ? "outline" : "danger"} size="icon" aria-label={cameraOn ? "Turn camera off" : "Turn camera on"} aria-pressed={!cameraOn} onClick={toggleCamera}><Icon name={cameraOn ? "camera" : "cameraOff"} className="h-5 w-5"/></Button>
          <Button variant="danger" className="rounded-full px-6" onClick={() => void endCall()}><Icon name="phone" className="h-4 w-4 rotate-[135deg]"/>Leave call</Button>
          {SHOW_TEST_CAPTION_CONTROL && <Button variant="outline" onClick={sendTestCaption}>Send test caption</Button>}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-sm">
          <span className="font-medium text-slate-600">Your role:</span>
          <div className="flex rounded-xl bg-slate-100 p-1" role="radiogroup" aria-label="Your role in this call">
            <button type="button" role="radio" aria-checked={role === "speak"} onClick={() => selectRole("speak")} className={`min-h-9 rounded-lg px-3 font-semibold transition ${role === "speak" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"}`}>I speak</button>
            <button type="button" role="radio" aria-checked={role === "sign"} onClick={() => selectRole("sign")} className={`min-h-9 rounded-lg px-3 font-semibold transition ${role === "sign" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"}`}>I sign</button>
          </div>
          {role === "speak" && <>
            <span className="flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600">
              <span className={`h-2 w-2 rounded-full ${speech.status === "listening" ? "bg-emerald-500" : speech.status === "starting" ? "animate-pulse bg-amber-400" : speech.status === "error" ? "bg-rose-500" : "bg-slate-300"}`} />
              Speech: {speech.status === "listening" ? "listening" : speech.status === "starting" ? "starting…" : speech.status === "error" ? "error" : "inactive"}
            </span>
            <Button variant={speechActive ? "danger" : "secondary"} className="min-h-9 py-1.5" onClick={toggleListening} disabled={speech.supported === false}>{speechActive ? "Stop listening" : "Start listening"}</Button>
          </>}
        </div>
        {role === "speak" && <div className="mx-auto mt-2 max-w-2xl space-y-1 text-center text-xs leading-5">
          {speech.supported === false && <p role="alert" className="text-rose-700">Speech recognition is not available in this browser. Use Google Chrome or Microsoft Edge on a computer.</p>}
          {speech.error && speech.supported !== false && <p role="alert" className="text-rose-700">{speech.error}</p>}
          {!micOn && <p className="text-amber-700">Your microphone is muted, so nothing is transcribed.</p>}
          {speechActive && captionChannelState !== "open" && <p className="text-amber-700">No participant is connected, so captions are shown only to you.</p>}
          <p className="text-slate-400">Speech captions use your browser&apos;s online speech service (Chrome or Edge) and need an internet connection. Use headphones so the other person&apos;s voice is not transcribed.</p>
        </div>}
        {role === "sign" && <div className="mx-auto mt-2 max-w-2xl space-y-1 text-center text-xs leading-5" aria-live="polite">
          <p className="flex flex-wrap items-center justify-center gap-2 text-slate-600">
            <span className="flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1.5">
              <span className={`h-2 w-2 rounded-full ${!signActive ? "bg-slate-300" : sign.status === "ready" ? "bg-emerald-500" : sign.status === "connecting" ? "animate-pulse bg-amber-400" : "bg-rose-500"}`} />
              ASL: {!signActive ? (!cameraOn ? "paused (camera off)" : !pageVisible ? "paused (tab in background)" : "off") : sign.status === "ready" ? (sign.stats?.segment_open ? "sign detected…" : "watching") : sign.status === "connecting" ? "connecting…" : sign.status === "unavailable" ? "service unavailable" : "error"}
            </span>
            {signActive && sign.status === "ready" && sign.stats && <span className="text-slate-400">{sign.stats.fps_processed} fps · hands {sign.stats.hands_visible > 0 ? "visible" : "not visible"}</span>}
          </p>
          {signActive && sign.message && <p role="alert" className="text-rose-700">{sign.message}</p>}
          {backgroundPauseNotice && <p role="status" className="text-amber-700">ASL recognition was paused while this tab was in the background. Keep the call tab in front while you sign.</p>}
          {signActive && sign.status === "ready" && sign.stats && sign.stats.fps_processed > 0 && sign.stats.fps_processed < 24 && <p className="text-amber-700">Only {sign.stats.fps_processed} frames per second are being recognised; the model works best near 30. Close other heavy apps or tabs.</p>}
          {signActive && sign.status === "ready" && sign.stats?.shoulder_width_ratio != null && sign.stats.shoulder_width_ratio < FRAMING_TOO_FAR && <p className="text-amber-700">Move closer to the camera: keep your upper body and both hands in frame.</p>}
          {signActive && sign.status === "ready" && sign.stats?.shoulder_width_ratio != null && sign.stats.shoulder_width_ratio > FRAMING_TOO_CLOSE && <p className="text-amber-700">You are very close to the camera: move back a little so your chest and both hands are visible.</p>}
          {signActive && sign.last && aslCaptionDecision(sign.last, ASL_CONFIDENCE_THRESHOLD) !== "caption" && <p className="text-slate-500">
            {aslCaptionDecision(sign.last, ASL_CONFIDENCE_THRESHOLD) === "unapproved"
              ? `Not sent: “${sign.last.emitted}” (${Math.round((sign.last.confidence ?? 0) * 100)}%) is not in the validated sign list (${APPROVED_ASL_SIGNS.join(", ")}).`
              : sign.last.status === "low_confidence" && sign.last.label
              ? `Not sent: “${sign.last.label}” was only ${Math.round((sign.last.confidence ?? 0) * 100)}% confident (needs ${Math.round(ASL_CONFIDENCE_THRESHOLD * 100)}%). Try the sign again.`
              : sign.last.status === "rejected"
                ? "Not sent: that movement was too short or the hands were not visible enough to recognise."
                : sign.last.emit_block_reason === "cooldown_suppressed" ? "Not sent: repeated too quickly after the previous sign." : "Not sent."}
          </p>}
          <p className="text-slate-400">Recognises isolated signs (not full ASL translation). Captions are sent only for validated signs: {APPROVED_ASL_SIGNS.join(", ")}. Sign one word, then lower your hands. Speech recognition is off for you.</p>
        </div>}
        <p className="mt-3 text-center text-xs text-slate-400">Peer-to-peer video. Keep your hands visible and gestures in frame. · Captions: {captionChannelState === "none" ? "waiting for participant" : captionChannelState}</p>
      </section>
    </main>
  );
}
