// Browser speech-to-text for live captions (Web Speech API; Chrome and Edge).
// Chrome and Edge send the audio to the browser vendor's online speech service, so this needs an
// internet connection. No audio passes through this app's server.
//
// `SpeechController` holds all recognition logic and has no React dependency (so it can be checked
// with a fake recognizer); `useSpeechRecognition` is a thin React wrapper around it.

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

// ------------------------------------------------------------------ minimal Web Speech API types
// TypeScript's DOM lib does not declare SpeechRecognition itself, only the result types.
interface SpeechAlternativeLike { transcript: string }
interface SpeechResultLike { readonly isFinal: boolean; readonly length: number; [index: number]: SpeechAlternativeLike }
interface SpeechResultListLike { readonly length: number; [index: number]: SpeechResultLike }
export interface SpeechResultEventLike { resultIndex: number; results: SpeechResultListLike }
export interface SpeechErrorEventLike { error: string; message?: string }

export interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onstart: (() => void) | null;
  onresult: ((event: SpeechResultEventLike) => void) | null;
  onerror: ((event: SpeechErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}
export type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

export type SpeechStatus = "inactive" | "starting" | "listening" | "error";
export interface SpeechTranscript { text: string; final: boolean }

export const SPEECH_UNSUPPORTED_MESSAGE =
  "Speech recognition is not available in this browser. Use Google Chrome or Microsoft Edge on a computer.";

export function getSpeechRecognitionConstructor(): SpeechRecognitionConstructor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: SpeechRecognitionConstructor; webkitSpeechRecognition?: SpeechRecognitionConstructor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

function errorMessage(code: string): string {
  switch (code) {
    case "not-allowed":
      return "Microphone access for speech recognition was blocked. Allow the microphone for this site (address bar → site settings), then press Start listening.";
    case "service-not-allowed":
      return "This browser does not allow its speech recognition service here. Use Google Chrome or Microsoft Edge over HTTPS or localhost.";
    case "audio-capture":
      return "No microphone was found for speech recognition. Check that a microphone is connected and not used exclusively by another app.";
    case "network":
      return "The speech recognition service could not be reached. Chrome/Edge speech recognition needs an internet connection (some Chromium browsers, such as Brave, do not provide it).";
    case "language-not-supported":
      return "Speech recognition does not support English (US) in this browser.";
    case "too-many-restarts":
      return "Speech recognition kept stopping unexpectedly. Press Start listening to try again.";
    case "start-failed":
      return "Speech recognition could not start. Press Start listening to try again.";
    default:
      return `Speech recognition stopped with an error (${code}). Press Start listening to try again.`;
  }
}

const MAX_RESTARTS = 6;              // ...within RESTART_WINDOW_MS before giving up
const RESTART_WINDOW_MS = 10_000;
const MAX_NETWORK_ERRORS = 3;        // consecutive, before giving up
const DUPLICATE_FINAL_MS = 1500;     // Chrome on Android can deliver the same final result twice

export interface SpeechControllerHandlers {
  onTranscript: (transcript: SpeechTranscript) => void;
  onStatus: (status: SpeechStatus, error: string | null) => void;
}

export class SpeechController {
  private recognition: SpeechRecognitionLike | null = null;
  private enabled = false;
  private finalizedIndexes = new Set<number>();
  private pendingInterim = "";
  private lastFinal = "";
  private lastFinalAt = 0;
  private restartTimer: ReturnType<typeof setTimeout> | null = null;
  private restartTimes: number[] = [];
  private networkErrors = 0;

  constructor(
    private readonly Recognition: SpeechRecognitionConstructor,
    private readonly handlers: SpeechControllerHandlers,
    private readonly lang = "en-US",
    private readonly now: () => number = () => Date.now(),
  ) {}

  get isEnabled() {
    return this.enabled;
  }

  /** Start listening. Call from a user action (click). No-op if already listening. */
  start() {
    if (this.enabled) return;
    this.enabled = true;
    this.restartTimes = [];
    this.networkErrors = 0;
    this.launch();
  }

  /** Stop listening now. Text still shown as interim is completed as a final caption. */
  stop() {
    this.enabled = false;
    this.teardown();
    this.flushPendingInterim();
    this.handlers.onStatus("inactive", null);
  }

  /** Stop without emitting anything (component unmount). */
  dispose() {
    this.enabled = false;
    this.teardown();
    this.pendingInterim = "";
  }

  private teardown() {
    if (this.restartTimer !== null) clearTimeout(this.restartTimer);
    this.restartTimer = null;
    const recognition = this.recognition;
    this.recognition = null;
    if (!recognition) return;
    recognition.onstart = recognition.onresult = recognition.onerror = recognition.onend = null;
    try {
      recognition.abort();
    } catch {
      // already stopped
    }
  }

  private launch() {
    if (!this.enabled) return;
    const recognition = new this.Recognition();
    recognition.lang = this.lang;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    this.recognition = recognition;
    // Result indexes restart at 0 for every recognition session.
    this.finalizedIndexes = new Set();
    this.pendingInterim = "";
    const isCurrent = () => this.recognition === recognition;

    recognition.onstart = () => {
      if (isCurrent()) this.handlers.onStatus("listening", null);
    };
    recognition.onresult = (event) => {
      if (isCurrent()) this.handleResult(event);
    };
    recognition.onerror = (event) => {
      if (isCurrent()) this.handleError(event.error);
    };
    recognition.onend = () => {
      if (!isCurrent()) return;
      this.recognition = null;
      this.flushPendingInterim();
      if (this.enabled) this.scheduleRestart();
      else this.handlers.onStatus("inactive", null);
    };

    this.handlers.onStatus("starting", null);
    try {
      recognition.start();
    } catch {
      this.fail("start-failed");
    }
  }

  private handleResult(event: SpeechResultEventLike) {
    this.networkErrors = 0;
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const result = event.results[i];
      const text = (result?.[0]?.transcript ?? "").replace(/\s+/g, " ").trim();
      if (result.isFinal) {
        if (this.finalizedIndexes.has(i)) continue; // a final result is reported again in later events
        this.finalizedIndexes.add(i);
        this.emitFinal(text);
      } else if (text) {
        interim = interim ? `${interim} ${text}` : text;
      }
    }
    if (interim && interim !== this.pendingInterim) {
      this.pendingInterim = interim;
      this.handlers.onTranscript({ text: interim, final: false });
    }
  }

  private emitFinal(text: string) {
    const pending = this.pendingInterim;
    this.pendingInterim = "";
    // An empty final after visible interim text would leave an interim caption stuck; complete it instead.
    const finalText = text || pending;
    if (!finalText) return;
    const now = this.now();
    if (finalText === this.lastFinal && now - this.lastFinalAt < DUPLICATE_FINAL_MS) return;
    this.lastFinal = finalText;
    this.lastFinalAt = now;
    this.handlers.onTranscript({ text: finalText, final: true });
  }

  private flushPendingInterim() {
    if (this.pendingInterim) this.emitFinal("");
  }

  private handleError(code: string) {
    if (code === "no-speech" || code === "aborted") return; // onend follows and restarts while enabled
    if (code === "network") {
      this.networkErrors += 1;
      if (this.networkErrors >= MAX_NETWORK_ERRORS) this.fail("network");
      return; // onend follows and restarts (with back-off)
    }
    // Everything else (not-allowed, service-not-allowed, audio-capture, language-not-supported, ...)
    // needs the user to act, so recognition is switched off instead of restarted.
    this.fail(code);
  }

  private scheduleRestart() {
    const now = this.now();
    this.restartTimes = this.restartTimes.filter((t) => now - t < RESTART_WINDOW_MS);
    this.restartTimes.push(now);
    if (this.restartTimes.length > MAX_RESTARTS) {
      this.fail("too-many-restarts");
      return;
    }
    this.handlers.onStatus("starting", null);
    const delay = this.networkErrors > 0 ? 1000 * this.networkErrors : 250;
    this.restartTimer = setTimeout(() => {
      this.restartTimer = null;
      this.launch();
    }, delay);
  }

  private fail(code: string) {
    this.enabled = false;
    this.teardown();
    this.flushPendingInterim();
    this.handlers.onStatus("error", errorMessage(code));
  }
}

// ------------------------------------------------------------------ React hook
const noopSubscribe = () => () => undefined;

export function useSpeechRecognition(onTranscript: (transcript: SpeechTranscript) => void, lang = "en-US") {
  // null during server rendering, then true/false in the browser (no hydration mismatch).
  const supported = useSyncExternalStore<boolean | null>(
    noopSubscribe,
    () => getSpeechRecognitionConstructor() !== null,
    () => null,
  );
  const [state, setState] = useState<{ status: SpeechStatus; error: string | null }>({ status: "inactive", error: null });
  const onTranscriptRef = useRef(onTranscript);
  const controllerRef = useRef<SpeechController | null>(null);

  useEffect(() => {
    onTranscriptRef.current = onTranscript;
  }, [onTranscript]);

  const start = useCallback(() => {
    const Recognition = getSpeechRecognitionConstructor();
    if (!Recognition) {
      setState({ status: "error", error: SPEECH_UNSUPPORTED_MESSAGE });
      return;
    }
    controllerRef.current ??= new SpeechController(Recognition, {
      onTranscript: (transcript) => onTranscriptRef.current(transcript),
      onStatus: (status, error) => setState({ status, error }),
    }, lang);
    controllerRef.current.start();
  }, [lang]);

  const stop = useCallback(() => {
    if (controllerRef.current) controllerRef.current.stop();
    else setState({ status: "inactive", error: null });
  }, []);

  useEffect(() => () => {
    controllerRef.current?.dispose();
    controllerRef.current = null;
  }, []);

  return { supported, status: state.status, error: state.error, start, stop };
}
