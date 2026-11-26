// Caption messages exchanged over the WebRTC "captions" data channel.
// Contract: {"type":"caption","source":"asl"|"speech","text":string,"confidence"?:number,"final":boolean,"t":number}
// Kept free of React and path aliases so it can be reused by the speech/ASL producers and checked in isolation.

export type CaptionSource = "asl" | "speech";

export interface CaptionMessage {
  type: "caption";
  source: CaptionSource;
  text: string;
  confidence?: number;
  final: boolean;
  t: number;
}

export interface CaptionEntry extends CaptionMessage {
  id: string;
}

// Same configuration on both peers: a pre-negotiated channel needs no ondatachannel handler
// and no renegotiation, as long as it is created before the offer/answer exchange.
export const CAPTION_CHANNEL_LABEL = "captions";
export const CAPTION_CHANNEL_INIT: RTCDataChannelInit = { negotiated: true, id: 0, ordered: true };

const MAX_MESSAGE_CHARS = 4096;
const MAX_TEXT_CHARS = 500;
export const MAX_CAPTIONS_PER_SIDE = 6;

/** Parse and validate one incoming data-channel message. Returns null for anything malformed. */
export function parseCaptionMessage(data: unknown): CaptionMessage | null {
  if (typeof data !== "string" || data.length === 0 || data.length > MAX_MESSAGE_CHARS) return null;
  let value: unknown;
  try {
    value = JSON.parse(data);
  } catch {
    return null;
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const message = value as Record<string, unknown>;
  if (message.type !== "caption") return null;
  if (message.source !== "asl" && message.source !== "speech") return null;
  if (typeof message.text !== "string") return null;
  const text = message.text.trim().slice(0, MAX_TEXT_CHARS);
  if (!text) return null;
  if (typeof message.final !== "boolean") return null;
  if (typeof message.t !== "number" || !Number.isFinite(message.t)) return null;
  if (message.confidence !== undefined) {
    if (typeof message.confidence !== "number" || !Number.isFinite(message.confidence)
      || message.confidence < 0 || message.confidence > 1) return null;
  }
  return {
    type: "caption",
    source: message.source,
    text,
    ...(message.confidence !== undefined ? { confidence: message.confidence as number } : {}),
    final: message.final,
    t: message.t,
  };
}

let entryCounter = 0;

/**
 * Add a caption to a list without piling up interim results: if the newest entry from the
 * same source is still interim (final === false), it is replaced; otherwise a new entry is added.
 * The list is capped to the most recent MAX_CAPTIONS_PER_SIDE entries.
 */
export function upsertCaption(list: CaptionEntry[], message: CaptionMessage): CaptionEntry[] {
  let lastSameSource = -1;
  for (let i = list.length - 1; i >= 0; i -= 1) {
    if (list[i].source === message.source) {
      lastSameSource = i;
      break;
    }
  }
  if (lastSameSource >= 0 && !list[lastSameSource].final) {
    const next = list.slice();
    next[lastSameSource] = { ...message, id: list[lastSameSource].id };
    return next;
  }
  entryCounter += 1;
  return [...list, { ...message, id: `${message.t}-${entryCounter}` }].slice(-MAX_CAPTIONS_PER_SIDE);
}
