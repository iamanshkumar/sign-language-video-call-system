// Validated ASL caption vocabulary.
//
// The recognizer classifies every hand movement into one of its 100 development-vocabulary signs; it has no
// "not a sign" class, and in live tests most of those labels were wrong for this signer. Only signs listed
// here may become captions sent to the other participant. Every other prediction stays local.
//
// Add a sign MANUALLY and only after it passes the live validation rule used for the demo: at least 8/10
// correct captions at ASL_CONFIDENCE_THRESHOLD in a controlled real-camera test, with at most one wrong
// caption. Example: "more" failed that rule (A/B test, 22 Nov 2026) and "computer" scored 0/12 live.
//
// Kept free of React and path aliases so it can be unit-tested directly (tests/asl-vocabulary.test.mjs).

export const APPROVED_ASL_SIGNS: readonly string[] = ["please"];

const approved = new Set(APPROVED_ASL_SIGNS);

export function isApprovedAslSign(label: string | null | undefined): label is string {
  return typeof label === "string" && approved.has(label);
}

/** The fields of a service result this decision needs (a subset of SignResult). */
export interface AslPrediction {
  emitted: string | null;
  confidence: number | null;
}

/**
 * "caption"     -> send it (approved sign, emitted by the service, confidence at/above the threshold)
 * "not_emitted" -> the service did not emit it (rejected, low confidence, cooldown) or the confidence is
 *                  missing/below the threshold
 * "unapproved"  -> emitted, but the sign is not in the validated vocabulary: show locally only
 *
 * The service already applies the threshold and cooldown; the confidence check is repeated here so a
 * misconfigured service can never cause a low-confidence caption.
 */
export type AslCaptionDecision = "caption" | "not_emitted" | "unapproved";

export function aslCaptionDecision(result: AslPrediction, threshold: number): AslCaptionDecision {
  if (!result.emitted) return "not_emitted";
  if (typeof result.confidence !== "number" || !Number.isFinite(result.confidence) || result.confidence < threshold) {
    return "not_emitted";
  }
  return isApprovedAslSign(result.emitted) ? "caption" : "unapproved";
}
