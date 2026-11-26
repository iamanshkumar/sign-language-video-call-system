// Unit tests for the validated ASL caption vocabulary gate (src/lib/aslVocabulary.ts).
// Run: npm test   (Node's built-in test runner; Node >= 22.18 strips the TypeScript types itself)
import assert from "node:assert/strict";
import { test } from "node:test";
import { APPROVED_ASL_SIGNS, aslCaptionDecision, isApprovedAslSign } from "../src/lib/aslVocabulary.ts";

const THRESHOLD = 0.57; // ASL_CONFIDENCE_THRESHOLD in src/lib/signStream.ts (unchanged)

// Shapes as sent by the ASL service (model/src/asl/service/app.py event_json): `emitted` is null when the
// service's own threshold, cooldown or training rejection rules blocked the segment.
const result = (label, confidence, emitted = label) => ({ label, confidence, emitted });

test("the approved vocabulary contains exactly 'please'", () => {
  assert.deepEqual([...APPROVED_ASL_SIGNS], ["please"]);
  assert.equal(isApprovedAslSign("please"), true);
  for (const label of ["more", "computer", "Please", "please ", "", null, undefined]) {
    assert.equal(isApprovedAslSign(label), false, String(label));
  }
});

test("'please' at or above the threshold becomes a caption", () => {
  assert.equal(aslCaptionDecision(result("please", 0.99), THRESHOLD), "caption");
  assert.equal(aslCaptionDecision(result("please", 0.57), THRESHOLD), "caption");
});

test("'please' below the threshold is rejected", () => {
  // as the service reports it (status low_confidence, emitted null) ...
  assert.equal(aslCaptionDecision(result("please", 0.548, null), THRESHOLD), "not_emitted");
  // ... and even if a misconfigured service emitted it anyway
  assert.equal(aslCaptionDecision(result("please", 0.56), THRESHOLD), "not_emitted");
  assert.equal(aslCaptionDecision(result("please", null), THRESHOLD), "not_emitted");
  assert.equal(aslCaptionDecision(result("please", Number.NaN), THRESHOLD), "not_emitted");
});

test("unvalidated signs are never captioned, however confident", () => {
  assert.equal(aslCaptionDecision(result("more", 0.99), THRESHOLD), "unapproved");
  assert.equal(aslCaptionDecision(result("computer", 0.99), THRESHOLD), "unapproved");
  for (const label of ["sun", "school", "graduate", "impossible", "print", "africa", "here"]) {
    assert.equal(aslCaptionDecision(result(label, 1.0), THRESHOLD), "unapproved", label);
  }
});

test("segments the service did not emit (rejected, cooldown) are never captioned", () => {
  assert.equal(aslCaptionDecision({ label: null, confidence: null, emitted: null }, THRESHOLD), "not_emitted");
  // cooldown_suppressed: the service classifies it but sets emitted = null; the gate keeps that decision
  assert.equal(aslCaptionDecision(result("please", 0.99, null), THRESHOLD), "not_emitted");
});

test("the gate does not depend on any other field", () => {
  // e.g. top_k containing 'please' must not let an unapproved top-1 through
  const r = { ...result("more", 0.6), top_k: [["more", 0.6], ["please", 0.39]] };
  assert.equal(aslCaptionDecision(r, THRESHOLD), "unapproved");
});
