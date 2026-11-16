"""Live-evaluation helpers: frame sources, attempt/event matching and scoring (no model code).

Used by scripts/s6_03_webcam_eval.py. Kept free of camera/GUI calls (except inside CameraSource)
so the scoring can be unit-tested.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from asl.inference.capture_metrics import FrameInfo, driver_timestamp


# ---------------------------------------------------------------- frame sources
class CameraSource:
    """OpenCV camera. read() -> (ok, rgb frame, t seconds since start on the monotonic clock).

    A width/height/fps can be requested (the camera may deliver something else; the delivered
    values are recorded). Unthreaded, read() blocks in cap.read(): if processing a frame takes
    longer than one camera period, the next read waits for the following frame and every second
    frame is skipped (measured in session 2: 43.5 ms loop vs 33.3 ms period -> 15 fps), and drops
    are not observable (`dropped` is None).

    threaded=True: a reader thread calls cap.read() continuously, timestamps each frame when it
    arrives and keeps only the newest; read() returns the newest frame not yet returned (waiting
    only if none is new). Frames replaced before being read are counted in `dropped`.

    Instrumentation (B5, measurement only): every read() also sets `last_info` (a FrameInfo with the capture
    sequence number, arrival time, frames skipped before it, read wait, conversion time and the driver's
    CAP_PROP_POS_MSEC when it reports a positive value); `read_info()` returns it with the frame. `captured`
    counts frames received from the driver on both paths (the unthreaded path previously left it at 0);
    `arrivals` holds the arrival time of every frame the reader thread received (threaded only).
    """

    kind = "camera"

    def __init__(self, index: int, width: int | None = None, height: int | None = None, fps: float | None = None,
                 capture=None, threaded: bool = False):
        import cv2

        self.cv2 = cv2
        self.cap = capture if capture is not None else cv2.VideoCapture(index)
        self.requested = {"width": width, "height": height, "fps": fps}
        for prop, val in ((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                          (cv2.CAP_PROP_FPS, fps)):
            if val:
                self.cap.set(prop, val)
        self.t0 = time.monotonic()
        self.threaded = threaded
        self.dropped = 0 if threaded else None
        self.captured = 0
        self.last_info: FrameInfo | None = None
        self.arrivals: list[float] | None = [] if threaded else None
        self._returned_seq, self._closed = 0, False
        t_read = time.perf_counter()
        ok, frame = self.cap.read()
        first_wait_ms = 1000.0 * (time.perf_counter() - t_read)
        if not ok:
            self.cap.release()
            raise RuntimeError(f"cannot read from camera {index}: not authorized or no device "
                               "(macOS: System Settings > Privacy & Security > Camera, enable the app "
                               "running this command, then restart it)")
        self.height, self.width = frame.shape[:2]
        self.reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0) or None
        self._first = (frame, time.monotonic() - self.t0, first_wait_ms, self._driver_ts())
        self.captured = 1
        if threaded:
            import threading

            self._cond = threading.Condition()
            self._latest = (frame, self._first[1], 1, self._first[3])  # (frame, t, sequence number, driver ts)
            self.arrivals.append(self._first[1])
            self._eof, self._stop = False, False
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    def _driver_ts(self) -> float | None:
        try:
            return driver_timestamp(self.cap.get(self.cv2.CAP_PROP_POS_MSEC))
        except Exception:
            return None

    def _reader(self) -> None:
        seq = 1
        while not self._stop:
            ok, frame = self.cap.read()
            t = time.monotonic() - self.t0
            dts = self._driver_ts() if ok else None
            with self._cond:
                if not ok:
                    self._eof = True
                    self._cond.notify_all()
                    return
                seq += 1
                self._latest, self.captured = (frame, t, seq, dts), seq
                self.arrivals.append(t)
                self._cond.notify_all()

    def _convert(self, frame, t, seq, skipped, wait_ms, dts):
        t_conv = time.perf_counter()
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        self.last_info = FrameInfo(seq, t, "app_arrival_monotonic", skipped, wait_ms,
                                   1000.0 * (time.perf_counter() - t_conv), dts)
        return True, rgb, t

    def read(self):
        if self.threaded:
            t_wait = time.perf_counter()
            with self._cond:
                while self._latest[2] <= self._returned_seq and not self._eof:
                    if not self._cond.wait(timeout=2.0):
                        return False, None, None
                if self._latest[2] <= self._returned_seq:
                    return False, None, None
                frame, t, seq, dts = self._latest
                skipped = seq - self._returned_seq - 1
                self.dropped += skipped
                self._returned_seq = seq
            return self._convert(frame, t, seq, skipped, 1000.0 * (time.perf_counter() - t_wait), dts)
        if self._first is not None:
            (frame, t, wait_ms, dts), self._first = self._first, None
        else:
            t_wait = time.perf_counter()
            ok, frame = self.cap.read()
            wait_ms = 1000.0 * (time.perf_counter() - t_wait)
            if not ok:
                return False, None, None
            t = time.monotonic() - self.t0
            dts = self._driver_ts()
            self.captured += 1
        self._returned_seq += 1          # unthreaded: every received frame is returned (seq = read count)
        return self._convert(frame, t, self._returned_seq, 0, wait_ms, dts)

    def read_info(self):
        """read() plus the FrameInfo of the returned frame: (ok, rgb, t, info)."""
        ok, rgb, t = self.read()
        return ok, rgb, t, (self.last_info if ok else None)

    def now(self) -> float:
        return time.monotonic() - self.t0

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.threaded:
            self._stop = True
            self._thread.join(timeout=2.0)
        self.cap.release()


class VideoReplaySource:
    """A recorded clip replayed in real time, as a camera would deliver it (SIMULATION ONLY).

    read() waits until the next frame's timestamp on the wall clock; if processing fell behind, it
    returns the newest frame that is due and counts the skipped ones as dropped - like a live
    camera that always shows the current image. Timestamps are the clip's own frame times.
    """

    kind = "video_replay"

    def __init__(self, path: str, clock=time.monotonic, sleep=time.sleep):
        import av

        with av.open(path) as c:
            s = c.streams.video[0]
            fps = float(s.average_rate) if s.average_rate else 30.0
            self.frames = [(f.time if f.time is not None else i / fps, f.to_ndarray(format="rgb24"))
                           for i, f in enumerate(c.decode(s))]
        if not self.frames:
            raise RuntimeError(f"no decodable frames in {path}")
        t_first = self.frames[0][0]
        self.frames = [(t - t_first, img) for t, img in self.frames]
        self.height, self.width = self.frames[0][1].shape[:2]
        self.clock, self.sleep = clock, sleep
        self.t0 = clock()
        self.i = 0
        self.dropped = 0
        self.last_info: FrameInfo | None = None
        self.threaded = None

    @property
    def arrivals(self) -> list[float]:
        """Clip times of every frame consumed so far (returned or skipped as already due)."""
        return [t for t, _ in self.frames[:self.i]]

    @property
    def captured(self) -> int:
        """Clip frames consumed so far (returned or skipped as already due)."""
        return self.i

    def now(self) -> float:
        return self.clock() - self.t0

    def read(self):
        if self.i >= len(self.frames):
            return False, None, None
        due = self.now()
        j = self.i
        while j + 1 < len(self.frames) and self.frames[j + 1][0] <= due:
            j += 1  # newer frames are already due: skip to the newest one
        skipped = j - self.i
        self.dropped += skipped
        t, img = self.frames[j]
        wait_ms = 0.0
        if t > due:
            t_wait = time.perf_counter()
            self.sleep(t - due)
            wait_ms = 1000.0 * (time.perf_counter() - t_wait)
        self.i = j + 1
        self.last_info = FrameInfo(j + 1, t, "video_pts", skipped, wait_ms, None, None)
        return True, img, t

    def read_info(self):
        ok, rgb, t = self.read()
        return ok, rgb, t, (self.last_info if ok else None)

    def close(self):
        pass


# ---------------------------------------------------------------- attempts and scoring
@dataclass
class Attempt:
    index: int
    expected: str
    start_s: float              # "GO / sign now" prompt (stream time)
    end_s: float                # end of the signing window
    ready_start_s: float | None = None  # "get ready" prompt (the sign's name is shown from here)
    go_gate_wait_s: float | None = None  # extra WAIT time spent waiting for the hands to go down
    hands_down_at_go: bool | None = None  # False: GO was given after max wait with hands still visible
    hand_frames: int = 0
    frames: int = 0
    events: list = field(default_factory=list)        # (event, emitted_at_s) answering this attempt
    early_events: list = field(default_factory=list)  # signed during this attempt's READY phase


def assign_events(attempts: list[Attempt], events: list[tuple], grace_s: float) -> list[tuple]:
    """Attach each (SignEvent, emitted_at_s) to an attempt.

    - signing started (recorded `run_start_s`/`first_hand_s`) inside an attempt's GO window [start, end) -> that
      attempt's answers, however late it ends (session 3: a sign forced-cut past the 5 s window, and
      the tail segment after the cut, were pushed into the next prompt's WAIT phase);
    - otherwise by end of signing (`last_hand_s`): [start, end + grace) of an attempt -> its answers
      (a segment started in WAIT and ended after GO stays here and is scored as pre_go); the grace
      never extends into the next attempt's READY phase;
    - [ready_start, start) of an attempt -> that attempt's `early_events` (signed before "GO";
      reported, never scored as the answer);
    - anything else -> returned as orphans.
    """
    order = sorted(attempts, key=lambda a: a.start_s)
    limits = {}
    for a, nxt in zip(order, order[1:] + [None]):
        stop = a.end_s + grace_s
        if nxt is not None:
            stop = min(stop, nxt.ready_start_s if nxt.ready_start_s is not None else nxt.start_s)
        limits[id(a)] = stop
    orphans = []
    for ev, at in events:
        # only a recorded first hand frame: start_s includes the pre-roll, so older logs keep the old rule
        first = _recorded_run_start(ev)
        a = None if first is None else next((a for a in order if a.start_s <= first < a.end_s), None)
        if a is not None:
            a.events.append((ev, at))
            continue
        key = ev.last_hand_s if ev.last_hand_s is not None else ev.end_s
        a = next((a for a in order if a.start_s <= key < limits[id(a)]), None)
        if a is not None:
            a.events.append((ev, at))
            continue
        a = next((a for a in order if a.ready_start_s is not None and a.ready_start_s <= key < a.start_s), None)
        (a.early_events.append((ev, at)) if a is not None else orphans.append((ev, at)))
    return orphans


def _recorded_run_start(ev) -> float | None:
    """Start of signing: first hand frame of the uninterrupted hand run (a segment continuing a forced
    cut starts where the cut segment's run started), or None if the event did not record it."""
    for k in ("run_start_s", "first_hand_s"):
        if getattr(ev, k, None) is not None:
            return getattr(ev, k)
    return None


def _signing_start(ev) -> float:
    """Start of signing (falls back to the segment start, incl. pre-roll, for old events)."""
    r = _recorded_run_start(ev)
    return r if r is not None else ev.start_s


def _outcome(p, expected: str) -> str:
    return "correct" if p.status == "ok" and p.label == expected else "wrong" if p.status == "ok" else p.status


def attempt_row(a: Attempt) -> dict:
    """LEGACY (scorer v3) raw-prediction view of one attempt. Not the user-facing score: use `score_attempt`.

    Kept unchanged for the frozen experiment generators (e0_02, s6_06), which select the answer segment's
    landmarks with it, and as the source of the `legacy_v3_*` columns of `score_attempt`. It scores the model
    prediction, not the emission: the answer may be a rejected or low-confidence segment, and `duplicates`
    counts every further non-suppressed post-GO segment, emitted or not.

    The answer is the first event of the attempt that is not suppressed (cooldown) and whose
    signing started at or after GO (first hand frame >= GO). Events whose hands were already up
    before GO mix rest and sign; they are reported as `pre_go_events`, not scored. If an attempt has
    only such events its outcome is "pre_go_only". `legacy_*` keeps the previous rule (first event
    of the attempt, whatever its start) so earlier sessions stay comparable.
    """
    live = [(e, at) for e, at in a.events if not getattr(e, "suppressed", False)]
    post = [(e, at) for e, at in live if _signing_start(e) >= a.start_s]
    pre = [(e, at) for e, at in live if _signing_start(e) < a.start_s]
    row = {"attempt": a.index, "expected": a.expected, "ready_start_s": a.ready_start_s, "start_s": a.start_s,
           "end_s": a.end_s, "events": len(a.events), "duplicates": max(0, len(post) - 1),
           "suppressed_events": len(a.events) - len(live), "pre_go_events": len(pre),
           "pre_go_labels": [e.prediction.label for e, _ in pre],
           "early_events": len(a.early_events), "go_gate_wait_s": a.go_gate_wait_s,
           "hands_down_at_go": a.hands_down_at_go,
           "early_labels": [e.prediction.label for e, _ in a.early_events],
           "hand_visible_fraction": a.hand_frames / a.frames if a.frames else 0.0}
    if a.events:
        e0 = a.events[0][0]
        row["legacy_outcome"] = _outcome(e0.prediction, a.expected)
        row["legacy_predicted"] = e0.prediction.label
    else:
        row["legacy_outcome"], row["legacy_predicted"] = "missed", None
    if not post:
        return {**row, "outcome": "pre_go_only" if pre else "missed", "status": None, "predicted": None,
                "confidence": None, "in_top5": False,
                "reason": "only segments that started before GO" if pre else "no segment detected",
                "delay_s": None, "segment_frames": None, "forced_cut": None, "segment_start_s": None,
                "first_hand_s": None, "last_hand_s": None, "started_before_go": bool(pre) or None}
    ev, at = post[0]
    p = ev.prediction
    return {**row, "outcome": _outcome(p, a.expected), "status": p.status, "predicted": p.label,
            "confidence": p.confidence, "in_top5": any(l == a.expected for l, _ in p.top_k), "reason": p.reason,
            "delay_s": None if ev.last_hand_s is None else at - ev.last_hand_s, "segment_frames": ev.frames,
            "forced_cut": ev.forced, "segment_start_s": ev.start_s, "first_hand_s": _signing_start(ev),
            "last_hand_s": ev.last_hand_s, "started_before_go": False,
            "top3": [(l, round(c, 3)) for l, c in p.top_k[:3]]}


# ---------------------------------------------------------------- canonical emission scorer (scorer v4)
SCORER_VERSION = 4
OUTCOMES = ("correct", "incorrect", "missed_no_segment", "missed_not_emitted", "missed_pre_go_only")


def _not_emitted_reason(e) -> str | None:
    """Why a segment produced no emission (None if it was emitted).

    Schema v4 events carry the recognizer's own decision (`emit_block_reason`: rejected, low_confidence,
    cooldown_suppressed, smoother_withheld; first blocking decision in the recognizer's order), which is used
    as is. For legacy events only what the record makes certain is used: the status (rejected,
    low_confidence) and an explicitly stored `suppressed`. An accepted, non-emitted legacy event whose
    suppression was not stored is "unknown_legacy" (cooldown or smoother cannot be told apart)."""
    if e.emitted is not None:
        return None
    observed = getattr(e, "emit_block_reason", None)
    if observed is not None:
        return observed
    if e.prediction.status == "rejected":
        return "rejected"
    if e.prediction.status == "low_confidence":
        return "low_confidence"
    suppressed = getattr(e, "suppressed", None)
    if suppressed is None:
        return "unknown_legacy"
    return "cooldown_suppressed" if suppressed else "smoother_withheld"


def _uncertainties(post: list, pre: list) -> list[str]:
    """What a legacy event record leaves uncertain for this attempt (empty for schema v4 events)."""
    out = []
    if any(_recorded_run_start(e) is None for e, _ in post + pre):
        out.append("signing_start_from_segment_start")   # v1: GO split uses start_s (includes the pre-roll)
    if any(_not_emitted_reason(e) == "unknown_legacy" for e, _ in post):
        out.append("not_emitted_reason_unknown")
    if any(getattr(e, "suppressed", None) is None for e, _ in post):
        out.append("suppression_not_recorded")
    return out


def answer_event(a: Attempt):
    """(event, emitted_at_s) of the attempt's answer under the canonical rule - the first emitted segment whose
    signing started at or after GO - or None."""
    return next(((e, at) for e, at in a.events if _signing_start(e) >= a.start_s and e.emitted is not None), None)


def score_attempt(a: Attempt) -> dict:
    """Canonical user-facing score of one attempt: what the recognizer EMITTED (scorer v4).

    Matching: events are attached to attempts by `assign_events` (each event to at most one attempt, so no
    prediction is counted twice). Of an attempt's events, only those whose signing started at or after GO
    (`_signing_start` >= start_s; strict rule) are candidates, in emission order.

    Outcome (exactly one per attempt):
    - correct / incorrect: the first emitted label among the post-GO segments equals / differs from `expected`;
    - missed_not_emitted: post-GO segments exist but none was emitted (`not_emitted_reasons` says why:
      rejected, low_confidence, cooldown_suppressed, smoother_withheld; unknown_legacy for an old record that
      cannot tell cooldown from smoother);
    - missed_pre_go_only: the attempt's only segments started before GO (hands up in WAIT; not scorable under
      the strict rule, whether or not they were emitted);
    - missed_no_segment: no segment at all was attached to the attempt.
    Further emitted post-GO labels are `duplicate_emissions`. Raw-prediction fields (`raw_*`) are a separate
    diagnostic: the first post-GO segment the training rules accepted, whether or not it was emitted.
    `legacy_v3_*` repeat `attempt_row` for comparison with older reports. `uncertainties` lists what legacy
    event records leave uncertain (empty for schema v4). Cooldown counts keep the two meanings apart:
    `cooldown_condition_after_go` = segments that started inside the cooldown (the `suppressed` flag, rejected ones
    included); `cooldown_blocked_after_go` = segments the cooldown actually kept from being emitted
    (`SignEvent.cooldown_blocked`); `suppression_unknown_after_go` = legacy events that did not record the
    flag. Input events are not modified.
    """
    post = [(e, at) for e, at in a.events if _signing_start(e) >= a.start_s]
    pre = [(e, at) for e, at in a.events if _signing_start(e) < a.start_s]
    emitted = [(e, at) for e, at in post if e.emitted is not None]
    blocked = [r for r in (_not_emitted_reason(e) for e, _ in post) if r is not None]
    if emitted:
        ans, at = answer_event(a)
        outcome = "correct" if ans.emitted == a.expected else "incorrect"
    else:
        ans = at = None
        outcome = "missed_not_emitted" if post else ("missed_pre_go_only" if pre else "missed_no_segment")
    raw = next((e for e, _ in post if e.prediction.status != "rejected"), None)
    legacy = attempt_row(a)
    p = ans.prediction if ans is not None else None
    return {
        "attempt": a.index, "expected": a.expected, "ready_start_s": a.ready_start_s, "start_s": a.start_s,
        "end_s": a.end_s, "go_gate_wait_s": a.go_gate_wait_s, "hands_down_at_go": a.hands_down_at_go,
        "hand_visible_fraction": a.hand_frames / a.frames if a.frames else 0.0,
        "outcome": outcome, "answered": ans is not None, "correct": outcome == "correct",
        "answer": None if ans is None else ans.emitted,
        "answer_confidence": None if p is None else p.confidence,
        "answer_in_top5": bool(p is not None and any(l == a.expected for l, _ in p.top_k)),
        "answer_top3": None if p is None else [(l, round(c, 3)) for l, c in p.top_k[:3]],
        "delay_s": None if ans is None or ans.last_hand_s is None else at - ans.last_hand_s,
        "answer_segment_frames": None if ans is None else ans.frames,
        "answer_forced_cut": None if ans is None else ans.forced,
        "answer_segment_start_s": None if ans is None else ans.start_s,
        "answer_first_hand_s": None if ans is None else _signing_start(ans),
        "answer_last_hand_s": None if ans is None else ans.last_hand_s,
        "duplicate_emissions": max(0, len(emitted) - 1),
        "segments": len(a.events), "segments_after_go": len(post), "segments_pre_go": len(pre),
        "emitted_after_go": len(emitted), "emitted_pre_go": sum(e.emitted is not None for e, _ in pre),
        "rejected_after_go": sum(e.prediction.status == "rejected" for e, _ in post),
        "low_confidence_after_go": sum(e.prediction.status == "low_confidence" for e, _ in post),
        "cooldown_condition_after_go": sum(getattr(e, "suppressed", None) is True for e, _ in post),
        "cooldown_blocked_after_go": sum(_not_emitted_reason(e) == "cooldown_suppressed" for e, _ in post),
        "suppression_unknown_after_go": sum(getattr(e, "suppressed", None) is None for e, _ in post),
        "not_emitted_after_go": len(blocked),
        "not_emitted_reasons": dict(Counter(blocked)),
        "rejection_reasons_after_go": [e.prediction.reason for e, _ in post if e.prediction.status == "rejected"],
        "no_segment_after_go": not post,
        "pre_go_labels": [e.prediction.label for e, _ in pre],
        "early_events": len(a.early_events), "early_labels": [e.prediction.label for e, _ in a.early_events],
        "raw_answer": None if raw is None else raw.prediction.label,
        "raw_status_first_after_go": post[0][0].prediction.status if post else None,
        "raw_correct": bool(raw is not None and raw.prediction.label == a.expected),
        "raw_in_top5": bool(raw is not None and any(l == a.expected for l, _ in raw.prediction.top_k)),
        "raw_differs_from_answer": (None if raw is None else raw.prediction.label) != (None if ans is None else ans.emitted),
        "legacy_v3_outcome": legacy["outcome"], "legacy_v3_predicted": legacy["predicted"],
        "legacy_v3_duplicates": legacy["duplicates"],
        "uncertainties": _uncertainties(post, pre),
        "scorer_version": SCORER_VERSION,
    }


def summarize_scored(rows: list[dict]) -> dict:
    """Session summary of `score_attempt` rows with explicit numerators and denominators (scorer v4)."""
    n = len(rows)
    out = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    if sum(out.values()) != n:
        raise ValueError("every attempt must have exactly one outcome")
    answered = [r for r in rows if r["answered"]]
    delays = [r["delay_s"] for r in rows if r["delay_s"] is not None]
    reasons, rej = Counter(), Counter()
    for r in rows:
        reasons.update(r["not_emitted_reasons"])
        rej.update(r["rejection_reasons_after_go"])
    per_sign: dict[str, list] = {}
    for r in rows:
        per_sign.setdefault(r["expected"], []).append(r["correct"])

    def ratio(a, b):
        return {"numerator": a, "denominator": b, "value": a / b if b else None}

    def q(xs, p):
        return float(np.percentile(xs, p)) if xs else None
    return {
        "scorer_version": SCORER_VERSION,
        "scoring": "emission: first emitted label among segments whose signing started at/after GO",
        "attempts": n, "outcomes": out, "answered": len(answered),
        "accuracy": ratio(out["correct"], n),                                  # correct emitted / all attempts
        "coverage": ratio(len(answered), n),                                   # answered / all attempts
        "precision_when_answered": ratio(out["correct"], len(answered)),       # correct / answered
        "top5_when_answered": ratio(sum(r["answer_in_top5"] for r in answered), len(answered)),
        "attempts_with_duplicates": sum(r["duplicate_emissions"] > 0 for r in rows),
        "duplicate_emissions": sum(r["duplicate_emissions"] for r in rows),
        "segments": {"attached": sum(r["segments"] for r in rows),
                     "after_go": sum(r["segments_after_go"] for r in rows),
                     "pre_go": sum(r["segments_pre_go"] for r in rows),
                     "emitted_after_go": sum(r["emitted_after_go"] for r in rows),
                     "emitted_pre_go": sum(r["emitted_pre_go"] for r in rows),
                     "rejected_after_go": sum(r["rejected_after_go"] for r in rows),
                     "low_confidence_after_go": sum(r["low_confidence_after_go"] for r in rows),
                     "cooldown_condition_after_go": sum(r["cooldown_condition_after_go"] for r in rows),
                     "cooldown_blocked_after_go": sum(r["cooldown_blocked_after_go"] for r in rows),
                     "early_wait_phase": sum(r["early_events"] for r in rows)},
        "not_emitted_reasons_after_go": dict(reasons),
        "rejection_reasons_after_go": dict(rej),
        "raw_diagnostic": {"raw_accuracy": ratio(sum(r["raw_correct"] for r in rows), n),
                           "raw_top5": ratio(sum(r["raw_in_top5"] for r in rows), n),
                           "attempts_raw_differs_from_answer": sum(bool(r["raw_differs_from_answer"]) for r in rows)},
        "delay_s": {"n": len(delays), "median": q(delays, 50), "p95": q(delays, 95)},
        "confidence_correct_median": q([r["answer_confidence"] for r in rows if r["correct"]], 50),
        "confidence_incorrect_median": q([r["answer_confidence"] for r in rows if r["outcome"] == "incorrect"], 50),
        "per_sign_accuracy": {k: sum(v) / len(v) for k, v in sorted(per_sign.items())},
        "mean_hand_visible_fraction": float(np.mean([r["hand_visible_fraction"] for r in rows])) if rows else None,
        "attempts_with_uncertainty": dict(Counter(u for r in rows for u in r["uncertainties"])),
        "legacy_v3": {"outcomes": dict(Counter(r["legacy_v3_outcome"] for r in rows)),
                      "attempts_with_duplicates": sum(r["legacy_v3_duplicates"] > 0 for r in rows)},
    }


def summarize(rows: list[dict]) -> dict:
    """LEGACY (scorer v3) summary of `attempt_row` rows. Use `summarize_scored` for `score_attempt` rows."""
    n = len(rows)
    out = Counter(r["outcome"] for r in rows)
    answered = [r for r in rows if r["status"] == "ok"]
    delays = [r["delay_s"] for r in rows if r["delay_s"] is not None]
    conf_ok = [r["confidence"] for r in rows if r["outcome"] == "correct"]
    conf_bad = [r["confidence"] for r in rows if r["outcome"] == "wrong"]
    per_sign: dict[str, list] = {}
    for r in rows:
        per_sign.setdefault(r["expected"], []).append(r["outcome"] == "correct")

    def q(xs, p):
        return float(np.percentile(xs, p)) if xs else None
    return {
        "attempts": n, "outcomes": dict(out),
        "accuracy_all_attempts": out["correct"] / n if n else None,
        "accuracy_when_answered": (out["correct"] / len(answered)) if answered else None,
        "top5_rate_when_answered": (sum(r["in_top5"] for r in answered) / len(answered)) if answered else None,
        "attempts_with_duplicates": sum(r["duplicates"] > 0 for r in rows),
        "early_events_total": sum(r.get("early_events", 0) for r in rows),
        "pre_go_events_total": sum(r.get("pre_go_events", 0) for r in rows),
        "suppressed_events_total": sum(r.get("suppressed_events", 0) for r in rows),
        "attempts_with_hands_up_before_go": sum(bool(r.get("started_before_go")) for r in rows),
        "legacy_accuracy_all_attempts": (sum(r.get("legacy_outcome") == "correct" for r in rows) / n) if n else None,
        "scoring": "strict: first non-suppressed segment whose first hand frame is at/after GO",
        "rejection_reasons": dict(Counter(r["reason"] for r in rows if r["status"] == "rejected")),
        "delay_s": {"n": len(delays), "median": q(delays, 50), "p95": q(delays, 95)},
        "confidence_correct_median": q(conf_ok, 50), "confidence_wrong_median": q(conf_bad, 50),
        "per_sign_accuracy": {k: sum(v) / len(v) for k, v in sorted(per_sign.items())},
        "mean_hand_visible_fraction": float(np.mean([r["hand_visible_fraction"] for r in rows])) if rows else None,
    }


# ---------------------------------------------------------------- input diagnostics (no images needed)
def frame_diagnostics(times, observed, shoulder_dx) -> dict:
    """Per-session input statistics from per-frame MediaPipe output.

    times [N] s; observed [N, 4] bool (pose, face, left_hand, right_hand); shoulder_dx [N] = |x(11) -
    x(12)| in MediaPipe image-normalized units (= shoulder width / frame width) or NaN without pose.
    Comparable to the training store: shoulder_width_over_frame_width (dev100 median 0.371) and the
    hand mix (signers in the dataset mostly sign with the right hand).
    """
    t = np.asarray(times, float)
    o = np.asarray(observed, bool).reshape(-1, 4)
    dx = np.asarray(shoulder_dx, float)
    gaps = np.diff(t) * 1000.0
    left, right = o[:, 2], o[:, 3]
    hands = left | right
    sw = dx[np.isfinite(dx) & o[:, 0]]

    def frac(m):
        return float(m.mean()) if len(m) else None
    return {
        "frames": int(len(t)),
        "frame_interval_ms": {"median": float(np.median(gaps)) if len(gaps) else None,
                              "p95": float(np.percentile(gaps, 95)) if len(gaps) else None,
                              "share_over_50ms": frac(gaps > 50.0)},
        "processed_fps": float(1000.0 / np.median(gaps)) if len(gaps) else None,
        "pose_present": frac(o[:, 0]),
        "any_hand_present": frac(hands),
        "both_hands": frac(left & right),
        "left_hand_only": frac(left & ~right),
        "right_hand_only": frac(right & ~left),
        "shoulder_width_over_frame_width_median": float(np.median(sw)) if len(sw) else None,
    }


def framing_advice(shoulder_ratio: float | None, band: tuple[float, float] = (0.257, 0.421)) -> str:
    """Guidance from shoulder width / frame width vs the training interquartile range (dev100:
    25 % 0.257, median 0.371, 75 % 0.421)."""
    if shoulder_ratio is None or not np.isfinite(shoulder_ratio):
        return "framing: shoulders not visible - show your upper body"
    lo, hi = band
    pct = f"shoulders {100 * shoulder_ratio:.0f}% of width (training {100 * lo:.0f}-{100 * hi:.0f}%)"
    if shoulder_ratio < lo:
        return f"framing: {pct} - move closer"
    if shoulder_ratio > hi:
        return f"framing: {pct} - move back"
    return f"framing: {pct} - OK"
