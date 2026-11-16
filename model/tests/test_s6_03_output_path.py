"""B5 follow-up: s6_03 output paths (repository-relative, absolute, outside the repository).

Bug: the final `print(out.relative_to(PROJECT_ROOT))` raised ValueError for an --out outside model/, after every
file had been written. The unit tests check the path helpers; the end-to-end tests run s6_03 on a synthetic
3 s blank clip (no hands, so no segments) and need the local model."""
import importlib.util
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from asl.config import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("s6_03", PROJECT_ROOT / "scripts" / "s6_03_webcam_eval.py")
S603 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S603)
FILES = {"attempts.csv", "events.jsonl", "frames.csv", "summary.json", "summary.md"}


def test_relative_out_keeps_the_project_root_convention():
    assert S603.resolve_out_dir("reports/step6/webcam_eval", "S") == PROJECT_ROOT / "reports/step6/webcam_eval" / "S"


def test_absolute_and_home_out(tmp_path):
    assert S603.resolve_out_dir(str(tmp_path), "S") == tmp_path / "S"
    assert S603.resolve_out_dir("~/x", "S") == Path.home() / "x" / "S"


def test_display_path_inside_and_outside_the_repository(tmp_path):
    assert S603.display_path(PROJECT_ROOT / "reports" / "step6" / "webcam_eval" / "S") == str(Path("reports/step6/webcam_eval/S"))
    assert S603.display_path(tmp_path / "new" / "S") == str((tmp_path / "new" / "S").resolve())    # need not exist
    outside = PROJECT_ROOT / ".." / ".." / "elsewhere"
    assert S603.display_path(outside) == str(outside.resolve())


def _blank_clip(path: Path) -> Path:
    import av
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=30)
    s.width, s.height, s.pix_fmt = 640, 480, "yuv420p"
    for _ in range(90):
        for p in s.encode(av.VideoFrame.from_ndarray(np.full((480, 640, 3), 120, np.uint8), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return path


def _run(out_arg: str, clip: Path):
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    return subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "s6_03_webcam_eval.py"), "--video", str(clip),
                           "--expected", "africa", "--out", out_arg], cwd=PROJECT_ROOT, env=env,
                          capture_output=True, text=True, timeout=300)


def _session_dir(base: Path) -> Path:
    dirs = [d for d in base.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    return dirs[0]


needs_model = pytest.mark.skipif(not (PROJECT_ROOT / "models" / "best_model.pt").exists(),
                                 reason="models/best_model.pt absent (source-only checkout)")


@needs_model
@pytest.mark.parametrize("kind", ["absolute", "relative_outside_repo"])
def test_s6_03_writes_and_reports_outside_the_repository(tmp_path, kind):
    clip = _blank_clip(tmp_path / "blank.mp4")
    base = tmp_path / "out"
    arg = str(base) if kind == "absolute" else os.path.relpath(base, PROJECT_ROOT)
    r = _run(arg, clip)
    assert r.returncode == 0, r.stderr[-2000:]
    d = _session_dir(base)
    assert FILES <= {p.name for p in d.iterdir()}
    assert f"saved to {d.resolve()}" in r.stdout


@needs_model
def test_s6_03_repository_relative_output_prints_relative_path(tmp_path):
    clip = _blank_clip(tmp_path / "blank.mp4")
    rel = Path(".pytest_cache") / f"s6_03_out_{uuid.uuid4().hex[:8]}"          # inside model/, git-ignored
    try:
        r = _run(str(rel), clip)
        assert r.returncode == 0, r.stderr[-2000:]
        d = _session_dir(PROJECT_ROOT / rel)
        assert FILES <= {p.name for p in d.iterdir()}
        assert f"saved to {rel / d.name}" in r.stdout                          # unchanged repo-relative print
    finally:
        shutil.rmtree(PROJECT_ROOT / rel, ignore_errors=True)


# ---- I4: an event-validation failure must not lose the session's summary (in-process run, write_events patched)
def _main_with_failing_events(tmp_path, monkeypatch, fallback_error: Exception | None = None):
    import json
    clip = _blank_clip(tmp_path / "blank.mp4")
    base = tmp_path / "out"

    def invalid(*_a, **_k):
        raise ValueError("invalid event record (segment 0): ['synthetic validation failure']")
    monkeypatch.setattr(S603, "write_events", invalid)
    if fallback_error is not None:
        def broken(*_a, **_k):
            raise fallback_error
        monkeypatch.setattr(S603, "write_unvalidated_events", broken)
    monkeypatch.setattr(sys, "argv", ["s6_03", "--video", str(clip), "--expected", "africa", "--out", str(base)])
    with pytest.raises(SystemExit) as exit_info:
        S603.main()
    d = _session_dir(base)
    return exit_info.value, d, {p.name for p in d.iterdir()}, json.loads((d / "summary.json").read_text())


@needs_model
def test_event_validation_failure_keeps_summaries_and_raw_events(tmp_path, monkeypatch, capsys):
    exc, d, files, summary = _main_with_failing_events(tmp_path, monkeypatch)
    assert exc.code not in (0, None)                                    # non-zero exit
    assert "INCOMPLETE SESSION" in str(exc.code) and "events.jsonl was NOT written" in str(exc.code)
    assert {"summary.json", "summary.md", "attempts.csv", "frames.csv", S603.UNVALIDATED_EVENTS} <= files
    assert "events.jsonl" not in files
    assert summary["session_complete"] is False
    assert "synthetic validation failure" in summary["events_write_error"]
    assert summary["events_unvalidated_file"] == S603.UNVALIDATED_EVENTS and "events_fallback_error" not in summary
    md = (d / "summary.md").read_text()
    assert "INCOMPLETE SESSION" in md and "synthetic validation failure" in md and '"session_complete": false' in md
    assert f"saved to {d.resolve()}" in capsys.readouterr().out          # location printed before the exit


@needs_model
def test_event_fallback_failure_still_writes_summaries_with_both_errors(tmp_path, monkeypatch):
    exc, d, files, summary = _main_with_failing_events(tmp_path, monkeypatch, OSError("disk full (synthetic)"))
    assert exc.code not in (0, None) and "could not be saved either" in str(exc.code)
    assert {"summary.json", "summary.md"} <= files
    assert "events.jsonl" not in files and S603.UNVALIDATED_EVENTS not in files
    assert summary["session_complete"] is False
    assert "synthetic validation failure" in summary["events_write_error"]
    assert summary["events_fallback_error"] == "OSError: disk full (synthetic)"
    assert "events_unvalidated_file" not in summary
    assert "disk full (synthetic)" in (d / "summary.md").read_text()


def test_unvalidated_events_writer_keeps_records_that_fail_validation(tmp_path):
    """The fallback writes records that write_events would refuse (here: a legacy-style event with no
    observation fields), so the raw events of a failed session are not lost."""
    import json
    from asl.inference.events import write_events
    from asl.inference.postprocess import Prediction
    from asl.inference.recognizer import SignEvent
    e = SignEvent(Prediction("ok", "water", 0, 0.9, (("water", 0.9),)), "water", 1.0, 2.0, 30, False, 1.9, 1.2)
    with pytest.raises(ValueError):
        write_events(tmp_path / "events.jsonl", [(e, 2.05)], "live_wall_clock")
    S603.write_unvalidated_events(tmp_path / S603.UNVALIDATED_EVENTS, [(e, 2.05)], "live_wall_clock")
    recs = [json.loads(l) for l in (tmp_path / S603.UNVALIDATED_EVENTS).read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["label"] == "water" and recs[0]["emitted"] == "water"
    assert not (tmp_path / "events.jsonl").exists()
