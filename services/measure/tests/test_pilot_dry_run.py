"""What the pilot dry run on a real iPhone clip found, kept as small synthetic checks. Owner: aryan.

Every recording here is MOCK: synthetic sound (acoustic.synth), made-up sidecars and Sensor Logger exports.

- One unreadable clip (a .MOV still copying from the phone) stopped the whole build with a traceback.
  It is now that clip's problem in the summary, and the other clips are measured.
- "no watch file" said nothing when watch/ held files the code could not read as an export, or was empty.
- `python -m measure.pilot ask` with no terminal (run from Claude Code) stopped with an EOFError.

(The dry run also found the session's one watch export given to a clip it never recorded. PR #40 fixed that
in measure/session.py, and test_sensor_logger.py checks it.)
"""

from __future__ import annotations

import shutil

import pytest

from measure.build import build_session
from measure.session import load_session
from measure.tests.test_build import _add_clip, _session


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffprobe")
def test_a_clip_still_copying_is_reported_and_the_rest_still_measured(tmp_path):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=2)
    (folder / "phone" / "IMG_0001.MOV").write_bytes(b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00")
    rows, summary = build_session(folder, pose=False)
    assert len(rows) == 2
    problems = {p["clip"]: p["problem"] for p in summary["clips_with_problems"]}
    assert problems["IMG_0001.MOV"].startswith("sound could not be read: IMG_0001.MOV: ffprobe can't read it")


def test_watch_folder_with_no_motion_export_says_so(tmp_path):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=2, n_hits=1)
    (folder / "watch").mkdir()
    (take,) = load_session(folder).takes
    assert take.watch is None and take.watch_source == "none: watch/ is empty"
    (folder / "watch" / "2026-12-03_10-15-00.zip").write_bytes(b"PK\x05\x06" + bytes(18))  # an empty zip
    (folder / "watch" / ".DS_Store").write_bytes(b"")
    (take,) = load_session(folder).takes
    assert take.watch is None
    assert take.watch_source == ("none: nothing in watch/ is a motion export (2026-12-03_10-15-00.zip), "
                                 "check it with python -m wrist.watch_export")
    rows, summary = build_session(folder, pose=False)
    assert summary["recordings"][0]["watch_problem"].startswith("no watch file: nothing in watch/ is a motion export")
    assert rows and all("no watch file: nothing in watch/ is a motion export" in (r["flags"] or "") for r in rows)


def test_pilot_ask_with_no_terminal_says_how_to_answer(tmp_path, monkeypatch, capsys):
    """Claude Code runs commands with no terminal to type into: `ask` without --next stopped with an EOFError."""
    import io

    from measure.pilot import main as pilot_main

    folder = tmp_path / "2026-12-03-pilot"
    (folder / "phone").mkdir(parents=True)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert pilot_main(["ask", str(folder)]) == 2
    assert "use --next, then --answer VALUE" in capsys.readouterr().err
    assert not (folder / "session.yaml").exists()
