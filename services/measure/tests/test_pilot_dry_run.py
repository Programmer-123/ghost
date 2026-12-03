"""What the pilot dry run on a real iPhone clip found, kept as small synthetic checks. Owner: aryan.

Every recording here is MOCK: synthetic sound (acoustic.synth), made-up sidecars and Sensor Logger exports.

- One unreadable clip (a .MOV still copying from the phone) stopped the whole build with a traceback.
  It is now that clip's problem in the summary, and the other clips are measured.
- The session's one watch export was given to every clip, even one it never recorded. That clip's knocks
  were then searched for across the whole of another block's recording. Now that clip gets no watch file,
  and the reason names both clock times.
- "no watch file" said nothing when watch/ held files the code could not read as an export, or was empty.
"""

from __future__ import annotations

import shutil

import pytest

from measure.build import build_session
from measure.session import load_session
from measure.tests.test_build import START_MS, _add_clip, _session
from measure.tests.test_sensor_logger import _still, write_phone_export


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffprobe")
def test_a_clip_still_copying_is_reported_and_the_rest_still_measured(tmp_path):
    folder = _session(tmp_path)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=2)
    (folder / "phone" / "IMG_0001.MOV").write_bytes(b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00")
    rows, summary = build_session(folder, pose=False)
    assert len(rows) == 2
    problems = {p["clip"]: p["problem"] for p in summary["clips_with_problems"]}
    assert problems["IMG_0001.MOV"].startswith("sound could not be read: IMG_0001.MOV: ffprobe can't read it")


def test_the_one_export_is_not_given_to_a_clip_it_never_recorded(tmp_path):
    folder = _session(tmp_path)
    s0 = START_MS / 1000.0
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=2, n_hits=1)
    _add_clip(folder, "GC_20261203T111500Z_A2", "A2", seed=2, n_hits=1, start_ms=START_MS + 3_600_000.0)
    export = write_phone_export(folder / "watch" / "2026-12-03_10-14-50", _still(90.0), s0 - 10.0, as_zip=True)
    by = {t.clip.stem: t for t in load_session(folder).takes}
    assert by["GC_20261203T101500Z_A1"].watch == export
    assert by["GC_20261203T101500Z_A1"].watch_source == "the session's one watch export"
    late = by["GC_20261203T111500Z_A2"]
    assert late.watch is None
    assert late.watch_source.startswith("none: the session's one watch export (2026-12-03_10-14-50.zip, ")
    assert "was not recording at this clip's clock time" in late.watch_source
    rows, summary = build_session(folder, only=["GC_20261203T111500Z_A2"], pose=False)
    assert summary["recordings"][0]["watch_problem"].startswith("no watch file: the session's one watch export")
    assert rows and all("no watch file: the session's one watch export" in (r["flags"] or "") for r in rows)


def test_the_one_export_still_covers_a_clip_just_past_its_end_or_with_no_clock(tmp_path):
    folder = _session(tmp_path)
    s0 = START_MS / 1000.0
    # The export stops 30 s before this clip's clock time: within the slack (a creation time may be the clip's end).
    _add_clip(folder, "GC_20261203T101500Z_A1", "A1", seed=2, n_hits=1, start_ms=START_MS + 120_000.0)
    _add_clip(folder, "loose", None, seed=2, n_hits=1)  # no sidecar, no clock time: the clock fit decides
    export = write_phone_export(folder / "watch" / "2026-12-03_10-14-50", _still(90.0), s0, as_zip=True)
    assert all(t.watch == export for t in load_session(folder).takes)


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
