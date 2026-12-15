"""measure.build's clean rule and summary with the hand speed left out below about 81 fps (coach/hit_table.py LEFT_OUT,
measure/body.py hand_speed_left_out).

At 120 and 240 fps the hit table, its flags, clean, the clip reports and the screen are exactly what main 990379d gave
(measure/tests/frozen_990379d.py). At 60 fps a row empty of hand speed for exactly that reason can still be clean;
every other feature is still required, the watch's turn rate included.

This file replaces #152's test_build_speed_note.py. What changed on purpose: #152 put "wrist pace reads low against
240 fps: fitted over +-29.2 ms" last in every 60 fps row with a hand speed; there is no 60 fps hand speed now, so no
note, and the tests that checked the note now check the left-out reason and the clean rule instead. Its 120 and
240 fps identity test is kept, against the frozen code instead of a copy with the window popped.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from acoustic.geometry import load_geometry
from acoustic.synth import drive_session
from coach.hit_table import FEATURE_COLUMNS, LEFT_OUT, OUTCOME_COLUMNS
from coach.hits import features_left_out, left_out
from measure import build
from measure.body import BODY_COLUMNS, HAND_SPEED_LEFT_OUT, Pose, add_body
from measure.build import SEP, build_session, clean_blockers, empty_row, finish_rows, format_summary, is_clean
from measure.frames import FrameClock
from measure.tests import frozen_990379d as old
from measure.tests.test_body import _rows, skeleton
from measure.tests.test_body_speed60 import _wrist
from measure.tests.test_build import _session, _write_wav
from measure.timing import travel_s
from physics.skeleton import R_WR

SESSION = SimpleNamespace(name="s")
OLD_NOTE = "wrist pace reads low"


def _clip(fps: float, n: int, seed: int) -> tuple[list[dict], FrameClock, object, float | None]:
    """n hits of one clip, ready for add_body: test_body's skeleton with a random wrist path, pose-like noise and lost
    wrist frames (so some hits get no hand speed), contact anywhere within a frame. Most rows have every other number
    the clean rule reads; some lack the watch, a ball number, or carry a doubt, a failed source or the side wall. The
    pose function gives the same poses every time it is called, so old and new code see the same frames."""
    rng = np.random.default_rng(seed)
    t = np.arange(int((2.0 + 1.5 * n) * fps)) / fps
    tcs = [float(t[int((1.5 + 1.5 * k) * fps)] + rng.uniform(-0.5, 0.5) / fps) for k in range(n)]
    frames = FrameClock(t=t, fps=fps, source="test")

    def fake(clip, plans, times):
        prng = np.random.default_rng(seed + 1)
        out = []
        for p, tc in zip(plans, tcs):
            W, _ = skeleton(times[p], tc)
            W[:, R_WR] = W[:, R_WR] + _wrist(prng, times[p] - tc)
            out.append(Pose(p, times[p], W, np.full((p.size, 33), 0.95)))
        return out

    rows = _rows(tcs)
    for r in rows:
        r.update({c: 1.0 for c in FEATURE_COLUMNS + OUTCOME_COLUMNS if c not in BODY_COLUMNS})
        r.update(src_wall_point="auto", side_wall_first=False)
        u = rng.random()
        if u < 0.15:
            r.update(roll_rate_dps=None, forearm_roll_deg=None, heading_change_deg=None)
            r["_reasons"].append("no watch file")
        elif u < 0.22:
            r["speed_launch_mps"] = None
            r["_reasons"].append("no ball speed: wall before racket")
        elif u < 0.26:
            r["_reasons"].append("possible feed")
        elif u < 0.29:
            r["side_wall_first"] = True
        elif u < 0.32:
            r["src_wall_time"] = "failed"
    height = None if rng.random() < 0.5 else 1.8
    return rows, frames, fake, height


def _both(fps: float, n: int, seed: int) -> tuple[list[dict], dict, list[dict], dict]:
    """The clip through add_body + finish_rows, new code and main 990379d's frozen copies, from the same rows."""
    rows, frames, fake, height = _clip(fps, n, seed)
    was_rows = copy.deepcopy(rows)
    rep = add_body(rows, Path("c.mov"), frames, "right", height, pose_fn=fake)
    was_rep = old.add_body(was_rows, Path("c.mov"), frames, "right", height, pose_fn=fake)
    return finish_rows(SESSION, rows, None), rep, old.finish_rows(SESSION, was_rows, None), was_rep


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_add_body_and_finish_rows_at_120_and_240_fps_are_exactly_what_they_were(fps):
    out, rep, was, was_rep = _both(fps, 300, int(fps))
    assert out == was  # every column of every row, flags and clean included
    assert rep == was_rep  # the clip report too
    assert sum(r["hand_speed_mps"] is not None for r in out) > 100 and any(r["hand_speed_mps"] is None for r in out)
    assert 50 < sum(r["clean"] for r in out) < len(out)  # clean and not clean rows both compared
    for r in out:
        assert clean_blockers(r) == old.clean_blockers(r) and (clean_blockers(r) == []) == r["clean"]
        assert left_out(r) == () and not any(OLD_NOTE in f or HAND_SPEED_LEFT_OUT in f for f in (r["flags"] or "")
                                             .split(SEP))
    assert features_left_out(out, FEATURE_COLUMNS) == {}


def test_60_fps_rows_are_clean_without_a_hand_speed_and_need_everything_else():
    """Behaviour change: #152 gave these rows a hand speed and a note; now none, with the low-rate reason, and the
    clean rule doesn't ask for it. Everything else in each row is what 990379d's code gave."""
    out, rep, was, _ = _both(60.0, 300, 60)
    assert rep["hand_speed_left_out"] is True and rep["hand_speed_left_out_hits"] == 300
    assert sum(r["clean"] for r in out) > 100 and not all(r["clean"] for r in out)
    for r, w in zip(out, was):
        flags = (r["flags"] or "").split(SEP)
        assert r["hand_speed_mps"] is None and not any(OLD_NOTE in f for f in flags)
        assert flags.count(HAND_SPEED_LEFT_OUT) == 1 and left_out(r) == ("hand_speed_mps",)
        # The only change: no hand speed, and clean exactly as the old rule would have it with the hand speed there.
        assert r["clean"] == old.is_clean({**r, "hand_speed_mps": 1.0}, flags)
        assert (clean_blockers(r) == []) == r["clean"] and "hand_speed_mps empty" not in clean_blockers(r)
        assert clean_blockers(r) == old.clean_blockers({**r, "hand_speed_mps": 1.0})
        same = ("hit_no", "hit_id", "elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m",
                "contact_height_m", "scale_source", "roll_rate_dps", "speed_launch_mps", "src_wall_time")
        assert {c: r[c] for c in same} == {c: w[c] for c in same}
        if r["roll_rate_dps"] is None:  # no watch: not clean, and the watch's turn rate is why
            assert not r["clean"] and "roll_rate_dps empty" in clean_blockers(r)
    assert features_left_out(out, FEATURE_COLUMNS) == {"hand_speed_mps": LEFT_OUT["hand_speed_mps"]}


def _full_row() -> dict:
    row = empty_row()
    row.update({c: 1.0 for c in FEATURE_COLUMNS + OUTCOME_COLUMNS})
    row.update(src_contact="auto", src_wall_time="auto", src_wall_point="auto", side_wall_first=False)
    return row


def test_only_the_left_out_reason_excuses_the_hand_speed_and_nothing_else_is_excused():
    row = {**_full_row(), "hand_speed_mps": None}
    assert is_clean(row, [HAND_SPEED_LEFT_OUT]) and is_clean(row, ["speed uses the taped hitting spot",
                                                                    HAND_SPEED_LEFT_OUT])
    assert clean_blockers({**row, "flags": SEP.join(["a caveat", HAND_SPEED_LEFT_OUT])}) == []
    for why in ([], ["hand speed not measured"], ["hand speed not measured below 81 fps"], [HAND_SPEED_LEFT_OUT + "!"]):
        assert not is_clean(row, why), why  # empty for any other reason: still required
        assert clean_blockers({**row, "flags": SEP.join(why) or None}) == ["hand_speed_mps empty"]
    for c in FEATURE_COLUMNS + OUTCOME_COLUMNS:
        if c == "hand_speed_mps":
            continue
        other = {**row, c: None}  # a 60 fps row missing anything else is not clean
        assert not is_clean(other, [HAND_SPEED_LEFT_OUT]), c
        assert clean_blockers({**other, "flags": HAND_SPEED_LEFT_OUT}) == [f"{c} empty"]
    assert not is_clean(row, [HAND_SPEED_LEFT_OUT, "possible feed"])
    # A hand speed that is there is read as always, whatever the flags say.
    assert left_out({**_full_row(), "flags": HAND_SPEED_LEFT_OUT}) == ()
    assert is_clean(_full_row(), [HAND_SPEED_LEFT_OUT])


def test_finish_rows_decides_clean_from_the_reasons_before_they_are_joined():
    row = {**_full_row(), "hand_speed_mps": None}
    row.update(clip="c.mov", event="drive", t_contact_s=1.0, block="A1", _start_utc_s=None, _body=True,
               _reasons=["no wall point: sound only", HAND_SPEED_LEFT_OUT])
    out = finish_rows(SESSION, [copy.deepcopy(row)], None)[0]
    assert out["clean"] is True and clean_blockers(out) == [] and HAND_SPEED_LEFT_OUT in out["flags"].split(SEP)
    assert not any(k.startswith("_") for k in out)
    row["_reasons"] = ["hand speed not measured"]
    assert finish_rows(SESSION, [row], None)[0]["clean"] is False


# ---- the whole build --------------------------------------------------------------------------------------

def _real_session(tmp_path: Path, fps: float, n_hits: int = 3, seed: int = 6):
    """A synthetic session with one real (tiny) video clip at fps, its own sound, and a stub pose: test_body's
    skeleton at each moment of contact with a random wrist path. MOCK."""
    folder = _session(tmp_path, name="2026-12-03-synth")
    audio, truth = drive_session(n_hits=n_hits, rate=48000, seed=seed)
    wav = _write_wav(tmp_path / "sound.wav", audio.samples, audio.rate)
    clip = folder / "phone" / "IMG_0001.mov"
    video = f"color=c=gray:s=32x32:r={fps:g}:d={audio.duration_s:.3f}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", video, "-i", str(wav), "-c:v", "mpeg4", "-q:v", "31",
                    "-c:a", "pcm_s16le", "-shortest", str(clip)], check=True, timeout=120)
    t2, _ = travel_s(load_geometry(folder / "session.yaml"))

    def fake_pose(clip, plans, times):
        rng = np.random.default_rng(seed)
        out = []
        for p, tc in zip(plans, truth["racket"]):
            W, _ = skeleton(times[p], tc - t2)
            W[:, R_WR] = W[:, R_WR] + _wrist(rng, times[p] - (tc - t2))
            out.append(Pose(p, times[p], W, np.full((p.size, 33), 0.95)))
        return out

    return folder, fake_pose


def _old_build(monkeypatch):
    """measure.build running main 990379d's code: the frozen copies of the functions this branch changed."""
    for name in ("measure_take", "finish_rows", "is_clean", "clean_blockers", "format_summary"):
        monkeypatch.setattr(build, name, getattr(old, name))


def _same_summary(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k != "built_at"} == {k: v for k, v in b.items() if k != "built_at"}


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_the_hit_table_and_summary_at_120_and_240_fps_are_exactly_what_they_were(tmp_path, monkeypatch, fps):
    folder, fake_pose = _real_session(tmp_path, fps)
    rows, summary = build_session(folder, pose_fn=fake_pose)
    swings: dict = {}
    rows_sk, summary_sk = build_session(folder, pose_fn=fake_pose, swings=swings)
    text = format_summary(summary, rows)
    with monkeypatch.context() as m:
        _old_build(m)
        was, was_summary = build_session(folder, pose_fn=fake_pose)
        was_swings: dict = {}
        was_sk, was_summary_sk = build_session(folder, pose_fn=fake_pose, swings=was_swings)
        was_text = build.format_summary(was_summary, was)
    assert len(rows) == 3 and sum(r["hand_speed_mps"] is not None for r in rows) >= 1
    assert rows == was and _same_summary(summary, was_summary)
    assert rows_sk == was_sk and _same_summary(summary_sk, was_summary_sk) and swings == was_swings
    assert text == was_text and "hand speed" not in text
    assert json.dumps(summary, sort_keys=True, default=str).count("hand_speed_left_out") == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_a_60_fps_clip_leaves_the_hand_speed_out_and_says_so(tmp_path):
    folder, fake_pose = _real_session(tmp_path, 60.0)
    rows, summary = build_session(folder, pose_fn=fake_pose)
    rep = summary["recordings"][0]
    assert rep["hand_speed_left_out"] is True and rep["body"]["hand_speed_left_out_hits"] == 3
    assert "hand_speed_window_ms" not in rep["body"]
    for r in rows:
        flags = r["flags"].split(SEP)
        assert r["hand_speed_mps"] is None and HAND_SPEED_LEFT_OUT in flags and not any(OLD_NOTE in f for f in flags)
        assert r["elbow_deg"] is not None and not r["clean"]  # no watch file: the turn rate is missing
        assert "roll_rate_dps empty" in clean_blockers(r) and "hand_speed_mps empty" not in clean_blockers(r)
    assert ("hand_speed_mps empty", 3) not in summary["not_clean_because"]
    text = format_summary(summary, rows)
    assert ("hand speed: left out at 60.0 fps, 3 hits (hand speed not measured below 81 fps (60 fps is too coarse for "
            "it)); swing speed comes from the watch's turn rate at contact (roll_rate_dps), and this clip has no "
            "watch clock, so its hits can't be clean") in text
