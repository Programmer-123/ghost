"""measure.build's note on a hand speed fitted wider than the 240 fps rule's (wide_speed_note): every 60 fps row
with a hand speed carries it, it never stops a hit being clean, and at 120 and 240 fps the hit table is exactly
what it was before the note existed."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from coach.hit_table import FEATURE_COLUMNS, OUTCOME_COLUMNS
from measure.body import BODY_COLUMNS, HAND_SPEED_HALF_S, Pose, add_body
from measure.build import SEP, WIDE_SPEED_NOTE, clean_blockers, empty_row, finish_rows, is_clean, wide_speed_note
from measure.frames import FrameClock
from measure.tests.test_body import _rows, skeleton
from measure.tests.test_body_speed60 import _wrist
from physics.skeleton import R_WR

NOTE_60 = "wrist pace reads low against 240 fps: fitted over +-29.2 ms"
SESSION = SimpleNamespace(name="s")


def _hits(fps: float, n: int, seed: int) -> list[dict]:
    """n hits of one clip through add_body: test_body's skeleton with a random wrist path, pose-like noise and
    lost wrist frames (so some hits get no hand speed), contact anywhere within a frame."""
    rng = np.random.default_rng(seed)
    t = np.arange(int((2.0 + 1.5 * n) * fps)) / fps
    tcs = [float(t[int((1.5 + 1.5 * k) * fps)] + rng.uniform(-0.5, 0.5) / fps) for k in range(n)]
    frames = FrameClock(t=t, fps=fps, source="test")

    def fake(clip, plans, times):
        out = []
        for p, tc in zip(plans, tcs):
            W, _ = skeleton(times[p], tc)
            W[:, R_WR] = W[:, R_WR] + _wrist(rng, times[p] - tc)
            out.append(Pose(p, times[p], W, np.full((p.size, 33), 0.95)))
        return out

    rows = _rows(tcs)
    for r in rows:  # every other number the clean rule reads is there, so a hit is clean when its body is
        r.update({c: 1.0 for c in FEATURE_COLUMNS + OUTCOME_COLUMNS if c not in BODY_COLUMNS})
        r.update(src_wall_point="auto", side_wall_first=False)
    add_body(rows, Path("c.mov"), frames, "right", None if rng.random() < 0.5 else 1.8, pose_fn=fake)
    return rows


def _before(rows: list[dict]) -> list[dict]:
    """The rows as finish_rows saw them before the note existed: add_body left no window on them."""
    old = copy.deepcopy(rows)
    for r in old:
        r.pop("_speed_half_s", None)
    return finish_rows(SESSION, old, None)


@pytest.mark.parametrize("fps", [240.0, 120.0])
def test_the_hit_table_at_120_and_240_fps_is_exactly_what_it_was(fps):
    rows = _hits(fps, 300, int(fps))
    windows = [r["_speed_half_s"] for r in rows if "_speed_half_s" in r]
    assert len(windows) > 100 and all(w == HAND_SPEED_HALF_S for w in windows)  # real fits compared
    out = finish_rows(SESSION, copy.deepcopy(rows), None)
    assert out == _before(rows)  # every column of every row, flags and clean included
    assert not any(k.startswith("_") for r in out for k in r)  # the window never reaches hits.parquet
    assert not any(WIDE_SPEED_NOTE in (r["flags"] or "") for r in out)
    assert any(r["hand_speed_mps"] is None for r in out)  # rows without a hand speed were in it too


def test_every_60_fps_row_with_a_hand_speed_carries_the_note_last_and_nothing_else_changes():
    rows = _hits(60.0, 300, 60)
    out, before = finish_rows(SESSION, copy.deepcopy(rows), None), _before(rows)
    with_speed = [r for r in out if r["hand_speed_mps"] is not None]
    assert len(with_speed) > 100 and any(r["hand_speed_mps"] is None for r in out)
    assert sum(r["clean"] for r in with_speed) > 50  # clean hits carry the note too
    for r, b in zip(out, before):
        flags = (r["flags"] or "").split(SEP)
        if r["hand_speed_mps"] is None:
            assert r == b and not any(WIDE_SPEED_NOTE in f for f in flags)
            continue
        assert flags[-1] == NOTE_60 and sum(WIDE_SPEED_NOTE in f for f in flags) == 1
        assert r["flags"] == SEP.join(x for x in (b["flags"], NOTE_60) if x)
        assert {k: v for k, v in r.items() if k != "flags"} == {k: v for k, v in b.items() if k != "flags"}
        assert clean_blockers(r) == clean_blockers(b) and (clean_blockers(r) == []) == r["clean"]


def test_the_note_never_stops_a_hit_being_clean():
    row = empty_row()
    row.update({c: 1.0 for c in FEATURE_COLUMNS + OUTCOME_COLUMNS})
    row.update(src_contact="auto", src_wall_time="auto", src_wall_point="auto", side_wall_first=False)
    assert is_clean(row, [NOTE_60]) and clean_blockers({**row, "flags": NOTE_60}) == []
    row.update(clip="c.mov", event="drive", t_contact_s=1.0, block="A1", _reasons=[], _start_utc_s=None,
               _body=True, _speed_half_s=1.75 / 60.0)
    out = finish_rows(SESSION, [row], None)[0]
    assert out["clean"] is True and out["flags"].split(SEP)[-1] == NOTE_60 and clean_blockers(out) == []
    assert "_speed_half_s" not in out


def test_the_note_names_the_real_window_and_is_never_given_at_the_240_fps_rule():
    assert wide_speed_note(None) is None and wide_speed_note(HAND_SPEED_HALF_S) is None
    assert wide_speed_note(1.75 / 60.0) == NOTE_60
    assert wide_speed_note(1.75 / 59.94) == "wrist pace reads low against 240 fps: fitted over +-29.2 ms"
    assert wide_speed_note(1.75 / 30.0) == "wrist pace reads low against 240 fps: fitted over +-58.3 ms"
    # No word services/report matches a missing column's reason on (report/build.py _reason_for and ADVICE).
    for word in ("hand", "speed", "vs", "y", "wall", "front", "foot", "miss", "launch", "shoulder", "turn", "elbow",
                 "forearm", "roll", "body", "watch", "pose", "not seen", "corner", "bounce", "feet", ";"):
        assert word not in NOTE_60, word
