"""Tests for the reel: picks, cut windows, captions, and the cuts made from a MOCK clip. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from shotq import io
from shotq import mock
from shotq import reel as rl
from shotq import rule as ru
from shotq.__main__ import main
from shotq.validate import label_mock


def test_picks_are_the_highest_scoring_good_and_lowest_scoring_bad_shots_only():
    m = mock.make(11, 150, 5)
    labs, infos, _ = label_mock(m)
    picks = rl.pick(labs, {i.hit_id: i.order for i in infos})
    best = [p.label for p in picks if p.kind == "best"]
    worst = [p.label for p in picks if p.kind == "worst"]
    assert len(best) == len(worst) == rl.K
    assert all(lb.label == ru.GOOD for lb in best) and all(lb.label == ru.BAD for lb in worst)
    goods = sorted(lb.score for lb in labs if lb.label == ru.GOOD)
    bads = sorted(lb.score for lb in labs if lb.label == ru.BAD)
    assert [lb.score for lb in best] == goods[::-1][:rl.K]
    assert [lb.score for lb in worst] == bads[:rl.K]


def test_cut_window_runs_from_before_contact_to_after_the_later_of_wall_and_bounce():
    assert rl.window_s(10.0, 10.1, 10.6) == (10.0 - rl.PRE_S, 10.6 + rl.POST_S)
    assert rl.window_s(10.0, 10.1, None) == (10.0 - rl.PRE_S, 10.1 + rl.POST_S)
    assert rl.window_s(10.0, None, None) == (10.0 - rl.PRE_S, 10.0 + rl.NO_WALL_POST_S)
    assert rl.window_s(None, None, None) is None
    s, e = rl.window_s(10.0, 10.1, 30.0)
    assert e - s == rl.MAX_CUT_S
    t = np.arange(0, 20, 1 / 240)
    fr = rl.frames_for(t, 1.0, 1.5, 240.0)
    assert fr[1] - fr[0] == 2 and t[fr[0]] >= 1.0 - 1e-9 and t[fr[-1]] <= 1.5 + 1e-9


def test_caption_carries_the_numbers_the_label_and_report_only():
    o = ru.Outcome("h7", 0.72, 1.91, 0.03, "PREDICTED", "", 0.35, 6.8, 0.05, 0.12, "PREDICTED")
    lb = ru.label_shot(o, ru.Target(0.8, 1.78), "full")
    lines = rl.caption(rl.Pick("best", 1, lb), o, ru.Target(0.8, 1.78), 5, (31.2, "PREDICTED"))
    text = "\n".join(lines)
    assert "1.91 m high" in text and "target 1.78" in text and "6.80 m from front wall" in text
    assert "PREDICTED" in lines[-1] and "report only" in lines[-1] and "not scored" in text
    assert all(ord(ch) < 128 for ch in text)
    img = rl.panel(np.zeros((90, 160, 3), np.uint8), lines, lb.data_label)
    assert img.shape == (90 + rl.PANEL_H, 160, 3)
    assert (img[100:, :, 0] == rl.ORANGE[0]).any()  # orange text drawn in the panel


def test_reel_from_a_mock_clip_cuts_the_planned_frames(tmp_path):
    folder = tmp_path / "sess"
    (folder / "phone").mkdir(parents=True)
    fps = 60.0
    mock.write_clip(folder / "phone" / "MOCK.mp4", int(fps * 9), fps)
    m = mock.make(7, 8, 2, t0=0.8, spacing=1.0)
    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    pd.DataFrame(m["rows"]).to_parquet(tmp_path / "hits.parquet")
    (tmp_path / "bounces.json").write_text(json.dumps(m["bounces"]), encoding="utf-8")
    out = tmp_path / "reel"
    code = main(["reel", "--session", str(folder), "--hits", str(tmp_path / "hits.parquet"),
                 "--bounces", str(tmp_path / "bounces.json"), "--out", str(out)])
    rep = json.loads((out / "reel.json").read_text())
    assert code == 0 and rep["status"] == "ok" and rep["report_only"] is True and rep["label"] == "MOCK"
    made = [c for c in rep["cuts"] if c["file"]]
    assert made and len(made) == rep["n_best"] + rep["n_worst"]
    assert rep["frames_dropped_total"] == 0 and rep["reel_cut_frames_dropped"] == 0
    assert all(c["frames_dropped"] == 0 and c["frames_written"] == c["frames"][2] for c in made)
    scale = rl.OUT_W / 320.0
    for c in made:
        frames = list(io.read_video(out / c["file"]))
        first, last, count = c["frames"]
        assert len(frames) == count
        assert mock.number_at(frames[0], 180, scale) == first
        assert mock.number_at(frames[-1], 180, scale) == last
        assert first == int(np.searchsorted(np.arange(int(fps * 9)) / fps, c["window_s"][0]))
    n_reel = sum(1 for _ in io.read_video(out / "reel.mp4"))
    assert n_reel == 2 * int(rl.TITLE_S * rl.OUT_FPS) + sum(c["frames"][2] for c in made)
    # a second run into the same folder is refused and changes nothing
    before = (out / "reel.mp4").stat().st_size
    assert main(["reel", "--session", str(folder), "--hits", str(tmp_path / "hits.parquet"),
                 "--bounces", str(tmp_path / "bounces.json"), "--out", str(out)]) == 2
    assert (out / "reel.mp4").stat().st_size == before


def test_reel_with_no_good_or_bad_shot_exits_3(tmp_path):
    folder = tmp_path / "sess"
    folder.mkdir()
    m = mock.make(9, 6, 1)
    (folder / "session.yaml").write_text(yaml.safe_dump(m["session"]), encoding="utf-8")
    for r in m["rows"]:
        r["src_wall_point"], r["wall_x_m"], r["wall_y_m"] = "failed", None, None
    pd.DataFrame(m["rows"]).to_parquet(tmp_path / "hits.parquet")
    assert main(["reel", "--session", str(folder), "--hits", str(tmp_path / "hits.parquet"),
                 "--out", str(tmp_path / "r")]) == 3
    assert json.loads((tmp_path / "r" / "reel.json").read_text())["status"] == "not enough data"
