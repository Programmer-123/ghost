"""Tests for mapclick --marks wall: the page, hit windows, wall marks file, server and CLI. Owner: aryan.

Synthetic only: a drawn court clip and a made-up hit table under tmp_path. The bounce marks keep their own tests
(test_marks.py), unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest
import yaml

from measure.frames import FrameClock

from mapclick import __main__ as cli
from mapclick import io, markpage, synth, wallpage
from mapclick import marks as mk
from mapclick import page as pg
from mapclick import wallmarks as wm
from mapclick.tests.conftest import NAME

N_FRAMES = 16
SECRET = (4.321, 1.987, 0.0345)  # the hit table's wall_x_m, wall_y_m, wall_unc_m: they must never reach the page


def _clock(n: int = N_FRAMES) -> FrameClock:
    return FrameClock(t=np.arange(n) / 30.0, fps=30.0, source="test")


def _rows() -> list[dict]:
    base = {"session": NAME, "clip": "long.avi", "wall_x_m": SECRET[0], "wall_y_m": SECRET[1],
            "wall_unc_m": SECRET[2], "miss_m": 0.5}
    return [dict(base, hit_id="w1", t_wall_s=8 / 30 + wm.LEAD_S, src_wall_point="auto", flags=""),
            dict(base, hit_id="w2", t_wall_s=6 / 30 + wm.LEAD_S, src_wall_point="failed",
                 flags="wall point: no streak near the wall time", wall_x_m=None, wall_y_m=None),
            dict(base, hit_id="w3", t_wall_s=None, src_wall_point="", flags=""),
            dict(base, hit_id="w4", clip="other.mov", t_wall_s=0.2, src_wall_point="auto", flags=""),
            dict(base, hit_id="w5", t_wall_s=10 / 30 + wm.LEAD_S, src_wall_point="hand", flags="")]


@pytest.fixture
def long_court(court):
    synth.write_video(court.folder / "phone" / "long.avi", court.cam, N_FRAMES)
    return court


def _session(c, by="aryan", **kw) -> wm.WallMarkSession:
    frames = io.Frames(c.folder / "phone" / "long.avi")
    hits, left = wm.hits_from_table(_rows(), "long.avi", _clock(), N_FRAMES)
    try:
        return wm.WallMarkSession(frames, c.folder, "A", by, clip_name="long.avi", hits=hits, hits_from="hits.parquet",
                                  left_out=left, raw_root=c.raw_root, processed_root=c.processed_root, **kw)
    except Exception:
        frames.close()
        raise


def test_page_static_checks_and_it_reuses_the_click_pages_viewer():
    assert wallpage.page_problems() == [] and wallpage.page_problems("<html></html>")
    page = wallpage.PAGE
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    for tag in ("script", "style", "main", "header", "table", "section"):
        assert page.count(f"<{tag}") == page.count(f"</{tag}>"), tag
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for used in re.findall(r"\$\('([^']+)'\)", page) + re.findall(r"getElementById\('([^']+)'\)", page):
        assert used in ids, used
    for shared in (pg.STYLE, pg.JS_STATE, pg.JS_FRAMES, pg.JS_VIEW, pg.JS_INPUT):
        assert shared in page
    assert "/api/heldout" not in page and "Wall marks" in page
    assert markpage.page_problems() == [] and pg.page_problems() == []  # the other pages still pass their checks


def test_hit_windows_come_from_the_hit_table_without_its_wall_point(long_court):
    hits, left = wm.hits_from_table(_rows(), "long.avi", _clock(), N_FRAMES)
    assert [h.id for h in hits] == ["w1", "w2", "w5"] and left == [{"hit_id": "w3", "why": "no wall sound"}]
    w1 = hits[0]
    assert w1.wall_frame == 8 and (w1.first, w1.last) == (5, 11) and w1.found_window is None
    assert "found a wall point" in w1.note and "hidden" in w1.note
    assert "found no wall point" in hits[1].note and "no streak" in hits[1].note
    assert "hand wall click" in hits[2].note
    ms = _session(long_court)
    text = json.dumps(ms.state())
    for secret in SECRET:
        assert str(secret) not in text
    assert ms.state()["meta"]["mode"] == "wall" and ms.state()["held_items"] == []
    ms.frames.close()
    with pytest.raises(io.MapClickError, match="no hits in clip"):
        wm.hits_from_table(_rows()[3:4], "long.avi", _clock(), N_FRAMES)
    late = [dict(_rows()[0], t_wall_s=5.0)]
    assert wm.hits_from_table(late, "long.avi", _clock(), N_FRAMES)[1][0]["why"].startswith("the wall moment")


def test_wall_marks_are_saved_resumed_and_never_silently_replaced(long_court):
    ms = _session(long_court)
    with pytest.raises(io.MapClickError, match="nothing marked"):
        ms.save()
    ms.mark("w1", [320.5, 120.25], 8)
    ms.set_status("w2", "not_visible")
    for bad in (lambda: ms.mark("w9", [1, 1], 1), lambda: ms.set_status("w1", "visible"),
                lambda: ms.set_status("w1", "gathered_on_racket"), lambda: ms.held_out("t_point", [1, 1], 1),
                lambda: ms.mark("w1", [-40, 1], 1), lambda: ms.mark("w1", [1, 1], N_FRAMES)):
        with pytest.raises(io.MapClickError):
            bad()
    res = ms.save()
    out = long_court.processed_root / "mapclick" / NAME / "wall_marks.yaml"
    assert res["path"] == str(out) and res["backup"] is None and wm.marks_path(NAME, long_court.processed_root) == out
    assert "Saved the wall marks" in wm.save_message(res) and "cannot verify" in wm.save_message(res)
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["schema"] == wm.SCHEMA and doc["source"] == "hand-clicked" and doc["clicked_by"] == "aryan"
    assert doc["report_only"] is True and doc["verified_by_mapclick"] is False and doc["clip"] == "long.avi"
    assert doc["date"] and doc["spot"] == "A" and doc["image_size"] == [640, 360] and "held_out" not in doc
    assert doc["hits"]["w1"] == {"status": "visible", "frame": 8, "u": 320.5, "v": 120.25}
    assert doc["hits"]["w2"] == {"status": "not_visible", "frame": None, "u": None, "v": None}
    assert doc["hits"]["w5"]["status"] == wm.NOT_MARKED and doc["left_out_hits"][0]["hit_id"] == "w3"
    assert doc["counts"] == {"visible": 1, "not_visible": 1, "unclear": 0, "not_marked": 1}
    assert not (long_court.processed_root / "mapclick" / NAME / "bounce_marks.yaml").exists()
    out.write_text(out.read_text() + "# edited\n")
    with pytest.raises(io.MapClickError, match="changed on disk"):
        ms.save()
    ms.frames.close()
    again = _session(long_court)  # the same person, clip and spot: resumed
    assert again.resumed and again.marks["w1"]["xy"] == (320.5, 120.25)
    again.set_status("w1", "unclear")
    assert again.save()["backup"]
    again.frames.close()
    with pytest.raises(io.MapClickError, match="--replace"):
        _session(long_court, by="someone else")
    other = _session(long_court, by="Claude", replace=True)
    other.set_status("w2", "unclear")
    res = other.save()
    assert res["backup"] and "PREDICTED" in wm.save_message(res)
    other.frames.close()


def test_a_bounce_marks_file_is_not_taken_for_wall_marks(long_court):
    p = long_court.processed_root / "mapclick" / NAME / "wall_marks.yaml"
    p.parent.mkdir(parents=True)
    p.write_text(yaml.safe_dump({"schema": mk.SCHEMA, "clicked_by": "aryan", "clip": "long.avi", "spot": "A",
                                 "hits": {}}), encoding="utf-8")
    with pytest.raises(io.MapClickError):
        _session(long_court)


@pytest.fixture
def served(long_court):
    ms = _session(long_court)
    server, th = wallpage.start_in_thread(ms, 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield ms, base
    server.shutdown()
    server.server_close()
    th.join(5)
    ms.frames.close()


def _post(base, route, body, headers=None):
    req = Request(base + route, data=json.dumps(body).encode(), headers=headers or {"Content-Type": "application/json"})
    return json.loads(urlopen(req, timeout=20).read())


def _code(fn):
    try:
        fn()
    except HTTPError as exc:
        return exc.code, exc.read().decode()
    return 200, ""


def test_http_round_trip_and_guards(served):
    ms, base = served
    page = urlopen(base + "/", timeout=20).read().decode()
    assert "Wall marks" in page and "a person's clicks" in page
    st = json.loads(urlopen(base + "/api/state", timeout=20).read())
    assert st["meta"]["mode"] == "wall" and [h["id"] for h in st["hits"]] == ["w1", "w2", "w5"]
    assert all(str(s) not in json.dumps(st) for s in SECRET)
    assert urlopen(base + "/frame?i=3", timeout=20).read()[:2] == b"\xff\xd8"
    st = _post(base, "/api/mark", {"hit": "w1", "xy": [300.0, 100.0], "frame": 8})["state"]
    assert st["marks"]["w1"] == {"status": "visible", "frame": 8, "xy": [300.0, 100.0]}
    st = _post(base, "/api/status", {"hit": "w2", "status": "unclear"})["state"]
    assert st["counts"]["visible"] == 1 and st["counts"]["unclear"] == 1
    r = _post(base, "/api/undo", {})
    assert "undid" in r["message"] and r["state"]["counts"]["unclear"] == 0
    r = _post(base, "/api/save", {})
    assert "Saved the wall marks" in r["message"] and r["saved"]["path"].endswith("wall_marks.yaml")
    v = r["state"]["version"]
    for route, body in (("/api/mark", {"hit": "w1", "xy": [-50, 10], "frame": 3}),
                        ("/api/status", {"hit": "w1", "status": "gathered_on_racket"})):
        assert _code(lambda: _post(base, route, body))[0] == 400
    for route in ("/api/heldout", "/api/click"):
        assert _code(lambda: _post(base, route, {"name": "t_point", "xy": [5, 5], "frame": 0}))[0] == 404
    for headers in ({"Content-Type": "application/json", "Origin": "http://evil.example"},
                    {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                    {"Content-Type": "text/plain"}):
        assert _code(lambda: _post(base, "/api/mark", {"hit": "w1", "xy": [5, 5], "frame": 0}, headers))[0] == 403
    assert _code(lambda: urlopen(Request(base + "/api/state", headers={"Host": "evil.example"}), timeout=20))[0] == 403
    assert json.loads(urlopen(base + "/api/state", timeout=20).read())["version"] == v


def test_cli_wall_mode(long_court, tmp_path, capsys):
    hits = tmp_path / "hits.parquet"
    pd.DataFrame(_rows()).to_parquet(hits)
    assert cli.main([NAME, "--spot", "A", "--video", "long", "--by", "aryan", "--marks", "wall", "--apply"]) == 2
    assert "--apply is for the court map" in capsys.readouterr().err
    assert cli.main([NAME, "--spot", "A", "--video", "long", "--by", "aryan", "--marks", "wall",
                     "--bounces", "x.json"]) == 2
    assert "only works with --marks bounce" in capsys.readouterr().err
    assert cli.main([NAME, "--spot", "A", "--video", "long", "--by", "aryan", "--hits", str(hits)]) == 2
    assert "--marks wall" in capsys.readouterr().err
    a = argparse.Namespace(session=NAME, video="long", spot="a", by="aryan", frame=0, replace=False, hits=str(hits))
    ms, frames = cli.build_wall_marks(a, long_court.raw_root, long_court.processed_root, clock_fn=lambda _c: _clock())
    try:
        assert [h.id for h in ms.hits] == ["w1", "w2", "w5"] and ms.spot == "A" and ms.MODE == "wall"
        text = cli.intro_wall_marks(ms, "http://127.0.0.1:1/")
        assert "a person's clicks" in text and "cannot verify" in text and "hidden" in text
        assert "wall_marks.yaml" in text and "PREDICTED" not in text and "1 hits have no wall moment" in text
    finally:
        frames.close()
    a.by = "Claude"
    ms, frames = cli.build_wall_marks(a, long_court.raw_root, long_court.processed_root, clock_fn=lambda _c: _clock())
    try:
        assert "PREDICTED" in cli.intro_wall_marks(ms, "http://127.0.0.1:1/")
    finally:
        frames.close()
