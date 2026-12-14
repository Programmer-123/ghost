"""Bounce marks on a drawn MOCK court, never a real clip. Owner: aryan.

The hit windows (bounce's point never shown), the marks file, resuming and refusing, the page's routes and guards,
the command, and the court test reading what the page saved (run as a command, so nothing here imports bounce)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import yaml

from measure.frames import FrameClock

from mapclick import __main__ as cli
from mapclick import floormap as fm
from mapclick import io, markpage, synth
from mapclick import marks as mk
from mapclick import page as pg
from mapclick.tests.conftest import NAME, click_all, open_session

SERVICES = Path(__file__).resolve().parents[2]
N_FRAMES = 16
SECRET_PX = [123.456, 234.567]  # bounce's found pixel in the fake bounces.json: it must never reach the page


def _clock(n: int = N_FRAMES) -> FrameClock:
    return FrameClock(t=np.arange(n) / 30.0, fps=30.0, source="test")


def _bounces(clips=("long.avi",)) -> dict:
    return {"report_only": True, "label": "MEASURED", "clips": {c: {} for c in clips}, "bounces": [
        {"hit_id": "h1", "found": True, "frame": 8, "t_wall_made_s": 0.07, "px": SECRET_PX,
         "court_xz": [3.0, 6.0], "bounce_x_m": 3.4, "bounce_y_m": 6.0},
        {"hit_id": "h2", "found": False, "frame": None, "t_wall_made_s": 0.1, "why": "ball lost before a bounce"},
        {"hit_id": "h3", "found": False, "t_wall_made_s": None, "why": "wall time outside the video"}]}


@pytest.fixture
def long_court(court):
    synth.write_video(court.folder / "phone" / "long.avi", court.cam, N_FRAMES)
    return court


def _session(c, by="aryan", **kw) -> mk.MarkSession:
    frames = io.Frames(c.folder / "phone" / "long.avi")
    hits, left = mk.hits_from_bounces(_bounces(), "long.avi", _clock(), N_FRAMES)
    try:
        return mk.MarkSession(frames, c.folder, "A", by, clip_name="long.avi", hits=hits, hits_from="bounces.json",
                              left_out=left, raw_root=c.raw_root, processed_root=c.processed_root, **kw)
    except Exception:
        frames.close()
        raise


def test_page_static_checks_and_it_reuses_the_click_pages_viewer():
    assert markpage.page_problems() == [] and markpage.page_problems("<html></html>")
    page = markpage.PAGE
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    for tag in ("script", "style", "main", "header", "table", "section"):
        assert page.count(f"<{tag}") == page.count(f"</{tag}>"), tag
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for used in re.findall(r"\$\('([^']+)'\)", page) + re.findall(r"getElementById\('([^']+)'\)", page):
        assert used in ids, used
    for shared in (pg.STYLE, pg.JS_STATE, pg.JS_FRAMES, pg.JS_VIEW, pg.JS_INPUT):
        assert shared in page and shared in pg.PAGE
    assert pg.page_problems() == []  # the map page still passes its own checks


def test_hit_windows_come_from_bounces_json_without_its_point(long_court):
    hits, left = mk.hits_from_bounces(_bounces(), "long.avi", _clock(), N_FRAMES)
    assert [h.id for h in hits] == ["h1", "h2"] and [x["hit_id"] for x in left] == ["h3"]
    h1, h2 = hits
    assert (h1.wall_frame, h1.first, h1.last) == (2, 4, N_FRAMES - 1) and h1.found_window == (5, 11)
    assert h2.found_window is None and "no bounce" in h2.note and "hidden" in h1.note
    ms = _session(long_court)
    text = json.dumps(ms.state())
    assert "123.456" not in text and "234.567" not in text and "court_xz" not in text and "bounce_x_m" not in text
    ms.frames.close()
    with pytest.raises(io.MapClickError, match="give --hits"):
        mk.hits_from_bounces(_bounces(("long.avi", "other.mov")), "long.avi", _clock(), N_FRAMES)
    hits, _ = mk.hits_from_bounces(_bounces(("long.avi", "other.mov")), "long.avi", _clock(), N_FRAMES,
                                   {"h1": "other.mov", "h2": "long.avi", "h3": "long.avi"})
    assert [h.id for h in hits] == ["h2"]
    with pytest.raises(io.MapClickError, match="not clip.avi"):
        mk.hits_from_bounces(_bounces(), "clip.avi", _clock(), N_FRAMES)


def test_hit_windows_from_the_hit_table_without_bounces_json():
    rows = [{"hit_id": "a", "clip": "LONG.AVI", "t_wall_s": 0.1}, {"hit_id": "b", "clip": "other.mov", "t_wall_s": 0.1},
            {"hit_id": "c", "clip": "long.avi", "t_wall_s": None}]
    hits, left = mk.hits_from_table(rows, "long.avi", _clock(), N_FRAMES)
    assert [(h.id, h.first, h.found_window) for h in hits] == [("a", 2, None)] and left[0]["hit_id"] == "c"
    with pytest.raises(io.MapClickError, match="no hits"):
        mk.hits_from_table(rows[1:2], "long.avi", _clock(), N_FRAMES)


def test_marks_are_saved_resumed_and_never_silently_replaced(long_court):
    ms = _session(long_court)
    with pytest.raises(io.MapClickError, match="nothing marked"):
        ms.save()
    ms.mark("h1", [320.5, 200.25], 9)
    ms.set_status("h2", "gathered_on_racket")
    ms.held_out("t_point", [330.0, 250.0], 3)
    ms.held_out("box_left_front", [100.0, 260.0], 3)
    assert ms.undo().startswith("undid") and set(ms.held) == {"t_point"}
    for bad in (lambda: ms.mark("h9", [1, 1], 1), lambda: ms.set_status("h1", "visible"),
                lambda: ms.set_status("h1", "maybe"), lambda: ms.held_out("tin_left", [1, 1], 1),
                lambda: ms.mark("h1", [-40, 1], 1), lambda: ms.mark("h1", [1, 1], N_FRAMES)):
        with pytest.raises(io.MapClickError):
            bad()
    res = ms.save()
    out = long_court.processed_root / "mapclick" / NAME / "bounce_marks.yaml"
    assert res["path"] == str(out) and res["backup"] is None
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["schema"] == mk.SCHEMA and doc["source"] == "hand-clicked" and doc["clicked_by"] == "aryan"
    assert doc["report_only"] is True and doc["verified_by_mapclick"] is False and doc["clip"] == "long.avi"
    assert doc["date"] and doc["spot"] == "A" and doc["image_size"] == [640, 360]
    assert doc["hits"]["h1"] == {"status": "visible", "frame": 9, "u": 320.5, "v": 200.25}
    assert doc["hits"]["h2"] == {"status": "gathered_on_racket", "frame": None, "u": None, "v": None}
    assert doc["held_out"] == {"t_point": {"frame": 3, "u": 330.0, "v": 250.0}} and "h3" not in doc["hits"]
    assert doc["counts"]["visible"] == 1 and doc["left_out_hits"][0]["hit_id"] == "h3"
    assert ms.save()["backup"] is None  # its own file: saved over without a backup
    out.write_text(out.read_text() + "# edited\n")
    with pytest.raises(io.MapClickError, match="changed on disk"):
        ms.save()
    ms.frames.close()
    again = _session(long_court)  # the same person, clip and spot: resumed
    assert again.resumed and again.marks["h1"]["xy"] == (320.5, 200.25) and set(again.held) == {"t_point"}
    again.set_status("h1", "unclear")
    assert again.save()["backup"]  # the first save over a file that was there before: a backup
    again.frames.close()
    with pytest.raises(io.MapClickError, match="--replace"):
        _session(long_court, by="someone else")
    other = _session(long_court, by="someone else", replace=True)
    assert not other.resumed and other.marks == {}
    other.set_status("h2", "not_visible")
    assert other.save()["backup"]
    assert yaml.safe_load(out.read_text())["clicked_by"] == "someone else"
    other.frames.close()


def test_paths_are_guarded(long_court, tmp_path):
    link = long_court.processed_root / "mapclick"
    link.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "elsewhere").mkdir()
    link.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(io.UnsafePathError):
        _session(long_court)
    with pytest.raises(io.UnsafePathError, match="trials"):
        mk.read_json(tmp_path / "data" / "processed" / "trials" / "bounces.json")


@pytest.fixture
def served(long_court):
    ms = _session(long_court)
    server, th = markpage.start_in_thread(ms, 0)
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
    assert "Bounce marks" in page and "a person's clicks" in page
    st = json.loads(urlopen(base + "/api/state", timeout=20).read())
    assert st["meta"]["mode"] == "bounce" and [h["id"] for h in st["hits"]] == ["h1", "h2"]
    assert urlopen(base + "/frame?i=3", timeout=20).read()[:2] == b"\xff\xd8"
    st = _post(base, "/api/mark", {"hit": "h1", "xy": [300.0, 200.0], "frame": 8})["state"]
    assert st["marks"]["h1"] == {"status": "visible", "frame": 8, "xy": [300.0, 200.0]}
    st = _post(base, "/api/status", {"hit": "h2", "status": "unclear"})["state"]
    st = _post(base, "/api/heldout", {"name": "t_point", "xy": [330.0, 250.0], "frame": 2})["state"]
    assert st["counts"]["visible"] == 1 and st["counts"]["unclear"] == 1 and "t_point" in st["held"]
    r = _post(base, "/api/undo", {})
    assert "undid" in r["message"] and r["state"]["held"] == {}
    r = _post(base, "/api/save", {})
    assert "Saved the bounce marks" in r["message"] and "cannot verify" in r["message"] and r["saved"]["path"]
    v = r["state"]["version"]
    for route, body in (("/api/mark", {"hit": "h1", "xy": [-50, 10], "frame": 3}),
                        ("/api/status", {"hit": "h1", "status": "maybe"}),
                        ("/api/heldout", {"name": "tin_left", "xy": [5, 5], "frame": 3})):
        assert _code(lambda: _post(base, route, body))[0] == 400
    assert _code(lambda: _post(base, "/api/click", {"name": "t_point", "xy": [5, 5], "frame": 0}))[0] == 404
    for headers in ({"Content-Type": "application/json", "Origin": "http://evil.example"},
                    {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                    {"Content-Type": "text/plain"}):
        assert _code(lambda: _post(base, "/api/mark", {"hit": "h1", "xy": [5, 5], "frame": 0}, headers))[0] == 403
    assert _code(lambda: urlopen(Request(base + "/api/state", headers={"Host": "evil.example"}), timeout=20))[0] == 403
    assert json.loads(urlopen(base + "/api/state", timeout=20).read())["version"] == v


def test_cli_bounce_mode(long_court, tmp_path, capsys):
    bj = tmp_path / "bounces.json"
    bj.write_text(json.dumps(_bounces()), encoding="utf-8")
    assert cli.main([NAME, "--spot", "A", "--video", "long", "--by", "aryan", "--marks", "bounce", "--apply"]) == 2
    assert "--apply is for the court map" in capsys.readouterr().err
    assert cli.main([NAME, "--spot", "A", "--video", "long", "--by", "aryan", "--bounces", str(bj)]) == 2
    assert "only work with --marks bounce" in capsys.readouterr().err
    a = argparse.Namespace(session=NAME, video="long", spot="a", by="aryan", frame=0, replace=False, bounces=str(bj),
                           hits=None)
    ms, frames = cli.build_marks(a, long_court.raw_root, long_court.processed_root)  # the real frame clock
    try:
        assert [h.id for h in ms.hits] == ["h1", "h2"] and ms.spot == "A"
        text = cli.intro_marks(ms, "http://127.0.0.1:1/")
        assert "a person's clicks" in text and "cannot verify" in text and "hidden" in text
        assert "bounce_marks.yaml" in text and "PREDICTED" not in text
    finally:
        frames.close()
    a.by = "Claude"
    ms, frames = cli.build_marks(a, long_court.raw_root, long_court.processed_root, clock_fn=lambda _c: _clock())
    try:
        assert "PREDICTED" in cli.intro_marks(ms, "http://127.0.0.1:1/")
    finally:
        frames.close()


def test_the_court_test_reads_what_the_page_saved(long_court, tmp_path):
    """The whole path on a drawn court: the map clicked and applied with mapclick, a bounces.json made on that map,
    the bounce marked on the page, then python -m bounce.courttest (a separate process) scores it."""
    cs = open_session(long_court, apply=True)
    click_all(cs, long_court.clicks)
    cs.save()
    cs.frames.close()
    m = fm.read_back_session(long_court.folder, "A", (640, 360))
    data = _bounces()
    data["floor_map"] = fm.describe(m)
    data["bounces"][0].update(court_xz=[3.0, 6.0], parts_cm={"fit": [0.5, 1.0], "time": [0.5, 2.0],
                                                             "registration": [0.3, 0.4], "map": [2.0, 5.0]})
    bj = tmp_path / "bounces.json"
    bj.write_text(json.dumps(data), encoding="utf-8")
    ms = _session(long_court)
    ms.mark("h1", list(long_court.cam.project(np.array([[3.01, 0.02, 6.02]]))[0]), 8)
    ms.set_status("h2", "not_visible")
    ms.held_out("t_point", list(long_court.cam.project(np.array([fm.POINTS["t_point"]]))[0]), 2)
    saved = ms.save()
    ms.frames.close()
    out = tmp_path / "courttest"
    done = subprocess.run([sys.executable, "-m", "bounce.courttest", "--session", str(long_court.folder),
                           "--bounces", str(bj), "--marks", saved["path"], "--out", str(out)],
                          cwd=SERVICES, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["label"] == "MEASURED"  # a person's marks and a person's clicked floor map, not a mock session
    assert (cal["n_visible"], cal["n_found"], cal["n_scored"]) == (1, 1, 1)
    assert cal["verdict"] == {"A": "PASS", "B": "PASS"} and cal["map_scale"] is not None
    full = json.loads((out / "courttest.json").read_text())
    h = full["metric_a"]["hits"][0]
    assert np.allclose(h["err_cm"], [-1.0, -2.0], atol=0.2)  # found (3.00, 6.00) minus the hand point (3.01, 6.02)
