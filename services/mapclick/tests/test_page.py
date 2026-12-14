"""The page: its HTML (static checks), the local HTTP round trip on a synthetic clip, and the command line.
Owner: aryan."""

from __future__ import annotations

import argparse
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from mapclick import __main__ as cli
from mapclick import page as pg
from mapclick.tests.conftest import NAME, open_session


def test_page_is_offline_and_handles_every_promised_key():
    assert pg.page_problems() == []
    assert pg.page_problems("<html></html>")  # the checker does find problems


def test_page_html_is_well_formed_enough():
    page = pg.PAGE
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    for tag in ("script", "style", "main", "header", "table", "section"):
        assert page.count(f"<{tag}") == page.count(f"</{tag}>"), tag
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for used in re.findall(r"\$\('([^']+)'\)", page) + re.findall(r"getElementById\('([^']+)'\)", page):
        assert used in ids, used
    assert 'lang="en"' in page and "aria-live" in page and 'role="note"' in page


@pytest.fixture
def served(court):
    cs = open_session(court)
    server, th = pg.start_in_thread(cs, 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield cs, base
    server.shutdown()
    server.server_close()
    th.join(5)
    cs.frames.close()


def _post(base, route, body, headers=None):
    req = Request(base + route, data=json.dumps(body).encode(), headers=headers or {"Content-Type": "application/json"})
    return json.loads(urlopen(req, timeout=20).read())


def _code(fn):
    try:
        fn()
    except HTTPError as exc:
        return exc.code, exc.read().decode()
    return 200, ""


def test_http_round_trip(served, court):
    cs, base = served
    page = urlopen(base + "/", timeout=20).read().decode()
    assert "Map clicks" in page and "a person's clicks" in page
    st = json.loads(urlopen(base + "/api/state", timeout=20).read())
    assert st["meta"]["session"] == NAME and st["meta"]["size"] == [640, 360] and st["meta"]["by"] == "aryan"
    assert st["meta"]["n_frames"] == 6 and not st["check"]["can_save"]
    jpg = urlopen(base + "/frame?i=3", timeout=20).read()
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert jpg[:2] == b"\xff\xd8" and img.shape[:2] == (360, 640)
    assert _code(lambda: urlopen(base + "/frame?i=99", timeout=20))[0] == 400
    for k, v in court.clicks.items():
        st = _post(base, "/api/click", {"name": k, "xy": v, "frame": 3})["state"]
    assert st["check"]["can_save"] and st["check"]["flagged"] == []
    st = _post(base, "/api/skip", {"name": "cross"})["state"]
    assert st["skipped"] == ["cross"]
    r = _post(base, "/api/undo", {})
    assert r["state"]["skipped"] == [] and "undid" in r["message"]
    st = _post(base, "/api/line", {"name": "short", "xy": court.clicks["t_point"], "frame": 3})["state"]
    assert len(st["lines"]["short"]) == 1 and st["check"]["flagged"] == []
    bad = [court.clicks["t_point"][0] + 12.0, court.clicks["t_point"][1]]
    st = _post(base, "/api/click", {"name": "t_point", "xy": bad, "frame": 3})["state"]
    assert "t_point" in st["check"]["flagged"]
    code, text = _code(lambda: _post(base, "/api/save", {}))
    assert code == 400 and "t_point" in text
    _post(base, "/api/undo", {})
    r = _post(base, "/api/save", {})
    assert "Saved spot A" in r["message"] and "cannot verify" in r["message"]
    assert r["saved"]["file"]["read_back"]["measure_wall_map"]
    # bad input is refused and changes nothing
    v = r["state"]["version"]
    for route, body in (("/api/click", {"name": "t_point", "xy": [-50, 10], "frame": 3}),
                        ("/api/click", {"name": "nowhere", "xy": [5, 5], "frame": 3}),
                        ("/api/click", {"name": "t_point", "xy": [5, 5], "frame": 6}),
                        ("/api/line", {"name": "nowhere", "xy": [5, 5], "frame": 3})):
        assert _code(lambda: _post(base, route, body))[0] == 400
    assert json.loads(urlopen(base + "/api/state", timeout=20).read())["version"] == v


def test_other_sites_non_json_and_other_host_names_are_refused(served):
    cs, base = served
    body = {"name": "t_point", "xy": [5, 5], "frame": 0}
    for headers in ({"Content-Type": "application/json", "Origin": "http://evil.example"},
                    {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                    {"Content-Type": "text/plain"}):
        assert _code(lambda: _post(base, "/api/click", body, headers))[0] == 403
    assert _code(lambda: urlopen(Request(base + "/api/state", headers={"Host": "evil.example"}), timeout=20))[0] == 403
    assert cs.points == {}


def test_cli_builds_the_page_and_says_whose_clicks_these_are(court):
    a = argparse.Namespace(session=NAME, video="clip", spot="a", by="aryan", frame=4, apply=False, replace=False)
    cs, frames = cli.build(a, court.raw_root, court.processed_root)
    try:
        text = cli.intro(cs, "http://127.0.0.1:1/")
        assert "a person's clicks" in text and "cannot verify" in text and "clicked_by: aryan" in text
        assert cs.spot == "A" and cs.start_frame == 4 and "pilot_eye_clicks.yaml" in text
    finally:
        frames.close()
    a.by = "autocal"
    cs, frames = cli.build(a, court.raw_root, court.processed_root)
    try:
        assert "PREDICTED" in cli.intro(cs, "http://127.0.0.1:1/")
    finally:
        frames.close()


def test_cli_refuses_bad_input_in_plain_words(court, capsys):
    assert cli.main(["no-such-session", "--spot", "A", "--video", "x.mov", "--by", "aryan", "--no-open"]) == 2
    assert "no session folder" in capsys.readouterr().err
    assert cli.main([NAME, "--spot", "A", "--video", "x.mov", "--by", "aryan", "--replace"]) == 2
    assert "--replace only works with --apply" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([NAME, "--spot", "A", "--video", "x.mov"])  # --by is required
