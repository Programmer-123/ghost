"""The click and marks pages: exact frames, the local server's guards, the live checks and the safe save. Owner: aryan.

Pages are driven through their apps and their local server (port 0), never a browser; the page text is checked for
its keys, routes, colours, labels and visible focus.
"""

from __future__ import annotations

import ast
import http.client
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rallytrack import camera as cm
from rallytrack import clickpage as cp
from rallytrack import handfiles as hf
from rallytrack import io as rio
from rallytrack import markspage as mp
from rallytrack import pageserve as ps
from rallytrack import realscore as rs
from rallytrack.core import InputError

W, H, N, FPS = 320, 180, 300, 240.0


def _clip(path: Path, n: int = N) -> Path:
    """A lossless clip whose frame k carries k in two 8 x 8 blocks (k % 256, k // 256)."""
    import cv2

    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (W, H))
    if not wr.isOpened():
        pytest.skip("this OpenCV cannot write FFV1")
    for k in range(n):
        img = np.full((H, W, 3), 60, np.uint8)
        img[:8, :8] = k % 256
        img[8:16, :8] = k // 256
        wr.write(img)
    wr.release()
    return path


def _k(img: np.ndarray) -> int:
    return int(img[2:6, 2:6, 1].mean().round()) + 256 * int(img[10:14, 2:6, 1].mean().round())


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    return _clip(tmp_path_factory.mktemp("pages") / "clip.mov")


@pytest.fixture()
def folder(tmp_path, clip) -> Path:
    p = tmp_path / "s"
    p.mkdir()
    (p / "clip.mov").write_bytes(clip.read_bytes())
    return p


def _clock(n: int = N) -> SimpleNamespace:
    return SimpleNamespace(t=np.arange(n) / FPS, fps=FPS, source="test clock")


# ---- frames -------------------------------------------------------------------------------------------------------

def test_frames_are_exact_in_any_order(clip):
    fr = ps.Frames(clip)
    assert fr.size == (W, H) and fr.n_frames == N
    order = [0, 1, 2, 299, 150, 151, 10, 280, 5, 149, 298, 0]
    assert [_k(fr.image(i)) for i in order] == order
    with pytest.raises(InputError):
        fr.image(N)
    fr.close()


def test_frames_without_ffprobe_read_in_order(clip, monkeypatch):
    monkeypatch.setattr(ps, "container_times", lambda p: None)
    fr = ps.Frames(clip)
    assert "ffprobe is missing" in fr.numbering
    assert [_k(fr.image(i)) for i in (200, 3, 250)] == [200, 3, 250]
    assert fr.reads["from_start"] >= 1
    fr.close()


# ---- the server's guards ------------------------------------------------------------------------------------------

def _req(port: int, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    return r.status, r.read()


def test_server_guards_and_routes(folder):
    app = cp.ClickApp(folder / "clip.mov", "Aryan")
    server, _ = ps.start_in_thread(app, cp.PAGE, 0)
    port = server.server_address[1]
    try:
        assert _req(port, "GET", "/")[0] == 200
        assert _req(port, "GET", "/", headers={"Host": "evil.example"})[0] == 403
        s, b = _req(port, "GET", "/api/state")
        assert s == 200 and json.loads(b)["meta"]["by"] == "Aryan"
        s, b = _req(port, "GET", "/frame?i=3")
        assert s == 200 and b[:2] == b"\xff\xd8"
        assert _req(port, "GET", "/frame?i=99999")[0] == 400
        ok = json.dumps({"name": "far_base_centre", "xy": [100, 50], "frame": 0}).encode()
        assert _req(port, "POST", "/api/point", ok, {"Origin": "http://evil.example"})[0] == 403
        assert _req(port, "POST", "/api/point", ok, {"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert _req(port, "POST", "/api/point", ok, {"Content-Type": "text/plain"})[0] == 403
        assert _req(port, "POST", "/api/point", b"x" * (ps.MAX_BODY + 1))[0] == 400
        assert _req(port, "POST", "/api/nothing", b"{}")[0] == 404
        assert _req(port, "POST", "/api/point", json.dumps({"name": "nowhere", "xy": [1, 1], "frame": 0}).encode()
                    )[0] == 400
        s, b = _req(port, "POST", "/api/point", ok)
        assert s == 200 and json.loads(b)["state"]["points"]["far_base_centre"] == [100.0, 50.0]
    finally:
        server.shutdown()
        server.server_close()
        app.frames.close()


# ---- the click page -----------------------------------------------------------------------------------------------

def _camera() -> cm.Camera:
    c = cm.design_camera()
    return cm.Camera(c.R, c.C, c.f * W / 1920, W, H)


def _click_all(app: cp.ClickApp, cam: cm.Camera, frame: int = 0, lines: bool = True) -> None:
    ex = cm.exact_clicks(cam, lines, margin_px=2.0)
    for n, q in ex.points.items():
        app.point(n, q, frame)
    for n, qs in ex.lines.items():
        for q in qs:
            app.line(n, q, frame)


def test_click_page_solves_live_and_saves_safely(folder):
    app = cp.ClickApp(folder / "clip.mov", "Aryan", frames=ps.Frames(folder / "clip.mov"))
    chk = app.check()
    assert not chk["ok"] and any("ASSUMED" in w for w in chk["warnings"])
    with pytest.raises(InputError, match="nothing saved"):
        app.save(False)
    cam = _camera()
    _click_all(app, cam, frame=7)
    with pytest.raises(InputError, match="frame 7"):
        app.point("far_base_centre", [10, 10], 8)
    for q in cp.tape_curve(cam, 3)[[0, 1, 2]]:
        app.tape_click(q, 7)
    chk = app.check()
    assert chk["ok"] and chk["rms_px"] < 0.05 and chk["far_sd_along_cm"] > 0
    assert len(chk["map_table"]) == 7 and chk["line_resid"]
    assert max(chk["tape_px"]) < 0.5
    assert not [w for w in chk["warnings"] if "line clicks" in w or "named points" in w]
    res = app.save(False)
    assert res["new_file"] and res["backup"] is None
    back = rio.read_clicks(folder / rio.CLICKS_FILE)
    assert back.clicked_by == "Aryan" and back.frame == 7 and back.n_line_clicks == 12 and len(back.net_tape) == 3
    assert back.source == hf.CLICKS_SOURCE
    with pytest.raises(InputError, match="already exists"):
        app.save(False)
    res = app.save(True)
    assert res["backup"] and Path(res["backup"]).read_bytes() == Path(res["path"]).read_bytes()
    # a second page for the same person resumes the saved clicks; another person's file is never loaded
    again = cp.ClickApp(folder / "clip.mov", "Aryan", frames=app.frames)
    assert again.frame == 7 and len(again.points) == len(app.points) and "resumed" in again.existing
    other = cp.ClickApp(folder / "clip.mov", "Sam", frames=app.frames)
    assert other.points == {} and "not loaded" in other.existing
    app.frames.close()


def test_click_page_warns_as_spec_4_1(folder):
    app = cp.ClickApp(folder / "clip.mov", "Aryan")
    cam = _camera()
    ex = cm.exact_clicks(cam, False, margin_px=2.0)
    for n in ("far_base_dbl_L", "far_base_dbl_R", "far_service_T", "near_service_L", "near_service_R"):
        app.point(n, ex.points[n], 0)
    app.point("near_base_centre", ex.points["near_base_centre"] + [25.0, 0.0], 0)
    chk = app.check()
    text = " | ".join(chk["warnings"])
    assert "ASSUMED 1.5 px" not in text  # 6 named points
    assert "0 far-half line clicks" in text and "far_baseline (0 of 2)" in text
    assert chk["ok"] and any(w.startswith("near_base_centre: residual") for w in chk["warnings"])
    with pytest.raises(InputError, match="undo it first"):
        app.skip("far_base_dbl_L")
    assert app.undo().startswith("undid") and app.skip("near_base_dbl_L")
    while app.history:
        app.undo()
    assert app.frame is None
    app.frames.close()


@pytest.mark.parametrize("by", [None, "", "claude", "Auto clicker", "MOCK", "a:b"])
def test_a_machine_never_clicks(folder, by):
    with pytest.raises(InputError):
        cp.ClickApp(folder / "clip.mov", by)


# ---- the marks page -----------------------------------------------------------------------------------------------

def _bounce_clicks(f0: int = 150, each: int = 10) -> list[tuple[int, float, float]]:
    """A ball in pixels: a quadratic in time before frame f0 and another after, meeting at f0 (a turn)."""
    out = []
    for f in range(f0 - each, f0 + each + 1):
        s = (f - f0) / FPS
        v = 120.0 + (900.0 * s if s < 0 else -700.0 * s) + 2000.0 * s * s
        out.append((f, 160.0 + 300.0 * s, v))
    return out


def test_marks_page_checks_and_saves(folder):
    app = mp.MarksApp(folder / "clip.mov", "Aryan", clock=_clock())
    assert app.target.name == rio.MARKS_FILE
    with pytest.raises(InputError, match="press b"):
        app.ball(10, [1, 1])
    app.new_bounce(150)
    for f, u, v in _bounce_clicks():
        app.ball(f, [u, v])
    app.call("in")
    st = app.state()
    c = st["bounces"][0]["check"]
    assert c["ok"] and c["n_before"] >= 6 and c["n_after"] >= 6 and abs(c["tx_frame"] - 150) <= 1
    assert c["t_touch_s"] < c["tx_s"] and st["blocks"] == []
    app.new_bounce(260)
    for f, u, v in _bounce_clicks(260, 3):
        app.ball(f, [u, v])
    with pytest.raises(InputError, match="belongs"):
        app.ball(150, [5, 5])
    assert app.state()["blocks"]
    with pytest.raises(InputError, match="marked seen"):
        app.save(False)
    app.seen(False)
    app.span("start", 20)
    app.span("end", 280)
    res = app.save(False)
    m = rs.read_marks_file(res["path"])
    assert [b["id"] for b in m["bounces"]] == ["b01", "b02"] and m["bounces"][1]["frame"] == 260
    assert m["bounces"][0]["mark_call"] == "in" and not m["bounces"][1]["seen"]
    assert m["spans"] == [(pytest.approx(20 / FPS, abs=1e-4), pytest.approx(280 / FPS, abs=1e-4))]
    rio.read_marks(res["path"])  # the registered reader takes it too
    with pytest.raises(InputError, match="already exists"):
        app.save(False)
    again = mp.MarksApp(folder / "clip.mov", "Aryan", frames=app.frames, clock=_clock())
    assert len(again.bounces) == 2 and again.bounces[0]["ball"] == app.bounces[0]["ball"]
    app.frames.close()


def test_marks_for_a_second_clip_go_beside_with_its_name(folder):
    (folder / rio.MARKS_FILE).write_text('source: "hand"\nclicked_by: "Aryan"\nclip: "other.mov"\nfps: 240\n'
                                         'bounces: []\n')
    assert mp.choose_target(folder / "clip.mov").name == "rally_marks-clip.yaml"
    assert rs.MARKS_GLOB == "rally_marks*.yaml"
    assert sorted(p.name for p in folder.glob(rs.MARKS_GLOB)) == [rio.MARKS_FILE]


# ---- the safe write -----------------------------------------------------------------------------------------------

def test_write_refuses_a_file_changed_on_disk_and_puts_back_a_bad_save(tmp_path):
    t = tmp_path / "court_clicks.yaml"
    t.write_text("old\n")
    with pytest.raises(InputError, match="changed on disk"):
        hf.write_hand_file(t, "new\n", replace=True, before=b"older\n", verify=lambda p: None)
    with pytest.raises(InputError, match="did not read back"):
        hf.write_hand_file(t, "new\n", replace=True, before=b"old\n", verify=rio.read_clicks)
    assert t.read_text() == "old\n"
    assert len(list(tmp_path.glob("court_clicks.yaml.bak-*"))) == 1
    link = tmp_path / "rally_marks.yaml"
    link.symlink_to(t)
    with pytest.raises(InputError, match="link"):
        hf.write_hand_file(link, "x\n", replace=True, before=b"old\n", verify=lambda p: None)


# ---- the page text ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [cp, mp])
def test_page_text(mod):
    assert ps.page_problems(mod.PAGE, mod.KEYS, mod.ROUTES) == []
    assert "a person's" in mod.PAGE and "cannot" in mod.PAGE


def test_marks_page_never_reads_the_tracker():
    tree = ast.parse(Path(mp.__file__).read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"run", "detect", "events", "fit", "link", "table", "flight", "uncert", "validate"}
    assert "never shown here" in mp.PAGE
