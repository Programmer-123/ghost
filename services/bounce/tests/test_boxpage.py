"""The box count's local pages, its scorer and its command line: safety, blindness, refusals, labels. Owner: aryan.

The clip is a small rendered video (MOCK) written for the test; the count.json beside it is made up by the test."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import threading

import numpy as np
import pytest

from bounce import box as bxc
from bounce import boxpage, boxscore, boxwall
from bounce import boxsynth as bx
from bounce.boxfile import CORNERS, box_text, read_box
from bounce.camera import Camera, aim, focal_from_fov

cv2 = pytest.importorskip("cv2")
W, H = 320, 180


def _clip(tmp_path, n=60):
    tmp = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 60.0, (W, H), isColor=False)
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    for k in range(n):
        out.write(np.full((H, W), 100 + k % 50, np.uint8))
    out.release()
    p = tmp_path / "IMG_0420.MOV"
    os.replace(tmp, p)
    return p


def _cam():
    C = np.array([6.4 - 3.2, 1.7, 2.6])
    return Camera(focal_from_fov(W, H, 70.0), (W - 1) / 2, (H - 1) / 2, aim(150.0, -18.0), C, W, H)


def _corners(cam):
    from bounce.boxfile import plan_box

    return {k: [float(v) for v in cam.project(X[None, :])[0]] for k, X in plan_box().corners_court().items()}


def _count(tmp_path, clip, label="MEASURED"):
    d = tmp_path / f"count-{label}"
    d.mkdir()
    corners = _corners(_cam())
    balls = []
    for k, call in enumerate(["IN", "IN", "OUT", "UNSURE", "NOT SEEN"], start=1):
        balls.append({"ball": k, "call": call, "why": f"secret why {k}", "x_m": 0.5, "z_m": 7.0,
                      "bounce_px": [10.0, 20.0], "review_window_s": [0.1 * k, 0.1 * k + 0.2], "label": label})
    rep = {"label": label, "report_only": True, "clip": clip.name, "clip_path": str(clip), "box": "standard box",
           "box_map": {"corners_px": corners}, "set": {"balls": 5, "range": [2, 4], "words": "IN 2 of 5 (1 too "
                                                       "close to call, 1 not seen)"}, "balls": balls}
    (d / "count.json").write_text(json.dumps(rep), encoding="utf-8")
    return d


def _request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}"}
    h.update(headers or {})
    data = None if body is None else json.dumps(body).encode()
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, r.read())
    c.close()
    return out


def _server(app, page):
    srv = boxpage.serve(app, page, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, srv.server_address[1]


def test_review_page_is_blind_and_safe(tmp_path):
    clip = _clip(tmp_path)
    d = _count(tmp_path, clip)
    app = boxpage.ReviewApp(d, tmp_path / "review.json", reviewer="R")
    text = json.dumps(app.state())
    for word in ('"call"', "secret why", "x_m", "bounce_px", '"NOT SEEN"', "UNSURE"):
        assert word not in text and word not in boxpage.REVIEW_PAGE
    srv, port = _server(app, boxpage.REVIEW_PAGE)
    try:
        assert _request(port, "GET", "/")[0] == 200
        assert _request(port, "GET", "/", headers={"Host": "evil.example:80"})[0] == 403
        j = {"Content-Type": "application/json"}
        assert _request(port, "POST", "/api/tap", {"ball": 1, "answer": "IN"},
                        {**j, "Origin": "http://evil.example"})[0] == 403
        tap = {"ball": 1, "answer": "IN"}
        assert _request(port, "POST", "/api/tap", tap, {**j, "Sec-Fetch-Site": "cross-site"})[0] == 403
        assert _request(port, "POST", "/api/tap", {"ball": 1, "answer": "IN"}, {"Content-Type": "text/plain"})[0] == 403
        i = app.balls[0]["frames"][0]
        code, img = _request(port, "GET", f"/frame?i={i}")
        assert code == 200 and img[:2] == b"\xff\xd8"
        assert _request(port, "GET", "/frame?i=59")[0] == 400  # not a frame the review shows
        for k, a in zip(range(1, 6), ["IN", "OUT", "OUT", "CANT_TELL", "IN"]):
            assert _request(port, "POST", "/api/tap", {"ball": k, "answer": a}, j)[0] == 200
        assert _request(port, "POST", "/api/save", {"reviewer": "R"}, j)[0] == 200
        assert _request(port, "POST", "/api/save", {"reviewer": "R"}, j)[0] == 400  # never overwrites
    finally:
        srv.shutdown()
        srv.server_close()
    rev = json.loads((tmp_path / "review.json").read_text())
    assert rev["count_sha256"] == hashlib.sha256((d / "count.json").read_bytes()).hexdigest()
    text = boxscore.score_text([str(d)], [str(tmp_path / "review.json")], [3])
    assert boxscore.R1 in text and boxscore.R2 in text and boxscore.R3 in text and boxscore.R4 in text
    assert "2 of 3 agree" in text and "3 of 5 (60.0%): FAIL" in text and "live hand count IN 3" in text


def test_score_refuses_mock(tmp_path):
    clip = _clip(tmp_path)
    d = _count(tmp_path, clip, label="MOCK")
    raw = (d / "count.json").read_bytes()
    r = tmp_path / "r.json"
    r.write_text(json.dumps({"label": "MOCK", "count_sha256": hashlib.sha256(raw).hexdigest(), "taps": []}))
    with pytest.raises(boxscore.ScoreError, match="MOCK"):
        boxscore.score([str(d)], [str(r)])
    d2 = _count(tmp_path, clip)
    r2 = tmp_path / "r2.json"
    r2.write_text(json.dumps({"label": "MEASURED", "count_sha256": "0" * 64, "taps": []}))
    with pytest.raises(boxscore.ScoreError, match="not made on"):
        boxscore.score([str(d2)], [str(r2)])


def test_click_page_writes_a_checked_box(tmp_path):
    clip = _clip(tmp_path)
    out = tmp_path / "box.yaml"
    app = boxpage.ClickApp(clip, out, frame=10)
    corners = _corners(_cam())
    with pytest.raises(boxpage.PageError, match="type your name"):
        app.post("/api/save", {"corners": corners})
    bad = dict(corners, open_far=[999.0, 50.0])
    with pytest.raises(boxpage.PageError, match="not saved"):
        app.post("/api/save", {"corners": bad, "clicked_by": "aryan"})
    with pytest.raises(boxpage.PageError, match="height m 7 is not 0.2 to 3 m"):
        app.post("/api/save", {"corners": corners, "clicked_by": "aryan",
                               "phone": {"from_forehand_wall_m": "3.2", "from_front_wall_m": "3.2", "height_m": "7"}})
    with pytest.raises(boxpage.PageError, match="all three"):
        app.post("/api/save", {"corners": corners, "clicked_by": "aryan", "phone": {"height_m": "1.7"}})
    msg, _ = app.post("/api/save", {"corners": corners, "clicked_by": "aryan",
                                    "phone": {"from_forehand_wall_m": None, "from_front_wall_m": "", "height_m": None}})
    assert msg.startswith("saved box.yaml") and "service line not clicked" in msg
    b = read_box(out)
    assert b.label() == "MEASURED" and b.frame == 10 and all(k in b.corners_px for k in CORNERS) and b.phone is None
    with pytest.raises(boxpage.PageError, match="already exists"):
        boxpage.ClickApp(clip, out)
    out2 = tmp_path / "box2.yaml"
    boxpage.ClickApp(clip, out2, frame=10).post("/api/save", {"corners": corners, "clicked_by": "aryan", "phone": {
        "from_forehand_wall_m": "3.2", "from_front_wall_m": "3.25", "height_m": "1.7"}})
    assert read_box(out2).phone == {"from_front_wall_m": 3.25, "from_forehand_wall_m": 3.2, "height_m": 1.7}


def _mock_box_file(tmp_path, bs):
    p = tmp_path / "box.yaml"
    p.write_text(box_text(bs.box), encoding="utf-8")
    return p


def test_count_refusals_and_mock_label(tmp_path):
    setup = bx.RECOMMENDED
    bs = bx.make_set(31, bx.TIDY, setup, n_balls=2)
    clip = tmp_path / "mock.MOV"
    clip.write_bytes(b"")
    box = _mock_box_file(tmp_path, bs)
    clock = bx.set_clock(bs)
    size = lambda _p: (setup.width, setup.height)  # noqa: E731
    with pytest.raises(bxc.CountError, match="frames are 320 x 180"):
        bxc.count(clip, box, tmp_path / "o1", size_fn=lambda _p: (320, 180), clock_fn=lambda _p: clock)

    class Slow:
        t, fps, source = clock.t, 30.0, "test"
    with pytest.raises(bxc.CountError, match="30.00 fps"):
        bxc.count(clip, box, tmp_path / "o2", size_fn=size, clock_fn=lambda _p: Slow())

    def no_sound(_p):
        raise boxwall.WallSoundError("no usable sound in the clip (test)")
    with pytest.raises(bxc.CountError, match="no usable sound"):
        bxc.count(clip, box, tmp_path / "o3", size_fn=size, clock_fn=lambda _p: clock, audio_fn=no_sound)
    rep = bxc.count(clip, box, tmp_path / "o4", size_fn=size, clock_fn=lambda _p: clock,
                    audio_fn=lambda _p: bx.set_audio(bs), reader=bx.set_reader(bx.Renderer(bs), clock))
    assert rep["label"] == "MOCK" and rep["report_only"] is True and len(rep["balls"]) == 2
    assert all(b["label"] == "MOCK" for b in rep["balls"])
    assert rep["line"].startswith("IN ") and "too close to call" in rep["line"]
    truth = ["IN" if b.truth_in else "OUT" for b in bs.balls]
    assert [b["call"] for b in rep["balls"] if b["call"] in ("IN", "OUT")] == \
        [t for t, b in zip(truth, rep["balls"]) if b["call"] in ("IN", "OUT")]
    with pytest.raises(bxc.CountError, match="never overwrites"):
        bxc.count(clip, box, tmp_path / "o4", size_fn=size, clock_fn=lambda _p: clock)
    assert "MOCK:" in (tmp_path / "o4" / "count.txt").read_text()


def test_pixels_diagnostic_on_mock_frames(tmp_path):
    """pixels: an ASSUMED camera, no box, no metres, labelled DIAGNOSTIC; on MOCK frames it finds the kinks."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    bs = bx.make_set(41, bx.TIDY, bx.RECOMMENDED, n_balls=2)
    tmp = tmp_path / "one.avi"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), 240.0, (1920, 1080), isColor=False)
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    out.write(np.zeros((1080, 1920), np.uint8))
    out.release()
    clip = tmp_path / "IMG_0001.MOV"
    os.replace(tmp, clip)
    hits = tmp_path / "hits.parquet"
    pq.write_table(pa.Table.from_pylist([{"hit_id": f"h{b.k + 1}", "clip": clip.name, "t_wall_s": float(b.t_wall)}
                                         for b in bs.balls]), hits)
    clock = bx.set_clock(bs)
    rep = bxc.pixels(clip, hits, tmp_path / "px", phone=(3.2, 3.2, 1.7), aim_at=(0.5, 7.89),
                     reader=bx.set_reader(bx.Renderer(bs), clock), clock_fn=lambda _p: clock)
    assert rep["label"] == "DIAGNOSTIC" and rep["report_only"] and rep["camera"]["ASSUMED"] and rep["hits"] == 2
    assert rep["found"] >= 1 and all(r["kink_px"] for r in rep["rows"] if r["found"])
    text = (tmp_path / "px" / "pixels.txt").read_text()
    assert "DIAGNOSTIC" in text and "MEASURED" not in text and "x_m" not in json.dumps(rep["rows"])
