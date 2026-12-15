"""Frames that cannot be judged, clicks, the clip reader and the command line (MOCK). Owner: aryan."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import yaml

from courtunit import clicks, court as ct, io, lines, place, synth
from courtunit.__main__ import main
from courtunit.errors import BadFrameError, InputError, UnsafePathError


def test_dark_frame_is_refused_in_plain_words():
    img = synth.render(synth.good_view_a(960, 540), gain=0.12)
    with pytest.raises(BadFrameError, match="too dark"):
        lines.features(img)


def test_blurred_frame_is_refused():
    img = synth.render(synth.good_view_a(960, 540), blur_sd=7.0)
    with pytest.raises(BadFrameError, match="blurred|no court lines"):
        lines.features(img)


def test_flat_frame_is_refused():
    with pytest.raises(BadFrameError, match="contrast"):
        lines.features(np.full((540, 960, 3), 128, np.uint8))


def test_frame_with_no_lines_is_refused():
    img = np.zeros((540, 960, 3), np.uint8)
    img[:, 480:] = 220
    with pytest.raises(BadFrameError, match="no court lines"):
        lines.features(img)


def test_tiny_frame_is_an_input_error():
    with pytest.raises(InputError):
        lines.features(np.zeros((50, 50, 3), np.uint8))


def _true_clicks(cam, margin=20.5):
    out = {}
    for n, X in ct.POINTS.items():
        if cam.inside_px(np.array([X]))[0] >= margin:
            out[n] = [float(v) for v in cam.project(np.array([X]))[0]]
    return out


def test_clicks_on_the_good_view_give_go():
    cam = synth.good_view_a()
    pts = _true_clicks(cam)
    f = clicks.fit_clicks(pts, 1920, 1080, "A", 69.4)
    assert f.ok, f.why
    res = place.judge(f, None, "A", 1920, 1080, {}, clicked=pts)
    assert res.verdict == place.GO and res.mode == "clicks"
    assert all(i.label == "MEASURED (hand-clicked)" for i in res.items if i.seen)


def test_clicks_on_the_dec11_view_with_marks_not_in_view_say_move():
    cam = synth.dec11_view_a()
    pts = _true_clicks(cam)
    assert "front_left" not in pts and len(pts) == 3  # only the right corner's three marks are in view
    f = clicks.fit_clicks(pts, 1920, 1080, "A", 69.0)
    assert not f.ok  # three marks on one line cannot fix a camera
    res = place.judge(f, None, "A", 1920, 1080, {}, clicked=pts, not_in_view=["front_left", "out_left", "t_point"])
    assert res.verdict == place.MOVE
    assert {i.id for i in res.items} == {"front_left", "out_left", "t_point"}
    assert place.judge(f, None, "A", 1920, 1080, {}, clicked=pts).verdict == place.CANNOT


def test_too_few_clicks_cannot_tell():
    f = clicks.fit_clicks({"tin_left": [10.0, 10.0], "tin_right": [900.0, 10.0]}, 1920, 1080, "A")
    res = place.judge(f, None, "A", 1920, 1080, {}, clicked={})
    assert not f.ok and res.verdict == place.CANNOT


def test_a_mis_click_is_refused():
    cam = synth.good_view_a()
    pts = _true_clicks(cam)
    pts["t_point"] = [pts["t_point"][0] + 300.0, pts["t_point"][1] - 200.0]
    pts["short_left"] = [pts["short_left"][0] - 250.0, pts["short_left"][1] + 150.0]
    f = clicks.fit_clicks(pts, 1920, 1080, "A", 69.4)
    assert not f.ok and "do not agree" in f.why


def test_read_clicks_takes_mapclicks_file_and_refuses_unknown_names(tmp_path):
    p = tmp_path / "pilot_eye_clicks.yaml"
    p.write_text(yaml.safe_dump({"wall_px": {"A": {"source": "hand-clicked", "tin_left": [1, 2]}},
                                 "floor_px": {"A": {"front_left": [3, 4], "lines": {"short": [[1, 1]]}}}}))
    assert io.read_clicks(p, "A", set(ct.POINTS)) == ({"tin_left": [1.0, 2.0], "front_left": [3.0, 4.0]}, [])
    with pytest.raises(InputError, match="spot"):
        io.read_clicks(p, "B", set(ct.POINTS))
    m = tmp_path / "m.yaml"
    m.write_text(yaml.safe_dump({"tin_right": [5, 6], "not_in_view": ["front_left"]}))
    assert io.read_clicks(m, "A", set(ct.POINTS)) == ({"tin_right": [5.0, 6.0]}, ["front_left"])
    q = tmp_path / "c.yaml"
    q.write_text(yaml.safe_dump({"t_piont": [1, 2]}))
    with pytest.raises(InputError, match="t_piont"):
        io.read_clicks(q, "A", set(ct.POINTS))


def test_clip_reader_skips_dark_frames(tmp_path):
    cam = synth.good_view_a(960, 540)
    good = synth.render(cam, seed=2)
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4.0, (960, 540))
    for _ in range(3):
        w.write((good * 0.05).astype(np.uint8))
    w.write(good)
    w.release()
    _, feat, info = io.first_good_frame(path, lines.features)
    assert info["frame"] == 3 and feat.quality["label"] == "MEASURED"


def test_clip_with_no_usable_frame_says_so(tmp_path):
    path = tmp_path / "dark.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4.0, (320, 240))
    for _ in range(3):
        w.write(np.full((240, 320, 3), 5, np.uint8))
    w.release()
    with pytest.raises(BadFrameError, match="none of the 3 frames"):
        io.first_good_frame(path, lines.features)


def test_cli_place_writes_json_and_never_overwrites(tmp_path, capsys):
    img = tmp_path / "f.png"
    cam = synth.good_view_a()
    pts = _true_clicks(cam)
    cv2.imwrite(str(img), synth.render(cam, seed=4))
    ck = tmp_path / "clicks.yaml"
    ck.write_text(yaml.safe_dump(pts))
    out = tmp_path / "r.json"
    code = main(["place", "--frame", str(img), "--clicks", str(ck), "--fov", "69.4", "--json", str(out)])
    assert code == 0
    d = json.loads(out.read_text())
    assert d["report_only"] is True and d["verdict"] == "GO" and d["schema"] == "courtunit-place-v1"
    assert main(["place", "--frame", str(img), "--clicks", str(ck), "--json", str(out)]) == 1
    assert "never overwrites" in capsys.readouterr().err


def test_cli_place_on_a_dark_frame_cannot_tell(tmp_path, capsys):
    img = tmp_path / "d.png"
    cv2.imwrite(str(img), np.full((540, 960, 3), 8, np.uint8))
    assert main(["place", "--frame", str(img)]) == 3
    assert "too dark" in capsys.readouterr().out


def test_paths_refused(tmp_path):
    with pytest.raises(UnsafePathError):
        io.check_write(tmp_path / "data" / "raw" / "x.json")
    with pytest.raises(UnsafePathError):
        io.check_read(tmp_path / "data" / "processed" / "trials" / "order.json")
