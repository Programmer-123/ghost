"""Rows, labels and every file read and write (SPEC 3.3, 3.4, 8.2 to 8.4, 9). Owner: aryan."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rallytrack import camera as cm
from rallytrack import core
from rallytrack import court as ct
from rallytrack import io as rio
from rallytrack import table as tb
from rallytrack import validate as vd
from rallytrack.core import InputError

# ---- rows -----------------------------------------------------------------------------------------------------------


def _all_rows(analysed):
    return [r for s in analysed["settings"].values() for r in s["rows"]]


def test_every_row_has_every_column_and_a_reason_for_every_empty_cell(analysed):
    rows = _all_rows(analysed)
    assert rows
    for r in rows:
        assert tuple(r) == tb.COLUMNS
        for c in tb.COLUMNS:
            if r[c] is None:
                assert c in r["missing"] and r["missing"][c], (r["shot_id"], c)
        assert r["label"] == core.MOCK and r["source"]


def _inputs(label: str = "REAL", n_points: int = 8, source: str = "hand", by: str = "aryan", **kw):
    cam = cm.design_camera()
    pts = dict(list(cm.exact_clicks(cam, line_clicks=False).points.items())[:n_points])
    clicks = cm.Clicks(points=pts, size=(cam.width, cam.height), source=source, clicked_by=by)
    return SimpleNamespace(label=label, clicks=clicks, **kw)


def test_mock_measured_and_predicted_labels():
    assert tb.label_for(_inputs(label=core.MOCK), "cusp", False) == (core.MOCK, "")
    assert tb.label_for(_inputs(), "cusp", False) == (core.MEASURED, "")
    lab, why = tb.label_for(_inputs(), "one_side", False)
    assert lab == core.PREDICTED and "not seen on both sides" in why
    for word in ("autocal", "claude", "mock", "suggested", "script"):
        lab, why = tb.label_for(_inputs(by=f"{word} run"), "cusp", False)
        assert lab == core.PREDICTED and "machine" in why
    assert "fewer than 6" in tb.label_for(_inputs(n_points=5), "cusp", False)[1]
    assert "camera moved" in tb.label_for(_inputs(camera_moved=True), "cusp", False)[1]
    assert "another file" in tb.label_for(_inputs(clicks_other_file=True), "cusp", False)[1]
    assert "solve failed" in tb.label_for(_inputs(), "cusp", True)[1]


def test_serve_rows_for_both_ends():
    # a serve from the near end goes to the far boxes, from the far end to the near ones; side and depth by SPEC 3.1
    cases = [("near", 1.0, "far_deuce", (-2.0, 15.0), (2.0, 15.0 - ct.NET_Y_M)),
             ("near", -1.0, "far_ad", (2.0, 15.0), (2.0, 15.0 - ct.NET_Y_M)),
             ("far", -1.0, "near_deuce", (2.0, 8.0), (2.0, ct.NET_Y_M - 8.0)),
             ("far", 1.0, "near_ad", (-2.0, 8.0), (2.0, ct.NET_Y_M - 8.0))]
    for end, hit_x, box, xy, want in cases:
        a = ct.target_area(True, end, hit_x)
        assert a.name == box
        assert ct.is_in(np.array([xy]), a)[0]
        assert np.allclose(ct.to_box(np.array([xy]), box)[0], want)


def test_serve_rows_in_the_mock_carry_their_box(analysed):
    for r in _all_rows(analysed):
        if r["is_serve"] and r["landing_x_m"] is not None:
            assert r["box"] in ct.BOXES
            sd = ct.to_box(np.array([[r["landing_x_m"], r["landing_y_m"]]]), r["box"])[0]
            assert r["landing_side_m"] == pytest.approx(sd[0]) and r["landing_depth_m"] == pytest.approx(sd[1])
        elif not r["is_serve"]:
            assert r["box"] is None and r["missing"]["box"] == "not a serve"


# ---- the guards -----------------------------------------------------------------------------------------------------


@pytest.fixture
def no_trials(monkeypatch):
    """Every open and every listing fails the test if it reaches data/processed/trials."""
    touched: list[str] = []
    trials = str(rio.TRIALS)

    def bad(p) -> bool:
        try:
            s = os.path.abspath(os.fsdecode(p))
        except TypeError:
            return False
        return s == trials or s.startswith(trials + os.sep)

    def wrap(fn):
        def inner(p=".", *a, **k):
            if bad(p):
                touched.append(str(p))
                raise AssertionError(f"touched {p}")
            return fn(p, *a, **k)
        return inner

    for mod, name in ((os, "listdir"), (os, "scandir"), (os, "open"), (builtins, "open")):
        monkeypatch.setattr(mod, name, wrap(getattr(mod, name)))
    for name in ("iterdir", "glob", "rglob", "open", "read_text", "read_bytes"):
        real = getattr(Path, name)

        def m(self, *a, _real=real, **k):
            if bad(self):
                touched.append(str(self))
                raise AssertionError(f"touched {self}")
            return _real(self, *a, **k)
        monkeypatch.setattr(Path, name, m)
    return touched


def test_trials_are_never_opened_or_listed(no_trials, tmp_path):
    t = rio.TRIALS
    for probe in (lambda: os.listdir(t), lambda: list(t.iterdir()), lambda: open(t / "x.json")):
        with pytest.raises(AssertionError):  # the spy itself works
            probe()
    no_trials.clear()
    for call in (lambda: rio.check_read(t), lambda: rio.check_read(t / "a" / "b.json"),
                 lambda: rio.session_folder(str(t)), lambda: rio.takes(t), lambda: rio.find_file(t, "x.yaml"),
                 lambda: rio.read_yaml(t / "court_clicks.yaml"), lambda: rio.read_clicks(t / "court_clicks.yaml"),
                 lambda: rio.check_read(str(t) + "/../trials/x")):
        with pytest.raises(InputError, match="never opens data/processed/trials"):
            call()
    link = tmp_path / "sneaky"
    link.symlink_to(t, target_is_directory=True)
    with pytest.raises(InputError, match="never opens"):
        rio.session_folder(str(link))
    with pytest.raises(InputError, match="never opens"):
        rio.check_read(link / "x.json")
    # a whole --real run on a folder with nothing in it: NOT RUN, and trials untouched
    (tmp_path / "s1").mkdir()
    code, payload = vd.real(str(tmp_path / "s1"), quiet=True)
    assert code == core.EXIT_NOT_RUN
    assert no_trials == []


def test_writes_are_json_only_never_overwrite_and_stay_out_of_guarded_places(tmp_path):
    p = rio.write_json({"x": np.float64(1.5), "y": np.nan, "report_only": False}, tmp_path / "a.json")
    body = json.loads(p.read_text())
    assert body["report_only"] is True and body["x"] == 1.5 and body["y"] is None
    with pytest.raises(InputError, match="never overwrites"):
        rio.write_json({"x": 2}, tmp_path / "a.json")
    assert json.loads(p.read_text())["x"] == 1.5
    for bad in (rio.REPO / "data" / "raw" / "x.json", rio.TRIALS / "x.json", rio.REPO / "docs" / "showcase" / "r.json",
                tmp_path / "x.csv"):
        with pytest.raises(InputError):
            rio.check_write(bad)


# ---- the hand-made files --------------------------------------------------------------------------------------------


def _yaml(path: Path, d: dict) -> Path:
    import yaml

    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


def test_the_clicks_file(tmp_path):
    cam = cm.design_camera()
    ex = cm.exact_clicks(cam)
    d = {"source": "hand", "clicked_by": "aryan", "size": [cam.width, cam.height], "clip": "IMG_0001.MOV", "frame": 12,
         "points": {k: [float(v[0]), float(v[1])] for k, v in ex.points.items()},
         "lines": {k: [[float(q[0]), float(q[1])] for q in v] for k, v in ex.lines.items()}}
    c = rio.read_clicks(_yaml(tmp_path / "court_clicks.yaml", d))
    assert c.n_points == ex.n_points and c.n_line_clicks == ex.n_line_clicks and c.frame == 12
    assert np.allclose(cm.solve(c, 69.4).cam.C, cam.C, atol=1e-3)
    for change, msg in (({"points": {"nowhere": [1, 2]}}, "not a named point"),
                        ({"points": {"far_base_centre": [1]}}, r"\[u, v\]"),
                        ({"size": "big"}, "size")):
        with pytest.raises(InputError, match=msg):
            rio.read_clicks(_yaml(tmp_path / "bad.yaml", {**d, **change}))
    with pytest.raises(InputError, match="'clicked_by' is missing"):
        rio.read_clicks(_yaml(tmp_path / "bad2.yaml", {k: v for k, v in d.items() if k != "clicked_by"}))


def test_the_marks_file(tmp_path):
    ball = [[100 + k, 500.0 + k, 400.0] for k in range(2 * core.REAL_MARKS_EACH_SIDE)]
    d = {"source": "hand", "clicked_by": "aryan", "clip": "IMG_0001.MOV", "fps": 240, "spans": [[1.0, 9.5]],
         "bounces": [{"id": "b1", "seen": True, "ball": ball, "mark_call": "in"}, {"id": "b2", "seen": False}]}
    m = rio.read_marks(_yaml(tmp_path / "rally_marks.yaml", d))
    assert [b["seen"] for b in m["bounces"]] == [True, False] and m["spans"] == [(1.0, 9.5)]
    with pytest.raises(InputError, match="machine"):
        rio.read_marks(_yaml(tmp_path / "m2.yaml", {**d, "clicked_by": "autocal"}))
    few = {**d, "bounces": [{"id": "b1", "seen": True, "ball": ball[:5]}]}
    with pytest.raises(InputError, match="clicks each side"):
        rio.read_marks(_yaml(tmp_path / "m3.yaml", few))
    with pytest.raises(InputError, match="mark_call"):
        rio.read_marks(_yaml(tmp_path / "m4.yaml", {**d, "bounces": [{"id": "b", "seen": False, "mark_call": "x"}]}))
