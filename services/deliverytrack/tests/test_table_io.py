"""Rows, labels and every file read and written: the columns, the trials folder never touched, JSON by exclusive
create only, and the pitch clicks file. Owner: aryan."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path

import numpy as np
import pytest

from deliverytrack import camera as cm
from deliverytrack import core
from deliverytrack import io as dio
from deliverytrack import table as tb
from deliverytrack import validate as vd
from deliverytrack.core import InputError

# ---- rows -----------------------------------------------------------------------------------------------------------


def _all_rows(analysed):
    return [r for s in analysed["settings"].values() for r in s["rows"]]


def test_every_row_has_every_column_and_a_reason_for_every_empty_pitch_cell(analysed):
    rows = _all_rows(analysed)
    assert rows
    for r in rows:
        assert tuple(r) == tb.COLUMNS
        assert r["label"] == core.MOCK and r["why_predicted"] == ""
        for c in tb.PITCH_COLS + tb.RELEASE_COLS:
            if r[c] is None:
                assert r["missing"].get(c), (r["delivery_id"], c)
        assert r["contact"] in ("bat", "none", "unknown")
        if r["pitch_x_m"] is not None:
            C = np.asarray(r["pitch_cov"])
            assert C.shape == (2, 2) and np.all(np.linalg.eigvalsh(C) > 0)
            assert r["sd_x_m"] == pytest.approx(np.sqrt(C[0, 0])) and r["sd_y_m"] == pytest.approx(np.sqrt(C[1, 1]))
            assert r["length_m"] == r["pitch_y_m"] and r["zone_call"] in ("in", "out", "unsure")
            assert r["pitch_method"] in ("cusp", "one_side", "one_side+sound", "sound+arc", "arc")
            assert r["t_pitch_sd_s"] > 0 and r["pace_sd_kph"] > 0 and r["t_release_s"] < r["t_s"]
            assert 50.0 < r["pace_kph"] < 170.0


def test_the_mock_session_s_rows_find_its_pitches(analysed, mock_session):
    inputs, truth = mock_session
    rows = analysed["settings"]["all on"]["rows"]
    recs, _ = vd.records(rows, inputs, truth, 0)
    inview = [r for r in recs if r["in_view"]]
    assert inview and sum(r["found"] for r in inview) >= len(inview) - 1
    errs = [r["err"] for r in inview if r["found"]]
    assert np.median(errs) < 0.25  # metres; the bars themselves are for validate, not this one session
    speeds = [abs(r["dv"]) for r in recs if r["found"] and r["dv"] is not None and np.isfinite(r["dv"])]
    assert speeds and np.median(speeds) < 3.0


# ---- the guards -----------------------------------------------------------------------------------------------------


@pytest.fixture
def no_trials(monkeypatch):
    """Every open and every listing fails the test if it reaches data/processed/trials."""
    touched: list[str] = []
    trials = str(dio.TRIALS)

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
    t = dio.TRIALS
    for probe in (lambda: os.listdir(t), lambda: list(t.iterdir()), lambda: open(t / "x.json")):
        with pytest.raises(AssertionError):  # the spy itself works
            probe()
    no_trials.clear()
    for call in (lambda: dio.check_read(t), lambda: dio.check_read(t / "a" / "b.json"),
                 lambda: dio.session_folder(str(t)), lambda: dio.takes(t), lambda: dio.find_file(t, "x.yaml"),
                 lambda: dio.read_yaml(t / "pitch_clicks.yaml"), lambda: dio.read_pitch_clicks(t / "p.yaml"),
                 lambda: dio.check_read(str(t) + "/../trials/x")):
        with pytest.raises(InputError, match="never opens data/processed/trials"):
            call()
    link = tmp_path / "sneaky"
    link.symlink_to(t, target_is_directory=True)
    with pytest.raises(InputError, match="never opens"):
        dio.session_folder(str(link))
    with pytest.raises(InputError, match="never opens"):
        dio.check_read(link / "x.json")
    code, payload = vd.real(quiet=True)  # the real bars: NOT RUN, and trials untouched
    assert code == core.EXIT_NOT_RUN and all(ln["status"] == core.NOT_RUN for ln in payload["lines"])
    assert no_trials == []


def test_writes_are_json_only_never_overwrite_and_stay_out_of_guarded_places(tmp_path):
    p = dio.write_json({"x": np.float64(1.5), "y": np.nan, "report_only": False}, tmp_path / "a.json")
    body = json.loads(p.read_text())
    assert body["report_only"] is True and body["x"] == 1.5 and body["y"] is None
    with pytest.raises(InputError, match="never overwrites"):
        dio.write_json({"x": 2}, tmp_path / "a.json")
    assert json.loads(p.read_text())["x"] == 1.5
    with pytest.raises(InputError, match="never overwrites"):
        dio.check_new(tmp_path / "a.json")
    assert dio.check_new(tmp_path / "b.json") == (tmp_path / "b.json").resolve()
    for bad in (dio.REPO / "data" / "raw" / "x.json", dio.TRIALS / "x.json", dio.REPO / "docs" / "showcase" / "r.json",
                tmp_path / "x.csv"):
        with pytest.raises(InputError):
            dio.check_write(bad)
    assert dio.default_out("run").parent == dio.OUT_DIR
    assert dio.OUT_DIR.relative_to(dio.REPO).as_posix() == "data/processed/frontier/deliverytrack"


# ---- the hand-made file ---------------------------------------------------------------------------------------------


def _yaml(path: Path, d: dict) -> Path:
    import yaml

    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


def test_the_pitch_clicks_file(tmp_path):
    cam = cm.mock_camera()
    ex = cm.exact_clicks(cam)
    d = {"source": "hand", "clicked_by": "aryan", "size": [cam.width, cam.height], "clip": "IMG_0001.MOV", "frame": 12,
         "points": {k: [float(v[0]), float(v[1])] for k, v in ex.points.items()}}
    c = dio.read_pitch_clicks(_yaml(tmp_path / "pitch_clicks.yaml", d))
    assert c.n_points == ex.n_points and c.frame == 12 and c.clip == "IMG_0001.MOV"
    assert np.allclose(cm.solve(c, cm.HFOV_DEG).cam.C, cam.C, atol=1e-3)
    for change, msg in (({"points": {"third_slip": [1, 2]}}, "unknown point names"),
                        ({"points": {"bat_middle_stump": [1]}}, r"\[u, v\]"),
                        ({"size": "big"}, "size"),
                        ({"points": dict(list(d["points"].items())[:3])}, "at least 4")):
        with pytest.raises(InputError, match=msg):
            dio.read_pitch_clicks(_yaml(tmp_path / "bad.yaml", {**d, **change}))
    with pytest.raises(InputError, match="'clicked_by' is missing"):
        dio.read_pitch_clicks(_yaml(tmp_path / "bad2.yaml", {k: v for k, v in d.items() if k != "clicked_by"}))
    with pytest.raises(InputError, match="no such file"):
        dio.read_pitch_clicks(tmp_path / "nowhere.yaml")


def test_the_settings_share_one_set_of_candidates_and_tracks(analysed):
    ids = {name: [r["delivery_id"] for r in s["rows"]] for name, s in analysed["settings"].items()}
    assert set(ids) == {"all on", "both off"} and ids["all on"] == ids["both off"]
    off = analysed["settings"]["both off"]["rows"]
    assert all(not r["sound_used"] and not r["watch_used"] and r["release_anchor"] in (None, "picture") for r in off)
