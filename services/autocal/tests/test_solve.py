"""Fast versions of A1 to A5 on a few rendered views (MOCK), and the suggestion's labels. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from autocal import court as ct
from autocal import place as pl
from autocal import render as rd
from autocal import synth
from autocal.camera import Camera, focal_from_fov, look_at
from autocal.labels import MOCK, PREDICTED
from autocal.validate import run_view


@pytest.fixture(scope="module")
def view():
    """A phone behind the court looking at the front wall, with a player, k1 and k2, a principal point 6 px off,
    paint off plan by a centimetre and a focal length 1.5% off what it is told."""
    C = np.array([4.2, 1.35, 9.6])
    f = focal_from_fov(1920, 1080, 69.4) * 1.015
    cam = Camera(f=f, cx=965.5, cy=534.0, R=look_at(C, [3.0, 1.0, 3.0], 1.0), C=C, k1=0.012, k2=-0.004)
    shift = (("tin", 0.01), ("service", -0.01), ("short", 0.008))
    look = rd.Look(players=(rd.Player(x=5.0, z=6.0),), paint_shift=shift)
    img = rd.render(cam, look, seed=4)
    sol = pl.place([img], 69.4)
    return cam, dict(shift), sol


def test_a1_a2_a3_on_one_view(view):
    cam, shift, sol = view
    assert sol.found, sol.why
    err = sol.cam.C - cam.C
    assert np.linalg.norm(err) < 0.10  # A1's bar, here for a single view
    assert abs(err[1]) < 0.05  # A2's bar
    truth = cam.project(synth.true_wall_points(shift))
    px = np.array([sol.wall_px[n]["px"] for n in ct.FOUR_WALL_POINTS])
    assert np.median(np.linalg.norm(px - truth, axis=1)) < 3.0  # A3's bar
    assert sol.band_offsets_m["tin"] == pytest.approx(0.01, abs=0.01)


def test_a4_the_stated_error_is_neither_zero_nor_huge(view):
    cam, _shift, sol = view
    z = (sol.cam.C - cam.C) / sol.position_sd_m
    assert np.all(sol.position_sd_m > 1e-4) and np.all(sol.position_sd_m < 0.20)
    assert np.all(np.abs(z) < 4.0)


def test_a1_on_two_views_of_the_registered_world():
    runs = [run_view(synth.normal_trial(s)) for s in (11, 12)]
    good = [r for r in runs if r["found"] and r["err_m"] < 0.10]
    assert len(good) >= 1, [r["why"] for r in runs]


def test_a5_too_few_lines_is_not_found():
    """Zoomed on the middle of the front wall from behind: only horizontal lines, no corner, no floor."""
    C = np.array([3.2, 1.3, 9.5])
    fov = 22.0
    cam = Camera(f=focal_from_fov(1920, 1080, fov), cx=959.5, cy=539.5, R=look_at(C, [3.2, 1.3, 0.0]), C=C)
    img = rd.render(cam, rd.Look(), seed=2)
    assert synth.lines_in_view(cam, rd.Look()) <= 3
    sol = pl.place([img], fov)
    assert not sol.found
    assert sol.why.startswith("not found")


def test_a5_a_registered_hard_view_is_refused_or_right():
    r = run_view(synth.hard_trial(21, 1))  # one front corner, zoomed in: the left/right twin case
    assert (not r["found"]) or r["err_m"] <= 0.5


def test_suggestion_is_labelled_and_report_only(view):
    _cam, _shift, sol = view
    report, text = pl.suggestion(sol, "right", "A", PREDICTED, "sidecar test")
    assert report["report_only"] is True and report["label"] == PREDICTED
    assert report["phone"]["label"] == PREDICTED and report["phone"]["report_only"] is True
    assert set(report["phone"]) >= {"from_front_wall_m", "from_forehand_wall_m", "height_m", "sd_m"}
    assert set(report["wall_px"]["A"]) == set(ct.FOUR_WALL_POINTS) | {"source"}
    assert "phone:" in text and "wall_px:" in text and "PREDICTED" in text
    pasted = yaml.safe_load(text)  # a pasted block keeps its label inside it, not only in a comment
    tag = "autocal PREDICTED (not tape, not hand clicks)"
    assert pasted["phone"]["source"] == pasted["wall_px"]["A"]["source"] == tag
    assert "copy into" not in text and "Never paste" in text and "not calibrated" in text
    back = ct.from_phone_block(report["phone"], "right")
    assert np.allclose(back, sol.cam.C, atol=0.001)
    mock, _ = pl.suggestion(sol, "left", "B", MOCK)
    assert mock["label"] == MOCK and "B" in mock["wall_px"]
    assert mock["phone"]["from_forehand_wall_m"] == pytest.approx(round(sol.cam.C[0], 3), abs=1e-3)


def test_not_found_suggests_no_numbers():
    sol = pl.sv.Solution(False, "not found: test")
    report, text = pl.suggestion(sol)
    assert report["found"] is False and "phone" not in report and "wall_px" not in report
    assert "not found" in text and "phone:" not in text


def test_the_left_right_twin_a_mirrored_frame_gives_the_mirrored_lens(view):
    """The court is left/right symmetric: a frame flipped left/right must give the lens at x -> 6.40 - x, not the
    same answer (that would be the twin chosen wrongly)."""
    cam, _shift, sol = view
    img = rd.render(cam, rd.Look(players=(rd.Player(x=5.0, z=6.0),), paint_shift=(("tin", 0.01),)), seed=4)
    flipped = pl.place([np.ascontiguousarray(img[:, ::-1])], 69.4)
    assert sol.found and flipped.found, flipped.why
    want = np.array([ct.W - cam.C[0], cam.C[1], cam.C[2]])
    assert np.linalg.norm(flipped.cam.C - want) < 0.10
    assert abs(flipped.cam.C[0] - sol.cam.C[0]) > 1.0  # the two answers are on opposite sides
