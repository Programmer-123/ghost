"""The found rule's parts one by one, with the image work stubbed out (no frame is drawn). Owner: aryan.

solve() is run with its search, chamfer, fine fit and unexplained-share stood in by fixed answers, so each test
changes exactly one thing against a clean, unique fit that the rule accepts. The thresholds are the solver's own.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from autocal import solve as sv
from autocal.camera import Camera, focal_from_fov, look_at

LINES = ("tin", "service", "front_out", "front_left_corner", "front_right_corner", "front_floor")
F = focal_from_fov(1920, 1080, 69.4)


def _fine(C, score, displaced=(), cov_pos=None, lines=LINES, share=0.9):
    C = np.asarray(C, float)
    cam = Camera(f=F, cx=959.5, cy=539.5, R=look_at(C, [3.2, 1.0, 0.0]), C=C)
    cov = np.eye(sv.N_THETA) * 1e-6
    if cov_pos is not None:
        cov[3:6, 3:6] = cov_pos
    return sv.Fine(cam, cov, np.zeros(len(sv.BAND_IDS)), 0.5, score, 600, share, tuple(lines), ("x", "y", "z"),
                   True, tuple(displaced))


def _solve(monkeypatch, best, other, unexplained=0.05):
    """solve() with two starts whose fine fits are `best` and `other`."""
    starts = [SimpleNamespace(score=2.0, fit=best), SimpleNamespace(score=1.0, fit=other)]
    monkeypatch.setattr(sv, "coarse", lambda *a, **k: list(starts))
    monkeypatch.setattr(sv, "_chamfer", lambda feat, p, *a, **k: p)
    monkeypatch.setattr(sv, "fine", lambda feat, p, *a, **k: p.fit)
    monkeypatch.setattr(sv, "unexplained_share", lambda *a, **k: unexplained)
    return sv.solve(SimpleNamespace(line_share=0.02), F, True)


def test_a_clean_unique_fit_is_found(monkeypatch):
    sol = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0), _fine([3.25, 1.3, 9.5], 590.0))
    assert sol.found, sol.why  # the second fit is the same pose (5 cm away), so it is no rival


def test_the_runner_up_rule_refuses_two_poses_that_explain_the_lines_alike(monkeypatch):
    close = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0), _fine([4.7, 1.3, 9.5], 0.9 * 600.0))
    assert not close.found and "ambiguous" in close.why
    clear = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0), _fine([4.7, 1.3, 9.5], 0.8 * 600.0))
    assert clear.found, clear.why
    assert clear.runner_up_score == pytest.approx(480.0) and clear.runner_up_gap_m == pytest.approx(1.5)


def test_the_displaced_rule_refuses_a_painted_line_the_fit_ignores(monkeypatch):
    sol = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0, displaced=(("service", 6.0),)), _fine([3.2, 1.3, 9.5], 1))
    assert not sol.found and "does not fit" in sol.why and "service is 6 px off" in sol.why


def test_the_unexplained_rule_refuses_lines_the_answer_does_not_explain(monkeypatch):
    best = _fine([3.2, 1.3, 9.5], 600.0)
    assert _solve(monkeypatch, best, best, unexplained=0.39).found
    sol = _solve(monkeypatch, best, best, unexplained=0.41)
    assert not sol.found and "off every court line" in sol.why


def test_corners_alone_are_not_enough(monkeypatch):
    corners = ("front_left_corner", "front_right_corner", "front_floor", "service")
    sol = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0, lines=corners), _fine([3.2, 1.3, 9.5], 1))
    assert not sol.found and "1 painted lines matched, 2 needed" in sol.why


def test_a_degenerate_fit_says_so_instead_of_an_sd_of_nan(monkeypatch):
    bad = _fine([3.2, 1.3, 9.5], 600.0, cov_pos=-np.eye(3) * 1e-4)
    sol = _solve(monkeypatch, bad, bad)
    assert not sol.found and "degenerate" in sol.why and "nan" not in sol.why
    wide = _solve(monkeypatch, _fine([3.2, 1.3, 9.5], 600.0, cov_pos=np.eye(3) * 0.09), _fine([3.2, 1.3, 9.5], 1))
    assert not wide.found and "sd is 0.30 m, over 0.20 m" in wide.why
