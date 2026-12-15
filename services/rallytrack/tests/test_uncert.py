"""The considered covariance, inflation and the call (SPEC 4.7). Owner: aryan."""

from __future__ import annotations

import math

import numpy as np

from rallytrack import court as ct
from rallytrack import uncert as uc


def test_an_honest_gaussian_is_inside_its_2_sd_ellipse_86_5_percent_of_the_time():
    rng = np.random.default_rng(865)
    cov = np.array([[0.004, 0.003], [0.003, 0.02]])
    e = rng.multivariate_normal([0.0, 0.0], cov, 20000)
    share = np.mean([uc.inside_ellipse(x, cov) for x in e])
    assert abs(share - (1.0 - math.exp(-2.0))) < 0.01


def test_the_camera_term_widens_the_ellipse_and_the_track_covariance_leaves_it_out():
    rng = np.random.default_rng(4)
    n_par, n_res = 5, 40
    Jw = rng.normal(0, 1, (n_res, n_par))
    P = np.linalg.inv(Jw.T @ Jw)
    Jc = np.zeros((n_res, 15))
    Jc[:, 0:7] = rng.normal(0, 1, (n_res, 7))  # the camera's 7 numbers move the residuals
    Sc = uc.sigma_c(np.eye(7) * 1e-2, 0.01, 0.05, 0.001, np.diag([1e-6, 1e-8, 1e-12]), 0.0)
    Pt, Ptr = uc.total(P, Jw, Jc, Sc)
    assert np.all(np.linalg.eigvalsh(Pt - P) > -1e-12) and np.trace(Pt) > np.trace(P) * 1.01
    assert np.allclose(Ptr, P)  # nothing but the camera was considered to move the residuals


def test_the_rows_carry_both(analysed):
    for r in analysed["settings"]["all on"]["rows"]:
        if r["landing_cov"] is None:
            continue
        d = np.array(r["landing_cov"]) - np.array(r["landing_cov_track"])
        assert np.all(np.linalg.eigvalsh(d) > -1e-12)


def test_in_out_and_unsure_on_built_cases():
    a = ct.AREAS["far_half"]
    small = np.diag([0.01 ** 2, 0.01 ** 2])
    assert uc.call(np.array([0.0, 18.0]), small, a)["in_out"] == "in"
    assert uc.call(np.array([ct.XS + 0.2, 18.0]), small, a)["in_out"] == "out"
    on_line = uc.call(np.array([ct.XS, 18.0]), small, a)
    assert on_line["in_out"] == "unsure" and on_line["in_out_point"] == "in" and on_line["close_call"]
    corner = uc.call(np.array([ct.XS - 0.005, ct.LENGTH_M - 0.005]), small, a)
    assert corner["in_out"] == "unsure" and corner["in_out_point"] == "in"
    past = uc.call(np.array([ct.XS + 0.005, ct.LENGTH_M + 0.005]), small, a)
    assert past["in_out"] == "unsure" and past["in_out_point"] == "out"
    assert past["line_margin_m"] < 0
    # a 5 cm SD along the court makes a ball 6 cm long of the baseline unsure, not out
    assert uc.call(np.array([0.0, ct.LENGTH_M + 0.06]), np.diag([0.01 ** 2, 0.05 ** 2]), a)["in_out"] == "unsure"


def test_inflation_scales_by_method():
    cov = np.eye(2)
    assert np.allclose(uc.inflate(cov, "cusp"), cov * uc.COVER_K ** 2)
    assert np.allclose(uc.inflate(cov, "arc"), cov * (uc.COVER_K * uc.EXTRAP_K) ** 2)
