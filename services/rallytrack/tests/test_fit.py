"""The joint solve (SPEC 4.6, 4.8) on rallies drawn from the model's own flight equation. Owner: aryan.

A far hit, a touch-down in the near court with its contact, and the outgoing flight, seen at 60 fps through the
design camera with the prior rolling shutter: the truth is inside the model family, so with no noise the solve gives
it back, and with noise its errors follow the fit's own covariance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.optimize import fsolve

from rallytrack import camera as cm
from rallytrack import events as evm
from rallytrack import fit as ft
from rallytrack import flight as fl
from rallytrack import run
from rallytrack import synth as sy
from rallytrack import uncert as uc
from rallytrack.sport import TENNIS

SURF = TENNIS.surface("hard")
KD, KL, R, TC = TENNIS.k_drag, TENNIS.k_lift, TENNIS.radius_m, SURF.tc_s
P0, T0 = np.array([-0.5, 24.5, 1.0]), 0.2
B, TB = np.array([1.0, 6.0]), 1.20
FPS, REC = 60.0, 240.0
BOTH_OFF = evm.Switches(False, False)
SOUND_ONLY = evm.Switches(True, False)


class Family:
    """The truth's samples and the estimator's Inputs for any subset of them."""

    def __init__(self) -> None:
        self.cam = cm.design_camera()

        def miss(v0: np.ndarray) -> np.ndarray:
            b = fl.integrate(P0[None], v0[None], np.zeros((1, 2)), [T0], [TB - T0], KD, KL)
            return b.pos([0], [TB])[0] - np.r_[B, R]

        v0 = fsolve(miss, np.array([1.0, -20.0, 4.0]))
        self.fin = fl.integrate(P0[None], v0[None], np.zeros((1, 2)), [T0], [TB - T0], KD, KL)
        vin = self.fin.vel([0], [TB])[0]
        vout = np.array([0.8 * vin[0], 0.7 * vin[1], -0.75 * vin[2]])
        lo = fl.lift_off(B[None], R, vin[None], vout[None], TC)[0]
        self.fout = fl.integrate(lo[None], vout[None], np.zeros((1, 2)), [TB + TC], [0.6], KD, KL)
        self.stamps = np.arange(0.0, 2.0, 1.0 / FPS)
        H = self.cam.height
        t_ro = evm.T_RO_PRIOR / REC
        v = np.full(len(self.stamps), H / 2.0)
        for _ in range(4):  # each row is exposed t_ro x (v / H - 0.5) after the stamp
            uv = self.cam.project(self.pos(self.stamps + t_ro * (v / H - 0.5)))
            v = np.where(np.isfinite(uv[:, 1]), uv[:, 1], H / 2.0)
        ok = np.isfinite(uv).all(1)
        self.f, self.uv = np.flatnonzero(ok), uv[ok]
        c = evm.speed_of_sound(20.0)
        arr = [T0 + np.linalg.norm(P0 - self.cam.C) / c, TB + np.linalg.norm(np.r_[B, R] - self.cam.C) / c]
        self.onsets = {"t": np.array(arr), "unc": np.full(2, 0.0005), "level": np.ones(2)}

    def pos(self, t: np.ndarray) -> np.ndarray:
        out = np.full((len(t), 3), np.nan)
        a = (t >= T0) & (t <= TB)
        out[a] = self.fin.pos(np.zeros(a.sum(), int), t[a])
        b = (t >= TB + TC) & (t <= TB + TC + 0.6)
        out[b] = self.fout.pos(np.zeros(b.sum(), int), t[b])
        return out

    def inputs(self, keep: np.ndarray | None = None, noise: np.ndarray | None = None, sound: bool = False
               ) -> sy.Inputs:
        keep = np.ones(len(self.f), bool) if keep is None else keep
        uv = (self.uv if noise is None else self.uv + noise)[keep]
        n = int(keep.sum())
        cand = {"f": self.f[keep], "u": uv[:, 0], "v": uv[:, 1], "strength": np.full(n, 20.0),
                "area": np.full(n, 7.07), "length": np.full(n, 3.0), "angle": np.zeros(n)}  # blob SD at the 0.3 floor
        boxes = {"f": np.zeros(0, int), "u0": np.zeros(0), "v0": np.zeros(0), "u1": np.zeros(0), "v1": np.zeros(0)}
        on = self.onsets if sound else {"t": np.zeros(0), "unc": np.zeros(0), "level": np.zeros(0)}
        return sy.Inputs("fit", "verdict", (self.cam.width, self.cam.height), REC, self.stamps,
                         np.arange(len(self.stamps)) * 4, cand, boxes, cm.exact_clicks(self.cam), 69.4, 20.0, on,
                         None, None)


@pytest.fixture(scope="module")
def fam() -> Family:
    return Family()


def _row(inputs: sy.Inputs, sw: evm.Switches) -> dict[str, Any]:
    res = run.analyse(inputs, TENNIS, SURF, settings=(sw,))
    rows = [r for r in res["settings"][sw.name]["rows"] if r["landing_x_m"] is not None]
    assert len(rows) == 1
    return rows[0]


def _err(r: dict[str, Any]) -> np.ndarray:
    return np.array([r["landing_x_m"] - B[0], r["landing_y_m"] - B[1]])


def test_truth_in_the_model_family_with_no_noise_comes_back(fam):
    r = _row(fam.inputs(), BOTH_OFF)
    assert r["bounce_method"] == "cusp"
    assert np.max(np.abs(_err(r))) < 0.001
    assert abs(r["t_bounce_s"] - TB) < 1e-4


def test_with_noise_the_errors_follow_the_fit_s_covariance(fam, monkeypatch):
    # the truth uses the model's own drag, contact and clock, so the considered part is switched off here
    monkeypatch.setattr(uc, "sigma_c", lambda *a, **k: np.zeros((15, 15)))
    rng = np.random.default_rng(21)
    q = []
    for _ in range(10):
        r = _row(fam.inputs(noise=rng.normal(0.0, 0.3, fam.uv.shape)), BOTH_OFF)
        e = _err(r)
        q.append(float(e @ np.linalg.solve(np.array(r["landing_cov_track"]), e)))
    assert 1.0 <= float(np.mean(q)) <= 3.5  # chi-squared with 2 degrees of freedom has mean 2


def test_a_one_sided_bounce_is_closer_with_its_sound(fam, monkeypatch):
    # the clock as many dual events would pin it (d_clip 0, as planted): this tests the sound's pull on the instant
    monkeypatch.setattr(evm, "fit_clock", lambda prior, duals, exclude=None: evm.Clock(
        0.0, prior.t_ro, prior.invc, np.diag([1e-8, prior.cov[1, 1], prior.cov[2, 2]]), len(duals), "all three"))
    t = fam.stamps[fam.f]
    keep = ~((t > TB) & (t < TB + 0.15))
    rng = np.random.default_rng(22)
    with_s, without = [], []
    for _ in range(3):
        n = rng.normal(0.0, 0.3, fam.uv.shape)
        a = _row(fam.inputs(keep, n, sound=True), SOUND_ONLY)
        b = _row(fam.inputs(keep, n), BOTH_OFF)
        assert a["bounce_method"] == "one_side+sound" and b["bounce_method"] == "one_side"
        assert abs(a["t_bounce_s"] - TB) < 0.001
        with_s.append(np.hypot(*_err(a)))
        without.append(np.hypot(*_err(b)))
    assert np.mean(with_s) < np.mean(without)


def test_a_hidden_bounce_is_placed(fam):
    t = fam.stamps[fam.f]
    r = _row(fam.inputs(np.abs(t - TB) >= 0.12), BOTH_OFF)
    assert r["bounce_method"] == "arc"
    assert np.hypot(*_err(r)) < 0.05 and abs(r["t_bounce_s"] - TB) < 0.005
    assert r["landing_sd_y_m"] > 0.0 and r["label"] == "MOCK"


def test_the_four_settings_share_candidates(analysed):
    sh = analysed["shared"]
    keys = {name: [r["shot_id"] for r in s["rows"]] for name, s in analysed["settings"].items()}
    assert keys["all on"] == keys["both off"]
    # the settings' sound and watch priors went on copies: the shared events carry none
    assert all(e.onset is None and e.watch is None for rs in sh.starts for e in rs.events)


def test_a_failed_solve_falls_back_to_its_start_values_and_is_flagged(fam, monkeypatch):
    real_lm = ft.RallyModel.lm

    def lm_fails(self, th, ov, steps=ft.MAX_STEPS, free=None):
        th, info = real_lm(self, th, ov, steps=1, free=free)
        info["converged"] = False
        return th, info

    monkeypatch.setattr(ft.RallyModel, "lm", lm_fails)
    inputs = fam.inputs()
    res = run.analyse(inputs, TENNIS, SURF, settings=(BOTH_OFF,))
    rows = [r for r in res["settings"][BOTH_OFF.name]["rows"] if r["landing_x_m"] is not None]
    assert len(rows) == 1
    r = rows[0]
    assert any(f.startswith("solve_failed: no convergence") for f in r["flags"])
    start = next(e.start for e in res["shared"].starts[0].events if e.kind == "bounce" and e.start is not None)
    assert r["landing_x_m"] == pytest.approx(float(start.bxy[0])) and r["landing_y_m"] == pytest.approx(
        float(start.bxy[1]))
