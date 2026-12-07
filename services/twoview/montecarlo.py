"""Monte Carlo runs of the full MOCK simulator, to check the error propagation. Owner: aryan.

One trial is a whole swing as the two devices would record it: a second clock with its own offset
and drift, tied by the sounds of the block (with the sources' places only roughly known), frames
that are not locked together, rolling shutter, blur, detector noise and missing detections; then
the same solve the estimator runs. The spread of (estimate - truth) over many trials is what the
placement tool's prediction is held against (bar T6).
"""

from __future__ import annotations

import time

import numpy as np

from twoview.body import Swing
from twoview.camera import Camera
from twoview.clock import TieFit, path_cov, sound_tie, travel_times
from twoview.court import W
from twoview.errors import TwoViewError
from twoview.pipeline import QUANTITIES, solve_swing
from twoview.simulate import Clock, SimSetup, film, sound_events

WALL_TARGET = np.array([W - 0.8, 1.4, 0.0])  # where a straight forehand drive meets the front wall


def tie_for(ev: dict[str, np.ndarray], mic_a: np.ndarray, mic_b: np.ndarray, onset_sd_s: float = 1.0e-4) -> TieFit:
    """The sound tie of a block's onsets, told the nominal places and how well they are known."""
    cov = path_cov(ev["sources"], mic_a, mic_b, ev["each_sd_m"], ev["shared_sd_m"], ev["groups"])
    return sound_tie(ev["t_a"], ev["t_b"], travel_times(ev["sources"], mic_a), travel_times(ev["sources"], mic_b),
                     onset_sd_s, cov)


def predicted_tie_sd(cam_a: Camera, cam_b: Camera, spot: np.ndarray, t_swing: float) -> float:
    """The standard deviation the sound tie will state at the swing's time, before any sound is heard."""
    ev = sound_events(None, Clock(), cam_a.C, cam_b.C, spot, WALL_TARGET)
    return tie_for(ev, cam_a.C, cam_b.C).sd_at(t_swing)


def truth_numbers(swing: Swing) -> dict[str, float]:
    tr = swing.truth()
    return {"hand_z_m": float(tr["hand_xyz"][2]), "face_tilt_deg": tr["face_tilt_deg"],
            "face_lr_deg": tr["face_lr_deg"], "launch_elev_deg": tr["launch_elev_deg"],
            "launch_dir_deg": tr["launch_dir_deg"]}


def run_trials(swing: Swing, cam_a: Camera, cam_b: Camera, cfg: SimSetup, n: int, seed: int,
               spot: np.ndarray | None = None) -> dict[str, object]:
    """n MOCK trials of the whole chain. Returns each headline number's errors and z scores, and the clock's."""
    truth = truth_numbers(swing)
    spot = np.asarray(swing.spec.contact, float) if spot is None else spot
    err = {k: np.full(n, np.nan) for k in QUANTITIES}
    z = {k: np.full(n, np.nan) for k in QUANTITIES}
    d_err, d_sd, tie_err, tie_sd = (np.full(n, np.nan) for _ in range(4))
    failed, t0 = 0, time.perf_counter()
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = Clock(a=float(rng.uniform(-100.0, 100.0)), b=1.0 + float(rng.uniform(-30e-6, 30e-6)))
        tie = tie_for(sound_events(rng, clock_b, cam_a.C, cam_b.C, spot, WALL_TARGET), cam_a.C, cam_b.C)
        tie_sd[i] = tie.sd_at(swing.tc)
        true_delta = (tie.to_b(swing.tc) - clock_b.to_own(swing.tc)) / tie.b  # how late the tie's clock runs
        tie_err[i] = true_delta
        raw_a, _ = film(swing, cam_a, Clock(), cfg, rng)
        raw_b, _ = film(swing, cam_b, clock_b, cfg, rng)
        try:
            sol = solve_swing(raw_a, raw_b, (tie.a, tie.b), tie_sd[i], swing.tc, cfg)
        except (TwoViewError, np.linalg.LinAlgError):
            failed += 1
            continue
        num = sol.numbers()
        d_err[i], d_sd[i] = -(num["delta_s"][0] + true_delta), num["delta_s"][1]
        for k in QUANTITIES:
            err[k][i], z[k][i] = num[k][0] - truth[k], (num[k][0] - truth[k]) / num[k][1]
    return {"err": err, "z": z, "delta_err_s": d_err, "delta_sd_s": d_sd, "tie_err_s": tie_err, "tie_sd_s": tie_sd,
            "failed": failed, "ms_per_trial": 1e3 * (time.perf_counter() - t0) / max(n, 1), "label": "MOCK"}


def spread(e: np.ndarray) -> float:
    """Standard deviation of the finite entries."""
    e = e[np.isfinite(e)]
    return float(np.std(e)) if len(e) > 1 else float("nan")
