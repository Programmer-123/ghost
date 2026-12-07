"""One swing through the two-view chain: wrist path and clock offset, racket face, ball launch. Owner: aryan.

The same function serves three callers. On real or MOCK detections it is the estimator. On noise-free
detections with information weights it is the error propagation behind the placement tool: the fits
land on the truth and their normal matrices give the predicted covariance. And the Monte Carlo check
runs it on thousands of noisy MOCK swings to test that prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from twoview.body import HOOP_MODEL, HOOP_NAMES, R_WRIST
from twoview.errors import FitError
from twoview.flight import BallFit, fit_ball
from twoview.noise import NoiseModel
from twoview.rigid import RigidFit, fit_rigid
from twoview.simulate import RawView, SimSetup
from twoview.triangulate import TrackFit, View, fit_track, make_view

QUANTITIES = ("hand_z_m", "face_tilt_deg", "face_lr_deg", "launch_elev_deg", "launch_dir_deg")


@dataclass
class SwingSolution:
    """The fits of one swing and the views they were made from. REPORT ONLY."""

    tc: float
    wrist: TrackFit
    racket: RigidFit | None
    ball: BallFit | None
    views: dict[str, list[View]] = field(repr=False, default_factory=dict)
    notes: list[str] = field(default_factory=list)
    report_only: bool = True

    def numbers(self) -> dict[str, tuple[float, float]]:
        """Each headline number as (value, standard deviation). Missing fits give (nan, inf)."""
        out: dict[str, tuple[float, float]] = {}
        p, c = self.wrist.position(np.array([self.tc]))[0], self.wrist.position_cov(np.array([self.tc]))[0]
        out["hand_z_m"] = (float(p[2]), float(np.sqrt(c[2, 2])))
        out["delta_s"] = (self.wrist.delta, self.wrist.delta_sd)
        if self.racket is not None:
            f = self.racket.face(self.tc)
            out["face_tilt_deg"], out["face_lr_deg"] = (f["tilt_deg"], f["tilt_sd_deg"]), (f["lr_deg"], f["lr_sd_deg"])
        else:
            out["face_tilt_deg"] = out["face_lr_deg"] = (float("nan"), float("inf"))
        if self.ball is not None:
            b = self.ball.launch()
            out["launch_elev_deg"] = (b["elev_deg"], b["elev_sd_deg"])
            out["launch_dir_deg"] = (b["dir_deg"], b["dir_sd_deg"])
        else:
            out["launch_elev_deg"] = out["launch_dir_deg"] = (float("nan"), float("inf"))
        return out

    def readouts(self) -> dict[str, tuple[object, np.ndarray, list[View], NoiseModel | None]]:
        """For each headline number: its fit and the row that reads it off the fit's unknowns."""
        out = {"hand_z_m": (self.wrist, self.wrist.read_row(self.tc, 2), self.views["wrist"])}
        if self.racket is not None:
            rows = self.racket.face_rows(self.tc)[1]
            out["face_tilt_deg"] = (self.racket, rows[0], self.views["racket"])
            out["face_lr_deg"] = (self.racket, rows[1], self.views["racket"])
        if self.ball is not None:
            rows = self.ball.launch_rows()[1]
            out["launch_elev_deg"] = (self.ball, rows[1], self.views["ball"])
            out["launch_dir_deg"] = (self.ball, rows[2], self.views["ball"])
        return out


def track_views(raw_a: RawView | None, raw_b: RawView | None, names: list[str], tie: tuple[float, float],
                wts_a: dict[str, np.ndarray] | None = None, wts_b: dict[str, np.ndarray] | None = None,
                readout_a: float | None = None, readout_b: float | None = None) -> list[View]:
    """Views of one or more named tracks from each camera that has them. Several names give a rigid body's views."""
    out = []
    for raw, wts, tie_k, shift, ro in ((raw_a, wts_a, (0.0, 1.0), 0.0, readout_a), (raw_b, wts_b, tie, 1.0, readout_b)):
        if raw is None or any(n not in raw.tracks for n in names):
            continue
        uv = np.concatenate([raw.tracks[n] for n in names])
        stamps = np.tile(raw.stamps, len(names))
        idx = np.repeat(np.arange(len(names)), len(raw.stamps))
        w = None if wts is None else np.concatenate([wts[n] for n in names])
        v = make_view(raw.cam, stamps, uv, tie_k, shift, ro, w, idx if len(names) > 1 else None)
        if v.w is not None:
            keep = v.w > 0
            v = View(v.cam, v.t[keep], v.uv[keep], v.shift, v.w[keep], None if v.idx is None else v.idx[keep])
        if len(v.t):
            out.append(v)
    return out


def solve_swing(raw_a: RawView | None, raw_b: RawView | None, tie: tuple[float, float], tie_sd: float, tc: float,
                cfg: SimSetup = SimSetup(), wts_a: dict[str, np.ndarray] | None = None,
                wts_b: dict[str, np.ndarray] | None = None, robust: bool = True,
                racket_start: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                contact_prior: tuple[np.ndarray, float] | None = None, wrist: int = R_WRIST,
                readout_a: float | None = None, readout_b: float | None = None,
                model: np.ndarray | None = None, hoop_names: list[str] | None = None) -> SwingSolution:
    """Solve one swing around contact time tc (master clock).

    tie = (a, b) is the sound tie, own_B = a + b x master, and tie_sd its standard deviation in seconds: the
    wrist fit refines the offset from there, and the racket and ball fits start from the wrist's answer.
    """
    names = HOOP_NAMES if hoop_names is None else hoop_names
    model = np.array([HOOP_MODEL[k] for k in HOOP_NAMES], float) if model is None else np.asarray(model, float)
    kw = dict(tie=tie, wts_a=wts_a, wts_b=wts_b, readout_a=readout_a, readout_b=readout_b)
    views = {"wrist": track_views(raw_a, raw_b, [str(wrist)], **kw)}
    two = raw_a is not None and raw_b is not None
    wfit = fit_track(views["wrist"], tc + cfg.window[0], tc + cfg.window[1], cfg.joint_noise,
                     delta_prior=(0.0, tie_sd) if two else None, robust=robust)
    prior = (wfit.delta, max(wfit.delta_sd, 1e-6)) if two else None
    sol = SwingSolution(tc=tc, wrist=wfit, racket=None, ball=None, views=views)
    views["racket"] = track_views(raw_a, raw_b, names, **kw)
    if views["racket"]:
        try:
            sol.racket = fit_rigid(views["racket"], model, tc + cfg.hoop_window[0], tc + cfg.hoop_window[1],
                                   cfg.hoop_noise, delta_prior=prior, robust=robust, start=racket_start)
        except (FitError, np.linalg.LinAlgError) as e:
            sol.notes.append(f"racket: {e}")
    views["ball"] = track_views(raw_a, raw_b, ["ball"], **kw)
    if views["ball"]:
        try:
            sol.ball = fit_ball(views["ball"], tc, cfg.ball_noise, delta_prior=prior, robust=robust,
                                contact_prior=contact_prior)
        except (FitError, np.linalg.LinAlgError) as e:
            sol.notes.append(f"ball: {e}")
    return sol


def solve_joints(raw_a: RawView, raw_b: RawView, tie: tuple[float, float], delta: float, tc: float,
                 cfg: SimSetup = SimSetup(), joints: list[int] | None = None, min_each: int = 4,
                 readout_a: float | None = None, readout_b: float | None = None,
                 robust: bool = True) -> tuple[dict[int, TrackFit], list[str]]:
    """Fit every joint's path with the clock offset held at delta (the wrist's refined value).

    A joint needs min_each detections in each camera; one seen by a single camera has no depth and is left
    out. Returns the fits by joint index and a note for every joint that was left out.
    """
    both = [k for k in raw_a.tracks if k.isdigit() and k in raw_b.tracks]
    names = both if joints is None else [str(j) for j in joints if str(j) in both]
    fits: dict[int, TrackFit] = {}
    notes: list[str] = []
    for name in names:
        views = track_views(raw_a, raw_b, [name], tie, readout_a=readout_a, readout_b=readout_b)
        if len(views) < 2 or min(len(v.t) for v in views) < min_each:
            notes.append(f"joint {name}: fewer than {min_each} detections in one of the cameras, left out")
            continue
        try:
            fits[int(name)] = fit_track(views, tc + cfg.window[0], tc + cfg.window[1], cfg.joint_noise, delta0=delta,
                                        robust=robust)
        except (FitError, np.linalg.LinAlgError) as e:
            notes.append(f"joint {name}: {e}")
    return fits, notes
