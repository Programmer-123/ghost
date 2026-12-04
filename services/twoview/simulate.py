"""The MOCK measurement simulator: a swing seen by two unlocked cameras. Owner: aryan.

Each camera stamps frames on its own clock (own = a + b x master), exposes each row a little later
than the one above it (rolling shutter), smears moving points along their motion (blur), adds
detector noise, and misses some detections: at random, when the point leaves the frame, and when
the body hides it. Everything this file makes is MOCK and is never a recording.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from twoview.body import CAPSULES, HOOP_NAMES, L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, R_WRIST, Swing
from twoview.camera import Camera
from twoview.noise import BALL_NOISE, HOOP_NOISE, JOINT_NOISE, NoiseModel
from twoview.occlusion import hidden

Path = Callable[..., np.ndarray]  # path(t, deriv=0) -> (n, 3)


@dataclass(frozen=True)
class Clock:
    """A camera's clock against the master clock: own = a + b x master."""

    a: float = 0.0
    b: float = 1.0

    def to_own(self, t: np.ndarray) -> np.ndarray:
        return self.a + self.b * np.asarray(t, float)

    def to_master(self, t: np.ndarray) -> np.ndarray:
        return (np.asarray(t, float) - self.a) / self.b


@dataclass
class RawView:
    """What one camera recorded: frame stamps on its own clock and, per track, pixels with NaN where missing."""

    cam: Camera
    stamps: np.ndarray
    tracks: dict[str, np.ndarray] = field(default_factory=dict)
    label: str = "MOCK"


def frame_stamps(fps: float, clock: Clock, t0: float, t1: float, phase: float = 0.0) -> np.ndarray:
    """Frame stamps on the camera's own clock that cover master times t0 to t1. phase is a share of a frame."""
    lo, hi = clock.to_own(t0), clock.to_own(t1)
    k = np.arange(np.ceil(lo * fps - phase), np.floor(hi * fps - phase) + 1)
    return (k + phase) / fps


def true_pixels(cam: Camera, clock: Clock, stamps: np.ndarray, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free pixels of a moving point and the master time each was exposed (the row's own time)."""
    t = clock.to_master(stamps)
    for _ in range(4):
        uv = cam.project(path(t))
        t = clock.to_master(cam.row_time(stamps, uv[:, 1]))
    return cam.project(path(t)), t


def observe(cam: Camera, clock: Clock, stamps: np.ndarray, path: Path, noise: NoiseModel,
            rng: np.random.Generator | None, p_miss: float = 0.0, seen: np.ndarray | None = None,
            outliers: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (n, 2) with NaN where missing, and the detection's information weight (n,).

    rng None gives the noise-free pixels with weights (1 - p_miss) where the point can be seen: what the
    error propagation uses. With an rng the noise is drawn and missing detections are NaN.
    """
    uv, t = true_pixels(cam, clock, stamps, path)
    X = path(t)
    ok = cam.in_frame(X) if seen is None else (cam.in_frame(X) & seen)
    if rng is None:
        return np.where(ok[:, None], uv, np.nan), np.where(ok, 1.0 - p_miss, 0.0)
    _, JX, _ = cam.project_jac(X, False)
    cov = noise.covariance(cam.f, cam.depth(X), np.einsum("nij,nj->ni", JX, path(t, 1)), cam.exposure_s)
    uv = uv + np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.standard_normal(uv.shape))
    if outliers > 0:
        bad = rng.random(len(uv)) < outliers
        uv[bad] += rng.normal(0.0, 30.0, (int(bad.sum()), 2))
    ok = ok & (rng.random(len(uv)) >= p_miss)
    return np.where(ok[:, None], uv, np.nan), ok.astype(float)


def own_capsules(joint: int) -> tuple[str, ...]:
    """The body capsules a joint sits on or in, which therefore cannot hide it."""
    if joint == R_WRIST:
        return ("racket forearm",)
    out = [name for name, a, b, _ in CAPSULES if joint in (a, b)]
    if joint in (L_HIP, R_HIP, L_SHOULDER, R_SHOULDER):
        out.append("torso")
    if joint <= 10:
        out.append("head")
    for hand, arm in (((17, 19, 21), "other forearm"), ((18, 20, 22), "racket forearm"),
                      ((29, 31), "left shank"), ((30, 32), "right shank")):
        if joint in hand:
            out.append(arm)
    return tuple(out)


@dataclass(frozen=True)
class SimSetup:
    """How a swing is filmed in the simulator. Defaults are ASSUMED."""

    joint_noise: NoiseModel = JOINT_NOISE
    hoop_noise: NoiseModel = HOOP_NOISE
    ball_noise: NoiseModel = BALL_NOISE
    p_miss_joint: float = 0.05
    p_miss_hoop: float = 0.10
    p_miss_ball: float = 0.30
    window: tuple[float, float] = (-0.30, 0.20)  # seconds either side of contact that the joints are tracked
    hoop_window: tuple[float, float] = (-0.035, 0.030)
    use_occlusion: bool = True
    outliers: float = 0.0


def film(swing: Swing, cam: Camera, clock: Clock, setup: SimSetup, rng: np.random.Generator | None,
         joints: tuple[int, ...] = (R_WRIST,), phase: float | None = None, racket: bool = True,
         ball: bool = True) -> tuple[RawView, dict[str, np.ndarray]]:
    """One camera's MOCK detections of a swing, and each detection's weight (for the error propagation)."""
    tc = swing.tc
    ph = (rng.random() if rng is not None else 0.37) if phase is None else phase
    stamps = frame_stamps(cam.fps, clock, tc + setup.window[0], tc + setup.window[1], ph)
    tm = clock.to_master(stamps)
    body = swing._joint_spl(tm).reshape(len(tm), -1, 3) if setup.use_occlusion else None
    raw, wts = RawView(cam, stamps), {}

    def add(name: str, path: Path, noise: NoiseModel, p_miss: float, skip: tuple[str, ...], lo: float,
            hi: float) -> None:
        inside = (tm >= lo) & (tm <= hi)
        vis = inside if body is None else inside & ~hidden(cam.C, path(tm), body, skip)
        raw.tracks[name], wts[name] = observe(cam, clock, stamps, path, noise, rng, p_miss, vis, setup.outliers)

    for j in joints:
        add(str(j), lambda t, d=0, j=j: swing.joint_pos(j, t, d), setup.joint_noise, setup.p_miss_joint,
            own_capsules(j), -np.inf, np.inf)
    if racket:
        for k, name in enumerate(HOOP_NAMES):
            add(name, lambda t, d=0, k=k: swing.hoop_pos(k, t, d), setup.hoop_noise, setup.p_miss_hoop, (),
                tc + setup.hoop_window[0], tc + setup.hoop_window[1])
    if ball:
        b0, b1 = swing.ball_window
        add("ball", lambda t, d=0: swing.ball_pos(np.clip(t, b0, b1), d), setup.ball_noise, setup.p_miss_ball, (),
            b0 + 0.004, b1 - 0.002)
    return raw, wts


def sound_events(rng: np.random.Generator | None, clock_b: Clock, mic_a: np.ndarray, mic_b: np.ndarray,
                 spot: np.ndarray, wall: np.ndarray, t_first: float = 2.0, n_hits: int = 10, gap_s: float = 3.5,
                 each_sd_m: float = 0.2, shared_sd_m: float = 0.5, onset_sd_s: float = 1.0e-4,
                 c: float = 343.0) -> dict[str, np.ndarray]:
    """MOCK onsets of the sounds both devices hear in a block: three claps, then racket and wall impacts.

    The estimator is told the nominal places (the hitting spot and the front wall target). The sounds are
    really made a little way off: a shift shared by each kind of sound plus each sound's own scatter.
    rng None gives the noise-free onsets (for predicting the tie's standard deviation).
    """
    t = [t_first, t_first + 0.4, t_first + 0.8]
    nominal, groups = [spot, spot, spot], [0, 0, 0]
    for k in range(n_hits):
        t0 = t_first + 3.0 + k * gap_s
        t += [t0, t0 + 0.14]
        nominal += [spot, wall]
        groups += [1, 2]
    t, nominal, groups = np.array(t), np.array(nominal, float), np.array(groups)
    true = nominal.copy()
    if rng is not None:
        true += rng.normal(0.0, shared_sd_m, (3, 3))[groups] + rng.normal(0.0, each_sd_m, true.shape)
    da = np.linalg.norm(true - mic_a, axis=1) / c
    db = np.linalg.norm(true - mic_b, axis=1) / c
    jit = (lambda: rng.normal(0.0, onset_sd_s, len(t))) if rng is not None else (lambda: 0.0)
    return {"t_a": t + da + jit(), "t_b": clock_b.to_own(t + db) + jit(), "sources": nominal, "groups": groups,
            "each_sd_m": each_sd_m, "shared_sd_m": shared_sd_m}
