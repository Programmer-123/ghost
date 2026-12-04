"""The watch's gyro as a source: how the racket forearm turns between frames. Owner: aryan.

The forearm gets a rotation R_k in every frame: its columns are e1 (from the elbow to the wrist), e2 and e3 (out
of the back of the wrist). The watch is strapped to it at a fixed, unknown rotation R_m (watch axes to forearm
axes), near a nominal one. Factors:

    axis         R_k e1 points from the elbow joint to the wrist joint, to 1 degree
    gyro         Log( dR^T  R_m^T R_k^T R_k+1 R_m ) ~ 0, where dR is the gyro pre-integrated over the gap between
                 the two frames (the product of Exp((w - bias) dtau), the samples joined by straight lines)
    turn_prior   where there is no gyro factor, a weak prior that the forearm turns at some thousands of deg/s
                 at most, so that the rotations stay tied to their neighbours
    priors       on R_m (30 degrees around nominal), on the gyro's bias (1 deg/s) and, when it is solved, on the
                 clock offset between watch and video

A gap holding a sample at or beyond 98% of the sensor's range is SATURATED: it gets no gyro factor, and its
length is counted. The gyro factor's noise has three parts: the sensor's white noise (sd_g^2 dt), what 100
samples a second cannot say about the turning between them (from the samples' second differences), and, when
the clock offset is not solved, what the known sync uncertainty does to a changing turn rate.

One thing no factor here can know: how far the watch is turned about the forearm's own long axis. Turning
every R_k about e1 and R_m back by the same angle changes nothing above, so that angle stays at the prior's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fusion import so3
from fusion.config import ARM, SLOT, FusionConfig, FusionError, WatchWindow, nominal_mounting
from fusion.layout import BlockSpec, Factor, FactorSource, Layout, State
from fusion.skeleton import smallest_turn

N_SOLVED = 12
E1 = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class Preintegrated:
    """The gyro summed over each gap between two frames."""

    dR: np.ndarray  # (m, 3, 3) the turn over the gap, in the watch's axes at the gap's start
    Jb: np.ndarray  # (m, 3, 3) how that turn changes with the bias: dR(bias + d) ~ dR Exp(Jb d)
    w_start: np.ndarray  # (m, 3) the bias-free turn rate at the gap's start, rad/s
    w_end: np.ndarray  # (m, 3) and at its end


def preintegrate(a: np.ndarray, b: np.ndarray, tg: np.ndarray, wg: np.ndarray, bias: np.ndarray) -> Preintegrated:
    """Sum the gyro over each gap [a_i, b_i] (watch times), the samples (tg, wg) joined by straight lines.

    Every gap must lie inside the samples' time range. Each gap is cut at the samples inside it. On a piece of
    length h with no sample inside, the turn rate runs in a straight line from w0 to w1, and the turn over the
    piece is Exp(h (w0 + w1) / 2 + h^2 (w0 x w1) / 12): the second term is what the rate's change of direction
    adds (the Magnus series to fourth order), so the sum is exact to the fifth power of the piece's length."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    first = np.searchsorted(tg, a, side="right")  # the first sample after the gap's start
    last = np.searchsorted(tg, b, side="left")  # one past the last sample before its end
    inside = np.maximum(last - first, 0)
    pieces = int(inside.max()) + 1 if len(a) else 1
    m = len(a)
    dR = np.broadcast_to(np.eye(3), (m, 3, 3)).copy()
    Jb = np.zeros((m, 3, 3))

    def rate(t: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(t, tg, wg[:, c]) for c in range(3)], axis=-1) - bias

    left, w0 = a, rate(a)
    w_start = w0
    for j in range(pieces):
        right = np.where(j < inside, tg[np.minimum(first + j, len(tg) - 1)], b)
        w1 = rate(right)
        h = (right - left)[:, None]
        theta = 0.5 * h * (w0 + w1) + (h * h / 12.0) * np.cross(w0, w1)
        dtheta = -h[:, :, None] * np.eye(3) + (h * h / 12.0)[:, :, None] * so3.hat(w1 - w0)  # d(theta) / d(bias)
        step = so3.exp(theta)
        Jb = np.swapaxes(step, -1, -2) @ Jb + so3.right_jacobian(theta) @ dtheta
        dR = dR @ step
        left, w0 = right, w1
    return Preintegrated(dR=dR, Jb=Jb, w_start=w_start, w_end=w0)


@dataclass(frozen=True)
class GyroGaps:
    """Which gaps between frames the gyro can speak for, and how well."""

    usable: np.ndarray  # (K - 1,) the gyro covers the gap and no sample near it is saturated
    saturated: np.ndarray  # (K - 1,) the gap holds, or touches, a sample at 98% of the range or beyond
    var: np.ndarray  # (K - 1, 3) the variance of the pre-integrated turn about each watch axis, rad^2
    saturated_s: float  # the saturated gaps' total length, s


def gaps(times: np.ndarray, watch: WatchWindow, config: FusionConfig, offset_s: float = 0.0) -> GyroGaps:
    """Sort the gaps between frames into usable and not, and give each usable gap its noise."""
    tg, wg = watch.t, watch.gyro
    a, b = times[:-1] + offset_s, times[1:] + offset_s
    dt = b - a
    margin = config.offset_margin_s if config.estimate_offset else 0.0
    covered = (a - margin >= tg[0]) & (b + margin <= tg[-1])
    lo = np.clip(np.searchsorted(tg, a, side="right") - 1, 0, len(tg) - 1)  # the sample at or before the start
    hi = np.clip(np.searchsorted(tg, b, side="left"), 0, len(tg) - 1)  # the sample at or after the end
    clipped = np.any(np.abs(wg) >= config.saturation * np.radians(watch.range_dps), axis=1)
    count = np.concatenate([[0], np.cumsum(clipped)])
    saturated = covered & (count[hi + 1] - count[lo] > 0)
    # What the samples cannot say between themselves: the size of their second differences and of their slopes.
    second = np.zeros_like(wg)
    second[1:-1] = np.abs(wg[:-2] - 2.0 * wg[1:-1] + wg[2:])
    slope = np.zeros_like(wg)
    slope[:-1] = np.abs(np.diff(wg, axis=0)) / np.diff(tg)[:, None]
    span = int(np.max(hi - lo)) + 1 if len(a) else 1
    bend = np.zeros((len(a), 3))
    steep = np.zeros((len(a), 3))
    for j in range(span):
        i = np.minimum(lo + j, hi)
        bend = np.maximum(bend, second[i])
        steep = np.maximum(steep, slope[np.minimum(lo + j, np.maximum(hi - 1, lo))])
    period = float(np.median(np.diff(tg)))
    var = (np.radians(config.gyro_noise_dps) ** 2 * period * dt)[:, None] + (bend / 8.0 * dt[:, None]) ** 2
    if not config.estimate_offset:
        var = var + (watch.sync_unc_s * steep * dt[:, None]) ** 2
    return GyroGaps(usable=covered & ~saturated, saturated=saturated, var=var,
                    saturated_s=float(np.sum(dt[saturated])))


def start_rotations(times: np.ndarray, u: np.ndarray, watch: WatchWindow, nominal: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Starting values (forearm rotations (K, 3, 3), mounting (3, 3)) from the integrated gyro.

    Over the frames the gyro covers, it gives each frame's rotation relative to the first. Saturated samples
    are integrated too, as they are: clipped readings turn a little too slowly, but they keep the start on the
    right side of a full turn, which the solver could not find again by itself. The whole run is then turned so
    that the forearm's long axis, as the watch carries it round, follows u, the line from elbow to wrist
    (K, 3). The long axis in the watch's own coordinates is found at the same time and gives the mounting its
    starting value. Frames the gyro does not reach follow u by the smallest turn from their neighbour."""
    K = len(times)
    a, b = times[:-1], times[1:]
    covered = np.flatnonzero((a >= watch.t[0]) & (b <= watch.t[-1]))
    first, last = (int(covered[0]), int(covered[-1]) + 1) if len(covered) else (0, 0)
    rel = np.broadcast_to(np.eye(3), (K, 3, 3)).copy()
    if len(covered):
        turn = preintegrate(a[covered], b[covered], watch.t, watch.gyro, np.zeros(3)).dR
        for i, k in enumerate(covered):
            rel[k + 1] = rel[k] @ turn[i]
    run = slice(first, last + 1)
    axis = nominal.T @ E1  # the forearm's long axis in the watch's coordinates
    world = np.eye(3)
    for _ in range(12):
        world = so3.align_vectors(rel[run] @ axis, u[run])
        back = np.einsum("kji,kj->i", world @ rel[run], u[run])  # sum of (world rel)^T u
        axis = back / np.linalg.norm(back)
    mounting = nominal @ smallest_turn(axis, nominal.T @ E1)
    R = world @ rel @ mounting.T
    for k in range(last + 1, K):
        R[k] = smallest_turn(R[k - 1, :, 0], u[k]) @ R[k - 1]
    for k in range(first - 1, -1, -1):
        R[k] = smallest_turn(R[k + 1, :, 0], u[k]) @ R[k + 1]
    return so3.project(R), mounting


class GyroSource(FactorSource):
    """The watch's gyro on the racket forearm."""

    name = "gyro"

    def __init__(self, watch: WatchWindow, hand: str = "R", config: FusionConfig = FusionConfig()) -> None:
        self.watch, self.hand, self.config = watch, hand, config
        self.nominal = nominal_mounting(hand) if watch.mounting is None else np.asarray(watch.mounting, dtype=float)
        if self.nominal.shape != (3, 3) or not np.allclose(self.nominal @ self.nominal.T, np.eye(3), atol=1e-6):
            raise FusionError("the watch's nominal mounting must be a 3 x 3 rotation matrix")
        self.gaps: GyroGaps | None = None

    def _arm(self) -> tuple[int, int]:
        return SLOT[ARM[self.hand]["el"]], SLOT[ARM[self.hand]["wr"]]

    def blocks(self, times: np.ndarray, start: State) -> list[BlockSpec]:
        K = len(times)
        self.gaps = gaps(times, self.watch, self.config)
        el, wr = self._arm()
        p = start["p"].reshape(K, N_SOLVED, 3)
        d = p[:, wr] - p[:, el]
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        R, mounting = start_rotations(times, u, self.watch, self.nominal)
        out = [BlockSpec("R", R, kind="so3", per_frame=1), BlockSpec("Rm", mounting[None], kind="so3"),
               BlockSpec("bg", np.zeros((1, 3)))]
        if self.config.estimate_offset:
            out.append(BlockSpec("toff", np.zeros((1, 1))))
        return out

    def factors(self, layout: Layout) -> list[Factor]:
        cfg, watch, times, K = self.config, self.watch, layout.times, layout.K
        info = self.gaps if self.gaps is not None else gaps(times, watch, cfg)
        el, wr = self._arm()
        frames = np.arange(K)
        out: list[Factor] = []

        # The forearm's e1 lies along the line from the elbow joint to the wrist joint. The residual is taken in
        # the world's axes (R e1 - u), so that turning the forearm about its own long axis, which no factor here
        # can see, leaves the residual vector exactly as it was and the solver's quadratic model exact along it.
        def axis_residual(R: np.ndarray, pe: np.ndarray, pw: np.ndarray) -> np.ndarray:
            d = pw - pe
            return R[:, :, 0] - d / np.linalg.norm(d, axis=1, keepdims=True)

        def axis_jacobian(R: np.ndarray, pe: np.ndarray, pw: np.ndarray) -> tuple[np.ndarray, ...]:
            d = pw - pe
            n = np.linalg.norm(d, axis=1, keepdims=True)
            u = d / n
            across = (np.eye(3) - u[:, :, None] * u[:, None, :]) / n[:, :, None]
            return -R @ so3.hat(E1), across, -across

        out.append(Factor("forearm_axis", ("R", "p", "p"), (frames, frames * N_SOLVED + el, frames * N_SOLVED + wr),
                          residual=axis_residual, jacobian=axis_jacobian, sd=np.radians(cfg.axis_sd_deg)))

        # The pre-integrated gyro between consecutive frames, where it is usable.
        use = np.flatnonzero(info.usable)
        if len(use):
            a, b = times[use], times[use + 1]
            zero = np.zeros(len(use), dtype=np.int64)
            solve_offset = cfg.estimate_offset
            cache: dict[str, tuple[bytes, Preintegrated]] = {}

            def pre(bg: np.ndarray, toff: np.ndarray | None) -> Preintegrated:
                shift = float(toff[0, 0]) if toff is not None else 0.0
                key = bg[0].tobytes() + np.float64(shift).tobytes()
                if "last" not in cache or cache["last"][0] != key:
                    cache["last"] = (key, preintegrate(a + shift, b + shift, watch.t, watch.gyro, bg[0]))
                return cache["last"][1]

            def parts(Ra: np.ndarray, Rb: np.ndarray, Rm: np.ndarray, bg: np.ndarray, toff: np.ndarray | None = None
                      ) -> tuple[Preintegrated, np.ndarray, np.ndarray, np.ndarray]:
                pi = pre(bg, toff)
                Rmt = np.swapaxes(Rm, -1, -2)
                M = Rmt @ np.swapaxes(Ra, -1, -2) @ Rb @ Rm
                E = np.swapaxes(pi.dR, -1, -2) @ M
                return pi, Rmt, M, E

            def gyro_residual(*values: np.ndarray) -> np.ndarray:
                return so3.log(parts(*values)[3])

            def gyro_jacobian(*values: np.ndarray) -> tuple[np.ndarray, ...]:
                pi, Rmt, M, E = parts(*values)
                Jri = so3.right_jacobian_inv(so3.log(E))
                Mt, Et = np.swapaxes(M, -1, -2), np.swapaxes(E, -1, -2)
                J = [-Jri @ Mt @ Rmt, Jri @ Rmt, Jri @ (np.eye(3) - Mt), -Jri @ Et @ pi.Jb]
                if solve_offset:
                    d = np.einsum("mij,mj->mi", Mt, pi.w_start) - np.einsum("mij,mj->mi", Et, pi.w_end)
                    J.append(np.einsum("mij,mj->mi", Jri, d)[:, :, None])
                return tuple(J)

            blocks = ("R", "R", "Rm", "bg") + (("toff",) if solve_offset else ())
            elements = (use, use + 1, zero, zero) + ((zero,) if solve_offset else ())
            out.append(Factor("gyro", blocks, elements, residual=gyro_residual, jacobian=gyro_jacobian,
                              sd=np.sqrt(info.var[use])))

        # Where the gyro says nothing, tie neighbouring rotations weakly.
        rest = np.flatnonzero(~info.usable)
        if len(rest):
            gap = np.diff(times)[rest][:, None]

            def turn_residual(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
                return so3.log(np.swapaxes(Ra, -1, -2) @ Rb)

            def turn_jacobian(Ra: np.ndarray, Rb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                E = np.swapaxes(Ra, -1, -2) @ Rb
                Jri = so3.right_jacobian_inv(so3.log(E))
                return -Jri @ np.swapaxes(E, -1, -2), Jri

            out.append(Factor("turn_prior", ("R", "R"), (rest, rest + 1), residual=turn_residual,
                              jacobian=turn_jacobian, sd=np.radians(cfg.rate_prior_dps) * gap))

        nominal_t = self.nominal.T
        one = np.zeros(1, dtype=np.int64)
        out.append(Factor("mount_prior", ("Rm",), (one,), residual=lambda Rm: so3.log(nominal_t @ Rm),
                          jacobian=lambda Rm: (so3.right_jacobian_inv(so3.log(nominal_t @ Rm)),),
                          sd=np.radians(cfg.mount_prior_sd_deg)))
        out.append(Factor("gyro_bias_prior", ("bg",), (one,), residual=lambda bg: bg,
                          jacobian=lambda bg: (np.eye(3)[None],), sd=np.radians(cfg.gyro_bias_prior_dps), linear=True))
        if cfg.estimate_offset:
            prior = max(float(watch.sync_unc_s), cfg.offset_prior_floor_s)
            out.append(Factor("offset_prior", ("toff",), (one,), residual=lambda toff: toff,
                              jacobian=lambda toff: (np.ones((1, 1, 1)),), sd=prior, linear=True))
        return out
