"""A simulated forehand with known truth, to test the estimator against (all MOCK). Owner: aryan.

A 12-joint body with fixed bone lengths plays a forehand-like swing: the pelvis turns, the shoulders turn past
it, the racket shoulder swings the upper arm through, the elbow straightens and the forearm rolls. Each of
these is a sum of smooth steps in time, S(x) = (1 + tanh x) / 2, with random size and timing, so the truth is
known at every instant, not only at the frames, and so are its velocities and the forearm's turn rate.

    make_swing(seed, config) -> SynthSwing     the noisy joints and gyro a session would give, plus the truth

The frame is the swing file's: metres, hip-centred, y up, z away from the phone (its depth axis). The player
is a right-hander side-on to the front wall, hitting within 35 degrees of the depth axis; hand="L" is the
mirror image. Frame times are a swing file's: 240 a second from 150 ms before contact to 100 ms after, 60 a
second outside, from 600 ms before to 400 ms after. The noise is the brief's: 1.5 cm across the image and 6 cm
in depth (white, or first-order Markov in depth), 3% of joints missing, 2% thrown 30 cm; a 100 Hz gyro with
2 deg/s noise, a bias of up to 1 deg/s, clipping at 2000 deg/s, a mounting within 25 degrees of nominal and a
clock off by up to 3 ms.

Nothing here is a measurement. Every array this module makes is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import brentq

from fusion import so3
from fusion.config import (BONES, L_ANKLE, L_EL, L_HIP, L_KNEE, L_SH, L_WR, MOCK, N_LANDMARKS, R_ANKLE, R_EL, R_HIP,
                          R_KNEE, R_SH, R_WR, SLOT, SOLVED, FusionError, WatchWindow, nominal_mounting)

U0 = np.array([0.0, 1.0, 0.0])  # up
F0 = np.array([-1.0, 0.0, 0.0])  # the way the player's chest faces in the stance (the side wall)
R0 = np.array([0.0, 0.0, -1.0])  # the player's right side (towards the phone); the front wall is +z
B0 = np.column_stack([-U0, F0, R0])  # the forearm's own axes with the arm hanging: e1 down, e2 forward, e3 right
MIRROR = np.diag([-1.0, 1.0, 1.0])  # a left-hander is the right-hander seen in a mirror across x = 0
DIFF_H = 1e-4  # s, the half-step of the central differences that give the true velocities and turn rates


class SynthError(FusionError):
    """The simulator was asked for something it can't make."""


@dataclass(frozen=True)
class SynthConfig:
    """What the simulator draws. The defaults are the brief's numbers."""

    hand: str = "R"
    rate_hz: float = 240.0  # the phone's frame rate
    slow_every: int = 4  # outside the full-rate stretch every 4th frame is kept
    window_s: tuple[float, float] = (-0.6, 0.4)  # the frames kept, relative to contact
    full_s: tuple[float, float] = (-0.15, 0.10)  # the stretch kept at the full rate
    sd_plane: float = 0.015  # m, pose noise across the image (x and y)
    sd_depth: float = 0.06  # m, pose noise along the camera's depth axis (z)
    markov_depth: bool = False  # depth noise that carries over from frame to frame, not white
    markov_rho: float = 0.9  # its correlation between two frames 1 / rate_hz apart
    missing: float = 0.03  # share of joints missing
    outliers: float = 0.02  # share of joints thrown off ...
    outlier_m: float = 0.30  # ... by this far, in a random direction
    gyro: bool = True
    gyro_hz: float = 100.0
    gyro_noise_dps: float = 2.0  # white noise of one sample
    gyro_bias_dps: float = 1.0  # the bias is at most this long
    gyro_range_dps: float = 2000.0  # the sensor clips here on each axis
    mount_max_deg: float = 25.0  # the watch sits within this of the nominal mounting
    offset_max_s: float = 0.003  # the watch's clock is off by at most this
    wrist_speed: tuple[float, float] = (8.0, 14.0)  # m/s, the peak wrist speed is drawn from this range
    roll_rate_dps: tuple[float, float] = (800.0, 2500.0)  # the peak forearm roll rate is drawn from this range
    extras: bool = True  # also place the other 21 landmarks, rigid with their segments


@dataclass(frozen=True)
class Motion:
    """The true swing: bone sizes and one smooth curve per joint angle. Times are seconds from contact."""

    hand: str
    half_hip: float
    half_shoulder: float
    side: float
    upper_arm: tuple[float, float]  # racket arm, other arm
    forearm: tuple[float, float]
    thigh: tuple[float, float]  # left, right of the right-hander the motion is built as
    shank: tuple[float, float]
    heading: float  # rad, the whole stance turned about the vertical
    time_scale: float  # every curve is stretched by this, to set the peak wrist speed
    # name -> (start, ((size, centre, width), ..))
    curves: dict[str, tuple[float, tuple[tuple[float, float, float], ...]]]
    feet: np.ndarray  # (2, 3) left and right ankle on the floor, in the stance frame, relative to the first hip centre
    extras: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (21, 3) offsets of the other landmarks

    def angle(self, name: str, t: np.ndarray) -> np.ndarray:
        """One curve at times t."""
        start, steps = self.curves[name]
        x = np.asarray(t, dtype=float) / self.time_scale
        out = np.full(x.shape, float(start))
        for size, centre, width in steps:
            out = out + size * 0.5 * (1.0 + np.tanh((x - centre) / width))
        return out

    # ---- the body, as the right-hander it is built as -------------------------------------------------------

    def _frames(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pelvis, chest, racket forearm) rotations at times t, before the heading: each (..., 3, 3)."""
        P = _rot(U0, self.angle("pelvis", t))
        T = P @ _rot(R0, -self.angle("lean", t)) @ _rot(U0, self.angle("twist", t))
        A = _rot(U0, self.angle("az", t)) @ _rot(-F0, self.angle("el", t)) @ _rot(-U0, self.angle("ax", t))
        F = T @ A @ _rot(R0, self.angle("flex", t))
        return P, T, F

    def _stance(self, t: np.ndarray) -> np.ndarray:
        """Joints (..., 12, 3) in SOLVED order, before the heading."""
        t = np.asarray(t, dtype=float)
        P, T, F = self._frames(t)
        a, b, S = self.half_hip, self.half_shoulder, self.side
        twist = self.angle("twist", t)
        h = np.sqrt(S * S - a * a - b * b + 2.0 * a * b * np.cos(twist))  # keeps both trunk sides exactly S long
        out = np.zeros(t.shape + (12, 3))
        right, up = T @ R0, T @ U0
        out[..., SLOT[R_HIP], :] = a * (P @ R0)
        out[..., SLOT[L_HIP], :] = -a * (P @ R0)
        out[..., SLOT[R_SH], :] = h[..., None] * up + b * right
        out[..., SLOT[L_SH], :] = h[..., None] * up - b * right
        # The racket arm (the right one): shoulder, then the upper arm's frame, then the elbow's hinge.
        U = F @ np.swapaxes(_rot(R0, self.angle("flex", t)), -1, -2)
        out[..., SLOT[R_EL], :] = out[..., SLOT[R_SH], :] + self.upper_arm[0] * (U @ -U0)
        out[..., SLOT[R_WR], :] = out[..., SLOT[R_EL], :] + self.forearm[0] * (F @ -U0)
        # The other arm: the same joint angles formula, mirrored left for right in the chest's frame.
        A2 = _rot(U0, self.angle("az2", t)) @ _rot(-F0, self.angle("el2", t)) @ _rot(-U0, self.angle("ax2", t))
        F2 = A2 @ _rot(R0, self.angle("flex2", t))
        side = np.eye(3) - 2.0 * np.outer(R0, R0)
        upper2, fore2 = (T @ (side @ (A2 @ -U0)[..., None]))[..., 0], (T @ (side @ (F2 @ -U0)[..., None]))[..., 0]
        out[..., SLOT[L_EL], :] = out[..., SLOT[L_SH], :] + self.upper_arm[1] * upper2
        out[..., SLOT[L_WR], :] = out[..., SLOT[L_EL], :] + self.forearm[1] * fore2
        # The legs: feet planted, the pelvis moving over them, the knee from the two bone lengths.
        hit = np.array([0.0, 0.0, 1.0])
        centre = self.angle("shift", t)[..., None] * hit - self.angle("drop", t)[..., None] * U0
        forward = P @ F0
        for i, (hip, knee, ankle) in enumerate(((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE))):
            k, f = _leg(out[..., SLOT[hip], :], self.feet[i] - centre, self.thigh[i], self.shank[i], forward)
            out[..., SLOT[knee], :], out[..., SLOT[ankle], :] = k, f
        return out

    # ---- what the tests and checks read ---------------------------------------------------------------------

    def joints(self, t: np.ndarray) -> np.ndarray:
        """The true joints at times t (seconds from contact): (..., 12, 3), SOLVED order, hip-centred."""
        J = self._stance(t) @ _rot(U0, self.heading).T
        return _mirror_joints(J) if self.hand == "L" else J

    def forearm_R(self, t: np.ndarray) -> np.ndarray:
        """The racket forearm's true rotation (..., 3, 3): columns e1 (elbow to wrist), e2, e3 (back of the wrist)."""
        t = np.asarray(t, dtype=float)
        _, _, F = self._frames(t)
        # pronation of a right forearm is a turn about -e1, which with the arm hanging is +up
        R = _rot(U0, self.heading) @ F @ _rot(U0, self.angle("pron", t)) @ B0
        return MIRROR @ R @ np.diag([1.0, -1.0, 1.0]) if self.hand == "L" else R

    def velocities(self, t: np.ndarray) -> np.ndarray:
        """The true joint velocities (..., 12, 3), by central differences of joints()."""
        t = np.asarray(t, dtype=float)
        return (self.joints(t + DIFF_H) - self.joints(t - DIFF_H)) / (2.0 * DIFF_H)

    def body_rate(self, t: np.ndarray) -> np.ndarray:
        """The racket forearm's true turn rate about its own axes (..., 3), rad/s: what a gyro fixed to it reads."""
        t = np.asarray(t, dtype=float)
        Ra, Rb = self.forearm_R(t - DIFF_H), self.forearm_R(t + DIFF_H)
        return so3.log(np.swapaxes(Ra, -1, -2) @ Rb) / (2.0 * DIFF_H)

    def landmarks(self, t: np.ndarray) -> np.ndarray:
        """All 33 landmarks (..., 33, 3): the 12 solved joints, and the other 21 rigid with their segments
        (NaN when the motion was made without them)."""
        t = np.asarray(t, dtype=float)
        J = self.joints(t)
        out = np.full(t.shape + (N_LANDMARKS, 3), np.nan)
        out[..., list(SOLVED), :] = J
        if len(self.extras) == 0:
            return out
        from fusion.skeleton import segment_frames  # here, because skeleton imports nothing from this module

        others = [j for j in range(N_LANDMARKS) if j not in SLOT]
        anchor, frame = segment_frames(J)
        for i, j in enumerate(others):
            out[..., j, :] = anchor[j] + (frame[j] @ self.extras[i][:, None])[..., 0]
        return out

    @property
    def bone_lengths(self) -> np.ndarray:
        """The 12 true bone lengths, in the order of config.BONES."""
        J = self.joints(np.zeros(1))[0]
        return np.array([np.linalg.norm(J[SLOT[a]] - J[SLOT[b]]) for a, b in BONES])


@dataclass(frozen=True)
class SynthSwing:
    """One simulated swing: what a session would give (noisy), and the truth behind it. Every number is MOCK."""

    seed: int
    hand: str
    times: np.ndarray  # (K,) frame times on the phone's clock, s
    t_contact: float  # the moment of contact on that clock
    full_rate: tuple[int, int]  # first and last frame of the full-rate stretch
    joints: np.ndarray  # (K, 33, 3) the noisy landmarks; NaN where missing
    watch: WatchWindow | None  # the noisy gyro, on the phone's clock as the sync step believes it
    motion: Motion  # the truth
    true_mounting: np.ndarray  # (3, 3) watch-to-forearm rotation
    true_bias: np.ndarray  # (3,) rad/s
    true_offset_s: float  # reported watch time less true time
    outlier: np.ndarray  # (K, 12) the joints that were thrown off
    missing: np.ndarray  # (K, 12) the joints that were dropped
    peak_wrist_speed: float  # m/s
    peak_roll_dps: float  # deg/s
    label: str = MOCK

    @property
    def rel(self) -> np.ndarray:
        """Frame times in seconds from contact."""
        return self.times - self.t_contact

    @property
    def clipped(self) -> bool:
        """Whether any gyro sample reached the sensor's range."""
        return self.watch is not None and bool(
            np.any(np.abs(self.watch.gyro) >= np.radians(self.watch.range_dps) * (1.0 - 1e-9)))


def _rot(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """The rotation by angle (any shape) about a fixed unit axis: (..., 3, 3). Rodrigues' formula."""
    a = np.asarray(angle, dtype=float)[..., None, None]
    K = so3.hat(axis)
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def _leg(hip: np.ndarray, foot: np.ndarray, thigh: float, shank: float, forward: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray]:
    """(knee, ankle) for a planted foot. The ankle leaves the floor, smoothly, only when the leg would overstretch."""
    d = foot - hip
    dist = np.linalg.norm(d, axis=-1)
    along = d / dist[..., None]
    reach, soft = 0.995 * (thigh + shank), 0.01
    dist = reach - soft * np.logaddexp(0.0, (reach - dist) / soft)  # a smooth min(dist, reach)
    x = (dist * dist + thigh * thigh - shank * shank) / (2.0 * dist)
    y = np.sqrt(np.clip(thigh * thigh - x * x, 0.0, None))
    bend = forward - np.sum(forward * along, axis=-1, keepdims=True) * along
    bend = bend / np.linalg.norm(bend, axis=-1, keepdims=True)
    return hip + x[..., None] * along + y[..., None] * bend, hip + dist[..., None] * along


def _mirror_joints(J: np.ndarray) -> np.ndarray:
    """A right-hander's joints (..., 12, 3) as the left-hander in the mirror: x flipped, left and right swapped."""
    out = np.empty_like(J)
    for a, b in ((L_SH, R_SH), (L_EL, R_EL), (L_WR, R_WR), (L_HIP, R_HIP), (L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE)):
        out[..., SLOT[a], :] = J[..., SLOT[b], :] * MIRROR.diagonal()
        out[..., SLOT[b], :] = J[..., SLOT[a], :] * MIRROR.diagonal()
    return out


def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _draw_motion(rng: np.random.Generator, hand: str, extras: bool) -> Motion:
    """A random swing, before its speed and its roll are set."""
    d = np.radians
    u = lambda lo, hi: _uniform(rng, lo, hi)  # noqa: E731
    side_scale = lambda: 1.0 + u(-0.015, 0.015)  # noqa: E731  left and right are never quite the same length
    upper, fore, thigh, shank = u(0.26, 0.31), u(0.23, 0.27), u(0.38, 0.45), u(0.37, 0.43)
    curves = {
        "pelvis": (d(u(-15, 5)), ((d(u(35, 65)), u(-0.14, -0.08), u(0.07, 0.11)),)),
        "lean": (d(u(10, 25)), ((d(u(-5, 10)), u(-0.10, 0.0), u(0.08, 0.12)),)),
        "twist": (-d(u(15, 40)), ((d(u(35, 70)), u(-0.09, -0.04), u(0.05, 0.08)),)),
        "az": (-d(u(40, 70)), ((d(u(90, 130)), u(-0.05, -0.015), u(0.045, 0.07)),)),
        "el": (d(u(75, 105)), ((-d(u(25, 50)), u(-0.12, -0.06), u(0.05, 0.08)),
                               (d(u(20, 50)), u(0.10, 0.18), u(0.05, 0.08)))),
        "ax": (d(u(20, 60)), ((-d(u(40, 90)), u(-0.03, 0.005), u(0.03, 0.05)),)),
        "flex": (d(u(80, 110)), ((-d(u(45, 75)), u(-0.05, -0.015), u(0.03, 0.05)),
                                 (d(u(40, 70)), u(0.10, 0.17), u(0.05, 0.08)))),
        "pron": (0.0, ((0.0, u(-0.015, 0.02), u(0.022, 0.035)),)),  # the size is set by _set_roll
        "az2": (d(u(20, 60)), ((-d(u(30, 70)), u(-0.08, 0.0), u(0.07, 0.10)),)),
        "el2": (d(u(40, 70)), ((-d(u(10, 30)), u(-0.08, 0.0), u(0.07, 0.10)),)),
        "ax2": (d(u(-20, 20)), ()),
        "flex2": (d(u(40, 80)), ((d(u(-20, 20)), u(-0.08, 0.0), u(0.07, 0.10)),)),
        "shift": (0.0, ((u(0.10, 0.25), u(-0.15, -0.05), u(0.08, 0.12)),)),
        "drop": (0.0, ((u(0.0, 0.05), u(-0.15, -0.05), u(0.08, 0.12)),)),
    }
    thighs, shanks = (thigh * side_scale(), thigh * side_scale()), (shank * side_scale(), shank * side_scale())
    height = (thigh + shank) * u(0.84, 0.93)  # the hips' height over the ankles: the knees start bent
    feet = np.array([-height * U0 + u(0.25, 0.45) * np.array([0.0, 0.0, 1.0]) + u(0.05, 0.25) * F0,
                     -height * U0 - u(0.15, 0.30) * np.array([0.0, 0.0, 1.0]) + u(-0.05, 0.10) * F0])
    offsets = np.zeros((0, 3))
    if extras:  # head, hands and feet: fixed places in their segment's own frame (segment_frames)
        offsets = np.concatenate([
            np.array([0.0, 0.22, 0.05]) + rng.uniform(-0.07, 0.07, size=(11, 3)),  # 0 to 10: the head
            np.array([0.08, 0.0, 0.0]) + rng.uniform(-0.03, 0.03, size=(6, 3)),  # 17 to 22: the hands
            np.array([-0.03, 0.0, 0.10]) + rng.uniform(-0.03, 0.03, size=(4, 3)),  # 29 to 32: heels and toes
        ])
    return Motion(hand=hand, half_hip=u(0.085, 0.105), half_shoulder=u(0.16, 0.19), side=u(0.46, 0.54),
                  upper_arm=(upper * side_scale(), upper * side_scale()),
                  forearm=(fore * side_scale(), fore * side_scale()), thigh=thighs, shank=shanks,
                  heading=d(u(-35, 35)), time_scale=1.0, curves=curves, feet=feet, extras=offsets)


def _racket_wrist(motion: Motion) -> int:
    return SLOT[R_WR] if motion.hand == "R" else SLOT[L_WR]


def peak_wrist_speed(motion: Motion) -> float:
    """The racket wrist's top speed (m/s) over the swing, in the hip-centred frame."""
    t = np.arange(-0.35, 0.25, 0.002) * motion.time_scale
    return float(np.max(np.linalg.norm(motion.velocities(t)[:, _racket_wrist(motion)], axis=-1)))


def peak_roll_dps(motion: Motion) -> float:
    """The forearm's top turn rate about its own long axis (deg/s) over the swing."""
    t = np.arange(-0.35, 0.25, 0.001) * motion.time_scale
    return float(np.degrees(np.max(np.abs(motion.body_rate(t)[:, 0]))))


def _set_roll(motion: Motion, target_dps: float) -> Motion | None:
    """The same motion with its pronation sized so the peak roll rate is target_dps; None if it can't be reached.

    The roll rate is the rest of the arm's part less size * (the step's slope): it is linear in the size, so its
    peak is a convex function of the size and there is one answer above the size that makes the peak smallest."""
    start, ((_, centre, width),) = motion.curves["pron"]

    def with_size(size: float) -> Motion:
        return replace(motion, curves={**motion.curves, "pron": (start, ((size, centre, width),))})

    t = np.arange(-0.35, 0.25, 0.001) * motion.time_scale
    base = with_size(0.0).body_rate(t)[:, 0]
    slope = base - with_size(1.0).body_rate(t)[:, 0]

    def peak(size: float) -> float:
        return float(np.degrees(np.max(np.abs(base - size * slope))))

    sizes = np.radians(np.arange(-240.0, 481.0, 20.0))
    peaks = np.array([peak(s) for s in sizes])
    low = int(np.argmin(peaks))
    if peaks[low] > target_dps or peaks[-1] < target_dps:
        return None
    high = low + int(np.argmax(peaks[low:] >= target_dps))
    if high == low:
        return with_size(float(sizes[low]))
    size = brentq(lambda s: peak(s) - target_dps, sizes[high - 1], sizes[high], xtol=1e-9)
    return with_size(float(size))


def make_motion(rng: np.random.Generator, config: SynthConfig = SynthConfig()) -> Motion:
    """A random true swing whose peak wrist speed and peak roll rate are drawn from the config's ranges."""
    if config.hand not in ("R", "L"):
        raise SynthError(f"hand must be 'R' or 'L', not {config.hand!r}")
    for _ in range(50):
        motion = _draw_motion(rng, config.hand, config.extras)
        speed = _uniform(rng, *config.wrist_speed)
        roll = _uniform(rng, *config.roll_rate_dps)
        motion = replace(motion, time_scale=peak_wrist_speed(motion) / speed)  # speeds go as 1 / time_scale
        if not 0.5 <= motion.time_scale <= 2.5:
            continue
        sized = _set_roll(motion, roll)
        if sized is not None:
            return sized
    raise SynthError("no swing with the asked-for wrist speed and roll rate in 50 draws; widen the ranges")


def frame_times(rng: np.random.Generator, config: SynthConfig) -> tuple[np.ndarray, float, tuple[int, int]]:
    """(frame times, the moment of contact, the full-rate stretch) laid out as measure/hit_files.py lays them out."""
    t_contact = _uniform(rng, 5.0, 60.0)
    first = _uniform(rng, 0.0, 1.0 / config.rate_hz)
    numbers = np.arange(int(np.ceil((t_contact + config.window_s[0] - first) * config.rate_hz)),
                        int(np.floor((t_contact + config.window_s[1] - first) * config.rate_hz)) + 1)
    t = first + numbers / config.rate_hz
    rel = t - t_contact
    full = (rel >= config.full_s[0]) & (rel <= config.full_s[1])
    keep = full | (numbers % config.slow_every == 0)
    kept_full = np.flatnonzero(full[keep])
    return t[keep], t_contact, (int(kept_full[0]), int(kept_full[-1]))


def _pose_noise(rng: np.random.Generator, times: np.ndarray, config: SynthConfig, n_joints: int) -> np.ndarray:
    """(K, n_joints, 3) pose noise: white across the image; white or first-order Markov in depth."""
    K = len(times)
    noise = rng.normal(size=(K, n_joints, 3)) * np.array([config.sd_plane, config.sd_plane, config.sd_depth])
    if config.markov_depth:
        rho = config.markov_rho ** (np.diff(times) * config.rate_hz)  # 0.9 over one frame of the full rate
        white = rng.normal(size=(K, n_joints)) * config.sd_depth
        depth = np.empty((K, n_joints))
        depth[0] = white[0]
        for k in range(1, K):
            depth[k] = rho[k - 1] * depth[k - 1] + np.sqrt(1.0 - rho[k - 1] ** 2) * white[k]
        noise[:, :, 2] = depth
    return noise


def make_watch(rng: np.random.Generator, motion: Motion, t_contact: float, config: SynthConfig
               ) -> tuple[WatchWindow, np.ndarray, np.ndarray, float]:
    """(the noisy gyro window, the true mounting, the true bias in rad/s, the true clock offset in s)."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    mounting = nominal_mounting(motion.hand) @ so3.exp(axis * np.radians(_uniform(rng, 0.0, config.mount_max_deg)))
    bias = rng.normal(size=3)
    bias *= np.radians(_uniform(rng, 0.0, config.gyro_bias_dps)) / np.linalg.norm(bias)
    offset = _uniform(rng, -config.offset_max_s, config.offset_max_s)
    lo, hi = config.window_s[0] - 0.1, config.window_s[1] + 0.1
    tau = lo + _uniform(rng, 0.0, 1.0 / config.gyro_hz) + np.arange(int((hi - lo) * config.gyro_hz)) / config.gyro_hz
    rate = motion.body_rate(tau) @ mounting  # the watch's own axes: R_m^T w, written for rows
    rate = rate + bias + rng.normal(size=rate.shape) * np.radians(config.gyro_noise_dps)
    limit = np.radians(config.gyro_range_dps)
    watch = WatchWindow(t=t_contact + tau + offset, gyro=np.clip(rate, -limit, limit),
                        range_dps=config.gyro_range_dps, sync_unc_s=config.offset_max_s / np.sqrt(3.0),
                        mounting=None, mock=True, source="fusion.synth (MOCK)")
    return watch, mounting, bias, offset


def make_swing(seed: int, config: SynthConfig = SynthConfig(), base: SynthSwing | None = None) -> SynthSwing:
    """One simulated swing. The same seed and config always give the same swing.

    The motion, the frame times, the pose noise and the watch each draw from their own stream of the seed, so
    two configs that differ only in, say, the share of outliers give the same swing with the same base noise.
    Pass `base` (an earlier swing of the same seed) to reuse its motion and skip drawing it again."""
    streams = [np.random.default_rng([seed, i]) for i in range(4)]
    if base is not None and (base.seed != seed or base.hand != config.hand):
        raise SynthError("base must be a swing of the same seed and hand")
    motion = make_motion(streams[0], config) if base is None else base.motion
    times, t_contact, full_rate = frame_times(streams[1], config)
    rel = times - t_contact
    K = len(times)
    rng = streams[2]
    truth = motion.landmarks(rel)
    joints = truth + _pose_noise(rng, times, config, N_LANDMARKS)
    outlier = rng.random((K, N_LANDMARKS)) < config.outliers
    throw = rng.normal(size=(K, N_LANDMARKS, 3))
    throw *= config.outlier_m / np.linalg.norm(throw, axis=-1, keepdims=True)
    joints = np.where(outlier[..., None], joints + throw, joints)
    missing = rng.random((K, N_LANDMARKS)) < config.missing
    joints[missing] = np.nan
    watch, mounting, bias, offset = None, nominal_mounting(config.hand), np.zeros(3), 0.0
    if config.gyro:
        watch, mounting, bias, offset = make_watch(streams[3], motion, t_contact, config)
    solved = list(SOLVED)
    speed = peak_wrist_speed(motion) if base is None else base.peak_wrist_speed
    roll = peak_roll_dps(motion) if base is None else base.peak_roll_dps
    return SynthSwing(seed=seed, hand=config.hand, times=times, t_contact=t_contact, full_rate=full_rate,
                      joints=joints, watch=watch, motion=motion, true_mounting=mounting, true_bias=bias,
                      true_offset_s=offset, outlier=outlier[:, solved], missing=missing[:, solved],
                      peak_wrist_speed=speed, peak_roll_dps=roll)


__all__ = ["Motion", "SynthConfig", "SynthError", "SynthSwing", "frame_times", "make_motion", "make_swing",
           "make_watch", "peak_roll_dps", "peak_wrist_speed"]
