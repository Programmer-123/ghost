"""MOCK swings with a known answer: a made-up forehand and three planted ways it varies. Owner: aryan.

Everything this file makes is MOCK. It exists so the checks have a truth to compare with.

The swing is drawn from simple kinematics in the swing file's axes (hip-centred, y up, +z towards the
front wall): a right-hander side-on to the front wall, the pelvis and shoulders unwinding, the hand
travelling a smooth path from behind the body, through contact in front of the front foot, to a finish
across the body, the elbow and knees placed by two-bone geometry. Three knobs move it. Their sizes were
CHOSEN BY HAND (ASSUMED), guided by the spread the repo's own MOCK session uses (model/synthetic.py BASE).
Git does not show that they were fixed before the checks first ran, so no such claim is made:

    reach    the contact point 5 cm further forward, with the shoulders a little more open (3 degrees)
    height   the knees bent 5 cm deeper, the trunk leaning 2 degrees more
    tempo    the whole swing 8% quicker through contact (0.8 m/s on a 10 m/s hand), the back foot placed
             5 degrees further round

The planted model is linear in the weights: mu is the middle swing's fitted weights and each column of B
is the change in the fitted weights for one knob moved by one standard deviation. A MOCK swing is
w = mu + B z with z ~ N(0, I), rebuilt on 240-a-second frames, thinned as measure.build thins a hit's
frames (every frame from 150 ms before contact to 100 ms after, every 4th outside), plus pose noise of
NOISE_M on every coordinate of every joint in every frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ghostgen import MOCK, body
from ghostgen.basis import Basis, grid
from measure.body import pose_plan
from measure.hit_files import swing_record

RATE_HZ = 240.0
NOISE_M = 0.005  # ASSUMED: the spec's planted pose noise, 5 mm a coordinate a frame
TORSO_M = 0.47
HEIGHT_M = 1.78
RANK = 3
KNOBS = ("reach", "height", "tempo")
UPPER, FORE, THIGH, SHIN, HALF_SH, HALF_HIP = 0.30, 0.27, 0.43, 0.41, 0.19, 0.13
DOWN_POWER = 2.8  # how sharply the hand speeds up into contact
UP = np.array([0.0, 1.0, 0.0])


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _turned(deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the left-to-right line, the way the chest faces) for a body turned deg from square to the front wall."""
    a = np.radians(deg)
    zero = np.zeros_like(a)
    return np.stack([np.cos(a), zero, -np.sin(a)], axis=1), np.stack([np.sin(a), zero, np.cos(a)], axis=1)


def _two_bone(root: np.ndarray, tip: np.ndarray, l1: float, l2: float,
              pole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle joint of a two-bone limb from root to tip, bent towards pole. The tip is pulled in if too far."""
    v = tip - root
    dist = np.linalg.norm(v, axis=1, keepdims=True)
    reach = np.minimum(dist, 0.985 * (l1 + l2))
    n = v / dist
    tip = root + n * reach
    a = (l1 * l1 - l2 * l2 + reach * reach) / (2.0 * reach)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0.0))
    side = pole - np.sum(pole * n, axis=1, keepdims=True) * n
    side = side / np.linalg.norm(side, axis=1, keepdims=True)
    return root + n * a + side * h, tip


def kinematic(tau: np.ndarray, reach: float = 0.0, height: float = 0.0, tempo: float = 0.0) -> np.ndarray:
    """(frames, 35, 3) the made-up forehand at these times (seconds from contact), knobs in standard deviations."""
    tau = np.asarray(tau, dtype=float)
    n = len(tau)
    s = tau * (1.0 + 0.08 * tempo)  # the swing's own clock: contact stays at 0
    P = np.full((n, 35, 3), np.nan)
    turn = _ease((s + 0.42) / 0.75)  # 0 at the top of the backswing, 1 at the finish
    pelvis_line, pelvis_face = _turned(72.0 - 50.0 * turn)
    sh_line, sh_face = _turned(104.0 - 92.0 * turn - 3.0 * reach * np.exp(-0.5 * (s / 0.12) ** 2))
    lean = np.radians(18.0 + 12.0 * np.exp(-0.5 * (s / 0.15) ** 2) + 2.0 * height)[:, None]
    sh_mid = TORSO_M * (np.sin(lean) * pelvis_face + np.cos(lean) * UP)
    P[:, 23], P[:, 24] = -HALF_HIP * pelvis_line, HALF_HIP * pelvis_line
    P[:, 11], P[:, 12] = sh_mid - HALF_SH * sh_line, sh_mid + HALF_SH * sh_line
    P[:, 0] = sh_mid + 0.21 * UP + 0.07 * sh_face
    for k in range(1, 11):
        P[:, k] = P[:, 0] + 0.012 * (k - 5.5) * sh_line + 0.03 * UP
    # the hand's path: from the top of the backswing down a loop to contact, then up and across to the finish.
    # It is slowest at the top and fastest at contact, where it travels forward and a little upward.
    top, low, hit = np.array([0.30, 0.52, -0.42]), np.array([0.50, -0.22, -0.30]), np.array([0.46, 0.0, 0.28])
    end = np.array([-0.22, 0.48, 0.34])
    hit = hit + np.array([0.0, 0.0, 0.05 * reach])
    go = (hit - low) / np.linalg.norm(hit - low)
    through = hit + 0.25 * go
    u = (np.clip((s + 0.40) / 0.40, 0.0, 1.0) ** DOWN_POWER)[:, None]
    down = (1 - u) ** 2 * top + 2 * u * (1 - u) * low + u ** 2 * hit
    after_power = DOWN_POWER * 0.30 / 0.40 * np.linalg.norm(hit - low) / 0.25  # the same speed either side of contact
    v = (1.0 - (1.0 - np.clip(s / 0.30, 0.0, 1.0)) ** after_power)[:, None]
    up = (1 - v) ** 2 * hit + 2 * v * (1 - v) * through + v ** 2 * end
    wrist = np.where((s <= 0)[:, None], down, up)
    pole = -0.75 * UP - 0.45 * sh_face + 0.5 * sh_line
    P[:, 14], P[:, 16] = _two_bone(P[:, 12], wrist, UPPER, FORE, pole)
    fore = (P[:, 16] - P[:, 14]) / FORE
    across = np.cross(fore, UP)
    across = across / np.linalg.norm(across, axis=1, keepdims=True)
    for k, d in ((18, 0.075), (20, 0.085), (22, 0.05)):
        P[:, k] = P[:, 16] + d * fore + 0.012 * (k - 20) * across
    # the free arm rides with the shoulders
    P[:, 13] = P[:, 11] - 0.26 * UP + 0.12 * sh_face - 0.05 * sh_line
    P[:, 15] = P[:, 13] - 0.10 * UP + 0.24 * sh_face
    for k, d in ((17, 0.075), (19, 0.085), (21, 0.05)):
        P[:, k] = P[:, 15] + d * sh_face + 0.012 * (k - 19) * UP
    # the feet stay on the floor while the hips travel forward and sink: in hip-centred axes the feet move
    drift = 0.10 * turn[:, None] * np.array([0.0, 0.0, -1.0])
    sink = (0.04 * np.exp(-0.5 * (s / 0.18) ** 2) + 0.05 * height)[:, None] * UP
    front, back0 = np.array([-0.02, -0.72, 0.24]), np.array([0.34, -0.72, -0.22])
    c, sn = np.cos(np.radians(5.0 * tempo)), np.sin(np.radians(5.0 * tempo))
    off = back0 - front  # the back foot goes round the front foot
    back = front + np.array([c * off[0] + sn * off[2], 0.0, -sn * off[0] + c * off[2]])
    P[:, 27], P[:, 28] = front + drift + sink, back + drift + sink
    P[:, 25], P[:, 27] = _two_bone(P[:, 23], P[:, 27], THIGH, SHIN, pelvis_face + 0.2 * UP)
    P[:, 26], P[:, 28] = _two_bone(P[:, 24], P[:, 28], THIGH, SHIN, pelvis_face + 0.2 * UP)
    toe_l, toe_r = np.array([0.55, 0.0, 0.83]), np.array([0.95, 0.0, 0.31])
    for ankle, heel, toe, d in ((27, 29, 31, toe_l), (28, 30, 32, toe_r)):
        P[:, heel] = P[:, ankle] - 0.05 * UP - 0.06 * d
        P[:, toe] = P[:, ankle] - 0.06 * UP + 0.13 * d
    return P


@dataclass
class Planted:
    """The model the MOCK swings are drawn from."""

    basis: Basis
    mu: np.ndarray  # (d,)
    B: np.ndarray  # (d, 3) one column per knob, one standard deviation each
    torso_m: float = TORSO_M
    height_m: float = HEIGHT_M
    hand: str = "R"

    def weights(self, z: np.ndarray) -> np.ndarray:
        return self.mu + np.asarray(z, dtype=float) @ self.B.T

    def clean(self, w: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """(frames, 35, 3): the swing with no pose noise, the uncovered joints riding on the covered ones."""
        P = body.to_joints(body.rebuild(self.basis, w, tau), self.torso_m)
        ref = kinematic(tau)
        for child, parent in body.parents(self.hand).items():
            if child < 33:
                P[:, child] = P[:, parent] + (ref[:, child] - ref[:, parent])
        return P


def planted(basis: Basis | None = None) -> Planted:
    """mu from the middle swing, B from each knob moved half a standard deviation either way."""
    basis = basis or Basis()
    fine = grid(960.0, basis.tau_min, basis.tau_max)

    def weights(**knob: float) -> np.ndarray:
        pts = body.to_points(body.hip_centred(kinematic(fine, **knob)), TORSO_M)
        return basis.fit(fine, pts.reshape(len(fine), -1)).T.reshape(-1)

    mu = weights()
    cols = [weights(**{k: 0.5}) - weights(**{k: -0.5}) for k in KNOBS]
    return Planted(basis, mu, np.stack(cols, axis=1))


def frame_times(rng: np.random.Generator, thinned: bool = True, basis: Basis | None = None) -> tuple[np.ndarray, float]:
    """(a hit's frame times on the clip's clock, its contact time): contact falls between two frames."""
    basis = basis or Basis()
    t_hit = 2.0 + float(rng.uniform(0.0, 1.0 / RATE_HZ))
    t = np.arange(0, int(4.0 * RATE_HZ)) / RATE_HZ
    keep = np.flatnonzero((t >= t_hit + basis.tau_min) & (t <= t_hit + basis.tau_max))
    if thinned:
        plan = pose_plan(t, t_hit, follow_s=basis.tau_max)
        keep = np.intersect1d(keep, plan)
    return t[keep], t_hit


def frame_times_like(t: np.ndarray, t_hit: float, basis: Basis | None = None) -> np.ndarray:
    """The times, out of t, that measure.build would keep for a hit at t_hit: every frame near contact, every 4th
    outside (measure.body.pose_plan), cut to the window."""
    basis = basis or Basis()
    t = np.asarray(t, dtype=float)
    return t[pose_plan(t, t_hit, follow_s=basis.tau_max)]


def mock_swing(model: Planted, z: np.ndarray, rng: np.random.Generator, hit_id: str, thinned: bool = True,
               noise_m: float = NOISE_M) -> dict[str, Any]:
    """One MOCK swing file (a dict in measure/hit_files.py's format) for latent place z."""
    t, t_hit = frame_times(rng, thinned, model.basis)
    P = model.clean(model.weights(z), t - t_hit)[:, :33]
    P = P + rng.normal(0.0, noise_m, P.shape)
    return swing_record(hit_id, t, P, t_contact_s=t_hit, fps=RATE_HZ, hand=model.hand, axes="y-up",
                        before_s=-model.basis.tau_min + 1e-6, after_s=model.basis.tau_max + 1e-6,
                        metadata={"label": MOCK, "synthetic": True, "report_only": True,
                                  "note": "MOCK: a made-up swing from ghostgen.synthetic, for checks only"})


def mock_swings(model: Planted, n: int, seed: int, thinned: bool = True, noise_m: float = NOISE_M,
                prefix: str = "mock") -> tuple[list[dict[str, Any]], np.ndarray]:
    """(n MOCK swing files, their latent places (n, 3)). The same seed gives the same swings."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, RANK))
    return [mock_swing(model, z[i], rng, f"{prefix}-{i + 1:04d}", thinned, noise_m) for i in range(n)], z
