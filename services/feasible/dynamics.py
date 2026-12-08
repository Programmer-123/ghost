"""Simple inverse dynamics: a planar four-link arm on a turning trunk, and the same model run forwards. Owner: aryan.

The model (ASSUMED): the trunk turns about the vertical, and the upper arm, the forearm and the hand with the racket
swing in one plane on top of it. Link 1 is the trunk, from the spine to the hitting shoulder; its own mass sits on
the spine, so it adds only its turning inertia. The generalised coordinates are the joint angles

    q = (shoulder turn, 180 - shoulder angle, 180 - elbow angle, 180 - wrist angle)   (radians)

and the absolute link angles are theta_k = q_1 + ... + q_k. For a planar chain the equations of motion are

    Q_k = sum_l A_kl [cos(theta_k - theta_l) theta''_l + sin(theta_k - theta_l) theta'_l^2],
    A_kl = sum_i m_i a_ik a_il + I_k delta_kl,   a_ik = L_k (k < i), c_i (k = i), 0 (k > i),

with c_i the distance of link i's centre of mass from its proximal joint and I_k its inertia about that centre. The
joint torque is tau_j = Q_j + ... + Q_4 (each joint drives every link beyond it) and the joint power is
P_j = tau_j q'_j. Gravity is left out (the swing plane is taken as level). Masses and inertias are ASSUMED from
de Leva 1996 (core.ANTHRO) and the racket from core.RACKET; only the lengths are measured from the swing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from feasible.core import ANTHRO, CHAIN, RACKET, TRUNK_LENGTH_SHARE, FeasibleError
from physics.skeleton import ARM, L_HIP, L_SH, R_HIP, R_SH, mid

N_LINKS = 4


@dataclass(frozen=True)
class Segments:
    """The chain's lengths (measured), masses and inertias (ASSUMED)."""

    lengths: np.ndarray  # (4,) m: trunk lever (spine to shoulder), upper arm, forearm, hand (wrist to index)
    mass: np.ndarray  # (4,) kg; the trunk's is 0 here because its mass sits on the spine
    com: np.ndarray  # (4,) m from the proximal joint
    inertia: np.ndarray  # (4,) kg m^2 about the link's own centre of mass (link 1: about the spine)
    A: np.ndarray  # (4, 4) the constant matrix of the equations of motion


def _median_length(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = np.linalg.norm(b - a, axis=-1)
    d = d[np.isfinite(d)]
    if not len(d):
        raise FeasibleError("a segment of the hitting arm or the trunk is never visible, so no power can be worked out")
    return float(np.median(d))


def build(lengths: np.ndarray, trunk_m: float, mass_kg: float) -> Segments:
    """Segments from the four link lengths, the trunk's length and the body mass (ASSUMED shares, de Leva 1996)."""
    L = np.asarray(lengths, dtype=float)
    if L.shape != (N_LINKS,) or not np.all(np.isfinite(L)) or np.any(L <= 0) or not trunk_m > 0:
        raise FeasibleError(f"segment lengths must be four positive numbers and a positive trunk, got {L}, {trunk_m}")
    if not (np.isfinite(mass_kg) and 20.0 <= mass_kg <= 250.0):
        raise FeasibleError(f"body mass must be between 20 and 250 kg, got {mass_kg}")
    ua, fa, hd = ANTHRO["upper_arm"], ANTHRO["forearm"], ANTHRO["hand"]
    m_t = ANTHRO["trunk"]["mass"] * mass_kg
    I_trunk = m_t * (ANTHRO["trunk"]["r"] * TRUNK_LENGTH_SHARE * trunk_m) ** 2
    m2, c2, I2 = ua["mass"] * mass_kg, ua["com"] * L[1], ua["mass"] * mass_kg * (ua["r"] * L[1]) ** 2
    m3, c3, I3 = fa["mass"] * mass_kg, fa["com"] * L[2], fa["mass"] * mass_kg * (fa["r"] * L[2]) ** 2
    mh, ch, Ih = hd["mass"] * mass_kg, hd["com"] * L[3], hd["mass"] * mass_kg * (hd["r"] * L[3]) ** 2
    mr, cr = RACKET["mass_kg"], RACKET["com_m"]
    Ir = mr * RACKET["length_m"] ** 2 / 12.0  # ASSUMED: a uniform rod about its centre
    m4 = mh + mr
    c4 = (mh * ch + mr * cr) / m4
    I4 = Ih + mh * (ch - c4) ** 2 + Ir + mr * (cr - c4) ** 2
    return from_params(L, np.array([0.0, m2, m3, m4]), np.array([0.0, c2, c3, c4]), np.array([I_trunk, I2, I3, I4]))


def from_params(lengths: np.ndarray, mass: np.ndarray, com: np.ndarray, inertia: np.ndarray) -> Segments:
    """Segments from each link's length, mass, centre of mass (from its proximal joint) and inertia (about it)."""
    L, m, c, I = (np.asarray(x, dtype=float) for x in (lengths, mass, com, inertia))
    if any(x.shape != (N_LINKS,) for x in (L, m, c, I)):
        raise FeasibleError(f"each of lengths, mass, com and inertia must hold {N_LINKS} numbers")
    a = np.zeros((N_LINKS, N_LINKS))  # a[i, k]: lever of link i's centre of mass about joint k's link
    for i in range(N_LINKS):
        for k in range(i):
            a[i, k] = L[k]
        a[i, i] = c[i]
    A = np.einsum("i,ik,il->kl", m, a, a) + np.diag(I)
    return Segments(lengths=L, mass=m, com=c, inertia=I, A=A)


def segments(P: np.ndarray, hand: str, mass_kg: float) -> Segments:
    """The chain of one swing: lengths are the swing's own median lengths. P: (frames, 35, 3)."""
    j = ARM[hand]
    sh_centre, hips = mid(P, L_SH, R_SH), mid(P, L_HIP, R_HIP)
    lengths = np.array([_median_length(P, sh_centre, P[:, j["sh"]]), _median_length(P, P[:, j["sh"]], P[:, j["el"]]),
                        _median_length(P, P[:, j["el"]], P[:, j["wr"]]),
                        _median_length(P, P[:, j["wr"]], P[:, j["index"]])])
    return build(lengths, _median_length(P, hips, sh_centre), mass_kg)


def to_q(angle: dict[str, np.ndarray]) -> np.ndarray:
    """(frames, 4) joint coordinates in radians from the chain's angles in degrees (signals.joint_angles)."""
    turn = np.radians(np.asarray(angle["shoulder_turn"], dtype=float))
    rest = [np.pi - np.radians(np.asarray(angle[k], dtype=float)) for k in CHAIN[1:]]
    return np.stack([turn, *rest], axis=-1)


def to_q_rate(rate: dict[str, np.ndarray]) -> np.ndarray:
    """Rates (speed or acceleration) of the chain's angles in degrees per second (or s^2) into q's rates."""
    turn = np.radians(np.asarray(rate["shoulder_turn"], dtype=float))
    rest = [-np.radians(np.asarray(rate[k], dtype=float)) for k in CHAIN[1:]]
    return np.stack([turn, *rest], axis=-1)


def from_q(q: np.ndarray) -> dict[str, np.ndarray]:
    """The chain's angles in degrees from q in radians (the inverse of to_q)."""
    return {"shoulder_turn": np.degrees(q[..., 0]), **{k: 180.0 - np.degrees(q[..., i + 1])
                                                         for i, k in enumerate(CHAIN[1:])}}


def generalised_forces(seg: Segments, th: np.ndarray, thd: np.ndarray, thdd: np.ndarray) -> np.ndarray:
    """(frames, 4) Q_k for absolute angles th (frames, 4) and their rates."""
    diff = th[:, :, None] - th[:, None, :]
    return (np.einsum("kl,nkl,nl->nk", seg.A, np.cos(diff), thdd)
            + np.einsum("kl,nkl,nl->nk", seg.A, np.sin(diff), thd ** 2))


def inverse(seg: Segments, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
    """(frames, 4) joint torques (N m) from the joint coordinates and their rates."""
    th, thd, thdd = (np.cumsum(x, axis=-1) for x in (q, qd, qdd))
    Q = generalised_forces(seg, th, thd, thdd)
    return np.cumsum(Q[:, ::-1], axis=-1)[:, ::-1]


def joint_powers(seg: Segments, angle: dict[str, np.ndarray], speed: dict[str, np.ndarray],
                 accel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """chain joint -> (frames,) power in watts, tau_j q'_j."""
    q, qd, qdd = to_q(angle), to_q_rate(speed), to_q_rate(accel)
    tau = inverse(seg, q, qd, qdd)
    P = tau * qd
    return {k: P[:, i] for i, k in enumerate(CHAIN)}


def forward(seg: Segments, q0: np.ndarray, qd0: np.ndarray, torque: Callable[[float], np.ndarray],
            t_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the chain from (q0, qd0) under joint torques torque(t) (4,). Returns q and qd at t_eval."""
    T_inv_T = np.eye(N_LINKS) - np.eye(N_LINKS, k=1)  # Q = T^-T tau: Q_k = tau_k - tau_(k+1)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        th, thd = y[:N_LINKS], y[N_LINKS:]
        diff = th[:, None] - th[None, :]
        M = seg.A * np.cos(diff)
        h = (seg.A * np.sin(diff)) @ (thd ** 2)
        thdd = np.linalg.solve(M, T_inv_T @ torque(t) - h)
        return np.concatenate([thd, thdd])

    y0 = np.concatenate([np.cumsum(q0), np.cumsum(qd0)])
    sol = solve_ivp(rhs, (float(t_eval[0]), float(t_eval[-1])), y0, t_eval=t_eval, rtol=1e-9, atol=1e-11,
                    max_step=1e-3)
    if not sol.success:
        raise FeasibleError(f"the forward simulation failed: {sol.message}")
    th, thd = sol.y[:N_LINKS].T, sol.y[N_LINKS:].T
    q = np.diff(th, axis=1, prepend=0.0)
    qd = np.diff(thd, axis=1, prepend=0.0)
    return q, qd


__all__ = ["N_LINKS", "Segments", "build", "forward", "from_params", "from_q", "generalised_forces", "inverse",
           "joint_powers",
           "segments", "to_q", "to_q_rate"]
