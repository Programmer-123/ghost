"""MOCK players, their swings and the planted ghosts. Every number made here is MOCK. Owner: aryan.

A MOCK player is seven joint motions plus the pelvis's turn. Each motion is a minimum-jerk move from a start angle
by an amount over a duration (theta = start + amount * (10 s^3 - 15 s^4 + 6 s^5), s the share of the move done).
A swing draws every motion near the player's own (ASSUMED sizes in SWING_SPREAD), and forward kinematics builds the
repo's skeleton array (35 points, hip-centred, y up, facing +z, metres) so that each hinge angle the repo measures
equals the motion's angle exactly. The planted envelope is the extremes of PLANTED_DRAWS noise-free swings.

Worlds (registered before any result): "planted", every swing's effort spread evenly near the top of the player's
capacity; "mismatch" (a REPORT), a player who reaches their capacity only in rare efforts, so the envelope's shape
differs from the one the verdict world plants.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from feasible.core import JOINTS, NOISE_DEPTH_FACTOR, NOISE_M, FeasibleError
from physics.skeleton import (L_ANKLE, L_EL, L_FOOT, L_HEEL, L_HIP, L_INDEX, L_KNEE, L_PINKY, L_SH, L_THUMB, L_WR,
                              N_POINTS, R_ANKLE, R_EL, R_FOOT, R_HEEL, R_HIP, R_INDEX, R_KNEE, R_PINKY, R_SH, R_THUMB,
                              R_WR, RACKET_THROAT, RACKET_TIP)

FPS = 240.0
T_START, T_END = -0.45, 0.25  # s from contact
MOTIONS = ("pelvis",) + JOINTS
# ASSUMED: one MOCK player's own motions, (start deg, amount deg, start time s, duration s). The shoulder turn is the
# shoulder line's heading; the pelvis is the hip line's heading (no limit is checked on it).
BASE = {
    "pelvis": (-40.0, 50.0, -0.32, 0.30),
    "knee": (140.0, 15.0, -0.25, 0.25),
    "hip": (150.0, 15.0, -0.25, 0.25),
    "trunk": (20.0, 10.0, -0.18, 0.25),
    "shoulder_turn": (-75.0, 90.0, -0.25, 0.35),
    "shoulder": (35.0, 40.0, -0.15, 0.25),
    "elbow": (95.0, 65.0, -0.10, 0.16),
    "wrist": (120.0, 45.0, -0.05, 0.10),
}
BODY = {"hip_half": 0.09, "spine": 0.50, "sh_half": 0.19, "upper_arm": 0.29, "forearm": 0.26, "hand": 0.09,
        "thigh": 0.44, "shank": 0.42}  # ASSUMED, metres
PLAYER_SPREAD = {"start_deg": 5.0, "amount": 0.15, "duration": 0.15, "time_s": 0.01, "height": 0.10}  # ASSUMED
SWING_SPREAD = {"effort": (0.92, 1.0), "amount": (0.85, 1.0), "duration": (1.0, 1.15), "start_deg": 4.0,
                "time_s": 0.008}  # ASSUMED, the planted world
MISMATCH_EFFORT = (0.80, 0.20, 0.6, 3.0)  # effort = 0.80 + 0.20 * Beta(0.6, 3): rare full efforts (ASSUMED)
PLANTED_DRAWS = 300
RACKET_THROAT_M, RACKET_TIP_M = 0.20, 0.68
# Left and right partners among the 33 MediaPipe points, for the left-handed mirror.
SWAP = list(range(33))
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(k, k + 1) for k in range(11, 33, 2)]:
    SWAP[_a], SWAP[_b] = _b, _a


@dataclass(frozen=True)
class Motion:
    start: float  # deg
    amount: float  # deg
    t0: float  # s from contact
    duration: float  # s

    def at(self, t: np.ndarray) -> np.ndarray:
        s = np.clip((t - self.t0) / self.duration, 0.0, 1.0)
        return self.start + self.amount * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


@dataclass(frozen=True)
class Player:
    motions: dict[str, Motion]
    body: dict[str, float]
    world: str = "planted"


def draw_player(rng: np.random.Generator, world: str = "planted") -> Player:
    if world not in ("planted", "mismatch"):
        raise FeasibleError(f"world must be planted or mismatch, got {world!r}")
    sp = PLAYER_SPREAD
    motions = {}
    for k, (start, amount, t0, dur) in BASE.items():
        motions[k] = Motion(start + rng.uniform(-sp["start_deg"], sp["start_deg"]),
                            amount * rng.uniform(1 - sp["amount"], 1 + sp["amount"]),
                            t0 + rng.uniform(-sp["time_s"], sp["time_s"]),
                            dur * rng.uniform(1 - sp["duration"], 1 + sp["duration"]))
    h = rng.uniform(1 - sp["height"], 1 + sp["height"])
    return Player(motions=motions, body={k: v * h for k, v in BODY.items()}, world=world)


def draw_swing(player: Player, rng: np.random.Generator) -> dict[str, Motion]:
    """One normal swing's motions."""
    s = SWING_SPREAD
    if player.world == "mismatch":
        lo, span, a, b = MISMATCH_EFFORT
        effort = lo + span * rng.beta(a, b)
    else:
        effort = rng.uniform(*s["effort"])
    out = {}
    for k, m in player.motions.items():
        out[k] = Motion(m.start + rng.uniform(-s["start_deg"], s["start_deg"]),
                        m.amount * rng.uniform(*s["amount"]),
                        m.t0 + rng.uniform(-s["time_s"], s["time_s"]),
                        m.duration * rng.uniform(*s["duration"]) / effort)
    return out


def times() -> tuple[np.ndarray, int]:
    n = int(round((T_END - T_START) * FPS)) + 1
    t = T_START + np.arange(n) / FPS
    return t, int(round(-T_START * FPS))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _perp(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The unit part of v at right angles to the unit vector u (row by row)."""
    return _unit(v - np.sum(v * u, axis=-1, keepdims=True) * u)


def _place(origin: np.ndarray, toward: np.ndarray, side: np.ndarray, angle_deg: np.ndarray,
           length: float) -> np.ndarray:
    """origin + length * (cos(angle) toward + sin(angle) side): the inside angle at origin between toward and the
    new segment is exactly angle_deg."""
    a = np.radians(angle_deg)[:, None]
    return origin + length * (np.cos(a) * toward + np.sin(a) * side)


def skeleton(angles: dict[str, np.ndarray], body: dict[str, float]) -> np.ndarray:
    """(frames, 35, 3) right-handed skeleton whose measured hinge angles equal `angles` (deg). Hip-centred, y up,
    facing +z (physics/skeleton.py). angles holds every name in MOTIONS, the headings as absolute headings."""
    n = len(angles["knee"])
    P = np.zeros((n, N_POINTS, 3))
    y = np.array([0.0, 1.0, 0.0])

    def lat(psi: np.ndarray) -> np.ndarray:  # towards the player's left
        r = np.radians(psi)
        return np.stack([np.cos(r), np.zeros_like(r), -np.sin(r)], axis=-1)

    def fwd(psi: np.ndarray) -> np.ndarray:
        r = np.radians(psi)
        return np.stack([np.sin(r), np.zeros_like(r), np.cos(r)], axis=-1)

    b = body
    psi_p, psi_s = angles["pelvis"], angles["shoulder_turn"]
    lp, fp, ls, fs = lat(psi_p), fwd(psi_p), lat(psi_s), fwd(psi_s)
    P[:, L_HIP], P[:, R_HIP] = b["hip_half"] * lp, -b["hip_half"] * lp
    lean = np.radians(angles["trunk"])[:, None]
    spine = np.cos(lean) * y + np.sin(lean) * fs
    S = b["spine"] * spine
    P[:, L_SH], P[:, R_SH] = S + b["sh_half"] * ls, S - b["sh_half"] * ls
    nose = S + 0.20 * spine + 0.09 * fs
    P[:, 0] = nose
    for k, (dx, dy) in {1: (0.02, 0.03), 2: (0.03, 0.03), 3: (0.04, 0.03), 7: (0.07, 0.0), 9: (0.02, -0.03)}.items():
        P[:, k] = nose + dx * ls + dy * y
        P[:, SWAP[k]] = nose - dx * ls + dy * y
    # The hitting (right) arm.
    down = _unit(P[:, R_HIP] - P[:, R_SH])
    n_arm = _perp(-0.766 * ls + 0.643 * fs, down)
    P[:, R_EL] = _place(P[:, R_SH], down, n_arm, angles["shoulder"], b["upper_arm"])
    u_es = _unit(P[:, R_SH] - P[:, R_EL])
    P[:, R_WR] = _place(P[:, R_EL], u_es, _perp(fs + 0.3 * y, u_es), angles["elbow"], b["forearm"])
    u_we = _unit(P[:, R_EL] - P[:, R_WR])
    P[:, R_INDEX] = _place(P[:, R_WR], u_we, _perp(fs - 0.5 * ls + 0.2 * y, u_we), angles["wrist"], b["hand"])
    hand_dir = _unit(P[:, R_INDEX] - P[:, R_WR])
    side = _unit(np.cross(hand_dir, u_we))
    P[:, R_PINKY] = P[:, R_WR] + 0.9 * b["hand"] * hand_dir - 0.02 * side
    P[:, R_THUMB] = P[:, R_WR] + 0.6 * b["hand"] * hand_dir + 0.03 * side
    P[:, RACKET_THROAT] = P[:, R_WR] + RACKET_THROAT_M * hand_dir
    P[:, RACKET_TIP] = P[:, R_WR] + RACKET_TIP_M * hand_dir
    # The free (left) arm rides with the shoulders.
    P[:, L_EL] = P[:, L_SH] + 0.28 * _unit(-0.85 * y + 0.4 * ls + 0.35 * fs)
    P[:, L_WR] = P[:, L_EL] + 0.25 * _unit(0.6 * fs - 0.3 * ls - 0.2 * y)
    P[:, L_INDEX] = P[:, L_WR] + 0.09 * _unit(0.6 * fs - 0.3 * ls - 0.3 * y)
    P[:, L_PINKY] = P[:, L_INDEX] + 0.02 * ls
    P[:, L_THUMB] = P[:, L_INDEX] - 0.03 * ls
    # The front (left) leg.
    u_hs = _unit(P[:, L_SH] - P[:, L_HIP])
    P[:, L_KNEE] = _place(P[:, L_HIP], u_hs, _perp(fp, u_hs), angles["hip"], b["thigh"])
    u_kh = _unit(P[:, L_HIP] - P[:, L_KNEE])
    P[:, L_ANKLE] = _place(P[:, L_KNEE], u_kh, _perp(-fp, u_kh), angles["knee"], b["shank"])
    P[:, L_HEEL] = P[:, L_ANKLE] - 0.05 * fp - 0.04 * y
    P[:, L_FOOT] = P[:, L_ANKLE] + 0.15 * fp - 0.06 * y
    # The back (right) leg rides with the pelvis.
    P[:, R_KNEE] = P[:, R_HIP] + b["thigh"] * _unit(-y - 0.25 * fp)
    P[:, R_ANKLE] = P[:, R_KNEE] + b["shank"] * _unit(-y - 0.15 * fp)
    P[:, R_HEEL] = P[:, R_ANKLE] - 0.05 * fp - 0.04 * y
    P[:, R_FOOT] = P[:, R_ANKLE] + 0.15 * fp - 0.06 * y
    return P


def angles_of(motions: dict[str, Motion], t: np.ndarray) -> dict[str, np.ndarray]:
    return {k: motions[k].at(t) for k in MOTIONS}


def swing_array(motions: dict[str, Motion], body: dict[str, float]) -> tuple[np.ndarray, int]:
    """(P, contact frame) of one noise-free swing."""
    t, contact = times()
    return skeleton(angles_of(motions, t), body), contact


def add_noise(P: np.ndarray, rng: np.random.Generator, noise_m: float = NOISE_M,
              depth_factor: float = NOISE_DEPTH_FACTOR) -> np.ndarray:
    """P plus ASSUMED joint noise: noise_m a coordinate a frame, depth_factor times larger along z (the depth)."""
    sd = np.array([noise_m, noise_m, noise_m * depth_factor])
    return P + rng.normal(0.0, 1.0, P.shape) * sd


def to_swing(P: np.ndarray, contact: int, hit_id: str, hand: str = "R", fps: float = FPS) -> dict:
    """A Swing dict (lib/ghost/types.ts) for physics.ghost.apply_fix, labelled MOCK."""
    frames = [{"t": float(i / fps), "joints": P[i, :33].tolist(), "racketTip": P[i, RACKET_TIP].tolist(),
               "racketThroat": P[i, RACKET_THROAT].tolist()} for i in range(len(P))]
    return {"id": hit_id, "fps": fps, "fpsReal": fps, "contactFrame": int(contact), "frames": frames,
            "metadata": {"hand": hand, "label": "MOCK", "synthetic": True}}


def mirror_array(P: np.ndarray) -> np.ndarray:
    """The left-handed mirror: every point's x negated and each left point swapped with its right partner."""
    Q = P.copy()
    Q[:, :33] = P[:, SWAP]
    Q[..., 0] *= -1.0
    return Q


def scaled(motions: dict[str, Motion], joint: str, mode: str, k: float) -> dict[str, Motion]:
    """The motions with one joint pushed: "amount" multiplies its amount by k, "speed" divides its duration by k."""
    m = motions[joint]
    if mode == "amount":
        new = replace(m, amount=m.amount * k)
    elif mode == "speed":
        new = replace(m, duration=m.duration / k)
    else:
        raise FeasibleError(f"mode must be amount or speed, got {mode!r}")
    return {**motions, joint: new}


# F4's planted rigid-chain swing (ASSUMED sizes): each joint gets a push then an equal brake, a Gaussian of width w
# (s) at time t (s from contact) and the same Gaussian 2.5 w later with the opposite sign. Amplitudes in N m.
CHAIN_PUSH = {"shoulder_turn": ((20.0, 40.0), -0.14, 0.040), "shoulder": ((-8.0, -3.0), -0.10, 0.030),
              "elbow": ((-12.0, -6.0), -0.07, 0.025), "wrist": ((-1.0, -0.3), -0.04, 0.020)}
CHAIN_START_DEG = {"shoulder_turn": -45.0, "shoulder": 40.0, "elbow": 90.0, "wrist": 105.0}
CHAIN_RANGE_DEG = (10.0, 170.0)  # a run whose arm angles leave this range in the window is drawn again
CHAIN_DENSE = 10  # the forward model is sampled this many times finer than the 240 fps frames


def chain_torque(amps: np.ndarray, centres: np.ndarray, widths: np.ndarray):
    """torque(t) -> (4,) N m for the planted push-and-brake pulses."""
    def torque(t: float) -> np.ndarray:
        g1 = np.exp(-0.5 * ((t - centres) / widths) ** 2)
        g2 = np.exp(-0.5 * ((t - centres - 2.5 * widths) / widths) ** 2)
        return amps * (g1 - g2)
    return torque


def planted_chain(player: Player, rng: np.random.Generator, mass_kg: float, tries: int = 20):
    """One planted rigid-chain swing for F4: (P at 240 fps, contact, true peak power per chain joint in the window,
    tries used). The chain is the package's own model (dynamics.py) on the player's segment lengths, run forwards
    under planted torques; the other joints follow one of the player's normal swings."""
    from feasible import dynamics  # local: dynamics is only needed here
    from feasible.core import CHAIN, WINDOW_MS

    b = player.body
    seg = dynamics.build(np.array([b["sh_half"], b["upper_arm"], b["forearm"], b["hand"]]), b["spine"], mass_kg)
    t, contact = times()
    dense = np.linspace(t[0], t[-1], (len(t) - 1) * CHAIN_DENSE + 1)
    win = (dense >= -WINDOW_MS[0] / 1000.0 - 1e-9) & (dense <= WINDOW_MS[1] / 1000.0 + 1e-9)
    q0 = np.radians([CHAIN_START_DEG["shoulder_turn"]] + [180.0 - CHAIN_START_DEG[k] for k in CHAIN[1:]])
    for attempt in range(1, tries + 1):
        amps = np.array([rng.uniform(*CHAIN_PUSH[k][0]) for k in CHAIN])
        centres = np.array([CHAIN_PUSH[k][1] + rng.uniform(-0.01, 0.01) for k in CHAIN])
        widths = np.array([CHAIN_PUSH[k][2] for k in CHAIN])
        torque = chain_torque(amps, centres, widths)
        q, qd = dynamics.forward(seg, q0, np.zeros(4), torque, dense)
        ang = dynamics.from_q(q[::CHAIN_DENSE])
        twin = (t >= -WINDOW_MS[0] / 1000.0 - 1e-9) & (t <= WINDOW_MS[1] / 1000.0 + 1e-9)
        if not all(CHAIN_RANGE_DEG[0] < ang[k][twin].min() and ang[k][twin].max() < CHAIN_RANGE_DEG[1]
                   for k in CHAIN[1:]):
            continue
        tau = np.stack([torque(x) for x in dense])
        true_peak = np.abs(tau * qd)[win].max(axis=0)
        angles = angles_of(draw_swing(player, rng), t)
        angles.update(ang)
        return skeleton(angles, b), contact, dict(zip(CHAIN, true_peak.tolist())), attempt
    raise FeasibleError(f"no planted chain swing stayed inside {CHAIN_RANGE_DEG} deg in {tries} tries")


__all__ = ["BASE", "BODY", "CHAIN_PUSH", "CHAIN_RANGE_DEG", "CHAIN_START_DEG", "FPS", "MISMATCH_EFFORT", "MOTIONS",
           "Motion", "PLANTED_DRAWS", "PLAYER_SPREAD", "Player", "SWAP", "SWING_SPREAD", "add_noise", "angles_of",
           "chain_torque", "draw_player", "draw_swing", "mirror_array", "planted_chain", "scaled", "skeleton",
           "swing_array", "times", "to_swing"]
