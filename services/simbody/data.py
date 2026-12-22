"""Real batting swings (OpenBiomechanics) turned into launch states. Report only.

Owner: aryan. The data is CC BY-NC-SA with a commercial exclusion: research only, never copied into this repo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLIT_SEED = 20261222
N_DEV = 33
LAUNCH_RATE = 150.0  # deg/s of torso turn that marks the start of the swing
GRID = 0.01
BODY = ("hip", "sho", "arm", "rad", "bat")


@dataclass
class Swing:
    key: str
    user: int
    speed: float  # measured peak bat speed, mph
    mass: float
    height: float
    bat_mass: float
    bat_len: float
    state: np.ndarray  # hip, shoulder, arm, bat (rad), hand radius (m) at launch: order BODY
    rate: np.ndarray
    path: np.ndarray  # (n, 5) every GRID seconds from launch to contact
    contact: np.ndarray  # state at contact
    t_contact: float
    tilt: float  # angle between the swing plane and the floor, rad
    ss_radius: float  # hand to sweet spot, m
    height_c: float  # sweet spot height at contact, a stand-in for pitch height
    depth_c: float  # how far in front of the hips the contact was


def split_users(users) -> tuple[list[int], list[int]]:
    """33 players to build on, the rest locked for one final test."""
    u = np.sort(np.unique(np.asarray(users)))
    np.random.default_rng(SPLIT_SEED).shuffle(u)
    return sorted(int(x) for x in u[:N_DEV]), sorted(int(x) for x in u[N_DEV:])


def _angle(a, e1, e2):
    return np.unwrap(np.arctan2(a @ e2, a @ e1))


def plane_basis(hand, tip):
    """Best-fit swing plane of the hand and sweet spot over the last part of the swing."""
    pts = np.vstack([hand - hand.mean(0), tip - tip.mean(0)])
    n = np.linalg.svd(pts, full_matrices=False)[2][2]
    n = n if n[2] > 0 else -n
    e1 = np.array([1.0, 0, 0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def swing_from_marks(t, marks, contact, left):
    """marks: name -> (n, 3). Returns the reduced swing or None when it cannot be read."""
    flip = np.array([1.0, -1.0, 1.0]) if left else np.ones(3)
    v = {k: a * flip for k, a in marks.items()}
    lead, rear = ("right", "left") if left else ("left", "right")
    ls, rs = ("rsjc", "lsjc") if left else ("lsjc", "rsjc")
    keep = (t >= contact - 0.35) & (t <= contact + 1e-6)
    if keep.sum() < 60 or any(np.isnan(a[keep]).any() for a in v.values()):
        return None
    t = t[keep]
    v = {k: a[keep] for k, a in v.items()}
    mid = (v[ls] + v[rs]) / 2
    hand, tip = v["blast_hand"], v["sweet_spot"]
    late = t >= contact - 0.09
    e1, e2, n = plane_basis(hand[late], tip[late])
    x, y = np.eye(3)[0], np.eye(3)[1]
    arm = hand - mid
    arm = arm - np.outer(arm @ n, n)
    q = np.column_stack([_angle(v[f"{lead}_hip"] - v[f"{rear}_hip"], x, y), _angle(v[ls] - v[rs], x, y),
                         _angle(arm, e1, e2), np.linalg.norm(arm, axis=1), _angle(tip - hand, e1, e2)])
    end = np.array([1.6, 1.7, -0.4, 0.0, 4.8])
    for j in (0, 1, 2, 4):  # same turn count for everyone
        q[:, j] += 2 * np.pi * np.round((end[j] - q[-1, j]) / (2 * np.pi))
    dq = np.gradient(q, t, axis=0)
    slow = np.flatnonzero(np.degrees(dq[:, 1]) < LAUNCH_RATE)
    if len(slow) == 0 or slow[-1] >= len(t) - 15:
        return None
    i = slow[-1] + 1
    grid = np.arange(t[i], t[-1] + 1e-9, GRID)
    path = np.column_stack([np.interp(grid, t, q[:, j]) for j in range(5)])
    hips = (v["left_hip"] + v["right_hip"]) / 2
    return dict(state=q[i], rate=dq[i], path=path, contact=q[-1], t_contact=float(t[-1] - t[i]),
                tilt=float(np.arccos(n[2])), ss_radius=float(np.median(np.linalg.norm(tip - hand, axis=1))),
                height_c=float(tip[-1, 2]), depth_c=float(tip[-1, 0] - hips[-1, 0]))


def load(root: Path, full_sig: Path, part: str) -> list[Swing]:
    """part 'dev' or 'test'. The test players are read once, after the plan is committed."""
    import pandas as pd

    meta = pd.read_csv(root / "baseball_hitting/data/metadata.csv")
    dev, test = split_users(meta.user)
    want = {"dev": dev, "test": test}[part]
    meta = meta[meta.user.isin(want)].set_index("session_swing")
    names = ["blast_hand", "sweet_spot", "left_hip", "right_hip", "lsjc", "rsjc"]
    cols = ["session_swing", "time", "contact_time"] + [f"{n}_{c}" for n in names for c in "xyz"]
    marks = pd.read_csv(full_sig / "landmarks.csv", usecols=cols)
    out = []
    for key, d in marks[marks.session_swing.isin(meta.index)].groupby("session_swing"):
        m = meta.loc[key]
        if not np.isfinite(m.bat_speed_mph_max_x):
            continue
        r = swing_from_marks(d.time.to_numpy(), {n: d[[f"{n}_{c}" for c in "xyz"]].to_numpy() for n in names},
                             float(d.contact_time.iloc[0]), m.hitter_side == "L")
        if r is None:
            continue
        out.append(Swing(key=key, user=int(m.user), speed=float(m.bat_speed_mph_max_x),
                         mass=m.session_mass_lbs * 0.4536, height=m.session_height_in * 0.0254,
                         bat_mass=m.bat_weight_oz * 0.02835, bat_len=m.bat_length_in * 0.0254, **r))
    return out
