"""The planar pushing task: a disc pusher slides a square box to a goal pose, in pure numpy. Owner: aryan.

Physics (quasi-static with damped sliding, fixed dt, every episode in a batch at once):

1. The box first coasts: it keeps `coast` times last step's motion (a crude stand-in for momentum, so a fast push
   makes the box slide on after the pusher stops).
2. The pusher moves by its commanded velocity (capped at v_max) times dt.
3. If the pusher disc now overlaps the box, the box is pushed out along the contact normal u. With a frictionless
   contact and the ellipsoidal limit surface (Lynch and Mason), the box's twist is proportional to (u, m / c^2),
   where m = r x u is the moment of the push about the box centre and c is the limit-surface length. The size k is
   set so the contact point moves out by the overlap d:  k = d / (1 + m^2 / c^2),  translation k u,  turn k m / c^2.
   So a push through the centre slides the box straight; an off-centre push also turns it.

Success: at the end, the box centre is within tol_pos of the goal and its heading within tol_angle.
A state is (pusher x, y, box x, y, heading). An action is the pusher's velocity (vx, vy) in world axes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from teachloop.params import TaskParams


@dataclass
class Batch:
    """B episodes at one instant: pusher (B, 2), box (B, 3) as x, y, heading, box motion last step (B, 3)."""

    pusher: np.ndarray
    box: np.ndarray
    motion: np.ndarray


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rot(theta: np.ndarray) -> np.ndarray:
    """(B, 2, 2) rotation matrices, box frame to world."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def to_local(vec: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """World vectors (B, 2) in the box frame."""
    return np.einsum("bji,bj->bi", rot(theta), vec)


def to_world(vec: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.einsum("bij,bj->bi", rot(theta), vec)


def start_states(n: int, rng: np.random.Generator, task: TaskParams) -> Batch:
    """n random start states: box near the origin with a random heading and sideways offset, pusher behind it."""
    box = np.zeros((n, 3))
    box[:, 1] = rng.uniform(-task.start_y, task.start_y, n)
    box[:, 2] = rng.uniform(-task.start_theta, task.start_theta, n)
    pusher = np.zeros((n, 2))
    pusher[:, 0] = task.pusher_start[0]
    pusher[:, 1] = rng.uniform(-task.pusher_start[1], task.pusher_start[1], n)
    return Batch(pusher=pusher, box=box, motion=np.zeros((n, 3)))


def copy_batch(b: Batch) -> Batch:
    return Batch(pusher=b.pusher.copy(), box=b.box.copy(), motion=b.motion.copy())


def _push(pusher: np.ndarray, box: np.ndarray, task: TaskParams) -> np.ndarray:
    """The box displacement (B, 3) that clears the pusher's overlap (zero where they do not touch)."""
    h, rp = task.half_size, task.pusher_radius
    q = to_local(pusher - box[:, :2], box[:, 2])
    closest = np.clip(q, -h, h)
    gap = q - closest
    dist = np.linalg.norm(gap, axis=1)
    inside = dist < 1e-12
    normal = np.where(dist[:, None] > 1e-12, gap / np.maximum(dist, 1e-12)[:, None], 0.0)
    depth = rp - dist
    if inside.any():  # centre inside the box: push out through the nearest face
        qi = q[inside]
        face = np.argmax(np.abs(qi) / h, axis=1)
        n_in = np.zeros_like(qi)
        n_in[np.arange(len(qi)), face] = np.sign(qi[np.arange(len(qi)), face])
        normal[inside] = n_in
        depth[inside] = rp + h - np.abs(qi[np.arange(len(qi)), face])
        closest[inside] = qi
        closest[inside, face] = h * n_in[np.arange(len(qi)), face]
    touching = depth > 0
    u = -normal
    m = closest[:, 0] * u[:, 1] - closest[:, 1] * u[:, 0]
    c2 = task.limit_c ** 2
    k = np.where(touching, depth / (1.0 + m * m / c2), 0.0)
    out = np.zeros_like(box)
    out[:, :2] = to_world(k[:, None] * u, box[:, 2])
    out[:, 2] = k * m / c2
    return out


def step(b: Batch, action: np.ndarray, task: TaskParams) -> Batch:
    """One control step for every episode. action: (B, 2) commanded pusher velocity, capped at v_max."""
    speed = np.linalg.norm(action, axis=1, keepdims=True)
    action = action * np.minimum(1.0, task.v_max / np.maximum(speed, 1e-12))
    box = b.box + task.coast * b.motion
    pusher = b.pusher + action * task.dt
    moved = np.zeros_like(box)
    for _ in range(2):  # a second pass clears the overlap the first pass's turn can leave
        d = _push(pusher, box, task)
        box = box + d
        moved = moved + d
    box[:, 2] = wrap(box[:, 2])
    return Batch(pusher=pusher, box=box, motion=box - b.box)


def errors(box: np.ndarray, task: TaskParams) -> tuple[np.ndarray, np.ndarray]:
    """(position error in metres, absolute heading error in radians) of each box."""
    g = np.asarray(task.goal)
    return np.linalg.norm(box[:, :2] - g[:2], axis=1), np.abs(wrap(box[:, 2] - g[2]))


def success(box: np.ndarray, task: TaskParams) -> np.ndarray:
    pos, ang = errors(box, task)
    return (pos <= task.tol_pos) & (ang <= task.tol_angle)


def state_array(b: Batch) -> np.ndarray:
    """(B, 5): pusher x, y, box x, y, heading."""
    return np.concatenate([b.pusher, b.box], axis=1)
