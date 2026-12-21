"""MOCK buzz-test recordings, for the tests only. Owner: aryan.

A made-up wrist that follows the median timeline of aryan's 11 Dec swings (watcher.py's table), wears the reference
watcher and gets buzzed by it, so the whole path from samples to verdict can be run with a known answer. `effect` is
how much harder the player swings after an in-time buzz (0.1 = 10%). `shake_g` is how hard a buzz shakes the watch.
Nothing here is a measurement, and every sidecar it writes says "mock": true.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from buzz import watcher
from buzz.plan import EARLY, LATE, SCHEMA, draws

RATE = 100.0
POSE = np.array([0.55, -0.60, 0.58]) / np.linalg.norm([0.55, -0.60, 0.58])
OTHER = np.array([-0.70, 0.20, -0.68]) / np.linalg.norm([-0.70, 0.20, -0.68])  # arm down between shots
PULL = np.array([0.90, -0.30, 0.32]) / np.linalg.norm([0.90, -0.30, 0.32])
AT = np.array([-1.2, -1.0, -0.4, -0.35, -0.25, -0.2, -0.15, -0.1, -0.05, -0.01])  # s before contact
G_AT = np.array([1.0, 1.0, 1.0, 0.7, 0.6, 1.9, 3.7, 7.6, 20.0, 31.0])
DELAY_S, LAST_S = 0.06, 0.30  # the mock buzz: starts this long after the call, lasts this long


def _wrist(d: float, gain: float) -> np.ndarray:
    """Total acceleration (g) at d seconds from contact (negative before)."""
    if d < -1.2 or d > 0.45:
        return OTHER
    if d < -1.0:
        w = (d + 1.2) / 0.2
        return (1 - w) * OTHER + w * POSE
    if d < 0:
        g = float(np.interp(d, AT, G_AT))
        return g * POSE if g <= 1.0 else POSE + (g * gain - 1.0) * PULL
    if d < 0.25:
        return POSE + 9.0 * float(np.exp(-d / 0.08)) * gain * PULL * (-1.0)  # the ball's knock turns the pull round
    return OTHER


def make(folder: str | Path, swings: int, seed: int = 1, effect: float = 0.0, shake_g: float = 0.3, spread: float = 0.08,
         haptic: str = "notification") -> Path:
    """One MOCK recording of `swings` hits (the first 8 are for learning), as the watch app would write it."""
    rng = np.random.default_rng(seed)
    contacts = 2.0 + np.cumsum(rng.uniform(3.5, 5.0, swings))
    gains = 1 + spread * rng.standard_normal(swings)
    n = int((contacts[-1] + 2.0) * RATE)
    t = np.arange(n) / RATE + 0.004
    noise = 0.02 * rng.standard_normal((n, 3))
    phase = rng.uniform(0, 2 * np.pi, n)
    S = np.empty((n, 3))
    W = np.empty((n, 3))
    w = watcher.Watcher()
    log_seed = int(rng.integers(1, 1 << 63))
    plan = draws(log_seed, swings + 20)
    trials: list[dict] = []
    k, buzzes, due = 0, [], None
    for i in range(n):
        ti = float(t[i])
        while k < swings - 1 and ti > contacts[k] + 0.6:
            k += 1
        d = ti - contacts[k]
        s = _wrist(d, gains[k]) + noise[i]
        for b in buzzes[-1:]:
            if b + DELAY_S <= ti < b + DELAY_S + LAST_S:
                s = s + shake_g * np.sin(phase[i]) * np.array([0.3, 0.2, 0.93])
        S[i] = s
        W[i] = np.array([0.6, 0.3, 0.2]) * max(0.0, float(np.linalg.norm(s)) - 1.0) * 1.5 + 0.02 * noise[i]
        for e in w.push(ti, tuple(float(x) for x in s)):
            if e.kind == watcher.READY:
                p = plan[len(trials)]
                trials.append({"index": p.index, "arm": p.arm, "delay_ms": p.delay_ms, "ready_s": e.t,
                               "ready_seen_s": e.t + 0.001, "swing_s": None, "contact_s": None, "closed": "stopped",
                               "buzz_planned_s": None, "buzz_called_s": None, "buzz_returned_s": None, "app_state": None})
                if p.arm == EARLY:
                    due = e.t + p.delay_ms / 1000.0
            elif e.kind == watcher.SWING and trials:
                trials[-1]["swing_s"] = e.t
                if trials[-1]["arm"] == LATE:
                    due = ti
            elif e.kind in (watcher.CONTACT, watcher.NO_CONTACT) and trials:
                trials[-1]["closed"] = e.kind
                trials[-1]["contact_s"] = e.t if e.kind == watcher.CONTACT else None
        if due is not None and ti >= due:
            trials[-1].update(buzz_planned_s=due, buzz_called_s=ti, buzz_returned_s=ti + 0.002, app_state="active")
            buzzes.append(ti)
            if trials[-1]["arm"] == EARLY and d < -0.25:
                gains[k] *= 1 + effect
            due = None
    folder = Path(folder)
    folder.mkdir(parents=True)
    write(folder, t, S, W, {
        "schema": SCHEMA, "mode": "test", "haptic": haptic, "seed": f"{log_seed:016x}", "pose": list(w.pose or ()),
        "pose_from": "this recording", "learn_hits": len(w.learned), "trials": trials, "checks": [], "note": "MOCK"})
    return folder


def make_check(folder: str | Path, haptics: tuple[str, ...] = ("notification", "start", "click"), plays: int = 8,
               shake_g: float = 0.3, seed: int = 1) -> Path:
    """One MOCK bench check: a still arm, each kind of buzz `plays` times."""
    rng = np.random.default_rng(seed)
    order = [h for h in haptics for _ in range(plays)]
    rng.shuffle(order)
    calls = 2.0 + np.cumsum(rng.uniform(1.0, 1.4, len(order)))
    t = np.arange(int((calls[-1] + 2) * RATE)) / RATE
    S = np.tile(OTHER, (t.size, 1)) + 0.002 * rng.standard_normal((t.size, 3))
    for c in calls:
        on = (t >= c + DELAY_S) & (t < c + DELAY_S + LAST_S)
        S[on, 2] += shake_g * np.where(np.arange(on.sum()) % 2, 1.0, -1.0) * rng.uniform(0.7, 1.0, on.sum())
    folder = Path(folder)
    folder.mkdir(parents=True)
    write(folder, t, S, np.zeros_like(S), {
        "schema": SCHEMA, "mode": "check", "haptic": haptics[0], "seed": None, "pose": None, "pose_from": None,
        "learn_hits": 0, "trials": [], "note": "MOCK",
        "checks": [{"haptic": h, "called_s": float(c), "returned_s": float(c) + 0.002, "app_state": "active"}
                   for h, c in zip(order, calls)]})
    return folder


def write(folder: Path, t: np.ndarray, S: np.ndarray, W: np.ndarray, log: dict) -> None:
    grav = np.tile([0.0, 0.0, -1.0], (t.size, 1))
    head = ("time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,accelerationX,accelerationY,accelerationZ,"
            "gravityX,gravityY,gravityZ,quaternionW,quaternionX,quaternionY,quaternionZ")
    ns = (1.8e9 + t) * 1e9
    rows = np.column_stack([t, W, S - grav, grav, np.tile([1.0, 0.0, 0.0, 0.0], (t.size, 1))])
    with (folder / "WristMotion.csv").open("w") as f:
        f.write(head + "\n")
        for a, r in zip(ns, rows):
            f.write(f"{int(a)}," + ",".join(f"{x:.6f}" for x in r) + "\n")
    (folder / "watch.json").write_text(json.dumps({
        "schema": "ghostcapture-watch/1", "mock": True, "recording_id": folder.name.removesuffix("_watch"),
        "block": "buzz", "session_type": "squash workout", "buzz": log}, sort_keys=True))
