"""Read a buzz-test recording and measure every swing in it. Owner: aryan.

A recording is what the watch app writes: WristMotion.csv, and watch.json with a "buzz" part (schema ghost-buzz/1,
Swift struct BuzzLog). Times in the log are seconds_elapsed, the same clock as the CSV.

Before anything is measured the log has to prove itself:
  - the arms and delays must be the list its seed gives (plan.draws), in order, with none missing;
  - a buzz must have been called on every early and late swing whose moment came, and on no silent one;
  - the reference watcher, run again over the CSV, must see the same swings (reported as a count, because the CSV's
    six decimals can flip a tie).

The numbers, per swing with a contact (s = user acceleration + gravity in g, w = rotation rate, contact at c):
  peak_g         largest |s| in the 0.15 s before the contact sample (wrist/accel_check.py's number)
  peak_turn_dps  largest |w| there
  roll_turn_deg  the turn about the watch's x axis, which lies along the forearm, added up over the last 0.1 s
  forward_ms     c minus the start of the last run of |s| >= 2.5 g before it
  ready_ms       c minus ready
  follow_g       mean |s| from 0.1 to 0.3 s after c
They are MEASURED, from the watch alone. No ball and no camera: whether the shot was better is another question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wrist.load import LoadError
from wrist.watch_app import MOTION_NAME, load_sidecar
from wrist.watch_export import ACC_COLS, GRAVITY_COLS, GYRO_COLS, read_table

from buzz import watcher
from buzz.plan import EARLY, LATE, SCHEMA, SILENT, draws

PEAK_S, ROLL_S = 0.15, 0.10
FOLLOW_S = (0.1, 0.3)
STOPPED = "stopped"  # closed, when the recording ended during the swing
HERE = "this recording"  # pose_from, when the position was learned in this recording
STOP_S = 1.0  # a buzz planned this close to the end may have been cut off by the stop button
LATE_CALL_S = 0.05
MAX_GAP_S = 0.05  # a hole this long inside a swing's window and that swing is not measured

# The log's keys, checked against BuzzCore.swift by tests/test_swift.py.
LOG_KEYS = ("schema", "mode", "haptic", "seed", "pose", "pose_from", "learn_hits", "trials", "checks", "note")
TRIAL_KEYS = ("index", "arm", "delay_ms", "ready_s", "ready_seen_s", "swing_s", "contact_s", "closed",
              "buzz_planned_s", "buzz_called_s", "buzz_returned_s", "app_state")
CHECK_KEYS = ("haptic", "called_s", "returned_s", "app_state")


class BuzzError(ValueError):
    """Not a buzz recording, or its log can't be trusted. The message says why."""


@dataclass
class Motion:
    t: np.ndarray
    s: np.ndarray  # (N, 3) total acceleration, g
    w: np.ndarray  # (N, 3) rotation rate, deg/s

    @property
    def mag(self) -> np.ndarray:
        return np.linalg.norm(self.s, axis=1)


@dataclass
class Swing:
    recording: str
    index: int
    group: int
    arm: str
    delay_ms: int
    ready_s: float
    contact_s: float | None
    buzz_s: float | None  # when the watch was told to buzz
    values: dict[str, float] = field(default_factory=dict)


@dataclass
class Recording:
    id: str
    label: str  # MEASURED, or MOCK for a simulated one
    haptic: str
    learn_hits: int
    motion: Motion
    swings: list[Swing]
    checks: list[dict[str, Any]]
    seen_again: int  # readies the reference watcher also finds, within one sample
    notes: list[str]


def load_motion(path: str | Path) -> Motion:
    table = read_table(path, MOTION_NAME)
    acc, grav, gyro = table.pick(ACC_COLS), table.pick(GRAVITY_COLS), table.pick(GYRO_COLS)
    if acc is None or grav is None or gyro is None:
        raise BuzzError(f"{path}: {MOTION_NAME} needs acceleration, gravity and rotation rate")
    return Motion(table.t, acc + grav, np.degrees(gyro))


def buzz_log(sidecar: dict[str, Any], where: str) -> dict[str, Any]:
    log = sidecar.get("buzz")
    if not isinstance(log, dict):
        raise BuzzError(f"{where}: no buzz log. Was Buzz test on when this block was recorded?")
    if log.get("schema") != SCHEMA:
        raise BuzzError(f"{where}: buzz schema is {log.get('schema')!r}, expected {SCHEMA!r}")
    return log


def _check_draw(log: dict[str, Any], end_s: float, where: str) -> list[int]:
    """Each trial's group, once the whole log agrees with its seed. end_s: the recording's last sample."""
    try:
        want = draws(int(str(log["seed"]), 16), len(log["trials"]))
    except (KeyError, ValueError) as e:
        raise BuzzError(f"{where}: the log has no readable seed") from e
    for d, tr in zip(want, log["trials"]):
        if (tr["index"], tr["arm"], tr["delay_ms"]) != (d.index, d.arm, d.delay_ms):
            raise BuzzError(f"{where}: swing {tr['index']} is logged as {tr['arm']} +{tr['delay_ms']} ms, but the "
                            f"seed gives {d.arm} +{d.delay_ms} ms. Nothing from this recording is used.")
        called = tr.get("buzz_called_s") is not None
        if tr["arm"] == SILENT and called:
            raise BuzzError(f"{where}: swing {tr['index']} was drawn silent, but the watch buzzed")
        planned = tr["ready_s"] + d.delay_ms / 1000 if d.arm == EARLY else tr.get("swing_s") if d.arm == LATE else None
        due = planned is not None and planned < end_s - STOP_S
        if due and not called:
            raise BuzzError(f"{where}: swing {tr['index']} was drawn {tr['arm']}, but no buzz was called")
    return [d.group for d in want]


def measure(m: Motion, contact: float, ready: float, mag: np.ndarray | None = None) -> dict[str, float]:
    """The numbers of one swing, or {} when the recording has a hole in its window."""
    mag = m.mag if mag is None else mag
    c = int(np.argmin(np.abs(m.t - contact)))
    a, b = np.searchsorted(m.t, [contact - PEAK_S - 1e-6, contact + FOLLOW_S[1] + 1e-6])
    if a >= c or m.t[0] > contact - PEAK_S or m.t[-1] < contact + FOLLOW_S[1]:
        return {}
    if np.diff(m.t[max(0, a - 1):b + 1]).max() > MAX_GAP_S:
        return {}
    r = int(np.searchsorted(m.t, contact - ROLL_S - 1e-6))
    f0, f1 = np.searchsorted(m.t, [contact + FOLLOW_S[0], contact + FOLLOW_S[1]])
    k = c - 1
    while k >= 0 and mag[k] >= watcher.SWING_G:
        k -= 1
    return {
        "peak_g": float(mag[a:c].max()),
        "peak_turn_dps": float(np.linalg.norm(m.w[a:c], axis=1).max()),
        "roll_turn_deg": float(np.trapezoid(m.w[r:c + 1, 0], m.t[r:c + 1])),
        "forward_ms": 1000.0 * (contact - float(m.t[k + 1])),
        "ready_ms": 1000.0 * (contact - ready),
        "follow_g": float(mag[f0:f1].mean()),
    }


def load(path: str | Path) -> Recording:
    """One recording, checked and measured."""
    where = Path(path).name
    try:
        sidecar = load_sidecar(path)
        motion = load_motion(path)
    except (LoadError, OSError) as e:
        raise BuzzError(f"{where}: {e}") from e
    log = buzz_log(sidecar, where)
    notes = []
    swings: list[Swing] = []
    if log["mode"] == "test":
        groups = _check_draw(log, float(motion.t[-1]), where)
        mag = motion.mag
        lost = 0
        for g, tr in zip(groups, log["trials"]):
            if tr["closed"] == STOPPED:
                continue  # the block ended during this swing
            sw = Swing(str(sidecar["recording_id"]), tr["index"], g, tr["arm"], tr["delay_ms"], tr["ready_s"],
                       tr.get("contact_s"), tr.get("buzz_called_s"))
            if sw.contact_s is not None:
                sw.values = measure(motion, sw.contact_s, sw.ready_s, mag)
                lost += not sw.values
            swings.append(sw)
        if lost:
            notes.append(f"{lost} swings sit on a hole in the recording and are left out")
        slow = sum(1 for tr in log["trials"]
                   if tr.get("buzz_called_s") is not None and tr["buzz_called_s"] - tr["buzz_planned_s"] > LATE_CALL_S)
        if slow:
            notes.append(f"{slow} buzzes were called more than {1000 * LATE_CALL_S:.0f} ms after their planned time")
        inactive = sum(1 for tr in log["trials"] if tr.get("app_state") == "background")
        if inactive and sidecar.get("session_type") != "squash workout":
            notes.append(f"{inactive} buzzes were called in the background without a workout, which watchOS ignores")
    seen = 0
    if log["mode"] == "test" and log.get("pose") and log["trials"]:
        pose = None if log["pose_from"] == HERE else tuple(log["pose"])
        events, _ = watcher.run(motion.t, motion.s, pose=pose)
        again = np.array([e.t for e in events if e.kind == watcher.READY])
        seen = sum(1 for tr in log["trials"] if again.size and np.abs(again - tr["ready_s"]).min() < 0.015)
        if seen < 0.95 * len(log["trials"]):
            notes.append(f"the watch's own copy of the rule and this one agree on only {seen} of {len(log['trials'])} "
                         "swings: tell Claude before trusting this recording")
    return Recording(str(sidecar["recording_id"]), "MOCK" if sidecar.get("mock") else "MEASURED", str(log["haptic"]),
                     int(log["learn_hits"]), motion, swings, list(log.get("checks") or []), seen, notes)
