"""MOCK watch streams: whole recordings with hits and planted non-hit movements, for the contact finder. Owner: aryan.

Every number made here is MOCK. A stream is one continuous watch recording at about 100 samples a second, with
jittered time stamps resampled to an even grid as wrist/load.py does. It holds 10 blocks of 20 forehands (the
blocks of wristnet/simulate.py) and, between them in a random order, planted movements that are not hits:

    practice   a forehand with no ball: the same swing as a hit (wristnet's own draw), with no knock
    walk       a bout of walking: the arm swings, and every step's heel strike sends a small knock up the arm
    pickup     picking the ball up: a slow turn of the wrist and a tap of the racket on the floor or the ball

A hit is wristnet/simulate.py's swing: its motion (wrist/synth.py's steps), the watch's rotation rate and its
acceleration on a rigid forearm, and the racket's knock (sync/synth.py) at contact. This module calls wristnet's
own draw and signal functions; it copies none of them. The sizes of the planted movements are ASSUMED, not
measured: no real watch recording of a squash player walking or picking up a ball has been seen. They are World
fields, so validate prints every one of them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from sync.synth import knock
from wristnet import simulate as wsim
from wristnet.windows import CHANNELS, G, Window, cut

LABEL = "MOCK"
RATE_HZ = 100.0
SLOT_S = 7.0  # each event sits in its own 7 s slot, so no two overlap (a swing's recovery lasts about 2 s)
SPAN_S = (-2.5, 3.0)  # each event's motion is worked out from 2.5 s before its centre to 3 s after
EVENT_KINDS = ("hit", "practice", "walk", "pickup")


class WorldError(ValueError):
    """Settings the stream simulator can't use."""


@dataclass(frozen=True)
class World:
    """One MOCK world. Every non-hit size is ASSUMED (see the module docstring); validate prints them all."""

    name: str = "main"
    swing: wsim.World = wsim.NORMAL  # the hits' and practice swings' motion (wristnet's NORMAL world)
    knock_g: tuple[float, float] = wsim.NORMAL.knock_g  # wristnet's racket knock at contact (ASSUMED there, no source)
    knock_rise_s: float = wsim.NORMAL.knock_rise_s  # read from wristnet since the review (same values: 6-10 g,
    knock_decay_s: float = wsim.NORMAL.knock_decay_s  # 15/15 ms), so a change there fails the fingerprint test
    practice: int = 20  # practice swings per stream (no ball, no knock)
    walks: int = 20  # walking bouts per stream
    pickups: int = 20  # ball pick-ups per stream
    walk_s: float = 4.0  # one bout
    walk_cadence_hz: tuple[float, float] = (1.6, 2.2)  # steps a second (ASSUMED)
    walk_gyro_rad_s: tuple[float, float] = (1.0, 3.0)  # arm swing's peak rotation rate (ASSUMED)
    walk_acc_g: tuple[float, float] = (0.2, 0.5)  # the arm's smooth sway in acceleration (ASSUMED)
    heel_g: tuple[float, float] = (1.0, 3.0)  # each heel strike's knock at the wrist (ASSUMED)
    heel_rise_s: float = 0.010
    heel_decay_s: float = 0.025
    pickup_gyro_rad_s: tuple[float, float] = (2.0, 5.0)  # the wrist's peak turn while bending (ASSUMED)
    pickup_width_s: float = 0.25  # the turn's spread in time (ASSUMED)
    pickup_tap_g: tuple[float, float] = (1.0, 5.0)  # the racket's tap on the floor or the ball (ASSUMED)
    tap_rise_s: float = 0.008
    tap_decay_s: float = 0.020
    hits_per_block: int = wsim.HITS_PER_BLOCK
    blocks: tuple[str, ...] = wsim.BLOCKS

    def assumed(self) -> dict[str, Any]:
        """The planted sizes, for printing (every one ASSUMED)."""
        d = asdict(self)
        d.pop("swing")
        d["swing_world"] = {k: v for k, v in asdict(self.swing).items()
                            if k in ("swing_mean_deg", "swing_sd_deg", "swing_width_s", "tau_mean_ms", "tau_sd_ms")}
        return d


MAIN = World()
# The mismatch world, registered with the design before any validate result: the impacts are softer and slower
# than the planted ones (a mishit, a half-volley, a different racket and grip). It shows how much L2 and L3 rest
# on the simulator's knock.
SOFT = replace(MAIN, name="soft-knock", knock_g=(2.5, 5.0), knock_rise_s=0.025, knock_decay_s=0.030)


@dataclass
class Event:
    """One planted event: its kind, its centre (contact for a hit), and its truth."""

    kind: str
    t_s: float  # contact for a hit or a practice swing (when the ball would have been), the tap or the bout's middle
    block: str = ""
    hit_id: str = ""
    truth: dict[str, float] = field(default_factory=dict)


@dataclass
class Stream:
    """A whole MOCK watch recording on an even grid: time (s), rotation rate (rad/s), user acceleration (g)."""

    world: World
    seed: int
    t: np.ndarray  # (N,)
    gyro: np.ndarray  # (N, 3) rad/s, watch axes
    acc_g: np.ndarray  # (N, 3) g, watch axes, gravity removed (Core Motion's userAcceleration)
    events: list[Event]
    label: str = LABEL

    @property
    def hits(self) -> list[Event]:
        return [e for e in self.events if e.kind == "hit"]

    @property
    def non_hits(self) -> list[Event]:
        return [e for e in self.events if e.kind != "hit"]

    def window(self, ev: Event, t_contact: float) -> Window:
        """wristnet's own window (windows.cut) around t_contact, cut from this stream as wristnet cuts a real one."""
        return cut(self.t, self.gyro, self.acc_g * G, t_contact, hit_id=ev.hit_id, block=ev.block, label=LABEL)

    def target(self, key: str) -> np.ndarray:
        return np.array([e.truth[key] for e in self.hits])

    @property
    def groups(self) -> np.ndarray:
        return np.array([e.block for e in self.hits])


class _HitsView:
    """What wristnet's planted_wall reads from a session (world, n, groups, truth), for this stream's hits."""

    def __init__(self, stream: Stream, keep: np.ndarray | None = None):
        idx = np.arange(len(stream.hits)) if keep is None else np.asarray(keep)
        self._hits = [stream.hits[i] for i in idx]
        self.world = stream.world.swing
        self.n = len(self._hits)
        self.groups = np.array([h.block for h in self._hits])

    def truth(self, key: str) -> np.ndarray:
        return np.array([h.truth[key] for h in self._hits])


def planted_wall(stream: Stream, share: float, rng: np.random.Generator) -> np.ndarray:
    """Wall height (m) with `share` of its within-block spread on roll timing: wristnet's own planted_wall."""
    return wsim.planted_wall(_HitsView(stream), share, rng)  # type: ignore[arg-type]


def _order(world: World, rng: np.random.Generator) -> list[tuple[str, str]]:
    """(kind, block) for every event: hits in block order, the non-hits spread at random between them."""
    hits = [("hit", b) for b in world.blocks for _ in range(world.hits_per_block)]
    others = ["practice"] * world.practice + ["walk"] * world.walks + ["pickup"] * world.pickups
    rng.shuffle(others)
    slots = np.sort(rng.integers(0, len(hits) + 1, size=len(others)))
    out: list[tuple[str, str]] = []
    j = 0
    for i, h in enumerate(hits + [("", "")]):
        while j < len(others) and slots[j] == i:
            out.append((others[j], hits[min(i, len(hits) - 1)][1]))
            j += 1
        if h[0]:
            out.append(h)
    return out


def _unit(rng: np.random.Generator) -> np.ndarray:
    d = rng.normal(size=3)
    return d / np.linalg.norm(d)


def _swing(t: np.ndarray, c: float, swing: dict[str, float], world: World) -> tuple[np.ndarray, np.ndarray]:
    """A forehand's rotation rate (rad/s) and acceleration (g) at times t, from wristnet's own motion."""
    motion = wsim._HitMotion(c, swing["swing_deg"], swing["roll_deg"], swing["back_deg"], swing["lead_s"],
                             swing["tau_ms"] / 1000.0, swing["nu_ms"] / 1000.0, swing["r0_deg"], world.swing)
    gyro, acc = wsim._watch_signals(motion, t, swing["radius_m"])
    return gyro, acc / G


def simulate_stream(seed: int, world: World = MAIN) -> Stream:
    """One MOCK stream. The same seed and world give the same stream; MAIN and SOFT with one seed share every swing,
    every non-hit and every bit of noise, and differ only in the knocks' sizes and shapes."""
    if world.hits_per_block < 1 or not world.blocks:
        raise WorldError("a stream needs at least one block of at least one hit")
    rng = np.random.default_rng([seed, 11])
    plan = _order(world, rng)
    n_raw = int(round(len(plan) * SLOT_S * RATE_HZ)) + 1
    t_raw = np.arange(n_raw) / RATE_HZ + rng.normal(0.0, world.swing.jitter_s, n_raw)
    t_raw = np.sort(t_raw)
    gyro = rng.normal(0.0, world.swing.gyro_noise_rad_s, (n_raw, 3))
    acc = rng.normal(0.0, world.swing.acc_noise_g, (n_raw, 3))
    events: list[Event] = []
    counts: dict[str, int] = {}
    for k, (kind, block) in enumerate(plan):
        er = np.random.default_rng([seed, 12, k])  # each event's own draws: the same whatever the world's knocks
        c = (k + 0.5) * SLOT_S + er.uniform(-0.5, 0.5)
        lo, hi = np.searchsorted(t_raw, [c + SPAN_S[0], c + SPAN_S[1]])
        ts = t_raw[lo:hi]
        if kind in ("hit", "practice"):
            swing = wsim._draw_swing(block, world.swing, er)
            g, a = _swing(ts, c, swing, world)
            peak = float(np.linalg.norm(g, axis=1).max())
            u = er.uniform(0.0, 1.0)
            if kind == "hit":
                height = world.knock_g[0] + u * (world.knock_g[1] - world.knock_g[0])
                d = np.array([swing["dir_x"], swing["dir_y"], swing["dir_z"]])
                a = a + height * knock(ts, c, world.knock_rise_s, world.knock_decay_s)[:, None] * d
                counts[block] = counts.get(block, 0) + 1
                hid = f"{block}-{counts[block]:02d}"
            else:
                height, hid = 0.0, ""
            truth = {"tau_ms": swing["tau_ms"], "knock_g": height, "peak_rad_s": peak,
                     "hand_speed_mps": 0.45 * peak + swing["speed_noise"], "elbow_deg": swing["elbow_deg"]}
            events.append(Event(kind, c, block if kind == "hit" else "", hid, truth))
        elif kind == "walk":
            cad = er.uniform(*world.walk_cadence_hz)
            amp = er.uniform(*world.walk_gyro_rad_s)
            sway = er.uniform(*world.walk_acc_g)
            axis = _unit(er)
            on = (ts >= c - world.walk_s / 2) & (ts <= c + world.walk_s / 2)
            ramp = np.clip(np.minimum(ts - (c - world.walk_s / 2), (c + world.walk_s / 2) - ts) / 0.3, 0.0, 1.0) * on
            phase = 2 * np.pi * (cad / 2.0) * (ts - c)
            g = (amp * ramp * np.sin(phase))[:, None] * axis
            a = (sway * ramp * np.cos(phase))[:, None] * _unit(er)
            steps = c - world.walk_s / 2 + 0.2 + np.arange(int(world.walk_s * cad)) / cad
            heights = []
            for ts0 in steps:
                h = er.uniform(*world.heel_g)
                heights.append(h)
                a = a + h * knock(ts, ts0, world.heel_rise_s, world.heel_decay_s)[:, None] * _unit(er)
            events.append(Event(kind, c, truth={"cadence_hz": cad, "gyro_rad_s": amp, "steps": float(len(steps)),
                                                "max_heel_g": float(max(heights, default=0.0))}))
        elif kind == "pickup":
            amp = er.uniform(*world.pickup_gyro_rad_s)
            tap = er.uniform(*world.pickup_tap_g)
            bump = np.exp(-0.5 * ((ts - c) / world.pickup_width_s) ** 2)
            g = (amp * bump)[:, None] * _unit(er)
            a = (0.4 * bump)[:, None] * _unit(er) + tap * knock(ts, c, world.tap_rise_s, world.tap_decay_s)[:, None] \
                * _unit(er)
            events.append(Event(kind, c, truth={"gyro_rad_s": amp, "tap_g": tap}))
        else:  # pragma: no cover - _order makes only the kinds above
            raise WorldError(f"unknown event kind {kind!r}")
        gyro[lo:hi] += g
        acc[lo:hi] += a
    # Resample to an even grid from the first time stamp, as wrist/load.py does.
    t = t_raw[0] + np.arange(int(np.floor((t_raw[-1] - t_raw[0]) * RATE_HZ)) + 1) / RATE_HZ
    gyro_u = np.column_stack([np.interp(t, t_raw, gyro[:, i]) for i in range(3)])
    acc_u = np.column_stack([np.interp(t, t_raw, acc[:, i]) for i in range(3)])
    return Stream(world=world, seed=seed, t=t, gyro=gyro_u, acc_g=acc_u, events=events)


__all__ = ["CHANNELS", "EVENT_KINDS", "Event", "LABEL", "MAIN", "RATE_HZ", "SOFT", "Stream", "World", "WorldError",
           "planted_wall", "simulate_stream"]
