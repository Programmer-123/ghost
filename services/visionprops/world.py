"""The made-up two-day world: discovery's simulator plus one planted visual timing fault. All MOCK. Owner: aryan.

discovery.simulate.simulate_day draws the nine features, the blocks, the ball and every skeleton, watch and sound
channel. Its own two hidden variables are switched off here (effect_r2 = 0), so the ONE thing beyond the nine
features that moves the ball is planted by this module:

    the elbow's lead: how many milliseconds before the wrist the hitting elbow reaches its top speed.

Each arm joint already moves towards the front wall at the hand's speed (discovery's skeleton). On top of that the
elbow gets a short forward push centred `lead` seconds before contact and the wrist (with the hand points) the
same push centred at contact:

    D_elbow(t) = A (Phi((t + lead) / s) - Phi(lead / s)),    D_wrist(t) = A (Phi(t / s) - 1/2)

so the two pushes add nothing at the contact frame (every channel discovery reads at contact is unchanged), and
each joint's speed peaks at its push's centre. The lead a skeleton shows is

    lead_ms = LEAD_MEAN_MS + LEAD_SD_MS h + read_sd_ms e,     h, e independent standard normals,

and the launch speed gains beta h, with beta set so h alone has partial R squared effect_r2 given the nine
features. None of the nine features carries h (it is drawn independently of them). Every size here is ASSUMED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr

from discovery import simulate
from discovery.day import Arrays, Day, Outcomes
from model import synthetic

OUTCOME = simulate.OUTCOME
LEAD_MEAN_MS = 15.0           # ASSUMED: the elbow peaks this long before the wrist on an average drive
LEAD_SD_MS = 4.0              # ASSUMED: spread of the true lead from drive to drive (about one frame at 240 fps)
READ_SD_MS = 4.0 / 3.0        # ASSUMED: how far the skeleton's lead is from the true one (reliability 0.90)
PUSH_M = 0.12                 # ASSUMED: size of each joint's forward push, metres
PUSH_SD_S = 0.012             # ASSUMED: spread of the push in time, seconds
ELBOW, WRIST, HAND = 14, 16, (16, 18, 20, 22)


@dataclass(frozen=True)
class WorldConfig:
    """The made-up world. The defaults are the pre-registered world the pass bars are judged on."""
    per_block: int = 19           # 10 blocks of 19: 190 clean hits a day, as discovery's world
    effect_r2: float = 0.10       # partial R squared of the true lead given the nine features (ASSUMED)
    read_sd_ms: float = READ_SD_MS
    block_sd_mps: float = 0.5
    missing_share: float = 0.02
    null: bool = False            # every ball goes to another swing: nothing predicts it

    @property
    def beta(self) -> float:
        """Launch-speed change per standard deviation of the true lead."""
        if not 0.0 <= self.effect_r2 < 1.0:
            raise ValueError("effect_r2 must be at least 0 and below 1")
        return synthetic.NOISE["speed"] * math.sqrt(self.effect_r2 / (1.0 - self.effect_r2))

    @property
    def reliability(self) -> float:
        """Share of the skeleton lead's spread that is the true lead."""
        return LEAD_SD_MS ** 2 / (LEAD_SD_MS ** 2 + self.read_sd_ms ** 2)

    def base(self) -> simulate.SimConfig:
        """discovery's settings for the same world, with its own planted effects switched off."""
        return simulate.SimConfig(per_block=self.per_block, effect_r2=0.0, block_sd_mps=self.block_sd_mps,
                                  missing_share=self.missing_share)


def session_name(seed: int, day: int) -> str:
    return f"mock-visionprops-{int(seed)}-day{int(day)}"


def vis_day(seed: int, day: int, config: WorldConfig = WorldConfig()) -> tuple[Day, Outcomes]:
    """Day `day` (1 or 2) of made-up study `seed`: what instruments see, and the ball column for the gate."""
    base_day, base_out = simulate.simulate_day(seed, day, config.base())
    lat = base_day.latent
    n = base_day.n
    rng = np.random.default_rng([int(seed), int(day), 17])
    lat["h_vis"] = rng.standard_normal(n)
    lat["e_vis"] = rng.standard_normal(n)
    lat["vis_config"] = config
    speed = base_out.column(OUTCOME) + config.beta * lat["h_vis"]
    values = speed[:, None]
    if config.null:
        values = values[rng.permutation(n)]
    session = session_name(seed, day)
    made = Day(session=session, label="MOCK", hit_ids=[f"{session}-{i + 1:03d}" for i in range(n)],
               blocks=list(base_day.blocks), features=base_day.features, feature_names=base_day.feature_names,
               arrays=lambda: plant(lat), notes=["made-up data: every number is MOCK"], latent=lat)
    return made, Outcomes(names=(OUTCOME,), values=values)


def lead_ms(latent: dict[str, Any]) -> np.ndarray:
    """The elbow's lead each skeleton shows, in milliseconds (true lead plus the reading error)."""
    cfg: WorldConfig = latent["vis_config"]
    return LEAD_MEAN_MS + LEAD_SD_MS * latent["h_vis"] + cfg.read_sd_ms * latent["e_vis"]


def _holder(latent: dict[str, Any]) -> Day:
    n = latent["n"]
    return Day("", "MOCK", [""] * n, [""] * n, np.zeros((n, 0)), (), ([], [], []), latent=latent)


def _pushes(times: np.ndarray, lead_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(elbow push, wrist push), each (hits, frames) in metres along the line of the swing."""
    t = times[None, :]
    lead = lead_s[:, None]
    elbow = PUSH_M * (ndtr((t + lead) / PUSH_SD_S) - ndtr(lead / PUSH_SD_S))
    wrist = np.broadcast_to(PUSH_M * (ndtr(t / PUSH_SD_S) - 0.5), elbow.shape)
    return elbow, wrist


def plant(latent: dict[str, Any]) -> Arrays:
    """discovery's arrays for the day, with the two pushes added to the hitting arm."""
    swings, watch, sound = simulate.materialise(latent)
    holder = _holder(latent)
    yaw = np.radians(simulate.channel(holder, ("yaw",)))
    forward = np.stack([np.sin(yaw), np.zeros_like(yaw), -np.cos(yaw)], axis=1)   # discovery's -z, turned by yaw
    times = swings[0]["times"]
    elbow, wrist = _pushes(times, lead_ms(latent) / 1000.0)
    out = []
    for i, s in enumerate(swings):
        joints = np.array(s["joints"], dtype=float)
        joints[:, ELBOW, :] += elbow[i][:, None] * forward[i][None, :]
        for j in HAND:
            joints[:, j, :] += wrist[i][:, None] * forward[i][None, :]
        out.append({**s, "joints": joints})
    return out, watch, sound


def peak_times(speed: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """The time of each row's top speed: the largest sample, refined by a parabola through the logs of it and its
    two neighbours (exact for a Gaussian bump). NaN when the top is at either end. The same steps as the stub's
    instrument code, for many rows at once."""
    rows = np.arange(len(speed))
    i = np.argmax(speed, axis=1)
    ok = (i > 0) & (i < speed.shape[1] - 1)
    j = np.clip(i, 1, speed.shape[1] - 2)
    a, b, c = np.log(speed[rows, j - 1]), np.log(speed[rows, j]), np.log(speed[rows, j + 1])
    bend = a - 2.0 * b + c
    shift = np.where(bend == 0.0, 0.0, 0.5 * (a - c) / np.where(bend == 0.0, 1.0, bend))
    out = mid[j] + shift * (mid[j + 1] - mid[j])
    return np.where(ok, out, np.nan)


def lead_values(day: Day) -> np.ndarray:
    """What the stub's good instrument returns on every hit, from the hidden table (no arrays built): each joint's
    speed is the hand's speed plus its push's rate, so the per-frame speeds can be written down directly."""
    lat = day.latent
    holder = _holder(lat)
    hand = simulate.channel(holder, ("wrist_speed",))
    times = (np.arange(simulate.FRAMES) - simulate.CONTACT) / simulate.FPS
    step = np.diff(times)
    mid = 0.5 * (times[1:] + times[:-1])
    elbow, wrist = _pushes(times, lead_ms(lat) / 1000.0)
    v_elbow = (hand[:, None] * step[None, :] + np.diff(elbow, axis=1)) / step[None, :]
    v_wrist = (hand[:, None] * step[None, :] + np.diff(wrist, axis=1)) / step[None, :]
    return 1000.0 * (peak_times(v_wrist, mid) - peak_times(v_elbow, mid))


__all__ = ["LEAD_MEAN_MS", "LEAD_SD_MS", "OUTCOME", "PUSH_M", "PUSH_SD_S", "READ_SD_MS", "WorldConfig",
           "lead_ms", "lead_values", "peak_times", "plant", "session_name", "vis_day"]
