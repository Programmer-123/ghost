"""A made-up two-day study with known answers, on model.synthetic's structure. Every number is MOCK. Owner: aryan.

The nine features and the ball follow model/synthetic.py exactly (same blocks, same rules, same random draws:
a test checks this against synthetic.session). On top of that the simulator plants what a discovery loop is
meant to find and what it is meant to resist:

- two hidden variables that the nine features do not carry and that truly move the launch speed:
  a wrist-lag angle (readable from the skeleton) and a sweet-spot variable (readable from the hit's sound as
  the balance of energy above and below 3 kHz). Each has partial R squared `effect_r2` given the features;
- block effects on the ball, a camera yaw and a watch strap offset that change from block to block
  (block proxies: they tell blocks apart and nothing else);
- skeleton, watch and sound channels that are pure noise, and channels that merely repeat a feature;
- optionally a slow drift inside every block in both the ball and a posture channel (a stress case).

The arrays an instrument reads are built so that each channel can be read back exactly, which lets the
simulations use a fast array formula per scripted instrument and a test prove that formula against the real
sandbox. The arrays are only built when something asks for them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from acoustic.geometry import COURT_WIDTH_M, geometry_from_dict
from discovery.day import Arrays, Day, Outcomes
from discovery.errors import DiscoveryError
from model import synthetic
from model.data import FEATURES
from physics.ball import COURT_LENGTH_M, GRAVITY, _K_DRAG

FRAMES, CONTACT, FPS = 41, 20, 240.0
WATCH_N, WATCH_HZ = 101, 100.0
SOUND_HZ, SOUND_N, SOUND_HIT = 48000.0, 4800, 960
BANDS = {"low": (800.0, 2000.0), "high": (4000.0, 8000.0), "n3": (10000.0, 11000.0), "n4": (12000.0, 13000.0)}
SPLIT_HZ = 3000.0
LAG_MEAN_DEG, LAG_SD_DEG, LAG_READ_SD_DEG = 25.0, 6.0, 1.2
SWEET_GAIN, SWEET_READ_SD = 0.25, 0.05
FACE_JOINTS, FACE_FRAMES = 11, 5            # joints 0..10, frames contact-5 .. contact+5
GYRO_NOISE_FIRST, GYRO_NOISES = 10, 20
SAG_M = 0.04                                # stress only: how far the head sinks over a block when drift is on
OUTCOME = "speed_launch_mps"


@dataclass(frozen=True)
class SimConfig:
    """What the made-up study looks like. The defaults are the design the pass bars are judged on."""
    per_block: int = 19             # 10 blocks of 19: 190 clean hits a day
    effect_r2: float = 0.10         # partial R squared of EACH hidden variable given the nine features
    block_sd_mps: float = 0.5       # how much whole blocks differ in launch speed, beyond the features
    missing_share: float = 0.02     # hits with no watch window, and hits with no sound
    drift_mps: float = 0.0          # stress only: launch speed falls this much from a block's first hit to its last
    null: bool = False              # every ball goes to another swing: nothing predicts it

    @property
    def beta(self) -> float:
        """Launch-speed change per standard deviation of a hidden variable, from effect_r2 and the noise."""
        if not 0.0 <= self.effect_r2 < 0.5:
            raise DiscoveryError("effect_r2 must be at least 0 and below 0.5 (two hidden variables share the noise)")
        return synthetic.NOISE["speed"] * math.sqrt(self.effect_r2 / (1.0 - 2.0 * self.effect_r2))


def base_seed(seed: int, day: int) -> int:
    """The seed model.synthetic would use for this study's day (two days never share draws)."""
    return 2 * int(seed) + (int(day) - 1)


def base_table(seed: int, per_block: int = 19) -> dict[str, np.ndarray]:
    """The nine features, the launch and the contact spot, drawn exactly as model.synthetic.session draws
    them (same generator, same order), but all hits at once."""
    rng = np.random.default_rng(seed)
    blocks = list(synthetic.BLOCKS)
    n = per_block * len(blocks)
    draws = rng.standard_normal((n, 14))
    block = np.repeat(np.arange(len(blocks)), per_block)
    out: dict[str, np.ndarray] = {"block": block}
    for j, (name, (mean, sd)) in enumerate(synthetic.BASE.items()):
        shift = np.array([synthetic.BLOCKS[b].get(name, 0.0) for b in blocks])[block]
        out[name] = mean + shift + sd * draws[:, j]
    out["speed"] = synthetic.SPEED_PER_HAND * out["hand_speed_mps"] + synthetic.NOISE["speed"] * draws[:, 9]
    out["elev"] = (9.0 - synthetic.ELEV_PER_ROLL * (out["forearm_roll_deg"] - 130.0)
                   + synthetic.ELEV_PER_HEIGHT * (out["contact_height_m"] - 0.6)
                   + synthetic.NOISE["elev"] * draws[:, 10])
    out["dir"] = (1.0 - synthetic.DIR_PER_HAND_FOOT * (out["hand_vs_front_foot_m"] - 0.2)
                  + synthetic.DIR_PER_TURN * (out["shoulder_turn_deg"] - 25.0) + synthetic.NOISE["dir"] * draws[:, 11])
    out["contact_x_m"] = 1.0 + 0.1 * draws[:, 12]
    out["contact_z_m"] = 5.0 + 0.15 * draws[:, 13]
    return out


def fly_many(p0: np.ndarray, speed: np.ndarray, elev_deg: np.ndarray, az_deg: np.ndarray,
             dt: float = 0.0005) -> np.ndarray:
    """Where each ball reaches the front wall (court xyz): coach.rules_fix.fly_to_front_wall for many balls
    at once (same gravity-and-drag steps; a test compares the two)."""
    el, az = np.radians(elev_deg), np.radians(az_deg)
    v = speed[:, None] * np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], axis=1)
    p = np.array(p0, dtype=float)
    out = np.full(p.shape, np.nan)
    alive = np.ones(len(p), dtype=bool)
    down = np.array([0.0, -GRAVITY, 0.0])

    def accel(vel: np.ndarray) -> np.ndarray:
        return down - _K_DRAG * np.linalg.norm(vel, axis=1, keepdims=True) * vel

    for _ in range(int(2.0 / dt) + 1):
        k1v, k1p = accel(v), v
        k2v, k2p = accel(v + 0.5 * dt * k1v), v + 0.5 * dt * k1v
        k3v, k3p = accel(v + 0.5 * dt * k2v), v + 0.5 * dt * k2v
        k4v, k4p = accel(v + dt * k3v), v + dt * k3v
        p1 = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        v1 = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hit = alive & (p1[:, 2] <= 0.0)
        if hit.any():
            gap = p[:, 2] - p1[:, 2]
            f = np.where(gap != 0.0, p[:, 2] / np.where(gap != 0.0, gap, 1.0), 1.0)
            out[hit] = (p + f[:, None] * (p1 - p))[hit]
            alive &= ~hit
            if not alive.any():
                break
        p, v = p1, v1
    if alive.any():
        raise DiscoveryError("a simulated ball never reached the front wall")
    return out


def wall_points(table: dict[str, np.ndarray], speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(wall_y_m, wall_x_m) for every hit, with model.synthetic's geometry and contact-point rules."""
    geo = geometry_from_dict({**synthetic.INFO})
    n = len(speed)
    p0 = np.tile(geo.contact.astype(float), (n, 1))
    cx, cz, h = table["contact_x_m"], table["contact_z_m"], table["contact_height_m"]
    ok = (cx >= 0.0) & (cx <= COURT_WIDTH_M) & (cz >= 0.5) & (cz <= COURT_LENGTH_M)
    p0[ok, 0] = np.array([geo.x_from_forehand(float(x)) for x in cx[ok]])
    p0[ok, 2] = cz[ok]
    high = (h >= 0.1) & (h <= 2.5)
    p0[high, 1] = h[high]
    wall = fly_many(p0, speed, table["elev"], table["dir"])
    return wall[:, 1], np.array([geo.forehand_x(float(x)) for x in wall[:, 0]])


def _noise(latent: dict[str, Any], family: int, k: int) -> np.ndarray:
    """Noise channel k of a family: its own seeded stream, drawn on first use and then kept for the day."""
    key = (family, k)
    if key not in latent["cache"]:
        rng = np.random.default_rng([latent["seed"], latent["day"], family, k])
        latent["cache"][key] = rng.standard_normal(latent["n"])
    return latent["cache"][key]


def simulate_day(seed: int, day: int, config: SimConfig = SimConfig(), wall: bool = False) -> tuple[Day, Outcomes]:
    """Day `day` (1 or 2) of made-up study `seed`: what instruments see, and the ball columns for the gate."""
    table = base_table(base_seed(seed, day), config.per_block)
    block = table["block"]
    names = list(synthetic.BLOCKS)
    n, n_blocks = len(block), len(names)
    rng = np.random.default_rng([int(seed), int(day), 1])
    latent: dict[str, Any] = {"seed": int(seed), "day": int(day), "n": n, "block": block, "config": config,
                              "cache": {}, "table": table}
    for key in ("h_lag", "h_sweet", "e_lag", "e_elbow", "e_speed", "e_roll", "e_sweet", "yaw_jitter", "s_n3",
                "s_n4"):
        latent[key] = rng.standard_normal(n)
    latent["block_effect"] = config.block_sd_mps * rng.standard_normal(n_blocks)
    latent["yaw_block"] = 8.0 * rng.standard_normal(n_blocks)
    latent["strap_block"] = 1.0 * rng.standard_normal(n_blocks)
    latent["has_watch"] = rng.random(n) >= config.missing_share
    latent["has_sound"] = rng.random(n) >= config.missing_share
    position = np.concatenate([np.arange(config.per_block) / max(config.per_block - 1, 1)] * n_blocks)
    latent["position"] = position                     # 0 at a block's first hit, 1 at its last
    speed = (table["speed"] + config.beta * (latent["h_lag"] + latent["h_sweet"]) + latent["block_effect"][block]
             - config.drift_mps * (position - 0.5))
    columns = [speed]
    out_names: tuple[str, ...] = (OUTCOME,)
    if wall:
        wall_y, wall_x = wall_points(table, speed)
        columns += [wall_y, wall_x]
        out_names = (OUTCOME, "wall_y_m", "wall_x_m")
    values = np.column_stack(columns)
    if config.null:
        values = values[rng.permutation(n)]
    session = f"mock-discovery-{int(seed)}-day{int(day)}"
    sim_day = Day(session=session, label="MOCK", hit_ids=[f"{session}-{i + 1:03d}" for i in range(n)],
                  blocks=[names[b] for b in block], features=np.column_stack([table[f] for f in FEATURES]),
                  feature_names=tuple(FEATURES), arrays=lambda: materialise(latent),
                  notes=["made-up data: every number is MOCK"], latent=latent)
    return sim_day, Outcomes(names=out_names, values=values)


def channel(day: Day, key: tuple) -> np.ndarray:
    """One readable channel's value for every hit of a simulated day (NaN where its sensor is missing)."""
    lat = day.latent
    if not lat:
        raise DiscoveryError("this day is not a simulated one: it has no hidden table")
    table, block, kind = lat["table"], lat["block"], key[0]
    nan_watch = np.where(lat["has_watch"], 0.0, np.nan)
    nan_sound = np.where(lat["has_sound"], 0.0, np.nan)
    if kind == "lag":
        return LAG_MEAN_DEG + LAG_SD_DEG * lat["h_lag"] + LAG_READ_SD_DEG * lat["e_lag"]
    if kind == "elbow":
        return table["elbow_deg"] + 0.5 * lat["e_elbow"]
    if kind == "wrist_speed":
        return table["hand_speed_mps"] + 0.08 * lat["e_speed"]
    if kind == "yaw":
        return lat["yaw_block"][block] + 0.05 * lat["yaw_jitter"]
    if kind == "roll_peak":
        return table["roll_rate_dps"] + 10.0 * lat["e_roll"] + nan_watch
    if kind == "strap":
        return lat["strap_block"][block] + nan_watch
    if kind == "sweet":
        high = np.exp(2.0 * (SWEET_GAIN * lat["h_sweet"] + SWEET_READ_SD * lat["e_sweet"]))
        return np.log(high + 0.01 * np.exp(0.4 * lat["s_n3"]) + 0.01 * np.exp(0.4 * lat["s_n4"])) + nan_sound
    if kind == "sound_noise":
        return 0.4 * (lat["s_n3"] - lat["s_n4"]) + nan_sound
    if kind == "face":
        joint, df = int(key[1]), int(key[2])
        value = 0.62 + 0.01 * joint + 0.01 * _noise(lat, 2, joint * (2 * FACE_FRAMES + 1) + df + FACE_FRAMES)
        if joint == 0 and df == 0:      # the posture channel sags with the block's clock when drift is on
            value = value - SAG_M * (lat["config"].drift_mps != 0.0) * lat["position"]
        return value
    if kind == "gyro":
        return 0.3 * _noise(lat, 3, int(key[1])) + nan_watch
    raise DiscoveryError(f"the simulator has no channel called {key}")


def _turn(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """2-D vectors (..., 2) turned anticlockwise by angle (radians, one per row)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], axis=-1)


def materialise(latent: dict[str, Any]) -> Arrays:
    """The skeleton, watch and sound arrays of a simulated day, built so every channel reads back exactly."""
    n = latent["n"]
    day = Day("", "MOCK", [""] * n, [""] * n, np.zeros((n, 0)), (), ([], [], []), latent=latent)
    fill = np.random.default_rng([latent["seed"], latent["day"], 9])
    t = (np.arange(FRAMES) - CONTACT) / FPS
    J = np.zeros((n, FRAMES, 33, 3))
    static = {11: (-0.19, 0.50, 0.0), 12: (0.19, 0.50, 0.0), 13: (-0.25, 0.25, 0.05), 15: (-0.30, 0.02, 0.10),
              17: (-0.31, -0.05, 0.12), 19: (-0.30, -0.07, 0.13), 21: (-0.28, -0.03, 0.12),
              23: (-0.15, 0.0, 0.0), 24: (0.15, 0.0, 0.0)}
    for joint, xyz in static.items():
        J[:, :, joint] = xyz
    for joint in range(FACE_JOINTS):                      # the face: steady, with a little vertical jitter
        J[:, :, joint, 0] = 0.02 * (joint - 5)
        J[:, :, joint, 2] = 0.08
        J[:, :, joint, 1] = 0.62 + 0.01 * joint + 0.01 * fill.standard_normal((n, FRAMES))
        for df in range(-FACE_FRAMES, FACE_FRAMES + 1):
            J[:, CONTACT + df, joint, 1] = channel(day, ("face", joint, df))
    # the right arm at contact, in the x-y plane: shoulder, elbow angle, forearm, wrist lag, hand
    lean = math.radians(35.0)
    u = np.array([math.sin(lean), -math.cos(lean)])
    shoulder = np.array([0.19, 0.50])
    elbow = shoulder + 0.30 * u
    forearm = _turn(np.tile(-u, (n, 1)), np.radians(channel(day, ("elbow",))))
    wrist = elbow + 0.27 * forearm
    lag = np.radians(channel(day, ("lag",)))
    arm = {14: np.tile(elbow, (n, 1)), 16: wrist, 20: wrist + 0.09 * _turn(forearm, lag),
           18: wrist + 0.08 * _turn(forearm, lag + 0.3), 22: wrist + 0.05 * _turn(forearm, lag - 0.5)}
    speed = channel(day, ("wrist_speed",))
    for joint, xy in arm.items():                         # the arm moves towards the front wall at hand speed
        J[:, :, joint, 0] = xy[:, None, 0]
        J[:, :, joint, 1] = xy[:, None, 1]
        J[:, :, joint, 2] = -speed[:, None] * t[None, :]
    ankle_y = wrist[:, 1] - latent["table"]["contact_height_m"]
    for side, (hip, knee, ankle, heel, toe) in ((-1.0, (23, 25, 27, 29, 31)), (1.0, (24, 26, 28, 30, 32))):
        J[:, :, ankle] = np.stack([np.full(n, side * 0.20), ankle_y, np.zeros(n)], axis=1)[:, None, :]
        J[:, :, knee] = 0.5 * (J[:, :, hip] + J[:, :, ankle]) + np.array([0.0, 0.0, 0.05])
        J[:, :, heel] = J[:, :, ankle] + np.array([0.0, -0.05, -0.05])
        J[:, :, toe] = J[:, :, ankle] + np.array([0.0, -0.07, 0.15])
    yaw = np.radians(channel(day, ("yaw",)))[:, None, None]  # the camera's view of the player, turned per block
    x, z = J[..., 0].copy(), J[..., 2].copy()
    J[..., 0] = x * np.cos(yaw) - z * np.sin(yaw)
    J[..., 2] = x * np.sin(yaw) + z * np.cos(yaw)
    swings = [{"times": t.copy(), "joints": J[i], "contact": CONTACT, "hand": "right"} for i in range(n)]

    tw = (np.arange(WATCH_N) - (WATCH_N - 1) / 2) / WATCH_HZ
    gyro = 0.2 * fill.standard_normal((n, WATCH_N, 3))
    peak = np.radians(np.nan_to_num(channel(day, ("roll_peak",))))
    gyro[:, :, 0] = peak[:, None] * np.exp(-0.5 * (tw[None, :] / 0.04) ** 2)
    for k in range(GYRO_NOISES):
        gyro[:, GYRO_NOISE_FIRST + k, 2] = np.nan_to_num(channel(day, ("gyro", k)))
    acc = 0.5 * fill.standard_normal((n, WATCH_N, 3))
    acc[:, :, 1] = latent["strap_block"][latent["block"]][:, None]
    watch: list[dict[str, Any] | None] = [
        {"t": tw.copy(), "gyro": gyro[i], "acc": acc[i], "quat": None} if latent["has_watch"][i] else None
        for i in range(n)]

    after = SOUND_N - SOUND_HIT
    f = np.fft.rfftfreq(after, 1.0 / SOUND_HZ)
    amp = {"low": np.ones(n), "high": np.exp(SWEET_GAIN * latent["h_sweet"] + SWEET_READ_SD * latent["e_sweet"]),
           "n3": 0.1 * np.exp(0.2 * latent["s_n3"]), "n4": 0.1 * np.exp(0.2 * latent["s_n4"])}
    spectrum = np.zeros((n, len(f)), dtype=complex)
    for band, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        phase = fill.uniform(0.0, 2.0 * math.pi, (n, int(mask.sum())))
        spectrum[:, mask] = (amp[band][:, None] / math.sqrt(mask.sum())) * np.exp(1j * phase)
    samples = np.concatenate([1e-3 * fill.standard_normal((n, SOUND_HIT)),
                              np.fft.irfft(spectrum, n=after, axis=1)], axis=1)
    sound: list[dict[str, Any] | None] = [
        {"rate_hz": SOUND_HZ, "samples": samples[i], "hit_index": SOUND_HIT} if latent["has_sound"][i] else None
        for i in range(n)]
    return swings, watch, sound
