"""The MOCK simulator: a population of made-up players, each playing the plan on two days. Owner: aryan.

It mirrors model/synthetic.py and reuses everything that file exports: the court (INFO), the usual swing's
means and spreads (BASE), the ten blocks and their shifts (BLOCKS), the launch slopes (SPEED_PER_HAND,
ELEV_PER_ROLL, ELEV_PER_HEIGHT, DIR_PER_HAND_FOOT, DIR_PER_TURN) and the ball's noise (NOISE). Each player
draws their own version of every one of them from a population (POPULATION; the spreads are assumptions,
and everything this file makes is MOCK):

    usual swing      BASE mean + usual_sd * BASE spread * N(0, 1), per feature
    spreads          BASE spread * exp(spread_log_sd * N(0, 1))
    block shifts     BLOCKS shift * exp(execution_log_sd * N(0, 1)): how strongly they make each change
    launch slopes    synthetic constant * exp(slope_log_sd * N(0, 1))
    ball noise       NOISE * exp(noise_log_sd * N(0, 1))

One deliberate change from model/synthetic.py: the player aims at the target. The usual swing's ball lands on
INFO's target (0.8 m from the forehand wall, 1.78 m high) give or take an aim bias of aim_sd_m per axis. In
model/synthetic.py the usual swing lands about 0.5 m below its own target, so a fix that raises the ball wins
for almost every fault and coach/trial_design.py FAULT_FIXES could never be the right answer for late
contact or an open face (docs/frontier/ONBOARDING.md shows the numbers).

Worlds: "standard" (as model/synthetic.py: forearm roll moves the wall height, so the watch carries part of
the signal), "null" (each ball given to another drive of the same day, as synthetic's null=True) and
"watch-noise" (forearm roll moves nothing, so every watch number is pure noise). The flight is physics/ball.py's
gravity and drag (coach/rules_fix.fly_to_front_wall), stepped for many balls at once; a test checks the two
land within a millimetre of each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from acoustic.geometry import geometry_from_dict
from coach.hit_table import HIT_TABLE_COLUMNS
from coach.hits import HitTable
from coach.rules_fix import contact_point
from model import synthetic
from model.synthetic import (
    BASE, BLOCKS, DIR_PER_HAND_FOOT, DIR_PER_TURN, ELEV_PER_HEIGHT, ELEV_PER_ROLL, INFO, NOISE, SPEED_PER_HAND,
)
from onboarding.plan import wall_target
from physics.ball import _K_DRAG, GRAVITY

POPULATION: dict[str, float] = {
    "usual_sd": 0.5,  # a player's usual swing sits this many BASE spreads (one sd) from BASE's means
    "spread_log_sd": 0.2,
    "execution_log_sd": 0.3,
    "slope_log_sd": 0.25,
    "noise_log_sd": 0.25,
    "aim_sd_m": 0.05,
}
WORLDS = ("standard", "null", "watch-noise")
PER_BLOCK = 19  # as model/synthetic.py and the data day
UNCLEAN = 6  # a few unclean hits spread over the blocks, as model/synthetic.py
TRAINING_DAY, HELD_OUT_DAY = 1, 2
DT = 0.0005  # the flight's time step, as coach/rules_fix.fly_to_front_wall
MAX_FLIGHT_S = 2.0


class SimulationError(ValueError):
    """A simulated player or ball can't be made as asked."""


# ---- the flight, many balls at once --------------------------------------------------------------------------

def _accel(v: np.ndarray) -> np.ndarray:
    a = -_K_DRAG * np.sqrt((v * v).sum(axis=1))[:, None] * v
    a[:, 1] -= GRAVITY
    return a


def _rk4(p: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    k1v, k1p = _accel(v), v
    k2v, k2p = _accel(v + 0.5 * dt * k1v), v + 0.5 * dt * k1v
    k3v, k3p = _accel(v + 0.5 * dt * k2v), v + 0.5 * dt * k2v
    k4v, k4p = _accel(v + dt * k3v), v + dt * k3v
    return (p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p), v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


def fly_many(p0: np.ndarray, speed: np.ndarray, elev_deg: np.ndarray, az_deg: np.ndarray,
             dt: float = DT) -> np.ndarray:
    """Where each ball reaches the front wall (court xyz, one row per ball): the same steps as
    coach/rules_fix.fly_to_front_wall, for all balls at once."""
    p = np.array(p0, dtype=float).reshape(-1, 3).copy()
    el, az = np.radians(np.asarray(elev_deg, float)), np.radians(np.asarray(az_deg, float))
    direction = np.column_stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)])
    v = np.asarray(speed, float).reshape(-1, 1) * direction
    out = np.full_like(p, np.nan)
    done = np.zeros(len(p), dtype=bool)
    t = 0.0
    while t < MAX_FLIGHT_S and not done.all():
        p1, v1 = _rk4(p, v, dt)
        hit = ~done & (p1[:, 2] <= 0.0)
        if hit.any():
            z0, z1 = p[hit, 2], p1[hit, 2]
            f = np.divide(z0, z0 - z1, out=np.ones_like(z0), where=z0 != z1)
            out[hit] = p[hit] + f[:, None] * (p1[hit] - p[hit])
            done |= hit
        p, v, t = p1, v1, t + dt
    if not done.all():
        raise SimulationError(f"{int((~done).sum())} simulated balls never reached the front wall; "
                              "check the launch speeds and angles")
    return out


# ---- players ------------------------------------------------------------------------------------------------

@dataclass
class Player:
    """One made-up player (MOCK): their usual swing, how they make each block's change, and how their swing
    sends the ball."""

    index: int
    seed: int
    world: str
    means: dict[str, float]
    spreads: dict[str, float]
    shifts: dict[str, dict[str, float]]
    slopes: dict[str, float]  # speed_per_hand, elev_per_roll, elev_per_height, dir_per_hand_foot, dir_per_turn
    noise: dict[str, float]  # speed (m/s), elev (deg), dir (deg)
    aim: tuple[float, float]  # where the usual swing lands minus the target: sideways (m), height (m)
    elev0: float = 0.0  # the launch angle and direction at BASE's means, solved so the usual swing lands on aim
    dir0: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"mock-sim-{self.world}-p{self.index:03d}"

    def launch(self, f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The noiseless launch (speed m/s, angle deg, direction deg) for swings with these features: model/synthetic.py's
        rule with this player's slopes and intercepts."""
        s = self.slopes
        speed = s["speed_per_hand"] * f["hand_speed_mps"]
        elev = (self.elev0 - s["elev_per_roll"] * (f["forearm_roll_deg"] - 130.0)
                + s["elev_per_height"] * (f["contact_height_m"] - 0.6))
        az = (self.dir0 - s["dir_per_hand_foot"] * (f["hand_vs_front_foot_m"] - 0.2)
              + s["dir_per_turn"] * (f["shoulder_turn_deg"] - 25.0))
        return speed, elev, az


def geometry_for(name: str) -> Any:
    """model/synthetic.py's court (INFO) for a made-up session."""
    return geometry_from_dict({**INFO, "session": name})


def _solve_aim(player: Player) -> None:
    """Set elev0 and dir0 so the usual swing's noiseless ball lands on the target plus the player's aim bias."""
    geo = geometry_for(player.name)
    tx, ty = wall_target(geo)
    want = np.array([tx + player.aim[0], ty + player.aim[1]])
    spot = INFO["hitting_spot"]
    p0 = contact_point(SimpleNamespace(geometry=geo), {"contact_x_m": spot["from_forehand_wall_m"],
                                                       "contact_z_m": spot["from_front_wall_m"],
                                                       "contact_height_m": player.means["contact_height_m"]})
    usual = {c: np.array([v]) for c, v in player.means.items()}
    speed = float(player.slopes["speed_per_hand"] * player.means["hand_speed_mps"])
    elev, az, h = 9.0, 1.0, 0.05
    for _ in range(12):
        pts = fly_many(np.repeat(p0[None, :], 3, axis=0), np.full(3, speed), np.array([elev, elev + h, elev]),
                       np.array([az, az, az + h]))
        got = np.array([[geo.forehand_x(float(x)), float(y)] for x, y in pts[:, :2]])
        miss = got[0] - want
        if np.abs(miss).max() < 1e-5:
            break
        jac = np.column_stack([(got[1] - got[0]) / h, (got[2] - got[0]) / h])
        step = np.linalg.solve(jac, miss)
        elev, az = elev - float(step[0]), az - float(step[1])
    else:
        raise SimulationError(f"could not aim {player.name}'s usual swing at the target")
    player.elev0, player.dir0 = 0.0, 0.0
    e_now, a_now = (float(x[0]) for x in player.launch(usual)[1:])
    player.elev0, player.dir0 = elev - e_now, az - a_now


def draw_player(index: int, seed: int = 0, world: str = "standard") -> Player:
    """Player `index` of the population with this seed. The same index and seed give the same player in every
    world; only the world's own change differs."""
    if world not in WORLDS:
        raise SimulationError(f"unknown world {world!r}; the worlds are {', '.join(WORLDS)}")
    rng = np.random.default_rng([int(seed), int(index)])
    pop = POPULATION
    means = {c: float(m + pop["usual_sd"] * s * rng.standard_normal()) for c, (m, s) in BASE.items()}
    spreads = {c: float(s * math.exp(pop["spread_log_sd"] * rng.standard_normal())) for c, (_, s) in BASE.items()}
    shifts = {b: {c: float(v * math.exp(pop["execution_log_sd"] * rng.standard_normal())) for c, v in shift.items()}
              for b, shift in BLOCKS.items()}
    base = {"speed_per_hand": SPEED_PER_HAND, "elev_per_roll": ELEV_PER_ROLL, "elev_per_height": ELEV_PER_HEIGHT,
            "dir_per_hand_foot": DIR_PER_HAND_FOOT, "dir_per_turn": DIR_PER_TURN}
    slopes = {k: float(v * math.exp(pop["slope_log_sd"] * rng.standard_normal())) for k, v in base.items()}
    noise = {k: float(v * math.exp(pop["noise_log_sd"] * rng.standard_normal())) for k, v in NOISE.items()}
    aim = (float(pop["aim_sd_m"] * rng.standard_normal()), float(pop["aim_sd_m"] * rng.standard_normal()))
    if world == "watch-noise":
        slopes["elev_per_roll"] = 0.0
    player = Player(index=int(index), seed=int(seed), world=world, means=means, spreads=spreads, shifts=shifts,
                    slopes=slopes, noise=noise, aim=aim)
    _solve_aim(player)
    return player


def base_rows(name: str, block_of: list[str], feats: dict[str, np.ndarray], cx: np.ndarray,
              cz: np.ndarray) -> list[dict[str, Any]]:
    """Hit-table rows (coach/hit_table.py columns) for made-up swings, every one a clean drive, before any ball
    numbers are filled in. MOCK."""
    rows: list[dict[str, Any]] = []
    for i, block in enumerate(block_of):
        row = {c: None for c in HIT_TABLE_COLUMNS}
        row.update({c: float(v[i]) for c, v in feats.items()})
        row.update({
            "hit_id": f"{name}-{i + 1:03d}", "session": name, "player_id": "player1", "block": block,
            "hit_no": i + 1, "event": "drive", "clip": f"MOCK_{block}.MOV", "contact_frame": 100 + i,
            "fps_real": 240.0, "cam_spot": "A", "feed": "tap", "scale_source": "height",
            "minutes_since_warmup": 2.0 + (i + 1) * 0.3, "t_contact_s": 10.0 + 4.0 * (i + 1),
            "contact_x_m": float(cx[i]), "contact_z_m": float(cz[i]), "sync_unc_ms": 2.0, "peak_rot_dps": 2000.0,
            "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "auto", "side_wall_first": False,
            "clean": True, "flags": "",
        })
        rows.append(row)
    return rows


def ball_fields(speed: float, elev: float, az: float, wall_x: float, wall_y: float, geo: Any) -> dict[str, Any]:
    """The ball columns of one made-up hit, its wall point given as the hit table measures it."""
    tx, ty = wall_target(geo)
    return {"speed_launch_mps": float(speed), "speed_launch_unc_mps": 1.0, "launch_elev_deg": float(elev),
            "launch_dir_deg": float(az), "wall_y_m": float(wall_y), "wall_x_m": float(wall_x), "wall_unc_m": 0.03,
            "miss_m": float(math.hypot(wall_x - tx, wall_y - ty)), "flight_time_s": 0.12,
            "speed_wall_mps": float(speed) * 0.9}


def play_day(player: Player, day: int = TRAINING_DAY, per_block: int = PER_BLOCK, unclean: int = UNCLEAN,
             blocks: tuple[str, ...] | None = None) -> HitTable:
    """One day of the plan for this player as a HitTable (mock=True: every number is MOCK). Day 1 is the
    training day whose blocks are dealt as cards; day 2 is the held-out day the metrics are scored on."""
    if per_block < 1:
        raise SimulationError("per_block must be at least 1")
    name = f"{player.name}-day{day}"
    geo = geometry_for(name)
    rng = np.random.default_rng([player.seed, player.index, 1000 + int(day)])
    order = tuple(BLOCKS) if blocks is None else blocks
    feats: dict[str, list[float]] = {c: [] for c in BASE}
    block_of: list[str] = []
    for block in order:
        shift = player.shifts.get(block, {})
        for _ in range(per_block):
            for c in BASE:
                feats[c].append(float(rng.normal(player.means[c] + shift.get(c, 0.0), player.spreads[c])))
            block_of.append(block)
    f = {c: np.array(v) for c, v in feats.items()}
    n = len(block_of)
    speed, elev, az = player.launch(f)
    speed = speed + rng.normal(0.0, player.noise["speed"], n)
    elev = elev + rng.normal(0.0, player.noise["elev"], n)
    az = az + rng.normal(0.0, player.noise["dir"], n)
    spot = INFO["hitting_spot"]
    cx = rng.normal(spot["from_forehand_wall_m"], 0.1, n)
    cz = rng.normal(spot["from_front_wall_m"], 0.15, n)
    rows = base_rows(name, block_of, f, cx, cz)
    table_like = SimpleNamespace(geometry=geo)
    p0 = np.array([contact_point(table_like, r) for r in rows])
    walls = fly_many(p0, speed, elev, az)
    balls = [ball_fields(speed[i], elev[i], az[i], geo.forehand_x(walls[i][0]), walls[i][1], geo) for i in range(n)]
    if player.world == "null":  # every ball goes to another swing of the same day: nothing predicts it
        balls = [balls[i] for i in rng.permutation(n)]
    for row, ball in zip(rows, balls):
        row.update(ball, t_wall_s=row["t_contact_s"] + 0.12)
    for row in rows[3:3 + unclean * 31:31][:unclean]:  # the same unclean pattern as model/synthetic.py
        row.update({"clean": False, "forearm_roll_deg": None, "flags": "watch not measured yet"})
    return HitTable(session=name, rows=rows, source="onboarding/simulate.py (MOCK)", mock=True, geometry=geo,
                    geometry_label="MOCK", player="player1")


def synthetic_days(seed: int = 0, per_block: int = PER_BLOCK) -> tuple[HitTable, HitTable]:
    """model/synthetic.py's own session (the training day) and a second draw of it as the held-out day, as the
    repo's model tests pair them (seed and seed + 1). Both MOCK."""
    train = synthetic.session(seed=seed, per_block=per_block)
    test = synthetic.session(seed=seed + 1, per_block=per_block, name=f"{synthetic.SESSION}-heldout")
    return train, test


def player_days(index: int, seed: int = 0, world: str = "standard",
                per_block: int = PER_BLOCK) -> tuple[Player, HitTable, HitTable]:
    """A simulated player with their training day and held-out day."""
    player = draw_player(index, seed, world)
    return player, play_day(player, TRAINING_DAY, per_block), play_day(player, HELD_OUT_DAY, per_block)


__all__ = [
    "HELD_OUT_DAY", "PER_BLOCK", "POPULATION", "Player", "SimulationError", "TRAINING_DAY", "UNCLEAN", "WORLDS",
    "ball_fields", "base_rows", "draw_player", "fly_many", "geometry_for", "play_day", "player_days", "synthetic_days",
]
