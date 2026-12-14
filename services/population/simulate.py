"""Made-up players and populations for the checks and the power analysis. Every number is MOCK. Owner: aryan.

Three kinds of made-up data:

1. World, draw: a population of exactly the model's kind, in standardised units. x is a 1 and d - 1
   independent standard normal features; theta_p = W z_p + u_p; each player their own noise. The checks
   with a known answer (U1 to U4, U9) run on these.
2. mock_table, mock_swings: a made-up player as a hit table, from model.synthetic.session with other planted
   launch rules (the ball is flown again with physics/ball.py, as the session does it), and made-up swing
   files of a given body size (mock_swing: a still pose with known bone lengths, jittered per frame). The
   pipeline check (U7) runs on these.
3. anchor, StudyWorld, draw_study: the ten-player study's world, as arrays. The swing features come block by
   block from model.synthetic's own BASE and BLOCKS; wall height and wall sideways are straight lines in
   the features whose slopes and noise are read off model.synthetic.session by least squares (the anchor).
   Players differ from the anchor in two ways, each with one dial:

       slope_p = (+ or -) anchor slope  +  extra * (the anchor's typical slope) * N(0, 1)

   flip: the share of players for whom a feature moves the ball the opposite way (0 = everybody is the
   anchor; 0.5 = the direction is anybody's guess, but which features matter is still common knowledge).
   extra: a further own slope on every feature, so that which features matter differs too. pattern = 0
   removes the anchor's slopes altogether: with extra = 1 that is the unrelated world, where other players
   say nothing about a new one. What is assumed, not anchored (model.synthetic has one player, so it says
   nothing about how players differ): flip and extra themselves, each player's usual ball differing by
   INTERCEPT_SD outcome spreads, and noise differing by NOISE_LOG_SD in log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from coach.hits import HitTable
from coach.rules_fix import contact_point, fly_to_front_wall
from model import synthetic
from model.data import FEATURES, dataset
from model.store import FIX_OUTCOMES
from population import model
from population.study import Prior

MOCK = "MOCK"
INTERCEPT_SD = 0.5  # ASSUMED: between-player spread of the usual ball, in outcome spreads
NOISE_LOG_SD = 0.25  # ASSUMED: between-player spread of log noise sd
BLOCK_KINDS = {"normal": ("normal", "normal-2"), "late": ("late",), "early": ("early",), "open": ("open",),
               "closed": ("closed",)}


class SimulateError(ValueError):
    """The made-up data can't be built as asked; the message says what to change."""


# ---- 1. a population of the model's own kind ------------------------------------------------------------

@dataclass(frozen=True)
class World:
    """The truth a made-up population is drawn from, in standardised units."""

    W: np.ndarray  # (d, q): theta_p = W z_p + u_p, z_p = (1, body metrics)
    tau: np.ndarray  # (d,) between-player sd of each coefficient
    noise: float = 0.3  # one hit's noise sd, the middle player
    noise_log_sd: float = NOISE_LOG_SD


@dataclass
class Population:
    Z: np.ndarray  # (P, q)
    theta: np.ndarray  # (P, d)
    noise: np.ndarray  # (P,)
    X: np.ndarray  # (P, n, d) design rows, a leading 1
    y: np.ndarray  # (P, n)


BASE_MEAN = np.array([0.0, 0.85, -0.35, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # the usual player's coefficients
BASE_TAU = 0.15


def related_world() -> World:
    """Players alike: a strong shared mean, a small spread round it."""
    return World(W=BASE_MEAN[:, None], tau=np.full(BASE_MEAN.size, BASE_TAU))


def unrelated_world() -> World:
    """Players unrelated: no shared mean, the same total size of coefficients spread evenly."""
    energy = float((BASE_MEAN ** 2).sum() + BASE_MEAN.size * BASE_TAU ** 2)
    return World(W=np.zeros((BASE_MEAN.size, 1)), tau=np.full(BASE_MEAN.size, math.sqrt(energy / BASE_MEAN.size)))


def body_world(share: float, metrics: int = 6, seed: int = 0) -> World:
    """Body metrics drive `share` of the between-player spread of every coefficient (0 = they are pure noise)."""
    if not 0.0 <= share <= 1.0:
        raise SimulateError("share must be between 0 and 1")
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(BASE_MEAN.size, metrics))
    B *= BASE_TAU * math.sqrt(share) / np.sqrt((B ** 2).sum(axis=1, keepdims=True))
    return World(W=np.concatenate([BASE_MEAN[:, None], B], axis=1),
                 tau=np.full(BASE_MEAN.size, BASE_TAU * math.sqrt(1.0 - share)))


def draw(world: World, players: int, hits: int, rng: np.random.Generator) -> Population:
    d, q = world.W.shape
    Z = np.concatenate([np.ones((players, 1)), rng.normal(size=(players, q - 1))], axis=1)
    theta = Z @ world.W.T + rng.normal(size=(players, d)) * world.tau
    noise = world.noise * np.exp(world.noise_log_sd * rng.normal(size=players))
    X = np.concatenate([np.ones((players, hits, 1)), rng.normal(size=(players, hits, d - 1))], axis=-1)
    y = np.einsum("pnd,pd->pn", X, theta) + noise[:, None] * rng.normal(size=(players, hits))
    return Population(Z=Z, theta=theta, noise=noise, X=X, y=y)


def stats_of(pop: Population, hits: int | None = None) -> model.Stats:
    X, y = (pop.X, pop.y) if hits is None else (pop.X[:, :hits], pop.y[:, :hits])
    return model.Stats(n=np.full(len(X), float(X.shape[1])), A=np.swapaxes(X, -1, -2) @ X,
                       b=np.einsum("pnd,pn->pd", X, y), c=(y ** 2).sum(-1))


# ---- 2. made-up players as hit tables ---------------------------------------------------------------------

def mock_table(seed: int, player: str, *, per_block: int = 19, name: str | None = None, roll: float = 1.0,
               height: float = 1.0, hand_foot: float = 1.0, turn: float = 1.0, noise: float = 1.0) -> HitTable:
    """A made-up player's session: model.synthetic.session with its launch rules scaled (roll: launch angle per
    degree of forearm roll; height: per metre of contact height; hand_foot: direction per metre of hand
    against front foot; turn: per degree of shoulder turn) and its launch noise scaled. 1.0 everywhere is
    model.synthetic's own player. The ball is flown again from each hit's own contact point."""
    name = name or f"mock-{player}-2026-12-05"
    table = synthetic.session(seed=seed, per_block=per_block, unclean=0, name=name)
    geo = table.geometry
    rows = []
    for r in table.rows:
        f = {c: float(r[c]) for c in synthetic.BASE}
        sp0, el0, az0 = synthetic.launch_for(f)
        sp = sp0 + noise * (float(r["speed_launch_mps"]) - sp0)
        el = (9.0 - roll * synthetic.ELEV_PER_ROLL * (f["forearm_roll_deg"] - 130.0)
              + height * synthetic.ELEV_PER_HEIGHT * (f["contact_height_m"] - 0.6)
              + noise * (float(r["launch_elev_deg"]) - el0))
        az = (1.0 - hand_foot * synthetic.DIR_PER_HAND_FOOT * (f["hand_vs_front_foot_m"] - 0.2)
              + turn * synthetic.DIR_PER_TURN * (f["shoulder_turn_deg"] - 25.0)
              + noise * (float(r["launch_dir_deg"]) - az0))
        wall = fly_to_front_wall(contact_point(SimpleNamespace(geometry=geo), r), sp, el, az)
        rows.append({**r, "player_id": player, "speed_launch_mps": float(sp), "launch_elev_deg": float(el),
                     "launch_dir_deg": float(az), "wall_y_m": float(wall[1]),
                     "wall_x_m": float(geo.forehand_x(wall[0])), "speed_wall_mps": float(sp) * 0.9,
                     "miss_m": float(math.hypot(wall[0] - geo.target[0], wall[1] - geo.target[1]))})
    return replace(table, rows=rows, player=player, source="population/simulate.py (MOCK)")


# The reference build's bone lengths (m) at height REF_HEIGHT_M. A size of 1.1 makes every bone 10% longer.
REF_HEIGHT_M = 1.78
REF_BONES = {"upper_arm": 0.30, "forearm": 0.26, "shoulder_width": 0.38, "torso": 0.50, "thigh": 0.44,
             "shin": 0.43, "neck_head": 0.25}


def mock_swing(size: float = 1.0, hand: str = "R", frames: int = 12, noise_m: float = 0.004, seed: int = 0,
               bones: dict[str, float] | None = None) -> dict[str, Any]:
    """A made-up swing file (MOCK): a still pose whose bones are `size` times REF_BONES (or `bones` exactly),
    every joint jittered by noise_m per frame, hip-centred, y up, metres, in the shape measure/hit_files.py
    writes. Only the joints body.py reads are placed; the rest stay [0, 0, 0] (missing)."""
    rng = np.random.default_rng(seed)
    b = {k: v * float(size) for k, v in REF_BONES.items()} if bones is None else dict(bones)
    side = 1.0 if str(hand).upper().startswith("R") else -1.0  # the hitting side's x sign
    J = np.zeros((33, 3))
    hw = b["shoulder_width"] / 2.0
    J[23], J[24] = [-0.09, 0.0, 0.0], [0.09, 0.0, 0.0]  # hips: hip centre at the origin
    J[11], J[12] = [-hw, b["torso"], 0.0], [hw, b["torso"], 0.0]  # shoulders
    J[0] = [0.0, b["torso"] + b["neck_head"], 0.02]  # nose
    for sgn, (knee, ankle) in ((-1.0, (25, 27)), (1.0, (26, 28))):
        J[knee] = [sgn * 0.10, -b["thigh"], 0.02]
        J[ankle] = [sgn * 0.11, -b["thigh"] - b["shin"], 0.0]
    hit_sh, hit_el, hit_wr = (12, 14, 16) if side > 0 else (11, 13, 15)
    off_sh, off_el, off_wr = (11, 13, 15) if side > 0 else (12, 14, 16)
    for sh, el, wr, out in ((hit_sh, hit_el, hit_wr, side), (off_sh, off_el, off_wr, -side)):
        upper = np.array([0.6 * out, -0.8, 0.0])
        fore = np.array([0.0, -0.6, 0.8])
        J[el] = J[sh] + b["upper_arm"] * upper / np.linalg.norm(upper)
        J[wr] = J[el] + b["forearm"] * fore / np.linalg.norm(fore)
    placed = np.abs(J).sum(axis=1) > 0
    out_frames = []
    for i in range(int(frames)):
        Ji = J + np.where(placed[:, None], rng.normal(scale=noise_m, size=J.shape), 0.0)
        out_frames.append({"t": round(i / 240.0, 6), "joints": Ji.round(5).tolist()})
    return {"id": f"mock-swing-{seed}", "fps": 240, "frames": out_frames, "contactFrame": int(frames) // 2,
            "metadata": {"coordinateSystem": "hip-centred-y-up-metres", "hand": "R" if side > 0 else "L",
                         "scale": 1.0, "scale_source": "height", "mock": True}}


def mock_swings(table: HitTable, size: float, hand: str = "R", count: int = 6, noise_m: float = 0.004,
                seed: int = 0) -> dict[str, dict[str, Any]]:
    """Made-up swing files (MOCK) for a table's first `count` clean hits, a body `size` times the reference
    build. Keyed by hit id."""
    out: dict[str, dict[str, Any]] = {}
    for i, r in enumerate([r for r in table.rows if r.get("clean")][:count]):
        sw = mock_swing(size=size, hand=hand, noise_m=noise_m, seed=seed * 1000 + i)
        sw["metadata"].update({"hit_id": str(r["hit_id"]), "session": table.session, "block": r.get("block"),
                               "player_id": r.get("player_id")})
        out[str(r["hit_id"])] = sw
    return out


# ---- 3. the ten-player study's world ----------------------------------------------------------------------

@dataclass(frozen=True)
class Anchor:
    """What one session says about the swing features and the ball: the study world's fixed part."""

    features: tuple[str, ...]
    blocks: tuple[str, ...]
    block_mean: np.ndarray  # (blocks, F) each block's mean of every feature
    feature_sd: np.ndarray  # (F,) the spread inside a block
    x_mean: np.ndarray  # (F,) over the whole session
    x_sd: np.ndarray
    y_mean: np.ndarray  # (2,) wall height, wall sideways (m)
    y_sd: np.ndarray
    slopes: np.ndarray  # (2, F) in outcome spreads per feature spread
    noise_sd: np.ndarray  # (2,) one hit's noise, m
    source: str
    label: str = MOCK


def anchor(table: HitTable | None = None, noise_sd: np.ndarray | None = None, source: str | None = None) -> Anchor:
    """The anchor from a session (default: model.synthetic.session(seed=0), every hit clean). The block layout
    is always model.synthetic's. noise_sd replaces the noise (the power command's --from-session)."""
    table = table if table is not None else synthetic.session(seed=0, unclean=0)
    ds = dataset(table, FEATURES, FIX_OUTCOMES)
    blocks = tuple(synthetic.BLOCKS)
    base = np.array([synthetic.BASE[c] for c in FEATURES])
    shift = np.array([[synthetic.BLOCKS[b].get(c, 0.0) for c in FEATURES] for b in blocks])
    x_mean = base[:, 0] + shift.mean(axis=0)
    x_sd = np.sqrt(base[:, 1] ** 2 + shift.var(axis=0))
    y_mean, y_sd = ds.Y.mean(axis=0), ds.Y.std(axis=0)
    D = np.concatenate([np.ones((ds.n, 1)), (ds.X - x_mean) / x_sd], axis=1)
    coef, *_ = np.linalg.lstsq(D, (ds.Y - y_mean) / y_sd, rcond=None)
    resid = (ds.Y - y_mean) / y_sd - D @ coef
    fitted_noise = np.sqrt((resid ** 2).sum(axis=0) / (ds.n - D.shape[1])) * y_sd
    return Anchor(features=FEATURES, blocks=blocks, block_mean=base[:, 0] + shift, feature_sd=base[:, 1],
                  x_mean=x_mean, x_sd=x_sd, y_mean=y_mean, y_sd=y_sd, slopes=coef[1:].T,
                  noise_sd=fitted_noise if noise_sd is None else np.asarray(noise_sd, float),
                  source=source or f"{table.source}, session {table.session}")


def session_noise(table: HitTable) -> np.ndarray:
    """One hit's noise in a session (m, for wall height and wall sideways): the spread left after a straight
    line in the features, by least squares. What --from-session reads."""
    ds = dataset(table, FEATURES, FIX_OUTCOMES)
    D = np.concatenate([np.ones((ds.n, 1)), (ds.X - ds.X.mean(0)) / np.where(ds.X.std(0) > 1e-12, ds.X.std(0), 1.0)], 1)
    if ds.n <= D.shape[1] + 1:
        raise SimulateError(f"session {table.session} has {ds.n} clean drives: too few to read its noise from")
    coef, *_ = np.linalg.lstsq(D, ds.Y, rcond=None)
    return np.sqrt(((ds.Y - D @ coef) ** 2).sum(axis=0) / (ds.n - D.shape[1]))


@dataclass(frozen=True)
class StudyWorld:
    anchor: Anchor
    flip: float = 0.0  # the share of players whose slope on a feature has the opposite sign to the anchor's
    extra: float = 0.0  # sd of a further own slope on every feature, in units of the anchor's typical slope
    pattern: float = 1.0  # 1 = every player has the anchor's slopes (up to sign); 0 = nobody does
    intercept_sd: float = INTERCEPT_SD
    noise_log_sd: float = NOISE_LOG_SD
    noise_scale: float = 1.0

    def typical(self) -> np.ndarray:
        """(2, 1) the anchor's typical slope for each outcome (root mean square over the features)."""
        return np.sqrt((self.anchor.slopes ** 2).mean(axis=1, keepdims=True))

    def mean(self) -> np.ndarray:
        """(2, F) the mean slope over players, anchor units."""
        return self.pattern * (1.0 - 2.0 * self.flip) * self.anchor.slopes

    def var(self) -> np.ndarray:
        """(2, F) the between-player variance of every slope, anchor units."""
        return (4.0 * self.flip * (1.0 - self.flip) * (self.pattern * self.anchor.slopes) ** 2
                + np.broadcast_to((self.extra * self.typical()) ** 2, self.anchor.slopes.shape))


@dataclass
class StudyData:
    """reps studies of P players with n hits each. label is always MOCK."""

    X: np.ndarray  # (reps, P, n, F) features in their own units
    Y: np.ndarray  # (reps, P, n, 2) wall height, wall sideways (m)
    block: np.ndarray  # (n,) index into anchor.blocks
    codes: dict[str, tuple[int, ...]]  # "normal", "late", ... -> block numbers
    slopes: np.ndarray  # (reps, P, 2, F) each player's true slopes, anchor units
    noise: np.ndarray  # (reps, P, 2) each player's true noise sd, m
    label: str = MOCK


def block_codes(blocks: tuple[str, ...]) -> dict[str, tuple[int, ...]]:
    return {kind: tuple(i for i, b in enumerate(blocks) if b in names) for kind, names in BLOCK_KINDS.items()}


def draw_study(world: StudyWorld, reps: int, players: int, hits: int, rng: np.random.Generator) -> StudyData:
    a = world.anchor
    nb = len(a.blocks)
    if hits % nb or hits < nb:
        raise SimulateError(f"hits per player must be a multiple of {nb} (the same number in every block)")
    block = np.repeat(np.arange(nb), hits // nb)
    F = len(a.features)
    X = a.block_mean[block] + a.feature_sd * rng.normal(size=(reps, players, hits, F))
    sign = np.where(rng.random((reps, players, 2, F)) < world.flip, -1.0, 1.0)
    slopes = (world.pattern * sign * a.slopes
              + world.extra * world.typical() * rng.normal(size=(reps, players, 2, F)))
    usual = world.intercept_sd * rng.normal(size=(reps, players, 2))
    noise = world.noise_scale * a.noise_sd * np.exp(world.noise_log_sd * rng.normal(size=(reps, players, 2)))
    Ys = usual[..., None, :] + np.einsum("rpnf,rpof->rpno", (X - a.x_mean) / a.x_sd, slopes)
    Y = a.y_mean + a.y_sd * Ys + noise[..., None, :] * rng.normal(size=(reps, players, hits, 2))
    return StudyData(X=X, Y=Y, block=block, codes=block_codes(a.blocks), slopes=slopes, noise=noise)


def oracle_prior(world: StudyWorld) -> Prior:
    """The prior a new player would get from infinitely many other players of this world: the truth."""
    a = world.anchor
    F = len(a.features)
    m0 = np.concatenate([np.zeros((2, 1)), world.mean()], axis=1)
    var = np.concatenate([np.full((2, 1), world.intercept_sd ** 2), world.var()], axis=1)
    S0 = np.zeros((2, F + 1, F + 1))
    S0[:, np.arange(F + 1), np.arange(F + 1)] = var
    centre = 2.0 * np.log(world.noise_scale * a.noise_sd / a.y_sd)
    nu0, s0_2 = model.match_noise(centre, np.full(2, (2.0 * world.noise_log_sd) ** 2))
    return Prior(x_mean=a.x_mean, x_sd=a.x_sd, y_mean=a.y_mean, y_sd=a.y_sd, m0=m0, S0=S0, nu0=nu0, s0_2=s0_2)


__all__ = ["Anchor", "BLOCK_KINDS", "INTERCEPT_SD", "MOCK", "NOISE_LOG_SD", "Population", "SimulateError",
           "REF_BONES", "REF_HEIGHT_M", "StudyData", "StudyWorld", "World", "anchor", "block_codes", "body_world",
           "draw", "draw_study", "mock_swing", "mock_swings", "mock_table", "oracle_prior", "related_world",
           "session_noise", "stats_of", "unrelated_world"]
