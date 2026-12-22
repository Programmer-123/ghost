"""Data sets: simulated players of one world, their observed context, test blocks and Monte Carlo truth.
Owner: aryan.

A World holds, per player, only what methods may see (features, block records, the 60 observed shots) plus the truth
the forecasts are scored against, and for test worlds the hidden Player records the try/keep loop needs to run new
test blocks. Generation runs in up to 4 worker processes; every random stream is seeded (params.SEED_DEFAULT,
params.PURPOSE). Every number is MOCK.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field

import numpy as np

from coachmodel import features as F
from coachmodel import params as P
from coachmodel import sim
from coachmodel.packs import Pack, make_named_pack, make_random_pack, prior, random_pack_seeds

TRAIN_CTX = "train"
RAW_KEYS = ("raw_w", "raw_c", "raw_miss", "raw_in")  # phase 2: the observed baseline shots in full


@dataclass
class World:
    name: str
    variant: str
    packs: list[Pack]
    pack_idx: np.ndarray
    level: np.ndarray  # 0 rec, 1 club, 2 elite
    seeds: list[tuple]
    shots: np.ndarray  # (N, 60, 4): observed v, a, b and score of the 60 baseline shots
    f_player: np.ndarray
    f_sens: np.ndarray
    f_slots: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    opt: np.ndarray
    R_obs: np.ndarray
    score_sd: np.ndarray
    ctx: dict  # name -> (cand (N, 3), vec (N, 3, NB))
    G: np.ndarray
    pts: np.ndarray
    launch: np.ndarray
    body: np.ndarray
    din: np.ndarray
    g: np.ndarray
    sigma_s: np.ndarray
    players: list | None = None
    split: np.ndarray | None = None  # 0 stage 1, 1 stage 2, 2 validation (training worlds)
    redraws: int = 0
    stats: dict = field(default_factory=dict)
    # phase 2 (ZOO.md 2): the 60 observed baseline shots in full, exactly what ObsShots holds (observables), float32
    raw_w: np.ndarray | None = None  # (N, 60, 8) observed slots
    raw_c: np.ndarray | None = None  # (N, 60) observed incoming difficulty
    raw_miss: np.ndarray | None = None  # (N, 60, 2) miss_u, miss_v
    raw_in: np.ndarray | None = None  # (N, 60) in flag

    def __len__(self) -> int:
        return len(self.level)

    def S_of(self, idx: np.ndarray | None = None) -> np.ndarray:
        S = np.stack([p.S for p in self.packs])
        return S[self.pack_idx if idx is None else self.pack_idx[idx]]

    def priors(self) -> list:
        return [prior(p) for p in self.packs]

    def obs_shots(self, i: int) -> F.ObsShots:
        s = self.shots[i]
        z = np.zeros(len(s))
        return F.ObsShots(np.zeros((len(s), P.K)), s[:, 0], s[:, 1], s[:, 2], z, s[:, 3], z, z, z.astype(bool))

    def subset(self, idx: np.ndarray) -> "World":
        """A view of some players (arrays are indexed copies; packs are shared)."""
        take = {k: getattr(self, k)[idx] for k in ("pack_idx", "level", "shots", "f_player", "f_sens", "f_slots",
                                                   "mean", "sd", "opt", "R_obs", "score_sd", "G", "pts", "launch",
                                                   "body", "din", "g", "sigma_s")}
        ctx = {k: (c[idx], v[idx]) for k, (c, v) in self.ctx.items()}
        raw = {k: getattr(self, k)[idx] for k in RAW_KEYS if getattr(self, k) is not None}
        return World(self.name, self.variant, self.packs, seeds=[self.seeds[i] for i in idx], ctx=ctx,
                     players=None if self.players is None else [self.players[i] for i in idx],
                     split=None if self.split is None else self.split[idx], **take, **raw)


def _contexts(pack: Pack, pl: sim.Player, pf: F.PlayerFeatures, pr, mode: str) -> dict:
    r = sim.player_rng(pl.seed, "context")
    if mode == "train":
        k = int(r.choice(np.array(P.TRAIN_TESTED_K)))
        recs = []
        for c in r.choice(P.N_CAND, k, replace=False):
            nb = int(r.choice(np.array(P.TRAIN_BLOCKS)))
            recs.append(F.block_record(pf, pr, int(c), [sim.run_block(pack, pl, int(c), r) for _ in range(nb)]))
        return {TRAIN_CTX: F.stack_blocks(recs)}
    c1, c2, c3 = (int(c) for c in r.choice(P.N_CAND, 3, replace=False))
    b = {c: [sim.run_block(pack, pl, c, r)] for c in (c1, c2, c3)}
    b[c1] += [sim.run_block(pack, pl, c1, r) for _ in range(3)]
    one = F.block_record(pf, pr, c1, b[c1][:1])
    return {"k0": F.stack_blocks([]), "k1": F.stack_blocks([one]),
            "k3": F.stack_blocks([one, F.block_record(pf, pr, c2, b[c2]), F.block_record(pf, pr, c3, b[c3])]),
            "k1x4": F.stack_blocks([F.block_record(pf, pr, c1, b[c1])])}


def one_player(pack: Pack, seed: tuple, variant: str, level: str | None, n_mc: int, mode: str,
               keep: bool) -> dict:
    pl, dr = sim.make_player(pack, seed, variant, level, n_mc)
    tr = sim.truth(pack, pl, dr)
    sh = sim.observed_baseline(pack, pl)
    pr = prior(pack)
    pf = F.player_features(F.Observed(sh, pl.z, pl.level, sim.r_obs(pl), pr))
    return {"level": pf.level, "shots": np.column_stack([sh.v, sh.a, sh.b, sh.score]), "f_player": pf.f_player,
            "f_sens": pf.f_sens, "f_slots": pf.f_slots, "mean": pf.mean, "sd": pf.sd, "opt": pf.opt,
            "R_obs": pf.R_obs, "score_sd": pf.score_sd, "ctx": _contexts(pack, pl, pf, pr, mode), "G": tr.G,
            "pts": tr.pts, "launch": tr.launch, "body": tr.body, "din": tr.din, "g": tr.g, "sigma_s": tr.sigma_s,
            "player": pl if keep else None,
            # phase 2 (additive): the same observed shots in full; no random stream is touched
            "raw_w": sh.w.astype(np.float32), "raw_c": sh.c.astype(np.float32),
            "raw_miss": np.column_stack([sh.miss_u, sh.miss_v]).astype(np.float32),
            "raw_in": sh.inn.astype(np.float32)}


def _chunk(job: tuple) -> list[dict]:
    from threadpoolctl import threadpool_limits
    packs, items, variant, n_mc, mode, keep = job
    with threadpool_limits(1):
        return [one_player(packs[pi], seed, variant, level, n_mc, mode, keep) | {"pack_i": pi, "seed": seed}
                for pi, seed, level in items]


def generate(name: str, packs: list[Pack], items: list[tuple], variant: str, n_mc: int, mode: str, keep: bool,
             procs: int = 4, chunk: int = 64) -> World:
    """items: (pack index, player seed, level or None). Runs in `procs` processes (1 = in this process)."""
    jobs = [(packs, items[i:i + chunk], variant, n_mc, mode, keep) for i in range(0, len(items), chunk)]
    if procs > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(procs) as pool:
            parts = pool.map(_chunk, jobs, chunksize=1)
    else:
        parts = [_chunk(j) for j in jobs]
    rows = [r for part in parts for r in part]
    ctx_names = list(rows[0]["ctx"])
    st = lambda k: np.stack([r[k] for r in rows])  # noqa: E731
    return World(name, variant, packs, pack_idx=np.array([r["pack_i"] for r in rows]),
                 level=np.array([r["level"] for r in rows]), seeds=[r["seed"] for r in rows], shots=st("shots"),
                 f_player=st("f_player"), f_sens=st("f_sens"), f_slots=st("f_slots"), mean=st("mean"), sd=st("sd"),
                 opt=st("opt"), R_obs=st("R_obs"), score_sd=np.array([r["score_sd"] for r in rows]),
                 ctx={c: (np.stack([r["ctx"][c][0] for r in rows]), np.stack([r["ctx"][c][1] for r in rows]))
                      for c in ctx_names},
                 G=st("G"), pts=st("pts"), launch=st("launch"), body=st("body"), din=st("din"), g=st("g"),
                 sigma_s=np.array([r["sigma_s"] for r in rows]),
                 players=[r["player"] for r in rows] if keep else None,
                 **{k: st(k) for k in RAW_KEYS})


def _split(n_units: int, seed: int, code: int) -> np.ndarray:
    r = np.random.default_rng([seed, P.PURPOSE["split"], code])
    order = r.permutation(n_units)
    n_val, n_s2 = int(round(P.VAL_SHARE * n_units)), int(round(P.STAGE2_SHARE * n_units))
    split = np.zeros(n_units, int)
    split[order[:n_val]] = 2
    split[order[n_val:n_val + n_s2]] = 1
    return split


def generalist(sizes: dict, seed: int, procs: int = 4) -> World:
    """Random packs only (seeds >= 10000): the named packs and their seeds never appear here."""
    packs = [make_random_pack(s) for s in random_pack_seeds(sizes["gen_packs"])]
    items = [(pi, (seed, P.PURPOSE["gen"], pi, j), None) for pi in range(len(packs))
             for j in range(sizes["gen_per_pack"])]
    w = generate("generalist", packs, items, "nominal", sizes["n_mc_train"], "train", False, procs)
    w.split = _split(len(packs), seed, 0)[w.pack_idx]
    return w


def specialist(pack_name: str, sizes: dict, seed: int, procs: int = 4) -> World:
    code = P.NAMED_PACKS.index(pack_name)
    items = [(0, (seed, P.PURPOSE["spec"], code, i), None) for i in range(sizes["spec_players"])]
    w = generate(f"specialist_{pack_name}", [make_named_pack(pack_name)], items, "nominal", sizes["n_mc_train"],
                 "train", False, procs)
    w.split = _split(len(w), seed, 1 + code)
    return w


def test_world(world_name: str, sizes: dict, seed: int, procs: int = 4) -> World:
    pack_name, variant = P.WORLD_PACK[world_name]
    code = P.TEST_WORLDS.index(world_name)
    levels = [lv for lv in P.LEVELS for _ in range(sizes["test_per_level"])]
    items = [(0, (seed, P.PURPOSE["test"], code, i), lv) for i, lv in enumerate(levels)]
    return generate(world_name, [make_named_pack(pack_name)], items, variant, sizes["n_mc_test"], "test", True,
                    procs)


def validation_world(per_level: int, n_mc: int, seed: int, procs: int = 4) -> World:
    """Phase 2 (ZOO.md 2): `wall_drive_val`, nominal, `per_level` players per level, player seeds (seed, 13, i)
    (purpose 13 "zoo_val", disjoint from every phase-1 stream), contexts k0, k1, k3 and k1x4 as for test worlds."""
    levels = [lv for lv in P.LEVELS for _ in range(per_level)]
    items = [(0, (seed, P.PURPOSE["zoo_val"], i), lv) for i, lv in enumerate(levels)]
    return generate("wall_drive_val", [make_named_pack("wall_drive")], items, "nominal", n_mc, "test", False, procs)


__all__ = ["RAW_KEYS", "TRAIN_CTX", "World", "generalist", "generate", "one_player", "specialist", "test_world",
           "validation_world"]
