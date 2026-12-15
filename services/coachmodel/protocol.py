"""The try/keep loop for a predictor, and the policies that are not predictors (B1, B1N, M0). Owner: aryan.

Loop, per player: each round, among allowed candidates passing the TRY bar (untested, or tested with fewer than 4
blocks; no new candidate once 3 are in the context) pick the highest utility; none: stop. Run one test block, pool
it, forecast again; KEEP if it now passes the FULL bar and its own pooled score change has z >= 1.0; then stop.
End: one kept change or "no change". Test blocks come from the player's "loop" stream keyed by (candidate, block
number), so every method that tests the same candidate sees the same shots (common random numbers). MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import sim
from coachmodel.baselines import Inputs, Predictor, make_inputs
from coachmodel.data import World


@dataclass
class LoopRecord:
    kept: int = -1
    tests: int = 0
    picks: list = field(default_factory=list)
    grades: list = field(default_factory=list)
    blocks: dict = field(default_factory=dict)  # cand -> list of (instructed, control) ObsShots
    order: list = field(default_factory=list)  # tested candidates in first-test order

    @property
    def first_pick(self) -> int:
        return self.picks[0] if self.picks else -1


def guard_inputs(w: World, idx: np.ndarray) -> D.GuardInputs:
    pri = w.priors()
    pk = w.pack_idx[idx]
    return D.GuardInputs(level=w.level[idx], shared=np.stack([pri[i].shared for i in pk]),
                         forbidden=np.array([pri[i].forbidden for i in pk]), band=np.array([pri[i].band for i in pk]),
                         mean=w.mean[idx], opt=w.opt[idx], sd=w.sd[idx], R_obs=w.R_obs[idx])


def _pf(w: World, i: int) -> F.PlayerFeatures:
    return F.PlayerFeatures(int(w.level[i]), w.f_player[i], w.f_sens[i], w.f_slots[i], w.mean[i], w.sd[i], w.opt[i],
                            w.R_obs[i], float(w.score_sd[i]))


def _block(w: World, i: int, rec: LoopRecord, cand: int) -> F.BlockRecord:
    pl = w.players[i]
    pack = w.packs[w.pack_idx[i]]
    nb = len(rec.blocks.get(cand, []))
    shots = sim.run_block(pack, pl, cand, sim.player_rng(pl.seed, "loop", cand, nb))
    if cand not in rec.blocks:
        rec.blocks[cand] = []
        rec.order.append(cand)
    rec.blocks[cand].append(shots)
    rec.tests += 1
    pr = w.priors()[w.pack_idx[i]]
    return F.block_record(_pf(w, i), pr, cand, rec.blocks[cand])


def _context(w: World, i: int, rec: LoopRecord) -> tuple[np.ndarray, np.ndarray]:
    pr = w.priors()[w.pack_idx[i]]
    pf = _pf(w, i)
    return F.stack_blocks([F.block_record(pf, pr, c, rec.blocks[c]) for c in rec.order])


def _forecast(pred: Predictor, w: World, idx: np.ndarray, recs: list[LoopRecord], oracle: bool):
    ctx = [_context(w, i, recs[i]) for i in idx]
    blk = (np.stack([c for c, _ in ctx]), np.stack([v for _, v in ctx]))
    x = make_inputs(w, idx, blk=blk, with_truth=oracle)
    return pred.predict(x)


def run_loop(pred: Predictor, w: World, rules: D.Rules = D.DEFAULT, idx: np.ndarray | None = None) -> list:
    """The try/keep loop of section 6 for every player of a test world. Returns one LoopRecord per player."""
    if w.players is None:
        raise P.CoachModelError(f"world {w.name} has no player records; the loop needs a test world")
    idx = np.arange(len(w)) if idx is None else np.asarray(idx)
    n = len(idx)
    oracle = pred.name == "ORACLE"
    recs_all = {int(i): LoopRecord() for i in idx}
    recs = [recs_all.get(i) for i in range(len(w))]
    g = guard_inputs(w, idx)
    allowed = D.guards(g, rules)["all"]
    level = w.level[idx]
    shared_c = g.shared[:, F.CAND_SLOT]
    mu, sd = _forecast(pred, w, idx, recs, oracle)
    done = np.zeros(n, bool)
    while True:
        act = np.flatnonzero(~done & (np.array([recs[i].tests for i in idx]) < rules.max_tests[level]))
        if len(act) == 0:
            break
        ok = allowed[act] & D.try_bar(mu[act], sd[act], level[act], rules)
        nblk = np.zeros((len(act), P.N_CAND), int)
        for r, a in enumerate(act):
            for c, b in recs[idx[a]].blocks.items():
                nblk[r, c] = len(b)
        distinct = (nblk > 0).sum(1)
        ok &= nblk < rules.max_blocks
        ok &= (nblk > 0) | (distinct < rules.max_distinct)[:, None]
        u = np.where(ok, D.utility(mu[act], level[act], rules), -np.inf)
        has = ok.any(1)
        done[act[~has]] = True
        act = act[has]
        if len(act) == 0:
            break
        pick = np.argmax(u[has], axis=1)
        full_now = D.full_bar(mu[act], sd[act], level[act], rules)
        z = np.zeros(len(act))
        for r, (a, c) in enumerate(zip(act, pick)):
            rec = recs[idx[a]]
            if c not in rec.blocks:
                rec.grades.append(D.grade(bool(full_now[r, c]), bool(shared_c[a, c]), int(level[a])))
            rec.picks.append(int(c))
            z[r] = _block(w, int(idx[a]), rec, int(c)).z
        mu_n, sd_n = _forecast(pred, w, idx[act], recs, oracle)
        mu[act], sd[act] = mu_n, sd_n
        full = D.full_bar(mu_n, sd_n, level[act], rules)[np.arange(len(act)), pick]
        keep = full & (z >= rules.own_z_keep)
        for a, c in zip(act[keep], pick[keep]):
            recs[idx[a]].kept = int(c)
        done[act[keep]] = True
    return [recs[i] for i in idx]


def textbook_picks(mean: np.ndarray, shared: np.ndarray, level: int, all_slots: bool = False) -> list[int]:
    """B1's picks in order of distance: slots (shared only, or all for B1N) at least 1.0 nu from the norm 0, each
    cued towards 0 at the level's textbook dose."""
    slots = [j for j in np.argsort(-np.abs(mean)) if (all_slots or shared[j]) and abs(mean[j]) >= P.TEXTBOOK_MIN_NU]
    dose = P.TEXTBOOK_DOSE[P.LEVELS[level]]
    return [sim.cand_index(int(j), -int(np.sign(mean[j])), dose) for j in slots]


def run_untested(w: World, all_slots: bool) -> list:
    """B1 (shared slots) or B1N (all slots): keep the textbook pick with no test."""
    out = []
    for i in range(len(w)):
        picks = textbook_picks(w.mean[i], w.packs[w.pack_idx[i]].shared, int(w.level[i]), all_slots)
        rec = LoopRecord()
        if picks:
            rec.picks, rec.grades, rec.kept = [picks[0]], ["untested"], picks[0]
        out.append(rec)
    return out


def run_m0(w: World, rules: D.Rules = D.DEFAULT) -> list:
    """M0: test B1's picks in order; keep on pooled one-sided z >= 1.645; retest when 0.5 <= z < 1.645."""
    out = []
    for i in range(len(w)):
        lv = int(w.level[i])
        picks = textbook_picks(w.mean[i], w.packs[w.pack_idx[i]].shared, lv)
        rec, ptr = LoopRecord(), 0
        while rec.tests < rules.max_tests[lv] and ptr < len(picks):
            c = picks[ptr]
            if c not in rec.blocks:
                rec.grades.append("textbook")
            rec.picks.append(c)
            z = _block(w, i, rec, c).z
            if z >= P.M0_Z_KEEP:
                rec.kept = c
                break
            if not (P.M0_Z_RETEST <= z < P.M0_Z_KEEP and len(rec.blocks[c]) < rules.max_blocks):
                ptr += 1
        out.append(rec)
    return out


def summarise(recs: list, w: World, seed: int, oracle_gain: np.ndarray | None = None) -> list[dict]:
    """Loop rows: overall and per level. "No change" counts as G = 0."""
    kept = np.array([r.kept for r in recs])
    has = kept >= 0
    ii = np.arange(len(recs))
    kc = np.where(has, kept, 0)
    G = np.where(has, w.G[ii, kc], 0.0)
    pts = np.where(has, w.pts[ii, kc], 0.0)
    dose = F.CAND_DOSE[kc]
    shift = np.abs(w.g[ii, kc])
    first = np.array([r.first_pick for r in recs])
    first_hit = np.where(first >= 0, w.G[ii, np.where(first >= 0, first, 0)] > 0, False)
    tests = np.array([r.tests for r in recs])
    conf = np.array([bool(r.grades) and r.grades[0] == "confident" for r in recs])
    rows = []
    for name, m in [("all", np.ones(len(recs), bool))] + [(lv, w.level == k) for k, lv in enumerate(P.LEVELS)]:
        n = int(m.sum())
        if n == 0:
            continue
        lo, hi = M.bootstrap_mean(G[m], seed)
        harm = int((has & (G < -P.HARM_DELTA) & m).sum())
        hp, hlo, hhi = M.wilson(harm, n)
        nk = int((has & m).sum())
        nf = int(((first >= 0) & m).sum())
        nc = int((conf & m).sum())
        row = {"level": name, "players": n, "mean_G": float(G[m].mean()), "mean_G_lo": lo, "mean_G_hi": hi,
               "mean_pts": float(pts[m].mean()), "harm_rate": hp, "harm_lo": hlo, "harm_hi": hhi, "harm_n": harm,
               "keep_rate": nk / n, "keeps": nk,
               "precision": float((G[has & m] > 0).mean()) if nk else float("nan"),
               "tests_used": float(tests[m].mean()),
               "first_pick_hit": float(first_hit[m & (first >= 0)].mean()) if nf else float("nan"),
               "mean_kept_dose": float(dose[has & m].mean()) if nk else float("nan"),
               "mean_kept_shift_nu": float(shift[has & m].mean()) if nk else float("nan"),
               "confident_share": nc / nf if nf else float("nan"),
               "confident_hit": float(first_hit[conf & m].mean()) if nc else float("nan")}
        if oracle_gain is not None:
            row["regret"] = float(oracle_gain[m].mean() - G[m].mean())
        rows.append(row)
    return rows


def kept_gain(recs: list, w: World) -> np.ndarray:
    kept = np.array([r.kept for r in recs])
    ii = np.arange(len(recs))
    return np.where(kept >= 0, w.G[ii, np.where(kept >= 0, kept, 0)], 0.0)


__all__ = ["Inputs", "LoopRecord", "guard_inputs", "kept_gain", "run_loop", "run_m0", "run_untested", "summarise",
           "textbook_picks"]
