"""Check wristnet's pass bars W1 to W9 on MOCK sessions, or run the pre-registered court test. Owner: aryan.

    python -m wristnet.validate --synthetic [--json [PATH]]
    python -m wristnet.validate --real [--session SATURDAY] [--test-session SUNDAY] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN. Exits 1 if
any check fails. --real exits 3 when the court test could not give a verdict (no session, or too few usable hits):
it never exits 0 after comparing nothing. Everything --synthetic prints is MOCK and report only. The plan below
(sessions, seeds, draws, shuffles) was fixed before any result was looked at; docs/frontier/WRISTNET.md copies
the numbers it prints.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from wristnet import evaluate as ev
from wristnet import io as wio
from wristnet import minirocket as mr
from wristnet import simulate as sim
from wristnet import slow
from wristnet.predictor import WristModel
from wristnet.windows import ACC_FULL_SCALE_G, CLIP_SHARE, GYRO_FULL_SCALE_DPS, N_SAMPLES

LABEL = "MOCK"


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one; tests use a small one."""

    base_seeds: tuple[int, ...] = tuple(range(1000, 1010))  # 10 sessions of 200 hits
    w1_share: float = 0.25  # roll timing carries a quarter of the wall height's spread within blocks
    w1_draws: int = 5  # outcome draws per session
    sweep_shares: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
    sweep_draws: int = 3
    null_draws: int = 30  # per session: 300 null simulations in all
    shuffles: int = 99  # within-block shuffles per p value
    scalar_null_draws: int = 30
    scalar_null_shuffles: int = 19  # an exact 5% test still; fewer shuffles to save time on a REPORT line
    w1b_draws: int = 3
    w3_sessions: int = 5  # the first sessions, read again with +-10 ms misalignment
    misalign_ms: float = 10.0
    w4_seeds: tuple[int, ...] = (2000, 2001, 2002, 2003)  # FAST world: swings near 2000 deg/s
    w4_draws: int = 5
    w6_hits_per_block: int = 30  # 300 windows to fit
    w6_predictions: int = 100
    num_features: int = mr.NUM_FEATURES
    slow_windows: tuple[int, int] = (6, 3)  # W5: windows to fit and new windows to transform at full size


PLAN = Plan()


def seed_set(k: int) -> Plan:
    """PLAN with fresh simulation seeds for the base and fast sessions: set 0 is the pre-registered run, set 1 and
    up re-run the same checks on other draws, to show which results hold and which were one draw's luck."""
    if k < 0:
        raise ValueError("--seed-set must be 0 or more")
    n, m = len(PLAN.base_seeds), len(PLAN.w4_seeds)
    return replace(PLAN, base_seeds=tuple(range(1000 + n * k, 1000 + n * (k + 1))),
                   w4_seeds=tuple(range(2000 + m * k, 2000 + m * (k + 1))))


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, FAIL or REPORT
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.id:<4} {self.what:<66} {self.value:>30}  {self.bar:>13}  {self.result}"


def _fmt_gain(values: np.ndarray) -> str:
    return f"{np.mean(values):+.3f} (sd {np.std(values):.3f})"


# ---- the base sessions: W1, W1b, W2, W2b, W9, the sweep, and the inputs to W3 and W8 ---------------------------

@dataclass
class BaseRun:
    w1_gain: list[float] = field(default_factory=list)
    w1_p: list[float] = field(default_factory=list)
    w1_r2: dict[str, list[float]] = field(default_factory=dict)
    w1_beyond: list[float] = field(default_factory=list)
    sweep_gain: dict[float, list[float]] = field(default_factory=dict)
    sweep_p: dict[float, list[float]] = field(default_factory=dict)
    null_p: list[float] = field(default_factory=list)
    scalar_null_p: list[float] = field(default_factory=list)
    w1b_gain: list[float] = field(default_factory=list)
    teacher_r2: dict[str, list[float]] = field(default_factory=dict)
    w3_base: list[float] = field(default_factory=list)
    w3_mis: list[float] = field(default_factory=list)
    hits: int = 0
    w8: dict[str, Any] = field(default_factory=dict)


TEACHERS = ("elbow_deg", "hand_speed_mps", "hand_vs_front_foot_m", "contact_height_m")


def run_base(plan: Plan, log: Any) -> BaseRun:
    out = BaseRun()
    config = ev.Config(num_features=plan.num_features)
    for i, seed in enumerate(plan.base_seeds):
        t0 = time.perf_counter()
        s = sim.simulate_session(seed)
        out.hits += s.n
        engine = ev.Engine(ev.Data(X=s.X, scalars=s.scalars, groups=s.groups, nine=s.nine), config)
        rng = np.random.default_rng([seed, 7])
        w1 = [sim.planted_wall(s, plan.w1_share, rng) for _ in range(plan.w1_draws)]
        sweep = [(share, sim.planted_wall(s, share, rng))
                 for share in plan.sweep_shares for _ in range(plan.sweep_draws)]
        null = [sim.planted_wall(s, 0.0, rng) for _ in range(plan.null_draws)]
        Y = np.column_stack(w1 + [y for _, y in sweep] + null)
        res = ev.gain_test(engine, Y, plan.shuffles, rng, report=("summary", "pca", "nine", "nine+window"))
        k1, k2 = plan.w1_draws, plan.w1_draws + len(sweep)
        out.w1_gain += res.gain[:k1].tolist()
        out.w1_p += res.p[:k1].tolist()
        for name, r2 in res.r2.items():
            out.w1_r2.setdefault(name, []).extend(r2[:k1].tolist())
        out.w1_beyond += (res.r2["nine+window"][:k1] - res.r2["nine"][:k1]).tolist()
        for j, (share, _) in enumerate(sweep):
            out.sweep_gain.setdefault(share, []).append(float(res.gain[k1 + j]))
            out.sweep_p.setdefault(share, []).append(float(res.p[k1 + j]))
        out.null_p += res.p[k2:].tolist()
        out.sweep_gain.setdefault(0.0, []).extend(res.gain[k2:].tolist())
        out.sweep_p.setdefault(0.0, []).extend(res.p[k2:].tolist())
        out.sweep_gain.setdefault(plan.w1_share, []).extend(res.gain[:k1].tolist())
        out.sweep_p.setdefault(plan.w1_share, []).extend(res.p[:k1].tolist())
        scalar_null = np.column_stack([sim.scalar_wall(s, 0.25, rng) for _ in range(plan.scalar_null_draws)])
        out.scalar_null_p += ev.gain_test(engine, scalar_null, plan.scalar_null_shuffles, rng).p.tolist()
        teachers = np.column_stack([s.camera[:, sim.CAMERA_COLUMNS.index(c)] for c in TEACHERS])
        w1b = np.column_stack([sim.tau_and_roll_wall(s, rng) for _ in range(plan.w1b_draws)])
        extra = ev.gain_test(engine, np.hstack([w1b, teachers]), 0, rng, report=("summary", "pca"))
        out.w1b_gain += extra.gain[:plan.w1b_draws].tolist()
        for j, c in enumerate(TEACHERS):
            for name in ("minirocket", "scalar", "summary", "pca"):
                out.teacher_r2.setdefault(f"{c}/{name}", []).append(float(extra.r2[name][plan.w1b_draws + j]))
        if i == 0:
            out.w8 = leak_check(engine, s, w1[0], config)
        if i < plan.w3_sessions:
            m = sim.paired(s, misalign_ms=plan.misalign_ms)
            same = [h.hit_id for h in m.hits] == [h.hit_id for h in s.hits]
            if not same:
                raise RuntimeError("the misaligned session kept different hits; W3 can't pair them")
            eng_m = ev.Engine(ev.Data(X=m.X, scalars=m.scalars, groups=m.groups), config)
            mis = ev.gain_test(eng_m, np.column_stack(w1), 0, rng)
            out.w3_base += res.gain[:k1].tolist()
            out.w3_mis += mis.gain.tolist()
        log(f"  session {seed}: {s.n} hits, W1 gains {np.round(res.gain[:k1], 3).tolist()} "
            f"({time.perf_counter() - t0:.1f} s)")
    return out


def leak_check(engine: ev.Engine, s: sim.Session, y: np.ndarray, config: ev.Config) -> dict[str, Any]:
    """W8: biases or scaling fitted on all rows change the held-out score; the code's own fit ignores held-out rows."""
    rows = engine.held_out_rows()
    proper = float(ev.r2_columns(y[:, None], engine.predict(y, ["minirocket"])["minirocket"], rows)[0])
    leaky_b = float(ev.r2_columns(y[:, None], ev.leaky_minirocket(engine, y[:, None], "biases"), rows)[0])
    leaky_s = float(ev.r2_columns(y[:, None], ev.leaky_minirocket(engine, y[:, None], "scaling"), rows)[0])
    train, test, _ = engine.folds[0]
    X2, y2 = s.X.copy(), y.copy()
    noise = np.random.default_rng(99)
    X2[test] = noise.normal(size=X2[test].shape) * 5.0
    y2[test] = noise.normal(size=test.size) * 10.0
    t1, r1 = ev.fold_fit(s.X, y, s.groups, train, config)
    t2, r2 = ev.fold_fit(X2, y2, s.groups, train, config)
    same_fit = (np.array_equal(t1.biases, t2.biases) and np.array_equal(r1.weights, r2.weights)
                and np.array_equal(r1.scaler.mean, r2.scaler.mean) and np.array_equal(r1.scaler.scale, r2.scaler.scale)
                and r1.alpha == r2.alpha and r1.intercept == r2.intercept)
    return {"r2_proper": proper, "r2_leaky_biases": leaky_b, "r2_leaky_scaling": leaky_s,
            "fold_fit_ignores_held_out": bool(same_fit)}


# ---- W4: clipping ------------------------------------------------------------------------------------------------

def run_clipping(plan: Plan, log: Any) -> dict[str, Any]:
    config = ev.Config(num_features=plan.num_features)
    gains_clean, gains_clip = [], []
    gyro_over, gyro_flagged, acc_over, acc_flagged, false_flags, below, hits, flagged_any, frac = (0,) * 8 + ([],)
    gyro_by_any, acc_by_any = 0, 0
    finite = True
    for seed in plan.w4_seeds:
        t0 = time.perf_counter()
        f = sim.simulate_session(seed, world=sim.FAST)
        fc = sim.paired(f, clip=True)
        if [h.hit_id for h in f.hits] != [h.hit_id for h in fc.hits]:
            raise RuntimeError("the clipped session kept different hits; W4 can't pair them")
        rng = np.random.default_rng([seed, 7])
        Y = np.column_stack([sim.planted_wall(f, plan.w1_share, rng) for _ in range(plan.w4_draws)])
        gains_clean += ev.gain_test(ev.Engine(ev.Data(X=f.X, scalars=f.scalars, groups=f.groups), config),
                                    Y, 0, rng).gain.tolist()
        eng_c = ev.Engine(ev.Data(X=fc.X, scalars=fc.scalars, groups=fc.groups), config)
        gains_clip += ev.gain_test(eng_c, Y, 0, rng).gain.tolist()
        train = eng_c.folds[0][0]
        F = eng_c.prepared.features(eng_c.prepared.fit(train))
        finite = finite and bool(np.isfinite(F).all()) and bool(np.isfinite(fc.scalars).all())
        for h in fc.hits:
            hits += 1
            over_gyro = h.raw_peak_dps >= GYRO_FULL_SCALE_DPS
            over_acc = h.raw_peak_g >= ACC_FULL_SCALE_G
            quiet = h.near_peak_dps < CLIP_SHARE * GYRO_FULL_SCALE_DPS and h.near_peak_g < CLIP_SHARE * ACC_FULL_SCALE_G
            flag = h.window.clipped_samples > 0  # either sensor's flag
            gyro_over += over_gyro
            gyro_flagged += over_gyro and h.window.clipped_gyro > 0  # the gyro's own flag
            gyro_by_any += over_gyro and flag
            acc_over += over_acc
            acc_flagged += over_acc and h.window.clipped_acc > 0  # the accelerometer's own flag
            acc_by_any += over_acc and flag
            below += quiet
            false_flags += quiet and flag
            flagged_any += flag
            frac.append(h.window.clipped_fraction)
        log(f"  fast session {seed}: {sum(h.window.clipped_samples > 0 for h in fc.hits)} of {fc.n} windows flagged "
            f"({time.perf_counter() - t0:.1f} s)")
    return {"gain_clean": gains_clean, "gain_clipped": gains_clip, "gyro_clipped": gyro_over,
            "gyro_clipped_flagged": gyro_flagged, "acc_clipped": acc_over, "acc_clipped_flagged": acc_flagged,
            "gyro_clipped_flagged_by_either": gyro_by_any, "acc_clipped_flagged_by_either": acc_by_any,
            "below_98": below, "false_flags": false_flags, "hits": hits, "flagged": flagged_any,
            "clipped_sample_fraction": float(np.mean(frac)), "finite": finite}


# ---- W5, W6, W7 ------------------------------------------------------------------------------------------------

def run_exactness(plan: Plan) -> dict[str, Any]:
    """W5: fast against the slow reference, on random and on exactly representable inputs; the fold engine."""
    rng = np.random.default_rng(55)
    worst_feat, worst_bias = 0.0, 0.0
    cases = [(plan.slow_windows, 6, 71, plan.num_features), ((8, 4), 3, 25, 1008)]
    for kind in ("random", "dyadic"):
        for (n_fit, n_new), c, L, nf in cases:
            if kind == "random":
                X = rng.normal(size=(n_fit + n_new, c, L)) * rng.uniform(0.1, 20.0, size=(1, c, 1))
            else:  # multiples of 2^-6: every sum is exact, so plateaus and ties are tested too
                X = rng.integers(-64, 65, size=(n_fit + n_new, c, L)) / 64.0
                X[:, :, 3:9] = 0.5
            model = mr.fit(X[:n_fit], num_features=nf, seed=int(rng.integers(1 << 30)))
            sk = model.skeleton
            sb = slow.slow_biases(X[:n_fit], list(sk.dilations), list(sk.features_per_dilation), sk.channel_sets,
                                  model.bias_windows)
            sf = slow.slow_transform(X, list(sk.dilations), list(sk.features_per_dilation), sk.channel_sets,
                                     model.biases)
            worst_bias = max(worst_bias, float(np.max(np.abs(np.array(sb) - model.biases))))
            worst_feat = max(worst_feat, float(np.max(np.abs(np.array(sf) - mr.transform(X, model)))))
    dil_ok = all(list(mr.fit_dilations(L, nf)[0]) == slow.slow_dilations(L, nf)[0]
                 and list(mr.fit_dilations(L, nf)[1]) == slow.slow_dilations(L, nf)[1]
                 for L in range(9, 300) for nf in (84, 1008, 10_000))
    # The fold engine against plain fit and transform, bit for bit.
    X = rng.normal(size=(40, 6, 71))
    groups = np.repeat(np.arange(4), 10)
    prep = mr.Prepared(X, num_features=plan.num_features, seed=3)
    engine_equal = True
    for g in range(4):
        train = np.flatnonzero(groups != g)
        a, b = prep.fit(train), mr.fit(X[train], num_features=plan.num_features, seed=3)
        engine_equal &= bool(np.array_equal(a.biases, b.biases)
                             and np.array_equal(prep.features(a), mr.transform(X, b)))
    return {"max_feature_diff": worst_feat, "max_bias_diff": worst_bias, "dilations_equal": dil_ok,
            "fold_engine_equal": engine_equal}


def run_timing(plan: Plan) -> dict[str, Any]:
    """W6: fit 300 windows; predict one window at a time."""
    s = sim.simulate_session(3000, hits_per_block=plan.w6_hits_per_block)
    y = sim.planted_wall(s, 0.25, np.random.default_rng(1))
    t0 = time.perf_counter()
    model = WristModel.fit(s.X, y, s.groups, num_features=plan.num_features)
    fit_s = time.perf_counter() - t0
    X = s.X
    times = []
    for i in range(plan.w6_predictions):
        x = X[i % len(X)][None]
        a = time.perf_counter()
        model.predict(x)
        times.append(time.perf_counter() - a)
    ms = np.array(times) * 1000.0
    return {"n_fit": len(X), "fit_s": fit_s, "predict_ms_median": float(np.median(ms)),
            "predict_ms_p90": float(np.percentile(ms, 90)), "predict_ms_max": float(ms.max())}


def run_determinism(plan: Plan) -> dict[str, Any]:
    """W7: the same seeds give the same windows, features and predictions; another seed gives other features."""
    runs = []
    for _ in range(2):
        s = sim.simulate_session(4000, hits_per_block=6)
        y = sim.planted_wall(s, 0.25, np.random.default_rng(2))
        model = WristModel.fit(s.X, y, s.groups, num_features=plan.num_features, seed=11)
        runs.append((s.X, model.features(s.X), model.predict(s.X)))
    other = WristModel.fit(runs[0][0], y, s.groups, num_features=plan.num_features, seed=12).features(runs[0][0])
    same = all(np.array_equal(a, b) for a, b in zip(runs[0], runs[1]))
    return {"same": bool(same), "other_seed_differs": bool(not np.array_equal(other, runs[0][1]))}


# ---- the table ---------------------------------------------------------------------------------------------------

def synthetic_checks(plan: Plan = PLAN, log: Any = print) -> list[Check]:
    checks: list[Check] = []
    log("simulating and fitting the base sessions (MOCK) ...")
    base = run_base(plan, log)
    g = np.array(base.w1_gain)
    p = np.array(base.w1_p)
    n_sessions = len(plan.base_seeds)
    checks.append(Check("W1", f"planted roll timing ({plan.w1_share:.0%} of spread): MiniRocket+ridge R2 gain over "
                              "3 numbers", _fmt_gain(g), ">= 0.10", "PASS" if g.mean() >= 0.10 else "FAIL",
                        {"gains": g.tolist(), "sessions": n_sessions, "draws_per_session": plan.w1_draws,
                         "r2_mean": {k: float(np.mean(v)) for k, v in base.w1_r2.items()}}))
    by_session = g.reshape(n_sessions, plan.w1_draws).mean(axis=1)  # the draws of one session share its swings
    se = float(np.std(by_session, ddof=1) / np.sqrt(n_sessions))
    checks.append(Check("W1s", f"  same runs: standard error of W1's mean, clustered by session ({n_sessions})",
                        f"{se:.3f}", "", "REPORT", {"session_means": by_session.tolist()}))
    checks.append(Check("W1d", "  same runs: share with shuffle p < 0.05 (detection rate)",
                        f"{np.mean(p < 0.05):.0%} of {p.size}", "", "REPORT"))
    for name in ("minirocket", "scalar", "summary", "pca", "nine", "nine+window"):
        checks.append(Check("W1m", f"  same runs: held-out R2 of {name}",
                            f"{np.mean(base.w1_r2[name]):+.3f} (sd {np.std(base.w1_r2[name]):.3f})", "", "REPORT"))
    beyond = np.array(base.w1_beyond)
    checks.append(Check("W1n", "  same runs: window on top of the nine features, R2 gain over the nine",
                        _fmt_gain(beyond), "", "REPORT"))
    w1b = np.array(base.w1b_gain)
    checks.append(Check("W1b", "wall on roll timing AND measured forearm roll (25% each): gain", _fmt_gain(w1b), "",
                        "REPORT"))
    null_p = np.array(base.null_p)
    share_ok = float(np.mean(null_p > 0.05))
    checks.append(Check("W2", f"null (wall unrelated to the swing): share of p > 0.05, {plan.shuffles} shuffles",
                        f"{share_ok:.1%} of {null_p.size}", ">= 93%", "PASS" if share_ok >= 0.93 else "FAIL",
                        {"p": null_p.tolist()}))
    sp = np.array(base.scalar_null_p)
    checks.append(Check("W2b", f"wall on the 3 numbers only (forearm roll): share of p > 0.05, "
                               f"{plan.scalar_null_shuffles} shuffles", f"{np.mean(sp > 0.05):.1%} of {sp.size}", "",
                        "REPORT"))
    base3, mis3 = np.array(base.w3_base), np.array(base.w3_mis)
    if base3.mean() > 0:
        cost = 1.0 - mis3.mean() / base3.mean()
        checks.append(Check("W3", f"+-{plan.misalign_ms:.0f} ms misalignment per hit: share of the W1 gain lost",
                            f"{cost:.1%} ({base3.mean():+.3f} -> {mis3.mean():+.3f})", "<= 20%",
                            "PASS" if cost <= 0.20 else "FAIL", {"base": base3.tolist(), "misaligned": mis3.tolist()}))
    else:
        checks.append(Check("W3", "misalignment cost: W1 gain not positive, so no share can be lost", "n/a", "<= 20%",
                            "FAIL"))
    log("simulating the fast world with and without the watch's limits (MOCK) ...")
    clip = run_clipping(plan, log)
    flag_ok = clip["gyro_clipped_flagged"] == clip["gyro_clipped"] > 0 and clip["false_flags"] == 0
    checks.append(Check("W4", "2000 deg/s clipping flagged by the gyro's flag; no flag below 98% of full scale",
                        f"{clip['gyro_clipped_flagged']}/{clip['gyro_clipped']} flagged, {clip['false_flags']} false",
                        "all, 0 false", "PASS" if flag_ok else "FAIL", clip))
    checks.append(Check("W4e", "  same gyro clips, flagged by either sensor's flag",
                        f"{clip['gyro_clipped_flagged_by_either']}/{clip['gyro_clipped']} flagged", "", "REPORT"))
    acc_ok = clip["acc_clipped_flagged"] == clip["acc_clipped"] > 0
    checks.append(Check("W4a", "  added: accelerometer clipping at 32 g (assumed) flagged by its own flag",
                        f"{clip['acc_clipped_flagged']}/{clip['acc_clipped']} flagged", "all",
                        "PASS" if acc_ok else "FAIL"))
    checks.append(Check("W4b", "  same accelerometer clips, flagged by either sensor's flag",
                        f"{clip['acc_clipped_flagged_by_either']}/{clip['acc_clipped']} flagged", "", "REPORT"))
    checks.append(Check("W4f", "  features and the 3 numbers stay finite with clipping", str(clip["finite"]), "True",
                        "PASS" if clip["finite"] else "FAIL"))
    checks.append(Check("W4c", "  fast world: windows flagged; share of window samples flagged",
                        f"{clip['flagged'] / clip['hits']:.1%}; {clip['clipped_sample_fraction']:.2%}", "", "REPORT"))
    checks.append(Check("W4g", "  fast world gain: unclipped -> clipped (same swings and walls)",
                        f"{np.mean(clip['gain_clean']):+.3f} -> {np.mean(clip['gain_clipped']):+.3f}", "", "REPORT"))
    log("checking the fast transform against the slow reference ...")
    ex = run_exactness(plan)
    worst = max(ex["max_feature_diff"], ex["max_bias_diff"])
    checks.append(Check("W5", "fast transform = slow reference (features, biases, dilations)",
                        f"{worst:.1e}, dilations {'equal' if ex['dilations_equal'] else 'DIFFER'}", "<= 1e-9",
                        "PASS" if worst <= 1e-9 and ex["dilations_equal"] else "FAIL", ex))
    checks.append(Check("W5b", "  fold engine = plain fit and transform, bit for bit", str(ex["fold_engine_equal"]),
                        "True", "PASS" if ex["fold_engine_equal"] else "FAIL"))
    tm = run_timing(plan)
    checks.append(Check("W6", f"fit {tm['n_fit']} windows (MiniRocket, scaling, ridge with inner CV)",
                        f"{tm['fit_s']:.2f} s", "<= 10 s", "PASS" if tm["fit_s"] <= 10.0 else "FAIL", tm))
    checks.append(Check("W6p", "  one prediction (median; p90 and max in the JSON)",
                        f"{tm['predict_ms_median']:.2f} ms (p90 {tm['predict_ms_p90']:.2f})", "<= 5 ms",
                        "PASS" if tm["predict_ms_median"] <= 5.0 else "FAIL"))
    det = run_determinism(plan)
    checks.append(Check("W7", "same seed: same windows, features and predictions", str(det["same"]), "True",
                        "PASS" if det["same"] and det["other_seed_differs"] else "FAIL", det))
    w8 = base.w8
    d_b = w8["r2_leaky_biases"] - w8["r2_proper"]
    d_s = w8["r2_leaky_scaling"] - w8["r2_proper"]
    ok8 = d_b != 0.0 and d_s != 0.0 and w8["fold_fit_ignores_held_out"]
    checks.append(Check("W8", "leak: biases / scaling on all rows change held-out R2; fold fit ignores them",
                        f"{d_b:+.4f} / {d_s:+.4f}; {w8['fold_fit_ignores_held_out']}", "!= 0; True",
                        "PASS" if ok8 else "FAIL", w8))
    for c, why in (("elbow_deg", "in the motion"), ("hand_speed_mps", "in the motion"),
                   ("hand_vs_front_foot_m", "only via blocks"), ("contact_height_m", "not in it")):
        r2m = np.array(base.teacher_r2[f"{c}/minirocket"])
        r2s = np.array(base.teacher_r2[f"{c}/summary"])
        checks.append(Check("W9", f"watch alone -> camera {c} ({why})",
                            f"{r2m.mean():+.3f} (summary {r2s.mean():+.3f})", "", "REPORT"))
    for share in sorted(base.sweep_gain):
        gs, ps = np.array(base.sweep_gain[share]), np.array(base.sweep_p[share])
        checks.append(Check("S", f"sweep: roll timing carries {share:.0%} of spread: mean gain; p < 0.05",
                            f"{gs.mean():+.3f}; {np.mean(ps < 0.05):.0%} of {ps.size}", "", "REPORT"))
    return checks


def real_checks(train: str = wio.SATURDAY, test: str = wio.SUNDAY, log: Any = print) -> tuple[list[Check], int]:
    """The court test. Exit code 0 PASS, 1 FAIL, 3 NOT RUN (no session, could not score, or too few test hits)."""
    from wristnet import fit as wfit

    what = "court test (train Saturday, test Sunday, wall height)"
    bar = "> 0, p < 0.05"
    command = f"python -m wristnet.validate --real --session {train} --test-session {test} --json"
    missing = [s for s in (train, test) if not wio.session_exists(s)]
    if missing:
        msg = (f"NOT RUN: no court session exists yet: no hit table for {', '.join(missing)} in "
               f"data/processed/sessions. 0 hits were compared, so nothing passed. After Saturday's and Sunday's "
               f"sessions are built, run: {command}")
        return [Check("C1", what, "0 of 0 hits compared", bar, "NOT RUN",
                      {"missing": missing, "command": command, "message": msg})], 3
    try:
        parts = [wio.windows(train), wio.windows(test)]
    except wio.SessionDataError as exc:
        msg = f"NOT RUN: the watch windows could not be cut: {exc}. Nothing was compared, so nothing passed."
        return [Check("C1", what, "no windows: 0 hits compared", bar, "NOT RUN",
                      {"why": str(exc), "command": command, "message": msg})], 3
    counts = wfit.usable_counts(parts, wfit.WATCH_FEATURES + (wfit.COURT_TARGET,))
    n = counts[test]
    try:
        report = wfit.score(parts[0], wfit.COURT_TARGET, parts[1])
    except (wfit.FitError, ev.EvaluationError) as exc:
        said = "; ".join(f"{name}: {c['usable']} of {c['of']} hits usable" for name, c in counts.items())
        msg = f"NOT RUN: the court test could not score ({said}): {exc}. Nothing was compared, so nothing passed."
        return [Check("C1", what, f"could not score: {n['usable']} of {n['of']} Sunday hits", bar, "NOT RUN",
                      {"why": str(exc), "usable": counts, "command": command, "message": msg})], 3
    status = wfit.court_status(report)
    if status != "NOT RUN":  # with too few Sunday hits the scores stay in the JSON only
        log(wfit.format_report(report))
    return [Check("C1", "court test: MiniRocket+ridge R2 gain over 3 numbers on Sunday's wall height",
                  wfit.court_value(report), f"{bar}, >= {wfit.COURT_MIN_TEST_HITS} hits", status,
                  {"report": report, "verdict": wfit.court_verdict(report)})], {"PASS": 0, "FAIL": 1}.get(status, 3)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check wristnet's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (W1 to W9)")
    mode.add_argument("--real", action="store_true", help="the court test, when Saturday's and Sunday's sessions exist")
    ap.add_argument("--seed-set", type=int, default=0,
                    help="--synthetic: 0 is the pre-registered seeds; 1 and up re-run every check on fresh seeds")
    ap.add_argument("--session", default=wio.SATURDAY, help=f"--real: the session to train on ({wio.SATURDAY})")
    ap.add_argument("--test-session", default=wio.SUNDAY, help=f"--real: the session to test on ({wio.SUNDAY})")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default folder {wio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    plan: Plan | None = None
    court: dict[str, Any] | None = None
    if args.synthetic:
        plan = seed_set(args.seed_set)
        checks = synthetic_checks(plan, log=_progress)
        code = 1 if any(c.result == "FAIL" for c in checks) else 0
        label: str | None = LABEL
        inputs_label: str | None = LABEL
    else:
        checks, code = real_checks(args.session, args.test_session, log=_progress)
        court = checks[0].details.get("report")
        label = None if court is None else court["label"]  # PREDICTED, or MOCK for MOCK inputs; None if unscored
        inputs_label = None if court is None else court["inputs_label"]
    runtime = time.perf_counter() - started
    if args.synthetic:
        labels = f"every number is MOCK; seed set {args.seed_set}" + (" (pre-registered)" if args.seed_set == 0
                                                                          else " (a re-run on fresh seeds)")
    elif court is not None:
        labels = f"inputs {court['inputs_label']}, scores {court['label']}" + (
            " in the JSON only (no verdict)" if checks[0].result == "NOT RUN" else "")
    else:
        labels = "court test NOT RUN: nothing was scored"
    print(f"wristnet validate --{'synthetic' if args.synthetic else 'real'}: {labels}; report only")
    print(f"{'id':<4} {'what':<66} {'value':>30}  {'bar':>13}  result")
    for c in checks:
        print(c.line())
    if args.real:
        for c in checks:
            msg = c.details.get("message") or c.details.get("verdict") or c.details.get("why")
            if msg:
                print(msg)
    not_run = sum(c.result == "NOT RUN" for c in checks)
    print(f"{sum(c.result == 'PASS' for c in checks)} PASS, {sum(c.result == 'FAIL' for c in checks)} FAIL, "
          f"{sum(c.result == 'REPORT' for c in checks)} REPORT" + (f", {not_run} NOT RUN" if not_run else "")
          + f" in {runtime:.0f} s" + (f"; exit {code}" if args.real else ""))
    if args.json is not None:
        report = {"label": label, "inputs_label": inputs_label, "report_only": True,
                  "mode": "synthetic" if args.synthetic else "real", "exit_code": code,
                  "runtime_s": round(runtime, 1), "plan": None if plan is None else plan.__dict__,
                  "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                              "label": label, "details": c.details} for c in checks]}
        name = f"validate-synthetic-set{args.seed_set}.json" if args.synthetic else "validate-real.json"
        path = wio.write_report(report, wio.DEFAULT_OUT / name if args.json == "" else args.json)
        print(f"wrote {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
