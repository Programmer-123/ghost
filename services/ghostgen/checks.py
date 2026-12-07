"""The checks behind `python -m ghostgen.validate`: rows with a value, a bar and a verdict. Owner: aryan.

Simulation checks (G1 to G8) run on MOCK swings with a planted answer (synthetic.py). Everything they print is
MOCK, model outputs included, because the swings are made up. The planted settings were chosen by hand and are
printed as ASSUMED. Real-data checks (P1 to P3 and their REPORT lines) run on the pro-swing skeletons under the
rule fixed in prodata.py: the clips are REFERENCE data (other players, filmed by others) and the numbers this
package works out from them are PREDICTED, never MEASURED. court() is the pre-registered Saturday-to-Sunday
test. A bar is never changed here to make a check pass: a FAIL is printed as a FAIL, with its cause.

Statuses: PASS, FAIL, REPORT (no bar), NOT RUN (too little data for a verdict: no effect size and no p value is
printed, and the JSON keeps any numbers marked "not_a_result"). A PASS within 10% of its bar is MARGINAL.
Seed set 0 is the first run's seeds; --seed-set 1 and up re-run every simulation on fresh seeds.
"""

from __future__ import annotations

import json
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ghostgen import ASSUMED, MOCK, PREDICTED, REFERENCE, body, edit, evaluate, io, prodata
from ghostgen import factor as fa
from ghostgen import features as ft
from ghostgen import model as gmodel
from ghostgen import synthetic as syn
from ghostgen.basis import Basis, grid

PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"
REAL_LABEL = f"{PREDICTED} on {REFERENCE} pro clips"
COUNT_LABEL = f"{REFERENCE} pro clips, counts"
N_TRAIN = 60  # G1's "at 60 swings"
MIN_COURT_TEST = 10  # the court test gives a verdict only with this many Sunday swings or more
RANK_CAP_CHECK = 24  # P2r: how far past the rank cap the held-out likelihood is looked at (no scoring)
WIDTH = 120
CHANGES = ({"hand_vs_front_foot_m": 0.02}, {"elbow_deg": -3.0, "contact_height_m": 0.01}, {"hand_speed_mps": 0.15},
           {"stance_deg": 3.0, "hand_vs_front_foot_m": -0.015}, {"hand_z_m": 0.02, "hand_y_m": -0.01},
           {"contact_height_m": -0.02, "elbow_deg": 2.0, "stance_deg": -2.0})


@dataclass(frozen=True)
class Seeds:
    """Every seed one run of the simulation checks uses."""

    set: int
    train: int  # + training set number
    held: int  # + training set number
    rank: int  # + training set number: the rank choice's fold split
    more: int  # G2n's training sets
    edit_train: int
    edit_big: int
    thin: int


def seed_set(k: int = 0) -> Seeds:
    """Seed set 0 is the first run's seeds; set k moves every seed by 100000 k, so no swing repeats."""
    if k < 0:
        raise ValueError("--seed-set must be 0 or more")
    b = 100000 * int(k)
    return Seeds(int(k), 1000 + b, 2000 + b, b, 1500 + b, 11 + b, 12 + b, 21 + b)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    verdict: str
    label: str
    numbers: dict[str, Any] = field(default_factory=dict)
    marginal: bool = False  # a PASS within 10% of its bar
    note: str = ""  # a FAIL's cause, or why a bar can only pass by construction

    def line(self) -> str:
        bar = f" [bar: {self.bar}]" if self.bar and self.bar != "none" else ""
        mark = " MARGINAL: within 10% of the bar." if self.marginal and self.verdict == PASS else ""
        note = f" {self.note}" if self.note else ""
        return f"{self.id:<4} {self.verdict:<7} [{self.label}] {self.what}: {self.value}{bar}{mark}{note}"

    def lines(self) -> list[str]:
        """The line wrapped at 120 characters, follow-on lines indented."""
        return textwrap.wrap(self.line(), width=WIDTH, subsequent_indent=" " * 13, break_long_words=True,
                             break_on_hyphens=False)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "what": self.what, "value": self.value, "bar": self.bar, "verdict": self.verdict,
                "label": self.label, "marginal": bool(self.marginal and self.verdict == PASS), "note": self.note,
                "numbers": _plain(self.numbers), "report_only": True}


def _plain(v: Any) -> Any:
    """JSON-safe numbers: NaN and infinities become None."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


def near_max(value: float, bar: float) -> bool:
    """A value that must stay at or under `bar` and sits within 10% of it."""
    return bool(0.9 * bar < value <= bar)


def near_range(value: float, lo: float, hi: float) -> bool:
    """A value that must lie in [lo, hi] and sits within 10% of either end."""
    return bool(lo <= value < 1.1 * lo or 0.9 * hi < value <= hi)


def not_run(cid: str, what: str, bar: str, reason: str, label: str, numbers: dict[str, Any] | None = None) -> Check:
    """A row with too little data for a verdict: its numbers stay in the JSON only, marked not a result."""
    return Check(cid, what, f"NOT RUN: {reason}", bar, NOT_RUN, label, {"not_a_result": True, **(numbers or {})})


def prepare_all(swings: list[dict[str, Any]], basis: Basis) -> list[body.Prepared]:
    return [body.prepare(s, io.swing_contact(s), basis) for s in swings]


# ---- simulation (MOCK) ---------------------------------------------------------------------------------------

def settings_row() -> Check:
    """S1: the model's and the tests' settings, all chosen by hand (ASSUMED), so the doc can quote them."""
    from coach.own_swing import K_DEFAULT

    from ghostgen import basis as bs

    b = Basis()
    return Check("S1", "settings (chosen by hand, fixed in the code)",
                 f"window tau {b.tau_min:+.2f} s to {b.tau_max:+.2f} s; {b.k} bumps a coordinate; {body.N_PTS} points; "
                 f"{body.size(b)} weights a swing; ridge {bs.RIDGE:g}; roughness halves a wiggle at "
                 f"{bs.SMOOTH_SHARE:g} of the frame rate; rank 1 to {fa.MAX_RANK} by {fa.FOLDS}-fold held-out "
                 f"likelihood; gate at {100 * fa.GATE_LEVEL:.0f}%; error also within {evaluate.AT_HALF_S:g} s of tau = "
                 f"{evaluate.AT_S:+.1f} s; averaged ghost of the {K_DEFAULT} nearest; P1 needs {prodata.MIN_UNIT} "
                 f"swings a player; a verdict needs {prodata.MIN_VERDICT_SWINGS} held-out swings (P2 also "
                 f"{prodata.MIN_VERDICT_CLIPS} clips); court test {gmodel.MIN_SWINGS} to train and {MIN_COURT_TEST} "
                 "to test", "none", REPORT, ASSUMED,
                 {"k": b.k, "tau": [b.tau_min, b.tau_max], "points": body.N_PTS, "weights": body.size(b),
                  "max_rank": fa.MAX_RANK, "folds": fa.FOLDS, "gate": fa.GATE_LEVEL})


def planted_row() -> Check:
    """S0: the planted MOCK player's settings. Every one was chosen by hand: they are ASSUMED, not measured."""
    return Check("S0", "the planted MOCK player (chosen by hand, not measured)",
                 f"rank {syn.RANK} (knobs {', '.join(syn.KNOBS)}: reach 5 cm forward with 3 deg more open shoulders, "
                 f"knees 5 cm deeper with 2 deg more lean, tempo 8% quicker with the back foot 5 deg further round, "
                 f"each one standard deviation); pose noise {1000 * syn.NOISE_M:.0f} mm a coordinate a frame; "
                 f"{syn.RATE_HZ:.0f} frames a second thinned as measure.build thins a hit; torso {syn.TORSO_M} m, "
                 f"height {syn.HEIGHT_M} m", "none", REPORT, ASSUMED,
                 {"rank": syn.RANK, "noise_m": syn.NOISE_M, "rate_hz": syn.RATE_HZ, "torso_m": syn.TORSO_M})


def oracle(pl: syn.Planted, tau: np.ndarray) -> fa.Factor:
    """The planted model with the noise a fit from frames at these times truly carries: the best any method can
    know. Pose noise is NOISE_M a coordinate; centring on the hips adds half as much again (a hip keeps half)."""
    per_weight = np.diag(pl.basis.weight_noise(tau)) * (syn.NOISE_M / pl.torso_m) ** 2
    share = np.where(np.arange(body.N_PTS) == body.HIP_POINT, 0.5, 1.5)
    psi = (share[:, None, None] * per_weight[None, None, :] * np.ones((1, 3, 1))).reshape(-1)
    return fa.Factor(pl.mu, pl.B, psi, 10 ** 9)


def _simulate(seeds: Seeds, sets: int, held: int, n_train: int, train_seed: int) -> dict[str, Any]:
    """G1 to G3's raw numbers over `sets` independent MOCK training sets of the same planted player."""
    basis = Basis()
    pl = syn.planted(basis)
    g = grid(240.0, basis.tau_min, basis.tau_max)
    got: dict[str, list[Any]] = {k: [] for k in ("angles", "ranks", "model", "oracle", "mean", "noisy", "outside",
                                                  "ratios", "rates", "knn", "model_at", "knn_at", "mean_at",
                                                  "noise_ratio")}
    for k in range(sets):
        train, _ = syn.mock_swings(pl, n_train, seed=train_seed + k)
        preps = prepare_all(train, basis)
        gm = gmodel.fit_model(preps, basis, pl.hand, pl.height_m, mock=True, seed=seeds.rank + k)
        got["angles"].append(float(fa.principal_angles_deg(fa.fit(np.stack([p.w for p in preps]), syn.RANK).B,
                                                           pl.B).max()))
        got["ranks"].append(gm.factor.q)
        test, z = syn.mock_swings(pl, held, seed=seeds.held + k, prefix="held")
        tp = prepare_all(test, basis)
        rig = ft.canonical(basis, gm.torso_m, pl.hand, pl.height_m)
        orc = oracle(pl, tp[0].tau)
        x_train = np.stack([p.w for p in preps])
        f_train = gm.feats[:, : len(ft.BODY_FEATURES)]
        a, b, c, d = [], [], [], []
        cm = 100 * pl.torso_m
        for p, zz in zip(tp, z):
            f = gmodel.swing_features(basis, p.w, p.torso_m, pl.hand, pl.height_m, ft.BODY_FEATURES)
            truth = evaluate.Item(p.id, p.w, g, body.rebuild(basis, pl.weights(zz), g), pl.torso_m, f)
            w = gmodel.rebuild(gm.factor, rig, f).w
            e_model = evaluate.error(body.rebuild(basis, w, g), truth, cm)
            a.append(e_model[0])
            b.append(evaluate.error(body.rebuild(basis, gmodel.rebuild(orc, rig, f).w, g), truth, cm)[0])
            e_mean = evaluate.error(body.rebuild(basis, gm.factor.mu, g), truth, cm)
            c.append(e_mean[0])
            ok = np.isfinite(f_train).all(axis=1)
            nn = np.flatnonzero(ok)[evaluate.nearest(f_train[ok], f)]
            e_knn = evaluate.error(body.rebuild(basis, x_train[nn].mean(axis=0), g), truth, cm)
            got["knn"].append(e_knn[0])
            got["model_at"].append(e_model[1])
            got["knn_at"].append(e_knn[1])
            got["mean_at"].append(e_mean[1])
            d.append(evaluate.error(body.rebuild(basis, w, p.tau), evaluate.item(p, f), cm)[0])
        got["model"] += a
        got["oracle"] += b
        got["mean"] += c
        got["noisy"] += d
        got["ratios"].append(float(np.mean(a) / np.mean(b)))
        res = np.stack([p.w - pl.weights(zz) for p, zz in zip(tp, z)])  # each fit's own noise in the weights
        got["noise_ratio"].append(float(np.sum(np.mean(res * res, axis=0)) / np.sum(orc.psi)))
        out = gm.factor.distance2(np.stack([p.w for p in tp])) > gm.contour
        got["outside"] += out.tolist()
        got["rates"].append(float(np.mean(out)))
    return got


def simulate(seeds: Seeds | None = None, sets: int = 8, held: int = 150, n_train: int = N_TRAIN) -> list[Check]:
    """G1, G2 and G3 over several independent MOCK training sets of the same planted player."""
    seeds = seeds or seed_set(0)
    r = _simulate(seeds, sets, held, n_train, seeds.train)
    angles, ratios, rates = r["angles"], r["ratios"], r["rates"]
    ratio = float(np.mean(r["model"]) / np.mean(r["oracle"]))
    rate = float(np.mean(r["outside"]))
    shape = f"{sets} training sets of {n_train} MOCK swings"
    g2_ok = ratio <= 1.3
    return [
        Check("G1", f"largest angle between the fitted (at rank 3) and the planted rank-3 subspace, worst of {shape}",
              f"{max(angles):.2f} deg (mean {np.mean(angles):.2f})", "under 10 deg", _verdict(max(angles) < 10.0), MOCK,
              {"angles_deg": angles}, near_max(max(angles), 10.0)),
        Check("G1r", "rank chosen by held-out likelihood in each training set (planted rank 3)",
              ", ".join(str(q) for q in r["ranks"]), "none", REPORT, MOCK, {"ranks": r["ranks"]}),
        Check("G2", f"held-out rebuild error against the noise-free truth, model over oracle, {sets * held} swings",
              f"{ratio:.3f} (model {np.mean(r['model']):.3f} cm, oracle {np.mean(r['oracle']):.3f} cm, "
              f"mean swing {np.mean(r['mean']):.3f} cm)", "at most 1.3", _verdict(g2_ok), MOCK,
              {"ratio": ratio, "model_cm": float(np.mean(r["model"])), "oracle_cm": float(np.mean(r["oracle"])),
               "mean_swing_cm": float(np.mean(r["mean"])), "ratio_by_set": ratios}, near_max(ratio, 1.3),
              "" if g2_ok else "Cause: the model estimates the mean swing and the loadings from 60 noisy swings, and "
              "that estimation error adds to an oracle error that is already small; G2n shows the same ratio with "
              "200 swings."),
        Check("G2r", "the same ratio in the worst single training set, and the model's error against the noisy frames",
              f"{max(ratios):.3f}; {np.mean(r['noisy']):.3f} cm", "none", REPORT, MOCK, {}),
        Check("G2o", "the oracle's noise term against the noise the held-out fits really carry (mean squared "
              "weight error over the planted weights, summed, over the oracle's summed psi; 1 = the oracle is right)",
              f"{np.mean(r['noise_ratio']):.3f} (sets {min(r['noise_ratio']):.3f} to {max(r['noise_ratio']):.3f})",
              "none", REPORT, MOCK, {"ratio": float(np.mean(r["noise_ratio"])), "by_set": r["noise_ratio"]}),
        Check("G2b", "the spec's baselines on the same held-out swings, overall and 0.2 s before contact: the model, "
              "the averaged ghost (8 nearest training swings by contact features) and the mean swing",
              f"model {np.mean(r['model']):.3f} cm, averaged ghost {np.mean(r['knn']):.3f} cm, mean swing "
              f"{np.mean(r['mean']):.3f} cm; at -0.2 s: model {np.nanmean(r['model_at']):.3f} cm, averaged ghost "
              f"{np.nanmean(r['knn_at']):.3f} cm, mean swing {np.nanmean(r['mean_at']):.3f} cm", "none", REPORT,
              MOCK, {"model_cm": float(np.mean(r["model"])), "knn_cm": float(np.mean(r["knn"])),
                     "mean_swing_cm": float(np.mean(r["mean"])), "model_at_cm": float(np.nanmean(r["model_at"])),
                     "knn_at_cm": float(np.nanmean(r["knn_at"])), "mean_at_cm": float(np.nanmean(r["mean_at"]))}),
        Check("G3", f"held-out own swings outside the 90% contour, pooled over {shape}",
              f"{100 * rate:.1f}% of {len(r['outside'])}", "between 5% and 15%", _verdict(0.05 <= rate <= 0.15), MOCK,
              {"rate": rate, "rate_by_set": rates}, near_range(rate, 0.05, 0.15),
              "The contour is the F prediction region, right by construction only if the weights are Gaussian with "
              "the fitted rank and noise, so this tests the fit, the frames and the noise model together."),
        Check("G3r", "the same share in each single training set, lowest to highest",
              f"{100 * min(rates):.1f}% to {100 * max(rates):.1f}%", "none", REPORT, MOCK, {}),
    ]


def more_swings(seeds: Seeds | None = None, sets: int = 4, held: int = 100, n_train: int = 200) -> list[Check]:
    """G2 again with more training swings: how much of the gap to the oracle is the small training set."""
    seeds = seeds or seed_set(0)
    r = _simulate(seeds, sets, held, n_train, seeds.more)
    ratio = float(np.mean(r["model"]) / np.mean(r["oracle"]))
    return [Check("G2n", f"G2's ratio with {n_train} training swings instead of {N_TRAIN} ({sets} sets, {sets * held} "
                  "held-out swings)", f"{ratio:.3f} (model {np.mean(r['model']):.3f} cm, oracle "
                  f"{np.mean(r['oracle']):.3f} cm)", "none", REPORT, MOCK,
                  {"ratio": ratio, "model_cm": float(np.mean(r["model"])), "oracle_cm": float(np.mean(r["oracle"]))})]


def edits(seeds: Seeds | None = None, bases: int = 5, ghosts: int = 36, n_train: int = N_TRAIN,
          time_fit: int = 200) -> list[Check]:
    """G4 (closed form), G5 (bones and targets on the written file), G6 (speed), G8 (the repo's readers)."""
    seeds = seeds or seed_set(0)
    basis = Basis()
    pl = syn.planted(basis)
    train, _ = syn.mock_swings(pl, n_train, seed=seeds.edit_train)
    preps = prepare_all(train, basis)
    gm = gmodel.fit_model(preps, basis, pl.hand, pl.height_m, mock=True, seed=seeds.rank)
    model = gm.factor
    sigma = model.B @ model.B.T + np.diag(model.psi)
    worst_cf, worst_gn, kkt = 0.0, 0.0, 0.0
    names = ft.LINEAR_FEATURES
    for i in range(bases):
        base = preps[i]
        rig = ft.Rig(basis, base.tau, gm.torso_m, pl.hand, pl.height_m, base.P, base.w)
        P = rig.frames(base.w)
        ctx = ft.context(P, rig.tau, pl.hand, pl.height_m)
        f0 = ft.quick(P, ctx, pl.hand, names)
        delta = np.array([0.02, -0.01, 0.03]) * (1 + i)
        a = ft.slopes(rig, P, ctx, names)
        dense = base.w + sigma @ a.T @ np.linalg.solve(a @ sigma @ a.T, delta)
        worst_cf = max(worst_cf, float(np.max(np.abs(edit.solve_linear(model, rig, names, f0 + delta,
                                                                       base.w).w - dense))))
        worst_gn = max(worst_gn, float(np.max(np.abs(edit.solve(model, rig, names, f0 + delta, base.w).w - dense))))
        # a non-linear edit must end on the same kind of point: w - w0 inside the span of Sigma J^T
        nl = ("elbow_deg", "hand_vs_front_foot_m", "contact_height_m")
        f0 = ft.quick(P, ctx, pl.hand, nl)
        sol = edit.solve(model, rig, nl, f0 + np.array([3.0, 0.02, -0.01]), base.w)
        sj = model.sigma_times(ft.slopes(rig, sol.P, ft.context(sol.P, rig.tau, pl.hand, pl.height_m), nl).T)
        step = sol.w - base.w
        rest = step - sj @ np.linalg.lstsq(sj, step, rcond=None)[0]
        kkt = max(kkt, float(np.linalg.norm(rest) / np.linalg.norm(step)))
    out = [
        Check("G4a", f"closed-form edit (through B and psi, never the full matrix) against the same formula with the "
              f"full covariance matrix, worst of {bases}", f"{worst_cf:.2e} torso lengths", "at most 1e-8",
              _verdict(worst_cf <= 1e-8), MOCK, {"max_abs": worst_cf}, near_max(worst_cf, 1e-8),
              "By construction: both sides are the same formula, so this can fail only through a coding or rounding "
              "error."),
        Check("G4b", "Gauss-Newton on the same linear features against the closed form, worst weight",
              f"{worst_gn:.2e} torso lengths", "at most 1e-8", _verdict(worst_gn <= 1e-8), MOCK, {"max_abs": worst_gn},
              near_max(worst_gn, 1e-8), "By construction for linear features (one Gauss-Newton step is the closed "
              "form); this checks the solver's code path, not the model."),
        Check("G4r", "a non-linear edit's step outside the span of Sigma J^T (0 = the constrained optimum's form)",
              f"{kkt:.2e} of the step", "none", REPORT, MOCK, {"kkt": kkt}),
    ]
    # G5, G6 (ghost), G8: ghosts written to a file and read back
    from physics.skeleton import to_array

    bone, miss_m, miss_deg, miss_v, times, readers, cuts = 0.0, 0.0, 0.0, 0.0, [], None, 0
    edit.make_ghost(gm, preps[0], train[0], CHANGES[0])  # warm-up, not timed
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(ghosts):
            base, swing, change = preps[i % len(preps)], train[i % len(preps)], CHANGES[i % len(CHANGES)]
            t0 = time.perf_counter()
            gh = edit.make_ghost(gm, base, swing, change)
            times.append(time.perf_counter() - t0)
            path = io.write_json(Path(tmp) / "sessions" / "mock-session" / "swings" / f"{gh.swing['id']}.json",
                                 gh.swing)
            back = io.read_json(path)
            P = body.hip_centred(to_array(back))
            tau = np.array([f["t"] for f in back["frames"]]) - back["metadata"]["t_hit_s"]
            bone = max(bone, body.bone_error_m(P, gm.bones))
            nums = ft.repo_numbers(P, tau, gm.hand, gm.height_m)
            hand = ft.hand_at_contact(P, tau, gm.hand)
            cuts += int(gh.gate["cut"])
            for n in gh.allowed:
                target = gh.base[n] + gh.allowed[n]
                got = float(nums[n]) if n in nums else float(hand[ft.AXIS[n]])
                unit = ft.UNIT[n]
                if unit == "m":
                    miss_m = max(miss_m, abs(got - target))
                elif unit == "deg":
                    miss_deg = max(miss_deg, abs(got - target))
                else:
                    miss_v = max(miss_v, abs(got - target))
            if readers is None:
                readers = _readers(path, back, Path(tmp) / "sessions", gm)
    readers = readers or {}
    ok5 = bone <= 1e-6 and miss_m <= 0.005 and miss_deg <= 0.5
    out += [
        Check("G5", f"{ghosts} ghosts read back from their files: largest bone-length error, and largest miss of a "
              "target feature by the repo's own ruler (measure.body)",
              f"bones {bone:.1e} m; lengths {100 * miss_m:.3f} cm; angles {miss_deg:.3f} deg",
              "bones at most 1e-6 m; 0.5 cm; 0.5 deg", _verdict(ok5), MOCK,
              {"bone_m": bone, "miss_m": miss_m, "miss_deg": miss_deg, "miss_mps": miss_v},
              near_max(bone, 1e-6) or near_max(miss_m, 0.005) or near_max(miss_deg, 0.5)),
        Check("G5r", "largest miss of a hand-speed target (the spec gives no bar for a speed), and ghosts the gate cut",
              f"{miss_v:.4f} m/s; {cuts} of {ghosts}", "none", REPORT, MOCK, {"miss_mps": miss_v, "cut": cuts}),
    ]
    big, _ = syn.mock_swings(pl, time_fit, seed=seeds.edit_big)
    t0 = time.perf_counter()
    gmodel.fit_model(prepare_all(big, basis), basis, pl.hand, pl.height_m, mock=True, seed=seeds.rank)
    fit_s = time.perf_counter() - t0
    slow = float(np.percentile(times, 95))
    out += [
        Check("G6", f"time to fit {time_fit} swings from their files (basis fits and rank choice included), and one "
              f"ghost (95th percentile of {ghosts})", f"{fit_s:.2f} s; {1000 * slow:.1f} ms",
              "5 s or less; 50 ms or less", _verdict(fit_s <= 5.0 and slow <= 0.050), MOCK,
              {"fit_s": fit_s, "ghost_p95_s": slow, "ghost_median_s": float(np.median(times))},
              near_max(fit_s, 5.0) or near_max(slow, 0.050), "Wall-clock on a shared machine: it varies run to run."),
        Check("G6r", "one ghost: median and slowest",
              f"{1000 * np.median(times):.1f} ms; {1000 * max(times):.1f} ms", "none", REPORT, MOCK, {}),
        Check("G8", "the repo's own swing readers that read a ghost file without complaint",
              f"{sum(readers.values())} of {len(readers)} "
              f"({', '.join(k for k, v in readers.items() if not v) or 'none failed'})",
              "all of them", _verdict(bool(readers) and all(readers.values())), MOCK, {"readers": readers}),
    ]
    return out


def _readers(path: Path, swing: dict[str, Any], sessions_dir: Path, gm: gmodel.GhostModel) -> dict[str, bool]:
    """Each of the repo's readers on one ghost file: True when it reads it and finds what it should."""
    from coach.own_swing import align, load_swing
    from measure.hit_files import check_session
    from model.fix import remeasure
    from physics.metrics import measure
    from physics.skeleton import to_array
    from proshape.skeleton import from_swing_json

    got: dict[str, bool] = {}

    def attempt(name: str, fn: Any) -> None:
        try:
            got[name] = bool(fn())
        except Exception:  # noqa: BLE001 - any failure of a reader is the finding
            got[name] = False

    session = path.parent.parent.name
    attempt("physics.skeleton.to_array", lambda: to_array(swing).shape[1:] == (35, 3))
    attempt("coach.own_swing.align", lambda: np.isfinite(
        align(swing, None)[0][int(np.argmin(np.abs(grid()))), list(body.MODEL_JOINTS)]).all())
    attempt("coach.own_swing.load_swing", lambda: load_swing({"session": session, "hit_id": swing["id"]},
                                                             sessions_dir)["id"] == swing["id"])
    attempt("measure.hit_files.check_session", lambda: (
        lambda r: r["swings"].get("files", 0) >= 1 and not r["swings"].get("problems"))(
            check_session(session, sessions_dir, sessions_dir)))
    attempt("model.fix.remeasure", lambda: all(
        remeasure(swing, gm.hand, gm.height_m)[c] is not None for c in ft.BODY_FEATURES))
    attempt("proshape.skeleton.from_swing_json", lambda: len(from_swing_json(swing,
            hand=gm.hand)) == len(swing["frames"]))
    attempt("physics.metrics.measure", lambda: np.isfinite(measure(swing, hand=gm.hand)["elbow_at_contact_deg"]))
    attempt("json without NaN", lambda: bool(json.dumps(swing, allow_nan=False)))
    return got


def _thinned_change(pl: syn.Planted, swings: int, noise_m: float, seed: int = 21) -> tuple[list[float], list[float],
                                                                                             float]:
    """(each swing's largest change as a share of its range, each swing's RMS change, tau of the largest of all)."""
    basis = pl.basis
    g = grid(240.0, basis.tau_min, basis.tau_max)
    full, _ = syn.mock_swings(pl, swings, seed=seed, thinned=False, noise_m=noise_m)
    worst, rms, where, top = [], [], 0.0, -1.0
    for s in full:
        t = np.array([f["t"] for f in s["frames"]])
        keep = set(np.flatnonzero(np.isin(t, syn.frame_times_like(t, io.swing_contact(s)))))
        thin = dict(s, frames=[f for i, f in enumerate(s["frames"]) if i in keep])
        a = body.rebuild(basis, body.prepare(s, io.swing_contact(s), basis).w, g)
        b = body.rebuild(basis, body.prepare(thin, io.swing_contact(s), basis).w, g)
        span = float(np.ptp(a, axis=0).max())
        by_time = np.abs(a - b).max(axis=(1, 2)) / span
        worst.append(float(by_time.max()))
        rms.append(float(np.sqrt(np.mean((a - b) ** 2)) / span))
        if worst[-1] > top:
            top, where = worst[-1], float(g[int(np.argmax(by_time))])
    return worst, rms, where


def thinning(seeds: Seeds | None = None, swings: int = 40) -> list[Check]:
    """G7: the same frames fitted at full rate and thinned as measure.build thins them (every 4th frame outside
    150 ms before to 100 ms after contact). The bar is read the strict way: frames with pose noise, the largest
    change anywhere in the trajectory, the worst swing."""
    seeds = seeds or seed_set(0)
    pl = syn.planted(Basis())
    worst, rms, where = _thinned_change(pl, swings, syn.NOISE_M, seeds.thin)
    clean, _, _ = _thinned_change(pl, swings, 0.0, seeds.thin)
    ok = max(worst) < 0.02
    return [
        Check("G7", f"largest change anywhere in the rebuilt trajectory when frames outside the contact stretch are "
              f"thinned to every 4th, as a share of the trajectory's range, worst of {swings} MOCK swings with "
              f"{1000 * syn.NOISE_M:.0f} mm pose noise", f"{100 * max(worst):.2f}% (at tau = {where:+.2f} s)",
              "under 2%", _verdict(ok), MOCK, {"share": max(worst), "tau": where}, near_max(max(worst), 0.02),
              "" if ok else "Cause: pose noise (G7r): where 3 frames in 4 are dropped the thinned fit averages over a "
              f"quarter of the frames, so it carries about twice the noise, most at the window's ends (the worst at "
              f"tau = {where:+.2f} s; the window runs {pl.basis.tau_min:+.2f} s to {pl.basis.tau_max:+.2f} s). That "
              "the uneven frames alone cost almost nothing is true by construction (G7r)."),
        Check("G7r", "the same with no pose noise (uneven frames alone: near zero by construction, because the MOCK "
              "curves lie inside the basis; not tested on curves the basis cannot draw); and with noise, the middle "
              "swing's largest change and the root-mean-square change",
              f"{100 * max(clean):.3f}%; {100 * float(np.median(worst)):.2f}%; {100 * float(np.mean(rms)):.2f}%",
              "none", REPORT, MOCK,
              {"no_noise": max(clean), "median_swing": float(np.median(worst)), "rms": float(np.mean(rms))}),
    ]


def synthetic(seeds: Seeds | None = None) -> list[Check]:
    """Every simulation check, in the order the spec lists the bars."""
    seeds = seeds or seed_set(0)
    return [settings_row(), planted_row()] + simulate(seeds) + more_swings(seeds) + edits(seeds) + thinning(seeds)


# ---- real pro swings (PREDICTED on REFERENCE clips) -------------------------------------------------------------

def _mean(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


P1_WHAT = "within one player, leave one swing out: rebuild error of the model, the averaged ghost (8 nearest own " \
          "swings) and the mean swing"
P1_BAR = "Wilcoxon p below 0.05 (model below the averaged ghost), and a lower mean error than the mean swing"
P2_WHAT = "across players, leave one clip out: a model trained on the other clips against their mean swing"
P2_BAR = "a lower mean error than the mean swing, Wilcoxon p below 0.05"
P3_WHAT = "held-out own swings outside the 90% contour"
P3_BAR = "between 5% and 20%"


def real(root: Path = io.PRO_DIR, clips: list[str] | None = None, min_unit: int = prodata.MIN_UNIT,
         seed: int = 0) -> list[Check]:
    """P1, P2 and P3 on the pro-swing skeletons, under the rule fixed in prodata.py, with their REPORT lines.
    Every row says how many usable swings it scored. A row with too little data says NOT RUN."""
    basis = Basis()
    root = Path(root)
    L = REAL_LABEL
    if not (root / "swings.json").is_file():
        why = f"no pro swings at {root}"
        return [Check("R0", "swing candidates; usable under the rule", f"0 usable of 0 candidates ({why})", "none",
                      REPORT, COUNT_LABEL, {"totals": {}}),
                not_run("P1", P1_WHAT, P1_BAR, f"{why}; scored 0 of 0 usable swings", L),
                not_run("P3", P3_WHAT, P3_BAR, f"{why}; scored 0 of 0 usable swings", L),
                not_run("P2", P2_WHAT, P2_BAR, f"{why}; scored 0 of 0 usable swings", L)]
    data = prodata.load(root, basis, clips)
    out_settings = settings_row()
    tot = {k: sum(c[k] for c in data.counts.values()) for k in ("candidates", "spec_example", "flags", "usable")}
    usable = tot["usable"]
    units = data.units(min_unit)
    out = [out_settings, Check("R0", "swing candidates; left by the spec's example rule (ok and p_forehand 0.8); "
                               "left by this package's flag rule; usable after the frame rule",
                 f"{tot['candidates']}; {tot['spec_example']}; {tot['flags']}; {usable} usable of "
                 f"{tot['candidates']} candidates", "none", REPORT, COUNT_LABEL,
                 {"totals": tot, "left_out_why": data.why})]
    per_clip = "; ".join(f"{name} {c['usable']} of {c['candidates']} (spec example {c['spec_example']})"
                         for name, c in data.counts.items() if c["usable"] or c["spec_example"])
    out.append(Check("R1", "usable swings per clip, of its candidates (and what the spec's example rule leaves)",
                     per_clip or "none", "none", REPORT, COUNT_LABEL, {"per_clip": data.counts}))
    out.append(Check("R2", f"players (a clip, or a clip and tracker slot) with {min_unit} or more usable swings",
                     f"{len(units)} with {sum(len(v) for v in units.values())} of {usable} usable swings"
                     + (": " + ", ".join(f"{u} {len(v)}" for u, v in units.items()) if units else ""),
                     "none", REPORT, COUNT_LABEL, {"units": {u: len(v) for u, v in units.items()}}))
    if units:
        sds = np.array([np.nanstd(np.stack([s.feats[: len(ft.BODY_FEATURES)] for s in v]), axis=0)
                        for v in units.values()])
        med = np.median(sds, axis=0)
        out.append(Check("R3", "how widely each contact feature spreads within one player (median over players of "
                         "its standard deviation), measured by the hit table's formulas on each swing's fitted curve",
                         ", ".join(f"{n} {v:.3g}" for n, v in zip(ft.BODY_FEATURES, med)), "none", REPORT, L,
                         {"median_sd": dict(zip(ft.BODY_FEATURES, med.tolist()))}))
    own_error = _real_within(out, units, usable, basis, seed)
    _real_across(out, data, usable, own_error, basis, seed)
    return out


def _real_within(out: list[Check], units: dict[str, list[prodata.ProSwing]], usable: int, basis: Basis,
                 seed: int) -> dict[str, float]:
    """P1, its REPORT lines, E1 and P3: leave one swing out within each player. Returns each swing's own-model
    error, for P2's gap."""
    L = REAL_LABEL
    if not units:
        why = f"no player has {prodata.MIN_UNIT} or more usable swings; scored 0 of {usable} usable swings"
        out += [not_run("P1", P1_WHAT, P1_BAR, why, L), not_run("P3", P3_WHAT, P3_BAR, why, L)]
        return {}
    rows: dict[str, list[np.ndarray]] = {}
    by_unit: dict[str, dict[str, float]] = {}
    own_error: dict[str, float] = {}
    for u, swings in units.items():
        items = [evaluate.item(s.prep, s.feats, s.swing) for s in swings]
        r = evaluate.loo(items, basis, "R", None, seed=seed, current=True, edits=True)
        for k, v in r.items():
            rows.setdefault(k, []).append(v)
        by_unit[u] = {k: _mean(r[k]) for k in ("model", "knn", "mean", "outside", "rank")} | {"swings": len(items)}
        by_unit[u]["ll0"], by_unit[u]["ll1"] = evaluate.rank_floor(items, fa.folds_for(len(items), fa.FOLDS, seed))
        own_error.update({s.id: float(e) for s, e in zip(swings, r["model"])})
    r = {k: np.concatenate(v) for k, v in rows.items()}
    n = len(r["model"])
    scored = f"scored {n} of {usable} usable swings, {len(units)} players"
    p_knn, _ = evaluate.paired_less(r["model"], r["knn"])
    p_mean, _ = evaluate.paired_less(r["model"], r["mean"])
    nums = {"model_cm": _mean(r["model"]), "knn_cm": _mean(r["knn"]), "mean_swing_cm": _mean(r["mean"]),
            "p_model_below_knn": p_knn, "p_model_below_mean": p_mean, "swings": n, "usable": usable,
            "by_unit": by_unit}
    if n < prodata.MIN_VERDICT_SWINGS:
        why = f"{n} held-out swings, under the {prodata.MIN_VERDICT_SWINGS} a verdict needs; {scored}"
        rate = _mean(r["outside"])
        out += [not_run("P1", P1_WHAT, P1_BAR, why, L, nums),
                not_run("P3", P3_WHAT, P3_BAR, why, L, {"rate": rate})]
        return own_error
    ok1 = bool(p_knn < 0.05 and _mean(r["model"]) < _mean(r["mean"]))
    out.append(Check("P1", f"{P1_WHAT} ({scored})",
                     f"model {_mean(r['model']):.2f} cm, averaged ghost {_mean(r['knn']):.2f} cm, mean swing "
                     f"{_mean(r['mean']):.2f} cm; Wilcoxon p(model below averaged ghost) = {p_knn:.2g}",
                     P1_BAR, _verdict(ok1), L, nums, bool(ok1 and 0.045 <= p_knn < 0.05),
                     "" if ok1 else "Likely causes, read from P1d, P1e, P1f, P3r and R3 but not tested: rank 1 is the "
                     "floor of the rank search, so the data may support no shared direction at all, and held-out "
                     "likelihood prefers rank 0 for most players (P1f); the solves that met their targets lose too "
                     "(P1e), so failed solves do not explain it; and the solve meets five widely spread contact "
                     "features, so the rebuilt swing lands no nearer the real one than the mean swing does."))
    p_at, _ = evaluate.paired_less(r["model_at"], r["knn_at"])
    out.append(Check("P1a", "the same errors 0.2 s before contact, far from where the features pin the swing down",
                     f"model {_mean(r['model_at']):.2f} cm, averaged ghost {_mean(r['knn_at']):.2f} cm, mean swing "
                     f"{_mean(r['mean_at']):.2f} cm; p(model below averaged ghost) = {p_at:.2g}", "none", REPORT, L,
                     {"model_cm": _mean(r["model_at"]), "knn_cm": _mean(r["knn_at"]),
                      "mean_swing_cm": _mean(r["mean_at"]), "p": p_at}))
    wins = sum(1 for v in by_unit.values() if v["model"] < v["knn"])
    p_units, _ = evaluate.paired_less(np.array([v["model"] for v in by_unit.values()]),
                                      np.array([v["knn"] for v in by_unit.values()]))
    p_rev, _ = evaluate.paired_less(r["knn"], r["model"])
    out.append(Check("P1b", "players where the model's mean error is below the averaged ghost's; Wilcoxon over "
                     "players' means; and the opposite one-sided test over swings (averaged ghost below model)",
                     f"{wins} of {len(by_unit)}; p = {p_units:.2g}; p = {p_rev:.2g}", "none", REPORT, L,
                     {"wins": wins, "p_units": p_units, "p_knn_below_model": p_rev}))
    p_cur, n_cur = evaluate.paired_less(r["model_same"], r["current"])
    out.append(Check("P1c", f"the current code path itself (frames joined by straight lines, averaged, bones rescaled) "
                     f"against the model on the same frames ({n_cur} swings)",
                     f"model {_mean(r['model_same']):.2f} cm, current path {_mean(r['current']):.2f} cm; "
                     f"p(model below) = {p_cur:.2g}", "none", REPORT, L,
                     {"model_cm": _mean(r["model_same"]), "current_cm": _mean(r["current"]), "p": p_cur}))
    ranks = r["rank"].astype(int)
    out.append(Check("P1d", "ranks chosen inside each training fold, from 1 (the floor of the search) to 8 (share of "
                     "held-out swings at each rank), and solves that met their target features",
                     ", ".join(f"rank {k}: {100 * np.mean(ranks == k):.0f}%" for k in sorted(set(ranks.tolist()))) +
                     f"; {100 * _mean(r['converged']):.1f}% met the solver's own tolerance (10 x 0.005 deg, 0.05 mm, "
                     f"0.002 m/s), {100 * float(np.mean(r['miss'] <= 1.0)):.1f}% within 0.5 deg, 0.5 cm and 0.05 m/s "
                     "(the speed tolerance chosen by hand)", "none", REPORT, L,
                     {"ranks": {int(k): int(np.sum(ranks == k)) for k in set(ranks.tolist())},
                      "met_solver": _mean(r["converged"]), "met_loose": float(np.mean(r["miss"] <= 1.0))}))
    conv = r["converged"] == 1.0
    p_ck, n_conv = evaluate.paired_less(r["model"][conv], r["knn"][conv])
    p_cm, _ = evaluate.paired_less(r["model"][conv], r["mean"][conv])
    out.append(Check("P1e", f"P1's errors on the solves that met the solver's own tolerance only ({n_conv} of {n} "
                     "swings, a subset picked after the solve, so a look and not a test)",
                     f"model {_mean(r['model'][conv]):.2f} cm, averaged ghost {_mean(r['knn'][conv]):.2f} cm, mean "
                     f"swing {_mean(r['mean'][conv]):.2f} cm; p(model below averaged ghost) = {p_ck:.2g}; p(model "
                     f"below mean swing) = {p_cm:.2g}", "none", REPORT, L,
                     {"swings": n_conv, "model_cm": _mean(r["model"][conv]), "knn_cm": _mean(r["knn"][conv]),
                      "mean_swing_cm": _mean(r["mean"][conv]), "p_model_below_knn": p_ck,
                      "p_model_below_mean": p_cm}))
    gap = np.array([v["ll0"] - v["ll1"] for v in by_unit.values()])
    out.append(Check("P1f", "held-out log likelihood per swing at rank 0 (no shared direction) against rank 1 (the "
                     "floor of the search, used for P1 to P3 as pre-registered), on P1's outer folds, each fold "
                     "scored under a model fitted on the other folds (a look added after review; no swing is scored "
                     "with rank 0)",
                     f"rank 0 higher for {int(np.sum(gap > 0))} of {len(gap)} players; rank 0 minus rank 1 per swing: "
                     f"median {float(np.median(gap)):.1f}, range {float(gap.min()):.1f} to {float(gap.max()):.1f}",
                     "none", REPORT, L,
                     {"rank0_higher": int(np.sum(gap > 0)), "players": len(gap), "gap_by_unit": gap.tolist()}))
    p_edit, n_edit = evaluate.paired_less(r["edit"], r["shift"])
    p_eb, _ = evaluate.paired_less(r["edit"], r["base"])
    p_bs, _ = evaluate.paired_less(r["base"], r["shift"])
    out.append(Check("E1", f"edit task ({n_edit} pairs): turn the player's previous swing into this one from its "
                     "contact features: the model's edit, a rigid shift of the hitting arm, and the base left alone",
                     f"model edit {_mean(r['edit']):.2f} cm, rigid shift {_mean(r['shift']):.2f} cm, base unchanged "
                     f"{_mean(r['base']):.2f} cm; p(model edit below rigid shift) = {p_edit:.2g}; p(model edit below "
                     f"base unchanged) = {p_eb:.2g}; p(base unchanged below rigid shift) = {p_bs:.2g}", "none",
                     REPORT, L, {"edit_cm": _mean(r["edit"]), "shift_cm": _mean(r["shift"]),
                                 "base_cm": _mean(r["base"]), "p": p_edit, "p_edit_below_base": p_eb,
                                 "p_base_below_shift": p_bs}))
    rate = _mean(r["outside"])
    rates = [v["outside"] for v in by_unit.values()]
    ok3 = 0.05 <= rate <= 0.20
    out.append(Check("P3", f"{P3_WHAT} ({scored}, pooled)",
                     f"{100 * rate:.1f}% (by player {100 * min(rates):.0f}% to {100 * max(rates):.0f}%)",
                     P3_BAR, _verdict(ok3), L, {"rate": rate, "by_unit": rates}, near_range(rate, 0.05, 0.20),
                     "" if ok3 else ("Cause, from P3r: held-out swings sit much nearer the middle than the training "
                     "swings the contour is set on (with 768 weights and 15 to 50 swings the fitted directions take in "
                     "noise a new swing does not share), so the contour is too wide for new swings."
                     if rate < 0.05 else "Cause, from P3r: held-out swings sit further out than the model expects.")))
    out.append(Check("P3r", "mean squared latent distance of the held-out swings, of the training swings under the "
                     "same fold's model, and the mean contour", f"held out {_mean(r['d2']):.2f}; training "
                     f"{_mean(r['d2_train']):.2f}; contour {_mean(r['contour']):.2f} (under the model a new swing's "
                     "mean is about the rank)", "none", REPORT, L,
                     {"d2_heldout": _mean(r["d2"]), "d2_train": _mean(r["d2_train"]), "contour": _mean(r["contour"])}))
    return own_error


def _real_across(out: list[Check], data: prodata.ProData, usable: int, own_error: dict[str, float], basis: Basis,
                 seed: int) -> None:
    """P2 and its gap line: leave one clip out, a model trained on the other clips (other players)."""
    L = REAL_LABEL
    every = data.swings
    clip_of = np.array([s.clip for s in every])
    n_clips = len(set(clip_of.tolist()))
    if n_clips < 2 or len(every) < gmodel.MIN_SWINGS:
        why = f"{n_clips} clips with usable swings; scored 0 of {usable} usable swings"
        out.append(not_run("P2", P2_WHAT, P2_BAR, why, L))
        return
    x = np.stack([s.prep.w for s in every])
    outer = fa.folds_for(len(every), fa.FOLDS, seed, groups=clip_of)
    ranks = fa.outer_ranks(x, outer, groups=clip_of, seed=seed)  # chosen without the held-out clip
    o_model, o_mean, own, o_at, m_at, used_ranks = [], [], [], [], [], []
    for clip in sorted(set(clip_of.tolist())):
        test = np.flatnonzero(clip_of == clip)
        train = np.flatnonzero(clip_of != clip)
        rank = ranks[int(outer[test[0]])]
        model = fa.fit(x[train], rank)
        used_ranks.append(rank)
        torso = float(np.median([every[j].prep.torso_m for j in train]))
        for unit in sorted({every[j].unit for j in test}):
            idx = [j for j in test if every[j].unit == unit]
            items = [evaluate.item(every[j].prep, every[j].feats) for j in idx]
            got = evaluate.across(items, model, torso, basis)
            o_model += got["model"].tolist()
            o_mean += got["mean"].tolist()
            o_at += got["model_at"].tolist()
            m_at += got["mean_at"].tolist()
            own += [own_error.get(every[j].id, np.nan) for j in idx]
    o_model_a, o_mean_a, own_a = np.array(o_model), np.array(o_mean), np.array(own)
    p2, n2 = evaluate.paired_less(o_model_a, o_mean_a)
    scored = f"scored {n2} of {usable} usable swings, {n_clips} clips"
    nums = {"model_cm": _mean(o_model_a), "mean_swing_cm": _mean(o_mean_a), "p": p2, "swings": n2, "usable": usable,
            "clips": n_clips, "ranks": used_ranks, "model_at_cm": _mean(np.array(o_at)),
            "mean_at_cm": _mean(np.array(m_at))}
    if n_clips < prodata.MIN_VERDICT_CLIPS or n2 < prodata.MIN_VERDICT_SWINGS:
        why = (f"{n_clips} clips and {n2} swings, under the {prodata.MIN_VERDICT_CLIPS} clips and "
               f"{prodata.MIN_VERDICT_SWINGS} swings a verdict needs; {scored}")
        out.append(not_run("P2", P2_WHAT, P2_BAR, why, L, nums))
        return
    ok2 = bool(_mean(o_model_a) < _mean(o_mean_a) and p2 < 0.05)
    rank_text = ", ".join(f"rank {k}: {used_ranks.count(k)}" for k in sorted(set(used_ranks)))
    out.append(Check("P2", f"{P2_WHAT} ({scored})",
                     f"other-player model {_mean(o_model_a):.2f} cm, other players' mean swing "
                     f"{_mean(o_mean_a):.2f} cm; Wilcoxon p(model below mean swing) = {p2:.2g}; held-out clips by "
                     f"rank chosen in fold: {rank_text}", P2_BAR, _verdict(ok2), L, nums,
                     bool(ok2 and 0.045 <= p2 < 0.05),
                     "" if ok2 else "Likely cause, not tested: as for P1, and the rank stopped at the cap in "
                     f"{sum(q >= fa.MAX_RANK for q in used_ranks)} of {len(used_ranks)} held-out clips (P2r)."))
    if max(used_ranks) >= fa.MAX_RANK:
        wide = fa.select_rank(x, max_rank=RANK_CAP_CHECK, seed=seed, groups=clip_of)
        table = wide.table()
        out.append(Check("P2r", f"the rank cap ({fa.MAX_RANK}) was reached, so held-out likelihood was tried up to "
                         f"rank {RANK_CAP_CHECK} on all usable swings, clips kept whole (a look at the cap, added "
                         "after P2 was first seen; no swing is scored with it)",
                         f"peak at rank {wide.rank}; per swing: " + ", ".join(
                             f"{t['rank']}: {t['heldout_loglik_per_swing']:.1f}" for t in table), "none", REPORT, L,
                         {"rank": wide.rank, "table": table}))
    both = np.isfinite(own_a) & np.isfinite(o_model_a)
    if both.sum() < prodata.MIN_VERDICT_SWINGS:
        out.append(not_run("P2g", "the value of a personal model (other-player error minus own-player error)", "none",
                           f"{int(both.sum())} swings scored both ways, under {prodata.MIN_VERDICT_SWINGS}", L))
        return
    gap = _mean(o_model_a[both]) - _mean(own_a[both])
    p_gap, n_gap = evaluate.paired_less(own_a[both], o_model_a[both])
    out.append(Check("P2g", f"the value of a personal model ({n_gap} swings scored both ways): error of a model fitted "
                     "on other players minus error of the player's own model",
                     f"{gap:+.2f} cm (own {_mean(own_a[both]):.2f} cm, other players {_mean(o_model_a[both]):.2f} cm, "
                     f"{100 * gap / _mean(o_model_a[both]):+.0f}% of the other-player error); "
                     f"p(own below) = {p_gap:.2g}", "none", REPORT, L,
                     {"gap_cm": gap, "own_cm": _mean(own_a[both]), "other_cm": _mean(o_model_a[both]), "p": p_gap}))


def court(train: str, test: str, sessions_dir: Path | None = None) -> list[Check]:
    """The pre-registered court test: fit on one session's swings, rebuild each swing of another session from
    its contact features, and compare with the averaged ghost built from the first session's swings."""
    basis = Basis()
    a, b = io.load_session(train, sessions_dir), io.load_session(test, sessions_dir)
    hand, height = a["hand"], a["height_m"]
    mock = any(bool(s["table"].mock) or any((sw.get("metadata") or {}).get("synthetic")
                                            for sw, _ in s["swings"].values()) for s in (a, b))
    label = MOCK if mock else PREDICTED

    def items(sess: dict[str, Any]) -> list[evaluate.Item]:
        got = []
        for swing, t_hit in sess["swings"].values():
            try:
                p = body.prepare(swing, t_hit, basis, hand)
            except body.BodyError:
                continue
            f = gmodel.swing_features(basis, p.w, p.torso_m, hand, height)
            if np.isfinite(f[: len(ft.BODY_FEATURES)]).all():
                got.append(evaluate.item(p, f, swing))
        return got

    tr, te = items(a), items(b)
    what = f"train on {train}, rebuild each swing of {test} from its contact features: model against the averaged " \
           "ghost (8 nearest of the training swings)"
    bar = "model's mean error below the averaged ghost's, Wilcoxon p below 0.05"
    counts = (f"{len(tr)} of {len(a['swings'])} {train} drives and {len(te)} of {len(b['swings'])} {test} drives "
              "usable")
    if len(tr) < gmodel.MIN_SWINGS or len(te) < MIN_COURT_TEST:
        return [not_run("C1", what, bar, f"too few usable swings ({counts}; a verdict needs {gmodel.MIN_SWINGS} to "
                        f"train on and {MIN_COURT_TEST} to test)", label)]
    x = np.stack([it.w for it in tr])
    feats = np.stack([it.feats for it in tr])
    model = fa.fit(x, fa.select_rank(x).rank)
    torso = float(np.median([it.torso_m for it in tr]))
    got = evaluate.across(te, model, torso, basis, hand, height, 100.0 * torso)
    knn = np.array([evaluate.error(body.rebuild(basis, x[evaluate.nearest(feats, it.feats)].mean(axis=0), it.tau),
                                   it, 100.0 * torso)[0] for it in te])
    p, n = evaluate.paired_less(got["model"], knn)
    ok = bool(_mean(got["model"]) < _mean(knn) and p < 0.05)
    return [Check("C1", f"{what} ({counts})",
                  f"model {_mean(got['model']):.2f} cm, averaged ghost {_mean(knn):.2f} cm, mean swing "
                  f"{_mean(got['mean']):.2f} cm; Wilcoxon p(model below averaged ghost) = {p:.2g} over {n} swings",
                  bar, _verdict(ok), label,
                  {"model_cm": _mean(got["model"]), "knn_cm": _mean(knn), "mean_swing_cm": _mean(got["mean"]), "p": p,
                   "rank": model.q, "train": len(tr), "test": n})]
