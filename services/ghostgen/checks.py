"""The checks behind `python -m ghostgen.validate`: rows with a value, a bar and a verdict. Owner: aryan.

Simulation checks (G1 to G8) run on MOCK swings with a planted answer (synthetic.py) and carry the label
MOCK. Real-data checks (P1 to P3 and their REPORT lines) run on the pro-swing skeletons under the rule fixed
in prodata.py and carry the label PREDICTED: they are this package's outputs for real swings, never
measurements. court() is the pre-registered Saturday-to-Sunday test. A bar is never changed here to make a
check pass: a FAIL is printed as a FAIL.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ghostgen import MOCK, PREDICTED, body, edit, evaluate, io, prodata
from ghostgen import factor as fa
from ghostgen import features as ft
from ghostgen import model as gmodel
from ghostgen import synthetic as syn
from ghostgen.basis import Basis, grid

PASS, FAIL, REPORT = "PASS", "FAIL", "REPORT"
N_TRAIN = 60  # G1's "at 60 swings"
CHANGES = ({"hand_vs_front_foot_m": 0.02}, {"elbow_deg": -3.0, "contact_height_m": 0.01}, {"hand_speed_mps": 0.15},
           {"stance_deg": 3.0, "hand_vs_front_foot_m": -0.015}, {"hand_z_m": 0.02, "hand_y_m": -0.01},
           {"contact_height_m": -0.02, "elbow_deg": 2.0, "stance_deg": -2.0})


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    verdict: str
    label: str
    numbers: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.id:<4} {self.verdict:<6} {self.what}: {self.value} [bar: {self.bar}] ({self.label})"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "what": self.what, "value": self.value, "bar": self.bar, "verdict": self.verdict,
                "label": self.label, "numbers": self.numbers, "report_only": True}


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


def prepare_all(swings: list[dict[str, Any]], basis: Basis) -> list[body.Prepared]:
    return [body.prepare(s, io.swing_contact(s), basis) for s in swings]


# ---- simulation (MOCK) ---------------------------------------------------------------------------------------

def oracle(pl: syn.Planted, tau: np.ndarray) -> fa.Factor:
    """The planted model with the noise a fit from frames at these times truly carries: the best any method can
    know. Pose noise is NOISE_M a coordinate; centring on the hips adds half as much again (a hip keeps half)."""
    per_weight = np.diag(pl.basis.weight_noise(tau)) * (syn.NOISE_M / pl.torso_m) ** 2
    share = np.where(np.arange(body.N_PTS) == body.HIP_POINT, 0.5, 1.5)
    psi = (share[:, None, None] * per_weight[None, None, :] * np.ones((1, 3, 1))).reshape(-1)
    return fa.Factor(pl.mu, pl.B, psi, 10 ** 9)


def simulate(seeds: int = 8, held: int = 150, n_train: int = N_TRAIN) -> list[Check]:
    """G1, G2 and G3 over several independent MOCK training sets of the same planted player."""
    basis = Basis()
    pl = syn.planted(basis)
    g = grid(240.0, basis.tau_min, basis.tau_max)
    angles, ranks, e_model, e_oracle, e_mean, e_noisy, outside, ratios, rates = [], [], [], [], [], [], [], [], []
    for seed in range(seeds):
        train, _ = syn.mock_swings(pl, n_train, seed=1000 + seed)
        preps = prepare_all(train, basis)
        gm = gmodel.fit_model(preps, basis, pl.hand, pl.height_m, mock=True, seed=seed)
        angles.append(float(fa.principal_angles_deg(fa.fit(np.stack([p.w for p in preps]), syn.RANK).B, pl.B).max()))
        ranks.append(gm.factor.q)
        test, z = syn.mock_swings(pl, held, seed=2000 + seed, prefix="held")
        tp = prepare_all(test, basis)
        rig = ft.canonical(basis, gm.torso_m, pl.hand, pl.height_m)
        orc = oracle(pl, tp[0].tau)
        a, b, c, d = [], [], [], []
        for p, zz in zip(tp, z):
            f = gmodel.swing_features(basis, p.w, p.torso_m, pl.hand, pl.height_m, ft.BODY_FEATURES)
            truth = evaluate.Item(p.id, p.w, g, body.rebuild(basis, pl.weights(zz), g), pl.torso_m, f)
            noisy = evaluate.item(p, f)
            w = gmodel.rebuild(gm.factor, rig, f).w
            a.append(evaluate.error(body.rebuild(basis, w, g), truth, 100 * pl.torso_m)[0])
            b.append(evaluate.error(body.rebuild(basis, gmodel.rebuild(orc, rig, f).w, g), truth, 100 * pl.torso_m)[0])
            c.append(evaluate.error(body.rebuild(basis, gm.factor.mu, g), truth, 100 * pl.torso_m)[0])
            d.append(evaluate.error(body.rebuild(basis, w, p.tau), noisy, 100 * pl.torso_m)[0])
        e_model += a
        e_oracle += b
        e_mean += c
        e_noisy += d
        ratios.append(float(np.mean(a) / np.mean(b)))
        out = gm.factor.distance2(np.stack([p.w for p in tp])) > gm.contour
        outside += out.tolist()
        rates.append(float(np.mean(out)))
    ratio = float(np.mean(e_model) / np.mean(e_oracle))
    rate = float(np.mean(outside))
    shape = f"{seeds} training sets of {n_train} MOCK swings"
    return [
        Check("G1", f"largest angle between the fitted and the planted rank-3 subspace, worst of {shape}",
              f"{max(angles):.2f} deg (mean {np.mean(angles):.2f})", "under 10 deg", _verdict(max(angles) < 10.0), MOCK,
              {"angles_deg": angles}),
        Check("G1r", "rank chosen by held-out likelihood in each training set (planted rank 3)",
              ", ".join(str(r) for r in ranks), "none", REPORT, MOCK, {"ranks": ranks}),
        Check("G2", f"held-out rebuild error against the noise-free truth, model over oracle, {seeds * held} swings",
              f"{ratio:.3f} (model {np.mean(e_model):.3f} cm, oracle {np.mean(e_oracle):.3f} cm, "
              f"mean swing {np.mean(e_mean):.3f} cm)", "at most 1.3", _verdict(ratio <= 1.3), MOCK,
              {"model_cm": float(np.mean(e_model)), "oracle_cm": float(np.mean(e_oracle)),
               "mean_swing_cm": float(np.mean(e_mean)), "ratio_by_set": ratios}),
        Check("G2r", "the same ratio in the worst single training set, and the model's error against the noisy frames",
              f"{max(ratios):.3f}; {np.mean(e_noisy):.3f} cm", "none", REPORT, MOCK, {}),
        Check("G3", f"held-out own swings outside the 90% contour, pooled over {shape}",
              f"{100 * rate:.1f}% of {len(outside)}", "between 5% and 15%", _verdict(0.05 <= rate <= 0.15), MOCK,
              {"rate": rate, "rate_by_set": rates}),
        Check("G3r", "the same share in each single training set, lowest to highest",
              f"{100 * min(rates):.1f}% to {100 * max(rates):.1f}%", "none", REPORT, MOCK, {}),
    ]


def edits(bases: int = 5, ghosts: int = 36, n_train: int = N_TRAIN, time_fit: int = 200) -> list[Check]:
    """G4 (closed form), G5 (bones and targets on the written file), G6 (speed), G8 (the repo's readers)."""
    basis = Basis()
    pl = syn.planted(basis)
    train, _ = syn.mock_swings(pl, n_train, seed=11)
    preps = prepare_all(train, basis)
    gm = gmodel.fit_model(preps, basis, pl.hand, pl.height_m, mock=True)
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
        Check("G4a", f"closed-form edit against the same formula with the full covariance matrix, worst of {bases}",
              f"{worst_cf:.2e} torso lengths", "at most 1e-8", _verdict(worst_cf <= 1e-8), MOCK, {"max_abs": worst_cf}),
        Check("G4b", "Gauss-Newton on the same linear features against the closed form, worst weight",
              f"{worst_gn:.2e} torso lengths", "at most 1e-8", _verdict(worst_gn <= 1e-8), MOCK, {"max_abs": worst_gn}),
        Check("G4r", "a non-linear edit's step outside the span of Sigma J^T (0 = the constrained optimum's form)",
              f"{kkt:.2e} of the step", "none", REPORT, MOCK, {"kkt": kkt}),
    ]
    # G5, G6 (ghost), G8: ghosts written to a file and read back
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
            from physics.skeleton import to_array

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
    ok5 = bone <= 1e-6 and miss_m <= 0.005 and miss_deg <= 0.5
    out += [
        Check("G5", f"{ghosts} ghosts read back from their files: largest bone-length error, and largest miss of a "
              "target feature by the repo's own ruler",
              f"bones {bone:.1e} m; lengths {100 * miss_m:.3f} cm; angles {miss_deg:.3f} deg",
              "bones at most 1e-6 m; 0.5 cm; 0.5 deg", _verdict(ok5), MOCK,
              {"bone_m": bone, "miss_m": miss_m, "miss_deg": miss_deg, "miss_mps": miss_v}),
        Check("G5r", "largest miss of a hand-speed target (the spec gives no bar for a speed), and ghosts the gate cut",
              f"{miss_v:.4f} m/s; {cuts} of {ghosts}", "none", REPORT, MOCK, {}),
    ]
    big, _ = syn.mock_swings(pl, time_fit, seed=12)
    t0 = time.perf_counter()
    gmodel.fit_model(prepare_all(big, basis), basis, pl.hand, pl.height_m, mock=True)
    fit_s = time.perf_counter() - t0
    slow = float(np.percentile(times, 95))
    out += [
        Check("G6", f"time to fit {time_fit} swings from their files (rank choice included), and one ghost "
              f"(95th percentile of {ghosts})", f"{fit_s:.2f} s; {1000 * slow:.1f} ms",
              "5 s or less; 50 ms or less", _verdict(fit_s <= 5.0 and slow <= 0.050), MOCK,
              {"fit_s": fit_s, "ghost_p95_s": slow, "ghost_median_s": float(np.median(times))}),
        Check("G6r", "one ghost: median and slowest (this machine is shared, so the slowest is noisy)",
              f"{1000 * np.median(times):.1f} ms; {1000 * max(times):.1f} ms", "none", REPORT, MOCK, {}),
        Check("G8", "the repo's own swing readers that read a ghost file without complaint",
              f"{sum(readers.values())} of {len(readers)} "
              f"({', '.join(k for k, v in readers.items() if not v) or 'all'})",
              "all of them", _verdict(all(readers.values())), MOCK, {"readers": readers}),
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


def _thinned_change(pl: syn.Planted, swings: int, noise_m: float) -> tuple[list[float], list[float], float]:
    """(each swing's largest change as a share of its range, each swing's RMS change, tau of the largest of all)."""
    basis = pl.basis
    g = grid(240.0, basis.tau_min, basis.tau_max)
    full, _ = syn.mock_swings(pl, swings, seed=21, thinned=False, noise_m=noise_m)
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


def thinning(swings: int = 40) -> list[Check]:
    """G7: the same frames fitted at full rate and thinned as measure.build thins them (every 4th frame outside
    150 ms before to 100 ms after contact). The bar is read the strict way: frames with pose noise, the largest
    change anywhere in the trajectory, the worst swing."""
    pl = syn.planted(Basis())
    worst, rms, where = _thinned_change(pl, swings, syn.NOISE_M)
    clean, _, _ = _thinned_change(pl, swings, 0.0)
    return [
        Check("G7", f"largest change anywhere in the rebuilt trajectory when frames outside the contact stretch are "
              f"thinned to every 4th, as a share of the trajectory's range, worst of {swings} MOCK swings with "
              f"{1000 * syn.NOISE_M:.0f} mm pose noise", f"{100 * max(worst):.2f}% (at tau = {where:+.2f} s)",
              "under 2%",
              _verdict(max(worst) < 0.02), MOCK, {"share": max(worst), "tau": where}),
        Check("G7r", "the same with no pose noise (uneven frames alone); and with noise, the middle swing's largest "
              "change and the root-mean-square change",
              f"{100 * max(clean):.3f}%; {100 * float(np.median(worst)):.2f}%; {100 * float(np.mean(rms)):.2f}%",
              "none",
              REPORT, MOCK, {"no_noise": max(clean), "median_swing": float(np.median(worst)),
                      "rms": float(np.mean(rms))}),
    ]


def more_swings(seeds: int = 4, held: int = 100, n_train: int = 200) -> list[Check]:
    """G2 again with more training swings: how much of the gap to the oracle is the small training set."""
    rows = simulate(seeds, held, n_train)
    g2 = next(c for c in rows if c.id == "G2")
    return [Check("G2n", f"the same ratio with {n_train} training swings instead of {N_TRAIN} ({seeds} sets)", g2.value,
                  "none", REPORT, MOCK, g2.numbers)]


# ---- real pro swings (PREDICTED: this package's outputs for real skeletons) -----------------------------------

def _mean(v: np.ndarray) -> float:
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def real(root: Path = io.PRO_DIR, clips: list[str] | None = None, min_unit: int = prodata.MIN_UNIT) -> list[Check]:
    """P1, P2 and P3 on the pro-swing skeletons, under the rule fixed in prodata.py, with their REPORT lines."""
    basis = Basis()
    data = prodata.load(root, basis, clips)
    L = PREDICTED
    tot = {k: sum(c[k] for c in data.counts.values()) for k in ("candidates", "spec_example", "flags", "usable")}
    units = data.units(min_unit)
    out = [Check("R0", "swing candidates; left by the spec's example rule (ok and p_forehand 0.8); left by this "
                 "package's flag rule; usable after the frame rule", f"{tot['candidates']}; {tot['spec_example']}; "
                 f"{tot['flags']}; {tot['usable']}", "none", REPORT, L, {"totals": tot, "left_out_why": data.why})]
    per_clip = "; ".join(f"{name} {c['usable']}/{c['spec_example']}" for name, c in data.counts.items()
                         if c["usable"] or c["spec_example"])
    out.append(Check("R1", "usable swings per clip / swings the spec's example rule would leave", per_clip, "none",
                     REPORT, L, {"per_clip": data.counts}))
    out.append(Check("R2", f"players (a clip, or a clip and tracker slot) with {min_unit} or more usable swings",
                     f"{len(units)} with {sum(len(v) for v in units.values())} swings: " +
                     ", ".join(f"{u} {len(v)}" for u, v in units.items()), "none", REPORT, L, {}))
    if not units:
        out.append(Check("P1", "no player has enough usable swings", "not run", "see spec", FAIL, L))
        return out
    # P1 and P3: leave one swing out within each player
    rows: dict[str, list[np.ndarray]] = {}
    unit_of: list[str] = []
    by_unit: dict[str, dict[str, float]] = {}
    own_error: dict[str, float] = {}
    for u, swings in units.items():
        items = [evaluate.item(s.prep, s.feats, s.swing) for s in swings]
        r = evaluate.loo(items, basis, "R", None, current=True, edits=True)
        for k, v in r.items():
            rows.setdefault(k, []).append(v)
        unit_of += [u] * len(items)
        by_unit[u] = {k: _mean(r[k]) for k in ("model", "knn", "mean", "outside", "rank")} | {"swings": len(items)}
        own_error.update({s.id: float(e) for s, e in zip(swings, r["model"])})
    r = {k: np.concatenate(v) for k, v in rows.items()}
    n = len(r["model"])
    p_knn, _ = evaluate.paired_less(r["model"], r["knn"])
    p_mean, _ = evaluate.paired_less(r["model"], r["mean"])
    ok1 = bool(p_knn < 0.05 and _mean(r["model"]) < _mean(r["mean"]))
    out.append(Check("P1", f"within one player, leave one swing out ({n} swings, {len(units)} players): rebuild error "
                     "of the model, the averaged ghost (8 nearest own swings) and the mean swing",
                     f"model {_mean(r['model']):.2f} cm, averaged ghost {_mean(r['knn']):.2f} cm, mean swing "
                     f"{_mean(r['mean']):.2f} cm; Wilcoxon p(model below averaged ghost) = {p_knn:.2g}",
                     "p below 0.05 against the averaged ghost, and a lower mean error than the mean swing",
                     _verdict(ok1), L, {"model_cm": _mean(r["model"]), "knn_cm": _mean(r["knn"]),
                                        "mean_swing_cm": _mean(r["mean"]), "p_model_below_knn": p_knn,
                                        "p_model_below_mean": p_mean, "swings": n, "by_unit": by_unit}))
    p_at, _ = evaluate.paired_less(r["model_at"], r["knn_at"])
    out.append(Check("P1a", "the same errors 0.2 s before contact, far from where the features pin the swing down",
                     f"model {_mean(r['model_at']):.2f} cm, averaged ghost {_mean(r['knn_at']):.2f} cm, mean swing "
                     f"{_mean(r['mean_at']):.2f} cm; p(model below averaged ghost) = {p_at:.2g}", "none", REPORT, L,
                     {"model_cm": _mean(r["model_at"]), "knn_cm": _mean(r["knn_at"]),
                             "mean_swing_cm": _mean(r["mean_at"]),
                      "p": p_at}))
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
    out.append(Check("P1d", "ranks chosen by held-out likelihood (share of folds at each rank), and solves that met "
                     "their target features",
                     ", ".join(f"rank {k}: {100 * np.mean(ranks == k):.0f}%" for k in sorted(set(ranks.tolist()))) +
                     f"; {100 * _mean(r['converged']):.1f}%", "none", REPORT, L, {}))
    p_edit, n_edit = evaluate.paired_less(r["edit"], r["shift"])
    out.append(Check("E1", f"edit task ({n_edit} pairs): turn the player's previous swing into this one from its "
                     "contact features: the model's edit, a rigid shift of the hitting arm, and the base left alone",
                     f"model edit {_mean(r['edit']):.2f} cm, rigid shift {_mean(r['shift']):.2f} cm, base unchanged "
                     f"{_mean(r['base']):.2f} cm; p(model edit below rigid shift) = {p_edit:.2g}", "none", REPORT, L,
                     {"edit_cm": _mean(r["edit"]), "shift_cm": _mean(r["shift"]), "base_cm": _mean(r["base"]),
                      "p": p_edit}))
    rate = _mean(r["outside"])
    rates = [v["outside"] for v in by_unit.values()]
    out.append(Check("P3", f"held-out own swings outside the 90% contour ({n} swings, pooled)",
                     f"{100 * rate:.1f}% (by player {100 * min(rates):.0f}% to {100 * max(rates):.0f}%)",
                     "between 5% and 20%", _verdict(0.05 <= rate <= 0.20), L, {"rate": rate, "by_unit": rates}))
    # P2: leave one clip out, a model trained on the other clips (other players)
    every = data.swings
    x = np.stack([s.prep.w for s in every])
    clip_of = np.array([s.clip for s in every])
    choice = fa.select_rank(x, groups=clip_of)
    o_model, o_mean, own, o_at, m_at = [], [], [], [], []
    for clip in sorted(set(clip_of.tolist())):
        test = np.flatnonzero(clip_of == clip)
        train = np.flatnonzero(clip_of != clip)
        model = fa.fit(x[train], choice.without(test))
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
    o_model, o_mean, own = np.array(o_model), np.array(o_mean), np.array(own)
    p2, n2 = evaluate.paired_less(o_model, o_mean)
    ok2 = bool(_mean(o_model) < _mean(o_mean) and p2 < 0.05)
    out.append(Check("P2", f"across players, leave one clip out ({n2} swings): a model trained on the other clips "
                     "against their mean swing",
                     f"other-player model {_mean(o_model):.2f} cm, other players' mean swing {_mean(o_mean):.2f} cm; "
                     f"Wilcoxon p(model below mean swing) = {p2:.2g}; rank {choice.rank}",
                     "a lower mean error than the mean swing, p below 0.05", _verdict(ok2), L,
                     {"model_cm": _mean(o_model), "mean_swing_cm": _mean(o_mean), "p": p2, "rank": choice.rank,
                      "model_at_cm": _mean(np.array(o_at)), "mean_at_cm": _mean(np.array(m_at))}))
    both = np.isfinite(own)
    gap = _mean(o_model[both]) - _mean(own[both])
    p_gap, n_gap = evaluate.paired_less(own[both], o_model[both])
    out.append(Check("P2g", f"the value of a personal model ({n_gap} swings scored both ways): error of a model fitted "
                     "on other players minus error of the player's own model",
                     f"{gap:+.2f} cm (own {_mean(own[both]):.2f} cm, other players {_mean(o_model[both]):.2f} cm, "
                     f"{100 * gap / _mean(o_model[both]):+.0f}% of the other-player error); p(own below) = {p_gap:.2g}",
                     "none", REPORT, L, {"gap_cm": gap, "own_cm": _mean(own[both]), "other_cm": _mean(o_model[both]),
                                         "p": p_gap}))
    return out


def court(train: str, test: str, sessions_dir: Path | None = None) -> list[Check]:
    """The pre-registered court test: fit on one session's swings, rebuild each swing of another session from
    its contact features, and compare with the averaged ghost built from the first session's swings."""
    basis = Basis()
    a, b = io.load_session(train, sessions_dir), io.load_session(test, sessions_dir)
    hand, height = a["hand"], a["height_m"]
    mock = bool(a["table"].mock) or any((s.get("metadata") or {}).get("synthetic") for s, _ in a["swings"].values())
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
    if len(tr) < gmodel.MIN_SWINGS or len(te) < 6:
        return [Check("C1", f"train on {train}, test on {test}", f"too few usable swings ({len(tr)} to train on, "
                      f"{len(te)} to test on)", "p below 0.05", FAIL, label)]
    x = np.stack([it.w for it in tr])
    feats = np.stack([it.feats for it in tr])
    model = fa.fit(x, fa.select_rank(x).rank)
    torso = float(np.median([it.torso_m for it in tr]))
    got = evaluate.across(te, model, torso, basis, hand, height, 100.0 * torso)
    knn = np.array([evaluate.error(body.rebuild(basis, x[evaluate.nearest(feats, it.feats)].mean(axis=0), it.tau),
                                   it, 100.0 * torso)[0] for it in te])
    p, n = evaluate.paired_less(got["model"], knn)
    return [Check("C1", f"train on {train} ({len(tr)} swings), rebuild each swing of {test} ({n}) from its contact "
                  "features: model against the averaged ghost (8 nearest of the training swings)",
                  f"model {_mean(got['model']):.2f} cm, averaged ghost {_mean(knn):.2f} cm, mean swing "
                  f"{_mean(got['mean']):.2f} cm; Wilcoxon p(model below averaged ghost) = {p:.2g}",
                  "model's mean error below the averaged ghost's, p below 0.05",
                  _verdict(bool(_mean(got["model"]) < _mean(knn) and p < 0.05)), label,
                  {"model_cm": _mean(got["model"]), "knn_cm": _mean(knn), "mean_swing_cm": _mean(got["mean"]), "p": p,
                   "rank": model.q, "train": len(tr), "test": n})]
