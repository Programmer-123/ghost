"""The reviewer's rows for a finished zoo run, added AFTER its results were known: post hoc, REPORT only, MOCK.
Owner: aryan.

    python -m coachmodel zoo --add-review RUN_DIR [--json PATH] [--procs N]

Kill rule K2 leaves the model to rank what is tested and the strict test (z >= 1.645) to decide what is kept, so
the configuration that would run for a player is a method's ranking with the strict keep rule. The zoo run holds
that loop row for NET, NETD and the trees, not for the variants it validated. This adds it, with paired
differences in loop mean G between methods over the same test players (the run's own intervals are per method).
It reloads the run's cached seed-0 models, rebuilds the three loop worlds from their seeds, and first repeats
the loop rows the run already holds: "reproduced" says whether they came out identical. Nothing in the run's own
tables is changed: every new number sits under the key "review" of zoo_results_with_review.json. No bar and no
kill rule reads these rows.

It also reads phase 1's bars with each model in NET's place: every bar but P6 (transfer needs generalist models;
the zoo reports it for a validated variant). The zoo's own bars cover P2, P5, P7 and P8 for a validated variant
and none of P1, P3, P4, P9 and P10. The formulas and value texts are bakeoff.judge's, so NET's nine rows must
repeat phase 1's own bars: "reproduced" under "phase1_bars" says whether they did. A PASS or FAIL there is a
reading of a phase-1 formula for a model the bar was not written for, not a verdict of any frozen document.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from coachmodel import bakeoff as BK
from coachmodel import baselines as B
from coachmodel import data
from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import io
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import protocol as L

WORLDS = ("wall_drive", "wall_drive_warp", "wall_drive_null")
PAIRED_WORLDS = ("wall_drive", "wall_drive_warp")  # every true gain is 0 in the null world
M0 = "M0_textbook_tested"
BOOT_STREAM = 77  # its own random stream under PURPOSE["zoo"] (ZB1 uses 1, the kal loadings 41 and 42)
COMPARED = ("mean_G", "keep_rate", "harm_rate", "tests_used")
NOTE = "added by the reviewer after the zoo results were known: REPORT only, no bar, no verdict changed"
BARS_NOTE = ("phase 1's bar formulas with another model in NET's place, read after the zoo results were known: "
             "REPORT only, a reading and not a verdict; the _strict rows use the keep rule K2 leaves in force")
NOT_MEASURED = "NOT MEASURED"


def paired_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """Mean of a - b over the same players, and the 95% percentile interval over the resamples in idx."""
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[idx].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "share_above_0": float((bs > 0).mean())}


def pairs(validated: list[str]) -> list[tuple[str, str]]:
    """The comparisons reported: each validated variant against the bases and M0, loose rule and strict rule."""
    out = []
    for v in validated:
        out += [(v, "NET"), (v, "trees"), (v, "NETD"), (v, M0), (f"{v}_strict", "NET_strict"),
                (f"{v}_strict", "trees_strict"), (f"{v}_strict", "NETD_strict"), (f"{v}_strict", M0),
                (f"{v}_strict", v)]
    return out + [("trees", "NET"), ("NET", M0), ("NET_strict", M0), ("trees_strict", M0), ("NETD_strict", M0)]


def review_rows(models: dict, tests: dict, seed: int, old_loop: list, log=print) -> tuple[list, dict, dict]:
    """Loop M0 and every model, with the default and with the strict keep rule, on each world. A row the run
    already holds is compared with it; a row it lacks is returned as new. Returns (new rows, per-player true
    gains by (world, method), {"rows": compared, "identical": all the same})."""
    strict = D.Rules(own_z_keep=P.ZOO_STRICT_Z_KEEP)
    old = {(r["world"], r["method"], r["level"]): r for r in old_loop}
    rows, gains, n_old, same = [], {}, 0, True
    for wn, w in tests.items():
        t0 = time.time()
        trap, b1n = BK.trap_mask(w)
        og = L.kept_gain(L.run_loop(B.Oracle(), w), w)
        runs = {M0: L.run_m0(w)}
        for n, m in models.items():
            runs[n] = L.run_loop(m, w)
            runs[f"{n}_strict"] = L.run_loop(m, w, rules=strict)
        for name, recs in runs.items():
            gains[(wn, name)] = L.kept_gain(recs, w)
            trap_keep = BK._same_slot_sign(np.array([r.kept for r in recs]), b1n) & trap
            for r in L.summarise(recs, w, seed, og):
                o = old.get((wn, name, r["level"]))
                if o is not None:
                    n_old += 1
                    same &= all(abs(float(o[k]) - float(r[k])) <= 1e-12 for k in COMPARED)
                    continue
                m = trap if r["level"] == "all" else trap & (w.level == P.LEVELS.index(r["level"]))
                r |= {"world": wn, "regime": "none" if name == M0 else "specialist", "method": name, "seed": 0,
                      "trap_players": int(m.sum()),
                      "trap_keep_rate": float(trap_keep[m].mean()) if m.any() else float("nan"),
                      "added_after_zoo_results": True}
                rows.append(r)
        log(f"  review loops: {wn} done in {time.time() - t0:.0f} s")
    return rows, gains, {"rows": n_old, "identical": bool(same and n_old > 0)}


def paired_rows(gains: dict, levels: dict, names: list[tuple[str, str]], seed: int) -> list[dict]:
    """Paired differences in mean true gain, overall with a bootstrap interval over players, and per level."""
    out = []
    for wn in PAIRED_WORLDS:
        if wn not in levels:
            continue
        n = len(levels[wn])
        idx = np.random.default_rng([seed, P.PURPOSE["zoo"], BOOT_STREAM]).integers(0, n, (P.BOOTSTRAP, n))
        for a, b in names:
            if (wn, a) not in gains or (wn, b) not in gains:
                continue
            ga, gb = gains[(wn, a)], gains[(wn, b)]
            row = {"world": wn, "a": a, "b": b, "mean_a": float(ga.mean()), "mean_b": float(gb.mean())}
            row |= paired_diff(ga, gb, idx)
            for k, lv in enumerate(P.LEVELS):
                m = levels[wn] == k
                row[f"diff_{lv}"] = float((ga - gb)[m].mean()) if m.any() else float("nan")
            out.append(row)
    return out


def body_shift(model, x: B.Inputs) -> np.ndarray | None:
    """The model's forecast of the body shift (players, candidates, slots) in own-SD, or None without a body head."""
    if hasattr(model, "forecast"):
        return model.forecast(x)["body_mu"]
    if type(model).__name__ == "NetDirect":  # NETD keeps NET's body head and has no forecast() of its own
        from coachmodel import net as N
        return N.heads(model.model, model.norm, x)["body_mu"]
    return None


def forecast_parts(model, tests: dict, comp: np.ndarray) -> dict:
    """What the forecast bars read from one model, computed as the bake-off does. On the wall_drive test players:
    CRPS at k=0 (P1), 80% coverage at k=0 and k=3 pooled and per level (P2), the body-shift error beside the
    pack-prior-only one (P9; comp is the training players' mean compliance per level), and CRPS at k=1 on the
    candidates the own block tested beside k=0 on those same candidates (P10). On the warp players, when that
    world is given: CRPS and coverage at k=0 (P8)."""
    tw = tests["wall_drive"]
    x = {k: B.make_inputs(tw, ctx=k) for k in ("k0", "k1", "k3")}
    fc = {k: model.predict(v) for k, v in x.items()}
    c0, c1 = M.crps_gauss(*fc["k0"], tw.G), M.crps_gauss(*fc["k1"], tw.G)
    tested = x["k1"].query[:, :, F.QUERY_NAMES.index("tested_exact")] > 0
    covs = [M.covered(*fc[k], tw.G) for k in ("k0", "k3")]
    pooled, lvl = np.concatenate(covs), np.concatenate([tw.level, tw.level])
    out = {"crps_k0": float(c0.mean()), "crps_k1_tested": float(c1[tested].mean()),
           "crps_k0_same": float(c0[tested].mean()), "cover": float(pooled.mean()),
           "cover_k0": float(covs[0].mean()), "cover_k3": float(covs[1].mean()),
           "cover_level": {lv: float(pooled[lvl == i].mean()) for i, lv in enumerate(P.LEVELS)}}
    body = body_shift(model, x["k0"])
    if body is not None:
        out |= {"body_mae": float(np.abs(body - tw.body).mean()),
                "prior_body_mae": float(np.abs(B.prior_body(x["k0"], comp) - tw.body).mean())}
    if "wall_drive_warp" in tests:
        ww = tests["wall_drive_warp"]
        mu, sd = model.predict(B.make_inputs(ww, ctx="k0"))
        out |= {"warp_crps_k0": float(M.crps_gauss(mu, sd, ww.G).mean()),
                "warp_cover_k0": float(M.covered(mu, sd, ww.G).mean())}
    return out


def _loop_bars(name: str, method: str, tag: str, parts: dict, b5: dict, lp) -> list[dict]:
    """P3, P4, P5, P7 and P8 for one keep rule: `method` is the loop row's name, `tag` the suffix of the ids."""
    wd, caps = "wall_drive, specialist", P.P_HARM_CAP
    nl, m0, e, rr = lp("wall_drive", method), lp("wall_drive", M0), lp("wall_drive", method, "elite"), lp(
        "wall_drive", method, "rec")
    harm = {lv: lp("wall_drive", method, lv)["harm_rate"] for lv in P.LEVELS}
    p3 = nl["mean_G"] >= P.BAR_P3_GAIN_VS_M0 * m0["mean_G"] and all(harm[lv] <= caps[lv] for lv in P.LEVELS)
    out = [BK._bar(f"P3{tag}", f"{method} loop gain against M0, and harm inside the caps", wd,
                   f"mean G {name} {nl['mean_G']:.4f} [{nl['mean_G_lo']:.4f}, {nl['mean_G_hi']:.4f}], M0 "
                   f"{m0['mean_G']:.4f}; harm " + ", ".join(f"{lv} {v:.3f}" for lv, v in harm.items()),
                   f"{name} >= 1.15 x M0 and harm <= 0.10 / 0.07 / 0.05", BK._ps(p3))]
    if e["keeps"] < P.BAR_P4_MIN_ELITE_KEEPS or rr["keeps"] == 0:
        st4 = "REPORT"
    else:
        st4 = BK._ps(e["mean_kept_shift_nu"] <= P.BAR_P4_SHIFT_RATIO * rr["mean_kept_shift_nu"])
    out.append(BK._bar(f"P4{tag}", "kept change size: elite against rec (mean |kept cued shift|, nu)",
                       f"{wd}, {method} loop", f"elite {e['mean_kept_shift_nu']:.3f} ({e['keeps']} keeps), rec "
                       f"{rr['mean_kept_shift_nu']:.3f} ({rr['keeps']} keeps)",
                       "elite <= rec / 3 (REPORT if fewer than 20 elite keeps)", st4))
    nul = lp("wall_drive_null", method)
    out.append(BK._bar(f"P5{tag}", f"{method} loop false-keep rate in the null world", "wall_drive_null, specialist",
                       f"{nul['keep_rate']:.3f} ({nul['keeps']} of {nul['players']})", "<= 0.10",
                       BK._ps(nul["keep_rate"] <= P.BAR_P5_FALSE_KEEP)))
    out.append(BK._bar(f"P7{tag}", f"{method} loop keeps the naive flaw-fixer's harmful pick", wd,
                       f"{nl['trap_keep_rate']:.3f} of {nl['trap_players']} trap players", "<= 0.05",
                       BK._ps(nl["trap_keep_rate"] <= P.BAR_P7_TRAP_KEEP)))
    wharm = {lv: lp("wall_drive_warp", method, lv)["harm_rate"] for lv in P.LEVELS}
    cov, crps, wb5 = parts["warp_cover_k0"], parts["warp_crps_k0"], b5["wall_drive_warp"]
    p8 = (P.BAR_P8_COVER[0] <= cov <= P.BAR_P8_COVER[1] and crps <= wb5
          and all(wharm[lv] <= P.BAR_P8_HARM_FACTOR * caps[lv] for lv in P.LEVELS))
    out.append(BK._bar(f"P8{tag}", "warp world: coverage, harm and CRPS against B5", "wall_drive_warp, specialist",
                       f"coverage {cov:.3f}; harm " + ", ".join(f"{lv} {v:.3f}" for lv, v in wharm.items())
                       + f"; CRPS {name} {crps:.4f}, B5 {wb5:.4f}",
                       f"coverage in [0.65, 0.92], harm <= 1.5 x caps, CRPS {name} <= B5", BK._ps(p8)))
    return out


def bar_rows(name: str, parts: dict, b5: dict, lp) -> list[dict]:
    """Phase 1's bars with `name` in NET's place: all but P6 (transfer, which needs generalist models), and the
    five loop bars again for its loop under the strict keep rule. b5: B5's CRPS at k=0 per world;
    lp(world, method, level="all") gives a loop row. "reading" is what the frozen formula says for this model.
    The value texts are bakeoff.judge's, so NET's rows can be compared with phase 1's own, text for text."""
    wd = "wall_drive, specialist"
    r1 = parts["crps_k0"] / b5["wall_drive"]
    out = [BK._bar("P1", f"{name} CRPS against B5 pooled ridge", f"{wd}, k=0",
                   f"CRPS {name} {parts['crps_k0']:.4f}, B5 {b5['wall_drive']:.4f}, ratio {r1:.3f}", "ratio <= 0.90",
                   BK._ps(parts["crps_k0"] <= P.BAR_P1_CRPS_VS_B5 * b5["wall_drive"]))]
    per, ov = parts["cover_level"], parts["cover"]
    p2 = P.BAR_P2_COVER[0] <= ov <= P.BAR_P2_COVER[1] and all(
        P.BAR_P2_COVER_LEVEL[0] <= v <= P.BAR_P2_COVER_LEVEL[1] for v in per.values())
    out.append(BK._bar("P2", f"{name} 80% interval coverage", f"{wd}, k=0 and k=3 pooled",
                       f"overall {ov:.3f}; " + ", ".join(f"{k} {v:.3f}" for k, v in per.items())
                       + f" (alone: k0 {parts['cover_k0']:.3f}, k3 {parts['cover_k3']:.3f})",
                       "overall in [0.74, 0.86], each level in [0.70, 0.90]", BK._ps(p2)))
    out += _loop_bars(name, name, "", parts, b5, lp) + _loop_bars(name, f"{name}_strict", "_strict", parts, b5, lp)
    what9 = f"{name} body-shift MAE against the pack-prior-only body shift"
    if "body_mae" in parts:
        bm, pm = parts["body_mae"], parts["prior_body_mae"]
        out.append(BK._bar("P9", what9, f"{wd}, k=0", f"{name} {bm:.4f}, prior {pm:.4f}, ratio {bm / pm:.3f}",
                           "ratio <= 0.85", BK._ps(bm <= P.BAR_P9_BODY_RATIO * pm)))
    else:
        out.append(BK._bar("P9", what9, f"{wd}, k=0", "the model forecasts no body shift", "ratio <= 0.85",
                           NOT_MEASURED))
    c1, c0 = parts["crps_k1_tested"], parts["crps_k0_same"]
    out.append(BK._bar("P10", "one own test block sharpens the forecast of the tested candidate", wd,
                       f"CRPS at k=1 {c1:.4f}, same candidates at k=0 {c0:.4f}, ratio {c1 / c0:.3f}",
                       "ratio <= 0.80", BK._ps(c1 <= P.BAR_P10_TESTED_RATIO * c0)))
    for r in out:
        r["reading"] = r.pop("status")
        r["model"] = name
    return out


def same_as_phase1(rows: list[dict], p1_bars: list[dict]) -> dict:
    """NET's rows against phase 1's own bars of the same id: value text and PASS or FAIL must both be identical."""
    old = {b["id"]: b for b in p1_bars}
    mine = [r for r in rows if r["id"] in old]
    same = all(r["value"] == old[r["id"]]["value"] and r["reading"] == old[r["id"]]["status"] for r in mine)
    return {"rows": len(mine), "identical": bool(mine) and same}


def second_seed(run_dir: Path, names: list[str], tests: dict, comp: np.ndarray, b5: dict) -> list[dict]:
    """The forecast bars' ratios (P1, P9, P10) and coverage (P2) for the seed-1 networks the run cached. The
    loops ran on seed 0 only, so the loop bars have no second seed; a model with one fit has no row here."""
    out = []
    for name in names:
        f = run_dir / "models" / f"{name}_s1.pkl"
        if not f.is_file():
            continue
        pt = forecast_parts(pickle.loads(f.read_bytes()), tests, comp)
        row = {"model": name, "seed": 1, "p1_ratio": pt["crps_k0"] / b5["wall_drive"], "p2_cover": pt["cover"],
               "p10_ratio": pt["crps_k1_tested"] / pt["crps_k0_same"]}
        if "body_mae" in pt:
            row["p9_ratio"] = pt["body_mae"] / pt["prior_body_mae"]
        out.append(row | {"parts": pt})
    return out


def phase1_bars(models: dict, run_dir: Path, res: dict, tests: dict, loop: list, procs: int) -> dict:
    """Nine of phase 1's ten bars for every loaded model, and the check that NET's rows repeat phase 1's own.
    The compliance prior is recomputed from the training players exactly as the bake-off did."""
    train = data.specialist("wall_drive", P.SIZES[res["mode"]], res["seed"], procs)
    comp = B.compliance_by_level(train, np.flatnonzero(train.split != 2))
    ridge = _load(run_dir, "B5")
    b5 = {wn: float(M.crps_gauss(*ridge.predict(B.make_inputs(tests[wn], ctx="k0")), tests[wn].G).mean())
          for wn in ("wall_drive", "wall_drive_warp")}
    rows = {(r["world"], r["method"], r["level"]): r for r in loop}
    out = []
    for name, m in models.items():
        out += bar_rows(name, forecast_parts(m, tests, comp), b5,
                        lambda world, method, level="all": rows[(world, method, level)])
    p1 = Path(res["phase1_dir"]) / "results.json" if res.get("phase1_dir") else None
    old = io.read_json(p1)["bars"] if p1 is not None and p1.is_file() else []
    return {"note": BARS_NOTE, "b5_crps_k0": b5, "compliance_by_level": comp.tolist(),
            "reproduced": same_as_phase1([r for r in out if r["model"] == "NET"], old), "rows": out,
            "second_seed": second_seed(run_dir, list(models), tests, comp, b5)}


def _load(run_dir: Path, key: str):
    f = run_dir / "models" / f"{key}.pkl"
    if not f.is_file():
        raise P.CoachModelError(f"no cached model at {f}; give the folder of a finished `zoo` run")
    return pickle.loads(f.read_bytes())


def _models(run_dir: Path, res: dict, log) -> dict:
    from coachmodel import net as N  # torch is needed from here on
    if res.get("phase1_dir"):
        p1 = Path(res["phase1_dir"]) / "weights" / "specialist_wall_drive.pt"
        net0 = N.NetPredictor.from_bytes(io.read_bytes(p1))  # the full run's seed-0 NET is phase 1's network
    else:
        net0 = _load(run_dir, "NET_s0")
    out = {"NET": net0, "trees": _load(run_dir, "trees"), "NETD": _load(run_dir, "NETD_s0")}
    for v in res["validated"]:
        out[v] = _load(run_dir, f"{v}_s0")
    for m in out.values():
        if hasattr(m, "log"):
            m.log = log
    return out


def print_review(rev: dict, log=print) -> None:
    rp = rev["reproduced"]
    log(f"review (MOCK, post hoc): {rp['rows']} loop rows of the run repeated, identical: {rp['identical']}")
    for r in rev["loop"]:
        if r["level"] == "all":
            log(f"  new row {r['world']:16s} {r['method']:16s} mean G {r['mean_G']:.4f} [{r['mean_G_lo']:.4f}, "
                f"{r['mean_G_hi']:.4f}], keep rate {r['keep_rate']:.4f}, harm {r['harm_n']}")
    for r in rev["paired"]:
        log(f"  paired  {r['world']:16s} {r['a']:14s} - {r['b']:20s} {r['diff']:+.4f} [{r['lo']:+.4f}, "
            f"{r['hi']:+.4f}]")
    pb = rev["phase1_bars"]
    log(f"  phase-1 bars read for other models (a reading, not a verdict); NET's {pb['reproduced']['rows']} rows "
        f"identical to phase 1's: {pb['reproduced']['identical']}")
    for r in pb["rows"]:
        log(f"  bar {r['model']:6s} {r['id']:10s} {r['reading']:12s} {r['value']}")
    for r in pb["second_seed"]:
        p9 = f"{r['p9_ratio']:.3f}" if "p9_ratio" in r else "none"
        log(f"  seed 1 {r['model']:6s} P1 ratio {r['p1_ratio']:.3f}, P2 coverage {r['p2_cover']:.3f}, P9 ratio {p9}, "
            f"P10 ratio {r['p10_ratio']:.3f}")


def add_review(run_dir: Path | str, procs: int = 4, log=print, json_path: str | None = None) -> dict:
    """Add the review rows to a finished zoo run. Reads zoo_results_with_transfer.json when it is there (else
    zoo_results.json), leaves it as it is, and writes zoo_results_with_review.json beside it."""
    run_dir = Path(run_dir)
    target = run_dir / "zoo_results_with_review.json"
    if target.exists():  # io.write_json never overwrites under data/processed: say so before the work, not after
        raise P.CoachModelError(f"{target} already exists; move it away to run the review again")
    src = run_dir / "zoo_results_with_transfer.json"
    src = src if src.is_file() else run_dir / "zoo_results.json"
    res = io.read_json(src)
    try:
        from coachmodel import zoo_net as Z
    except ImportError:
        raise P.CoachModelError("the review reloads networks and needs torch, which is not installed here") from None
    Z.set_threads(procs)
    t0 = time.time()
    seed, sizes = res["seed"], P.SIZES[res["mode"]]
    models = _models(run_dir, res, log)
    tests = {wn: data.test_world(wn, sizes, seed, procs) for wn in WORLDS}
    rows, gains, rep = review_rows(models, tests, seed, res["loop"], log)
    levels = {wn: np.asarray(w.level) for wn, w in tests.items()}
    bars = phase1_bars(models, run_dir, res, tests, res["loop"] + rows, procs)
    res["review"] = {"label": P.MOCK, "report_only": True, "note": NOTE, "source": src.name,
                     "strict_z_keep": P.ZOO_STRICT_Z_KEEP, "bootstrap": P.BOOTSTRAP, "reproduced": rep,
                     "loop": rows, "paired": paired_rows(gains, levels, pairs(res["validated"]), seed),
                     "phase1_bars": bars, "seconds": round(time.time() - t0, 1)}
    print_review(res["review"], log)
    path = io.write_json(target, res)
    log(f"review rows added to {path} ({res['review']['seconds']:.0f} s)")
    if json_path:
        log(f"results copy: {io.write_json(json_path, res)}")
    return res


__all__ = ["BARS_NOTE", "M0", "NOTE", "NOT_MEASURED", "PAIRED_WORLDS", "WORLDS", "add_review", "bar_rows",
           "body_shift", "forecast_parts", "paired_diff", "paired_rows", "pairs", "phase1_bars", "print_review",
           "review_rows", "same_as_phase1", "second_seed"]
