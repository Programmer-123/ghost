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
from coachmodel import io
from coachmodel import params as P
from coachmodel import protocol as L

WORLDS = ("wall_drive", "wall_drive_warp", "wall_drive_null")
PAIRED_WORLDS = ("wall_drive", "wall_drive_warp")  # every true gain is 0 in the null world
M0 = "M0_textbook_tested"
BOOT_STREAM = 77  # its own random stream under PURPOSE["zoo"] (ZB1 uses 1, the kal loadings 41 and 42)
COMPARED = ("mean_G", "keep_rate", "harm_rate", "tests_used")
NOTE = "added by the reviewer after the zoo results were known: REPORT only, no bar, no verdict changed"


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


def add_review(run_dir: Path | str, procs: int = 4, log=print, json_path: str | None = None) -> dict:
    """Add the review rows to a finished zoo run. Reads zoo_results_with_transfer.json when it is there (else
    zoo_results.json), leaves it as it is, and writes zoo_results_with_review.json beside it."""
    run_dir = Path(run_dir)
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
    res["review"] = {"label": P.MOCK, "report_only": True, "note": NOTE, "source": src.name,
                     "strict_z_keep": P.ZOO_STRICT_Z_KEEP, "bootstrap": P.BOOTSTRAP, "reproduced": rep,
                     "loop": rows, "paired": paired_rows(gains, levels, pairs(res["validated"]), seed),
                     "seconds": round(time.time() - t0, 1)}
    print_review(res["review"], log)
    path = io.write_json(run_dir / "zoo_results_with_review.json", res)
    log(f"review rows added to {path} ({res['review']['seconds']:.0f} s)")
    if json_path:
        log(f"results copy: {io.write_json(json_path, res)}")
    return res


__all__ = ["M0", "NOTE", "PAIRED_WORLDS", "WORLDS", "add_review", "paired_diff", "paired_rows", "pairs",
           "print_review", "review_rows"]
