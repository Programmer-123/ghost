"""The model report (Plan Prompt 10, claims C3 and C4): test the models, store the GP, fill the report.

From inside services/, with the Python environment active:

    python ../scripts/model_report.py 2026-12-05-data1
    python ../scripts/model_report.py 2026-12-05-data1 --test 2026-12-06-data2

The first tests on held-out blocks (leave one block out, Saturday). The second also trains on the first
session and tests on the second (claim C4: Saturday, then Sunday). Each session is read with
coach.hits.load_table, so only the player's own rows are used.

It writes:
- docs/showcase/model-report.md: every <!-- numbers:... --> block (the text outside them is left alone),
  and four plots in docs/showcase/img/ (predicted against measured for each outcome, and the ablation);
- data/processed/models/<player>.json: the GP trained on the training rows, with the held-out result that
  tested it. The coach decides from that result, at run time, whether its fix finder is learned or stays
  "RULES, not learned" (services/model/store.py). The gate (docs/showcase/TRIAL_RULES.md, fixed 3 Dec 2026)
  reads unseen real swings only, so only the second command can open it: leave one block out refits the
  stored model on every block it held out. Wall height and wall sideways are each tested on their own, at
  shuffle p < 0.025 (P_BAR below), and both must pass;
- c4 and the with/without-watch part of c3 in docs/showcase/results.json, keeping every other entry.

Never from made-up or old data: the default paths above are written only when every session is real (not
MOCK), its rows are clean, and its name starts with a claim day (2026-12-05 or later). Anything else, such as
a dry run on old recordings (--any-row, with --features and --outcomes for what they have), prints its
numbers and writes only to the --report, --img and --models paths you give it: never to docs/showcase,
results.json or the real stored model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach.hits import PROCESSED_SESSIONS, HitTableError, load_table  # noqa: E402
from measure.pilot import fill_report  # noqa: E402
from model import store  # noqa: E402
from model.data import FEATURES, OUTCOME_NAMES, OUTCOMES, ModelDataError, dataset, unit  # noqa: E402
from model.evaluate import LEARNED, MODEL_ORDER, SHUFFLES, combine, evaluate, lobo  # noqa: E402

REPORT = ROOT / "docs" / "showcase" / "model-report.md"
IMG = ROOT / "docs" / "showcase" / "img"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
CLAIM_FROM = date(2026, 12, 5)  # the claims are measured from Sat 5 Dec on
C4_CLAIM = "C4 It learned from my swings"
C4_TARGET = ("train on Saturday 5 Dec's self-fed straight drives, test on Sunday 6 Dec's; beats predict-the-average "
             "and the hackathon's assumed physics on the held-out day; 80% ranges hold about 80% of real results")
C3_CLAIM = "C3 Three sensors, one moment"
C3_TARGET = "watch-to-phone timing error of 3 ms or less; prediction error shown with and without the watch"
MODEL_NAMES = {"average": "predict the average", "physics": "hackathon physics (compare)", "ridge": "ridge regression",
               "gp": "Gaussian process", "grey box": "grey box (ridge launch + ball.py flight)"}
PLOTS = {"speed_launch_mps": "model-speed.png", "wall_y_m": "model-wall-height.png", "wall_x_m": "model-wall-side.png",
         "ablation": "model-ablation.png"}
P_BAR = store.ALPHA  # 0.025 for each outcome on its own: the report, C4 and the coach's gate use the same bar
BLOCKS = ("verdict", "data", "table", "coverage", "shuffle", "ablation", "cross", "lobo", "recentre", "plots", "model")


def claim_session(name: str) -> bool:
    """True when a session's name starts with a claim day (YYYY-MM-DD, 2026-12-05 or later)."""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})-", name)
    if not m:
        return False
    try:
        return date(int(m[1]), int(m[2]), int(m[3])) >= CLAIM_FROM
    except ValueError:
        return False


def _rel(p: Path) -> Path:
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def _f(x: Any, nd: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _nd(outcome: str) -> int:
    return 1 if outcome == "speed_launch_mps" else 2


def _beats(ev: dict[str, Any], outcome: str, model: str = LEARNED) -> tuple[bool, float | None]:
    """(beats the average's held-out MAE and the shuffle test at p < P_BAR, p) for one outcome, on its own."""
    s = ev["table"][model][outcome]
    p = ((ev.get("shuffle") or {}).get(model, {}).get(outcome) or {}).get("p")
    return bool(s.get("beats_average")) and p is not None and p < P_BAR, p


# ---- markdown ---------------------------------------------------------------------------------------

def verdict(ev: dict[str, Any], decision: tuple[bool, str]) -> str:
    good = [c for c in ev["outcomes"] if _beats(ev, c)[0]]
    lines = [f"**{ev['test']}, {ev['rows']} drives. Label: {ev['label']}.**", ""]
    if not good:
        lines.append("- **The model does not beat predict-the-average on any outcome.** Its held-out error is no "
                     f"better than the average's, or no better than with shuffled outcomes (p {P_BAR:g} or more).")
    for c in ev["outcomes"]:
        s, a = ev["table"][LEARNED][c], ev["table"]["average"][c]
        ok, p = _beats(ev, c)
        nd, u = _nd(c), unit(c)
        txt = (f"{OUTCOME_NAMES[c]}: MAE {_f(s['mae'], nd)} {u} against the average's {_f(a['mae'], nd)} {u}, "
               f"R squared {_f(s['r2'])}, shuffle p {_f(p, 3)}")
        lines.append(f"- Predicts well: {txt}." if ok else f"- Does not predict: {txt}.")
    learned, why = decision
    lines += ["", f"Fix finder: {'learned' if learned else 'RULES, not learned'} ({why})."]
    return "\n".join(lines)


def data_block(ev: dict[str, Any]) -> str:
    c = ev["counts"]
    parts = c.get("train", c), c.get("test")
    out = []
    for name, cc in zip(("Training rows" if parts[1] else "Rows", "Test rows"), parts):
        if not cc:
            continue
        drop = ", ".join(f"{k} {v}" for k, v in cc["dropped"].items()) or "none"
        blocks = ", ".join(f"{k} {v}" for k, v in (cc.get("blocks") or {}).items())
        out.append(f"- {name}: {cc['rows']} rows, {cc['drives']} drives, {cc['clean']} clean, **{cc['used']} used**"
                   f"{'' if cc['require_clean'] else ' (rows not required to be clean: a dry run)'}. "
                   f"Dropped: {drop}. Blocks: {blocks}.")
    out.append(f"- Features ({len(ev['features'])}): {', '.join(ev['features'])}.")
    if ev.get("skipped_folds"):
        out.append(f"- Folds skipped: {'; '.join(ev['skipped_folds'])}.")
    return "\n".join(out)


def score_block(ev: dict[str, Any]) -> str:
    head = "| Model | " + " | ".join(f"{OUTCOME_NAMES[c]} MAE ({unit(c)}) | R squared" for c in ev["outcomes"]) + " | rows |"
    lines = [head, "|" + "---|" * (2 + 2 * len(ev["outcomes"]))]
    for m in MODEL_ORDER:
        if m not in ev["table"]:
            continue
        cells = []
        ns = []
        for c in ev["outcomes"]:
            s = ev["table"][m][c]
            cells += [_f(s["mae"], _nd(c) + 1), _f(s["r2"])]
            ns.append(s["n"])
        rows = "0 (no skeleton files)" if m == "physics" and not any(ns) else str(min(ns)) if len(set(ns)) == 1 else \
            ", ".join(map(str, ns))
        lines.append(f"| {MODEL_NAMES[m]} | " + " | ".join(cells) + f" | {rows} |")
    return "\n".join(lines)


def coverage_block(ev: dict[str, Any]) -> str:
    lines = ["| Model | " + " | ".join(OUTCOME_NAMES[c] for c in ev["outcomes"]) + " |",
             "|" + "---|" * (1 + len(ev["outcomes"]))]
    for m in ("average", "ridge", "gp", "grey box"):
        if m in ev["table"]:
            lines.append(f"| {MODEL_NAMES[m]} | " + " | ".join(
                "-" if ev["table"][m][c]["coverage"] is None else f"{100 * ev['table'][m][c]['coverage']:.0f}%"
                for c in ev["outcomes"]) + " |")
    lines.append("")
    lines.append("Share of held-out drives whose measured value fell inside the model's 80% range (about 80% is right).")
    return "\n".join(lines)


def shuffle_block(ev: dict[str, Any]) -> str:
    sh = ev.get("shuffle") or {}
    if not sh:
        return "_No shuffle test in this run._"
    lines = ["| Model | Outcome | real MAE | shuffled MAE, median | p |", "|---|---|---|---|---|"]
    for m, per in sh.items():
        for c, r in per.items():
            nd = _nd(c) + 1
            lines.append(f"| {MODEL_NAMES[m]} | {OUTCOME_NAMES[c]} | {_f(r['real_mae'], nd)} | "
                         f"{_f(r['shuffled_mae_median'], nd)} | {_f(r['p'], 3)} |")
    n = next(iter(next(iter(sh.values())).values()))["shuffles"]
    lines += ["", f"The outcomes were shuffled over all rows {n} times and the whole fit redone each time. p is the share "
                  "of shuffles that scored as well as the real outcomes or better."]
    return "\n".join(lines)


def ablation_block(ev: dict[str, Any]) -> str:
    ab = ev.get("ablation")
    if not ab:
        return "_No ablation in this run._"
    lines = ["| Features | " + " | ".join(f"{OUTCOME_NAMES[c]} MAE ({unit(c)})" for c in ev["outcomes"]) + " |",
             "|" + "---|" * (1 + len(ev["outcomes"]))]
    for name, r in ab.items():
        if not r.get("features"):
            lines.append(f"| {name} only: {r.get('why')} |" + " - |" * len(ev["outcomes"]))
            continue
        label = name if name == "both" else f"{name} only"
        lines.append(f"| {label} ({len(r['features'])}) | " + " | ".join(
            _f(r[LEARNED][c]["mae"], _nd(c) + 1) for c in ev["outcomes"]) + " |")
    lines.append("| predict the average | " + " | ".join(
        _f(ev["table"]["average"][c]["mae"], _nd(c) + 1) for c in ev["outcomes"]) + " |")
    lines += ["", f"Held-out MAE of the Gaussian process with each set of features ({ev['test']})."]
    return "\n".join(lines)


def recentre_block(ev: dict[str, Any] | None) -> str:
    r = (ev or {}).get("recentre")
    if not r:
        return "_Only for one session on another (--test)._"
    if "why" in r:
        return f"_Not run: {r['why']}._"
    lines = [f"Gaussian process shifted by its mean error on the test day's first {r['first_hits']} hits, scored on "
             f"the {r['scored_hits']} hits after them. A separate row: never mixed into the table above.", "",
             "| | " + " | ".join(f"{OUTCOME_NAMES[c]} MAE" for c in ev["outcomes"]) + " |",
             "|" + "---|" * (1 + len(ev["outcomes"]))]
    for key, label in (("plain", "not re-centred, same hits"), ("recentred", "re-centred")):
        lines.append(f"| {label} | " + " | ".join(_f(r[c][key]["mae"], _nd(c) + 1) for c in ev["outcomes"]) + " |")
    return "\n".join(lines)


def plots_block(paths: dict[str, Path], report: Path) -> str:
    if not paths:
        return "_No plots written in this run._"
    out = []
    for key, p in paths.items():
        try:
            rel = p.resolve().relative_to(report.resolve().parent)
        except ValueError:
            rel = p
        out.append(f"![{key}]({rel.as_posix()})")
    return "\n\n".join(out)


def model_block(model: store.StoredModel | None, path: Path | None, decision: tuple[bool, str]) -> str:
    if model is None:
        return "_No model stored in this run._"
    lines = [f"- Gaussian process per outcome, trained on {model.rows} drives from {', '.join(model.sessions)} "
             f"(label {model.label}).",
             f"- Tested by: {model.held_out['test']}.",
             f"- The coach's fix finder: **{'learned' if decision[0] else 'RULES, not learned'}**: {decision[1]}. "
             "Decided again at run time from these held-out numbers, every time the coach asks."]
    unseen, why = store.unseen_real(model.held_out)
    lines.append(f"- Gate, unseen real swings only: {'yes' if unseen else 'no'}, {why}.")
    for v in store.verdicts(model.held_out).values():
        lines.append(f"- Gate, each outcome on its own at shuffle p < {P_BAR:g}: {v['why']}.")
    if path is not None:
        lines.append(f"- Stored at `{_rel(path)}` (git-ignored).")
    return "\n".join(lines)


def parts_for(main: dict[str, Any], lobo_ev: dict[str, Any], cross: dict[str, Any] | None, decision: tuple[bool, str],
              model: store.StoredModel | None, model_path: Path | None, plots: dict[str, Path], report: Path) -> dict[str, str]:
    return {
        "verdict": verdict(main, decision),
        "data": data_block(main),
        "table": score_block(main),
        "coverage": coverage_block(main),
        "shuffle": shuffle_block(main),
        "ablation": ablation_block(main),
        "cross": (f"**{cross['test']}.** The verdict and the tables above are this test. For comparison, leave one "
                  f"block out on {', '.join(lobo_ev['sessions'])} alone:") if cross is not None else
                 "_Not run yet: add `--test <the second session>` (train on one session, test on another)._",
        "lobo": score_block(lobo_ev) if cross is not None else "_The tables above are leave one block out._",
        "recentre": recentre_block(cross),
        "plots": plots_block(plots, report),
        "model": model_block(model, model_path, decision),
    }


# ---- plots ------------------------------------------------------------------------------------------

def plot(ev: dict[str, Any], img_dir: Path, label: str) -> dict[str, Path]:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    img_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if label == "MEASURED" else f" ({label})"
    preds, Y = ev["_preds"][LEARNED], ev["_y"]
    out: dict[str, Path] = {}
    for j, c in enumerate(ev["outcomes"]):
        ok = np.isfinite(preds["mean"][:, j])
        fig, ax = plt.subplots(figsize=(5, 4.6), dpi=120)
        if ok.any():
            m, lo, hi, y = preds["mean"][ok, j], preds["low"][ok, j], preds["high"][ok, j], Y[ok, j]
            ax.errorbar(y, m, yerr=[m - lo, hi - m], fmt="o", ms=3, color="#FF8A3D", ecolor="#FF8A3D", alpha=0.6,
                        elinewidth=0.8, label="held-out drive, PREDICTED with 80% range")
            span = [min(y.min(), lo.min()), max(y.max(), hi.max())]
            ax.plot(span, span, color="#5BE7F0", lw=1.2, label="predicted = measured")
            avg = ev["_preds"]["average"]["mean"][ok, j]
            ax.scatter(y, avg, s=6, color="grey", alpha=0.5, label="predict the average")
        ax.set_xlabel(f"MEASURED {OUTCOME_NAMES[c]} ({unit(c)})")
        ax.set_ylabel(f"PREDICTED ({unit(c)})")
        ax.set_title(f"{OUTCOME_NAMES[c]}: Gaussian process, {ev['test']}{tag}", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        out[c] = img_dir / PLOTS[c]
        fig.savefig(out[c])
        plt.close(fig)
    ab = ev.get("ablation") or {}
    sets = [k for k, v in ab.items() if v.get("features")]
    fig, axes = plt.subplots(1, len(ev["outcomes"]), figsize=(9, 3.4), dpi=120)
    for ax, c in zip(np.atleast_1d(axes), ev["outcomes"]):
        vals = [ab[k][LEARNED][c]["mae"] or 0.0 for k in sets]
        ax.bar(sets, vals, color=["#FF8A3D" if k != "both" else "#5BE7F0" for k in sets])
        avg = ev["table"]["average"][c]["mae"]
        if avg is not None:
            ax.axhline(avg, color="grey", ls="--", lw=1, label="predict the average")
        ax.set_title(f"{OUTCOME_NAMES[c]} MAE ({unit(c)})", fontsize=8)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"Ablation: camera only, watch only, both. Held-out MAE{tag}", fontsize=9)
    fig.tight_layout()
    out["ablation"] = img_dir / PLOTS["ablation"]
    fig.savefig(out["ablation"])
    plt.close(fig)
    return out


# ---- results.json ----------------------------------------------------------------------------------

def _table_json(ev: dict[str, Any]) -> dict[str, Any]:
    return {m: {c: {k: v for k, v in s.items()} for c, s in per.items()} for m, per in ev["table"].items()}


def gate_entry(held_out: dict[str, Any]) -> dict[str, Any]:
    """The coach's gate as the stored model reads it: unseen real swings, then each wall outcome's own verdict."""
    unseen, why = store.unseen_real(held_out)
    return {"rule": "docs/showcase/TRIAL_RULES.md (fixed 3 Dec 2026)", "p_bar_each": P_BAR,
            "unseen_real_swings": unseen, "unseen_why": why, "outcomes": store.verdicts(held_out),
            "both_needed": "the miss distance is made of wall height and wall sideways"}


def c4_entry(main: dict[str, Any], lobo_ev: dict[str, Any], cross: dict[str, Any] | None,
             decision: tuple[bool, str], previous: dict[str, Any] | None = None,
             gate: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = dict(previous or {})
    entry.update({"claim": C4_CLAIM, "target": C4_TARGET, "script": "scripts/model_report.py",
                  "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "fix_finder": "learned" if decision[0] else "RULES, not learned", "fix_finder_why": decision[1],
                  "fix_finder_gate": gate,
                  "leave_one_block_out": {"sessions": lobo_ev["sessions"], "rows": lobo_ev["rows"],
                                          "table": _table_json(lobo_ev), "shuffle": lobo_ev.get("shuffle")}})
    if cross is None:
        entry["result"] = ("not measured yet: leave one block out on " + ", ".join(lobo_ev["sessions"]) +
                           " only; the held-out day test (train Saturday, test Sunday) has not run")
        return entry
    t = cross["table"]
    per = {}
    for c in cross["outcomes"]:
        s = t[LEARNED][c]
        ok, p = _beats(cross, c)
        phys = t.get("physics", {}).get(c, {})
        per[c] = {"mae": s["mae"], "r2": s["r2"], "coverage80": s["coverage"], "n": s["n"],
                  "average_mae": t["average"][c]["mae"], "beats_average": ok, "shuffle_p": p,
                  "physics_mae": phys.get("mae"), "physics_n": phys.get("n"),
                  "beats_physics": None if not phys.get("n") else bool(s["mae"] < phys["mae"])}
    entry.update({"test": cross["test"], "rows": cross["rows"], "outcomes": per, "table": _table_json(cross),
                  "shuffle": cross.get("shuffle"), "recentre_separate_row": cross.get("recentre")})
    entry["result"] = c4_result(per)
    return entry


def c4_result(per: dict[str, dict[str, Any]]) -> str:
    """One line: which outcomes beat the average, then the physics, then the 80% ranges (C4's three parts)."""
    names = {c: OUTCOME_NAMES[c] for c in per}
    avg = [names[c] for c, o in per.items() if o["beats_average"]]
    bits = [f"beats predict-the-average on the held-out day for {', '.join(avg)}" if avg else
            "does not beat predict-the-average on the held-out day for any outcome"]
    scored = {c: o for c, o in per.items() if o["beats_physics"] is not None}
    if not scored:
        bits.append("the hackathon physics was not scored (no skeleton files for these drives)")
    else:
        phys = [names[c] for c, o in scored.items() if o["beats_physics"]]
        bits.append(f"beats the hackathon physics for {', '.join(phys) or 'no outcome'} "
                    f"(physics scored on {min(o['physics_n'] for o in scored.values())} drives)")
    cov = [f"{names[c]} {100 * o['coverage80']:.0f}%" for c, o in per.items() if o["coverage80"] is not None]
    if cov:
        bits.append("80% ranges held " + ", ".join(cov))
    return "; ".join(bits)


def c3_entry(main: dict[str, Any], previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """The with/without-watch part of c3, keeping the keys scripts/sync_report.py owns."""
    entry = dict(previous or {})
    ab = main.get("ablation") or {}
    ww = {}
    for c in main["outcomes"]:
        ww[c] = {k: (ab.get(k, {}).get(LEARNED, {}).get(c) or {}).get("mae") for k in ("camera", "watch", "both")}
    entry.update({"claim": C3_CLAIM, "target": C3_TARGET,
                  "with_without_watch": {"test": main["test"], "model": LEARNED, "mae": ww,
                                         "features": {k: ab.get(k, {}).get("features") for k in ("camera", "watch", "both")},
                                         "script": "scripts/model_report.py"}})
    bits = [f"{OUTCOME_NAMES[c]} {_f(ww[c]['camera'], _nd(c) + 1)} without the watch, {_f(ww[c]['both'], _nd(c) + 1)} "
            f"with it ({unit(c)})" for c in main["outcomes"]]
    entry["with_without_watch_result"] = f"prediction error (held-out MAE, {main['test']}): " + "; ".join(bits)
    bench = str(entry.get("result", "")).split("; ")[0]
    if not bench.startswith("bench:"):
        bench = "bench: not measured yet"
    entry["result"] = f"{bench}; {entry['with_without_watch_result']}"
    return entry


def write_results(path: Path, c3: dict[str, Any], c4: dict[str, Any]) -> None:
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError(f"{path} is not a JSON object: fix it by hand, nothing was written to it")
    except FileNotFoundError:
        results = {}
    results["c3"], results["c4"] = c3, c4
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ---- main -------------------------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    features = tuple(args.features.split(",")) if args.features else FEATURES
    outcomes = tuple(args.outcomes.split(",")) if args.outcomes else OUTCOMES
    sessions_dir = Path(args.sessions_dir) if args.sessions_dir else PROCESSED_SESSIONS
    try:
        train_tables = [load_table(s, sessions_dir=sessions_dir, player=args.player) for s in args.sessions]
        test_tables = [load_table(s, sessions_dir=sessions_dir, player=args.player) for s in (args.test or [])]
        train = dataset(train_tables, features, outcomes, require_clean=not args.any_row)
        test = dataset(test_tables, features, outcomes, require_clean=not args.any_row) if test_tables else None
    except (HitTableError, ModelDataError) as exc:
        print(f"Can't build the model: {exc}\nNothing was written.")
        return 2
    player = train_tables[0].player
    label = train.label if test is None or test.label == train.label else f"{train.label} + {test.label}"
    sessions = list(train.sessions) + ([] if test is None else list(test.sessions))
    claim = label == "MEASURED" and not args.any_row and all(claim_session(s) for s in sessions)
    print(f"Rows used: {train.n} from {', '.join(train.sessions)} ({train.counts['clean']} clean of "
          f"{train.counts['drives']} drives){'' if test is None else f'; test: {test.n} from ' + ', '.join(test.sessions)}"
          f". Label: {label}.")

    report = Path(args.report) if args.report else REPORT
    img = Path(args.img) if args.img else IMG
    models_dir = Path(args.models) if args.models else None
    text = ""
    if not args.no_write:  # every check before the long part, so a refused run writes nothing
        if not claim and (report.resolve() == REPORT.resolve() or img.resolve() == IMG.resolve() or models_dir is None
                          or models_dir.resolve() == store.MODELS_DIR.resolve()):
            print(f"{label} input, not real clean drives from a claim day (2026-12-05 on): give --report, --img and "
                  "--models outside docs/showcase and the real model folder. Nothing was written.")
            return 3
        text = report.read_text(encoding="utf-8") if report.exists() else REPORT.read_text(encoding="utf-8")
        _, missing = fill_report(text, dict.fromkeys(BLOCKS, ""))
        if missing:
            print(f"{report} has no numbers block for {', '.join(missing)}. Nothing was written.")
            return 4

    lobo_ev = evaluate(train, lobo(train), shuffles=args.shuffles, sessions_dir=sessions_dir, seed=args.seed)
    cross = None
    if test is not None:
        both, split = combine(train, test)
        cross = evaluate(both, split, shuffles=args.shuffles, sessions_dir=sessions_dir, seed=args.seed)
    main = cross or lobo_ev
    model = store.build(train, main, player)
    decision = store.decide(model.held_out)
    print(verdict(main, decision))
    if args.json:
        Path(args.json).write_text(json.dumps(_jsonable({"lobo": lobo_ev, "cross": cross}), indent=1), encoding="utf-8")
    if args.no_write:
        return 0

    plots = plot(main, img, label if claim or label != "MEASURED" else "not a claim day")
    model_path = store.save(model, models_dir)
    new, _ = fill_report(text, parts_for(main, lobo_ev, cross, decision, model, model_path, plots, report))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(new, encoding="utf-8")
    print(f"Wrote {report}, {len(plots)} plots in {img}, and the stored model {model_path}")
    if not claim:
        print("results.json not touched: only real, clean drives from a claim day (2026-12-05 on) go there.")
        return 0
    results = Path(args.results) if args.results else RESULTS
    prev = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}
    c4 = _jsonable(c4_entry(main, lobo_ev, cross, decision, prev.get("c4"), gate_entry(model.held_out)))
    c3 = _jsonable(c3_entry(main, prev.get("c3")))
    write_results(results, c3, c4)
    print(f"c3 and c4 in {results}: {c4['result']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions", nargs="+", help="the training session(s), as named in data/processed/sessions")
    ap.add_argument("--test", nargs="+", help="test on these sessions too (train on one session, test on another)")
    ap.add_argument("--sessions-dir", help="where the session folders are (default data/processed/sessions)")
    ap.add_argument("--player", help="whose rows (default: the session's player)")
    ap.add_argument("--shuffles", type=int, default=SHUFFLES, help=f"shuffle-test repeats (default {SHUFFLES})")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", help="comma-separated features instead of the fixed list (dry runs only)")
    ap.add_argument("--outcomes", help="comma-separated outcomes instead of all three (dry runs only)")
    ap.add_argument("--any-row", action="store_true", help="don't require clean rows (a dry run: never a claim)")
    ap.add_argument("--report", help=f"the report to fill (default {_rel(REPORT)})")
    ap.add_argument("--img", help=f"where the plots go (default {_rel(IMG)})")
    ap.add_argument("--models", help="where the stored model goes (default data/processed/models)")
    ap.add_argument("--results", help=f"results.json (default {_rel(RESULTS)})")
    ap.add_argument("--json", help="also write every number as JSON here")
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)
    if (args.features or args.outcomes) and not args.any_row:
        ap.error("--features and --outcomes change the fixed lists: use them only with --any-row (a dry run)")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
