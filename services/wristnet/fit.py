"""Score the wrist window on a real session: MiniRocket plus ridge against the three numbers, held out. Owner: aryan.

    python -m wristnet.fit --session NAME [--target wall_y_m] [--json [PATH]]
    python -m wristnet.fit --session 2026-12-05-data1 --test-session 2026-12-06-data2 --json   # the court test

One session: leave one block out. With --test-session: train on the first session, test on the second (the
pre-registered court test in docs/frontier/WRISTNET.md). Everything is report only: inputs from real recordings
are MEASURED and every score is PREDICTED (MOCK when the inputs are MOCK); nothing in Ghost's coach, trials or model
reads this. Exit codes: 0 scored (the court test prints PASS or FAIL), 2 one session that could not be scored (the
message says why), 3 the court test gave no verdict (NOT RUN: it could not score, or the test session has fewer
than 20 usable hits; its scores then stay in the JSON only).
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np

from model.data import CAMERA_FEATURES, WATCH_FEATURES
from wristnet import evaluate as ev
from wristnet import io as wio
from wristnet import ridge
from wristnet.minirocket import NUM_FEATURES

OUTCOMES = ("speed_launch_mps", "wall_y_m", "wall_x_m")  # coach/hit_table.py OUTCOME_COLUMNS
NINE = WATCH_FEATURES + CAMERA_FEATURES  # coach/hit_table.py FEATURE_COLUMNS
TEACHERS = ("hand_vs_front_foot_m", "elbow_deg", "contact_height_m")
DEFAULT_SHUFFLES = 999
COURT_ALPHA = 0.05
COURT_MIN_TEST_HITS = 20  # fewer usable Sunday hits than this: the court test gives no verdict (NOT RUN)
COURT_TARGET = "wall_y_m"


class FitError(ValueError):
    """A session that can't be scored; the message says why and what to do."""


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def _clean_drive(row: dict[str, Any]) -> bool:
    return row.get("event", "drive") == "drive" and row.get("clean") is True


def _usable(sw: wio.SessionWindows, columns: tuple[str, ...]) -> list[int]:
    """Indices of windows whose row is a clean drive with every named column finite (model/data.select_rows' rule)."""
    return [i for i, r in enumerate(sw.rows) if _clean_drive(r) and all(_finite(r.get(c)) for c in columns)]


def usable_counts(parts: list[wio.SessionWindows], columns: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """Per session: hit-table rows usable for these columns (clean drive, watch window, all finite) of all rows."""
    return {sw.session: {"usable": len(_usable(sw, columns)), "of": len(sw.rows) + len(sw.windows.left_out)}
            for sw in parts}


def _matrix(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> np.ndarray:
    return np.array([[float(r[c]) for c in columns] for r in rows], dtype=float).reshape(len(rows), len(columns))


def score(train: wio.SessionWindows, target: str, test: wio.SessionWindows | None = None,
          shuffles: int = DEFAULT_SHUFFLES, seed: int = 0, num_features: int = NUM_FEATURES) -> dict[str, Any]:
    """The report for one target: every model's held-out R^2 and MAE, the gain with its within-block shuffle p."""
    started = time.perf_counter()
    parts = [train] + ([test] if test is not None else [])
    rows: list[dict[str, Any]] = []
    windows = []
    sessions: list[str] = []
    for sw in parts:
        for i in _usable(sw, WATCH_FEATURES + (target,)):
            rows.append(sw.rows[i])
            windows.append(sw.windows.windows[i])
            sessions.append(sw.session)
    n_test = sum(s == parts[-1].session for s in sessions) if test is not None else 0
    if len(rows) - n_test < 20 or (test is not None and n_test < 5):
        raise FitError(f"too few clean hits with a watch window, the three numbers and {target}: {len(rows) - n_test} "
                       f"to train on{'' if test is None else f', {n_test} to test on'} (need at least 20 and 5)")
    X = np.stack([w.data for w in windows])
    groups = np.array([f"{s}/{r.get('block')}" for s, r in zip(sessions, rows)])  # blocks never merge across days
    nine = _matrix(rows, NINE) if all(all(_finite(r.get(c)) for c in NINE) for r in rows) else None
    data = ev.Data(X=X, scalars=_matrix(rows, WATCH_FEATURES), groups=groups, nine=nine)
    config = ev.Config(num_features=num_features, seed=seed)
    if test is None:
        folds = ev.block_folds(groups)
    else:
        folds = ev.session_fold(np.array([s == test.session for s in sessions]), name=test.session)
    if len(folds) < 2 and test is None:
        raise FitError("leave one block out needs at least two blocks with hits")
    engine = ev.Engine(data, config, folds)
    y = _matrix(rows, (target,))[:, 0]
    rng = np.random.default_rng(seed)
    report_models = ("summary", "pca") + (("nine", "nine+window") if nine is not None else ())
    try:
        main = ev.gain_test(engine, y, shuffles, rng, report=report_models)
    except ridge.RidgeError as exc:
        raise FitError(f"could not fit ridge on these hits: {exc}") from exc
    models = {name: {"r2": float(main.r2[name][0]), "mae": float(main.mae[name][0])} for name in main.r2}
    inputs_label = parts[0].label if all(p.label == parts[0].label for p in parts) else "MOCK"
    scores_label = "MOCK" if inputs_label == "MOCK" else "PREDICTED"  # a model's output on MOCK inputs is MOCK
    out: dict[str, Any] = {
        "label": scores_label, "scores_label": scores_label, "report_only": True, "inputs_label": inputs_label,
        "what": "held-out scores of models on the watch window around contact (wristnet)",
        "target": target, "train_session": train.session, "test_session": None if test is None else test.session,
        "split": "leave one block out" if test is None else "train on the first session, test on the second",
        "n_hits": len(rows), "n_held_out": main.n_held_out, "blocks": sorted(set(groups.tolist())),
        "usable": usable_counts(parts, WATCH_FEATURES + (target,)),
        "models": models,
        "gain": {"what": "R^2(minirocket) - R^2(scalar), pooled over held-out rows", "value": float(main.gain[0]),
                 "p_within_block_shuffle": float(main.p[0]), "shuffles": shuffles},
        "flags": {s.session: s.windows.flags() for s in parts},
        "left_out": {s.session: s.windows.left_out for s in parts},
        "missing": [m for s in parts for m in s.missing],
        "settings": {"num_features": num_features, "seed": seed, "grid": config.grid.tolist(),
                     "window_s": [-0.5, 0.2], "rate_hz": 100},
    }
    if nine is not None:
        beyond = ev.gain_test(engine, y, shuffles, np.random.default_rng(seed + 1), compared=("nine+window", "nine"))
        out["beyond_nine"] = {"what": "R^2(nine features, then the window on what they leave) - R^2(nine features)",
                              "value": float(beyond.gain[0]), "p_within_block_shuffle": float(beyond.p[0])}
    else:
        out["beyond_nine"] = {"what": "not run: some hits lack one of the nine features", "value": None}
    out["teachers"] = teacher_scores(parts, seed, num_features, test, scores_label)
    out["runtime_s"] = round(time.perf_counter() - started, 1)
    return out


def teacher_scores(parts: list[wio.SessionWindows], seed: int, num_features: int,
                   test: wio.SessionWindows | None, scores_label: str = "PREDICTED") -> dict[str, Any]:
    """Watch alone against the camera's numbers (the watch-only mode): held-out R^2 per camera number."""
    out: dict[str, Any] = {}
    for col in TEACHERS:
        rows, windows, sessions = [], [], []
        for sw in parts:
            for i in _usable(sw, WATCH_FEATURES + (col,)):
                rows.append(sw.rows[i])
                windows.append(sw.windows.windows[i])
                sessions.append(sw.session)
        groups = np.array([f"{s}/{r.get('block')}" for s, r in zip(sessions, rows)])
        n_test = sum(s == parts[-1].session for s in sessions) if test is not None else 0
        if len(rows) - n_test < 20 or (test is not None and n_test < 5) or len(set(groups.tolist())) < 2:
            out[col] = {"r2": None, "why": f"too few hits with {col}: {len(rows)}"}
            continue
        data = ev.Data(X=np.stack([w.data for w in windows]), scalars=_matrix(rows, WATCH_FEATURES), groups=groups)
        folds = ev.block_folds(groups) if test is None else ev.session_fold(
            np.array([s == test.session for s in sessions]), name=test.session)
        engine = ev.Engine(data, ev.Config(num_features=num_features, seed=seed), folds)
        try:
            res = ev.gain_test(engine, _matrix(rows, (col,))[:, 0], 0, np.random.default_rng(seed),
                               report=("summary",))
        except ridge.RidgeError as exc:
            out[col] = {"r2": None, "why": str(exc)}
            continue
        out[col] = {"r2_minirocket": float(res.r2["minirocket"][0]), "r2_scalar": float(res.r2["scalar"][0]),
                    "r2_summary": float(res.r2["summary"][0]), "n_hits": len(rows), "label": scores_label}
    return out


def court_status(report: dict[str, Any]) -> str:
    """The pre-registered court test's result: PASS, FAIL, or NOT RUN (no test session, or too few hits in it)."""
    test = report.get("test_session")
    n_test = (report.get("usable") or {}).get(test, {}).get("usable", 0) if test else 0
    if test is None or n_test < COURT_MIN_TEST_HITS:
        return "NOT RUN"
    g = report["gain"]
    return "PASS" if g["value"] > 0 and g["p_within_block_shuffle"] < COURT_ALPHA else "FAIL"


def court_verdict(report: dict[str, Any]) -> str:
    """The pre-registered court test's wording (docs/frontier/WRISTNET.md), led by court_status."""
    status, g, label = court_status(report), report["gain"], report["label"]
    counts = "; ".join(f"{name}: {c['usable']} of {c['of']} hits usable" for name, c in report["usable"].items())
    if status == "NOT RUN":  # no gain or p here: with too few hits they are not a result
        n = (report.get("usable") or {}).get(report.get("test_session"), {}).get("usable", 0)
        return (f"NOT RUN: only {n} usable Sunday hits ({counts}; a verdict needs {COURT_MIN_TEST_HITS}); "
                "the scores in the JSON are not a result.")
    if status == "PASS":
        return (f"PASS: the raw window beat the three numbers on {report['target']} by {g['value']:+.3f} R^2 "
                f"({label}; within-block shuffle p = {g['p_within_block_shuffle']:.3f}; {counts}). "
                "Report only: nothing in Ghost changes.")
    return (f"FAIL: gain {g['value']:+.3f} R^2 ({label}), p = {g['p_within_block_shuffle']:.3f} ({counts}). "
            "The three numbers stay: the raw signal added nothing measurable at this sample rate.")


def court_value(report: dict[str, Any]) -> str:
    """The court row's value: gain and p only when there is a verdict, else the count of usable Sunday hits."""
    n = report["usable"][report["test_session"]]
    if court_status(report) == "NOT RUN":
        return f"no verdict: {n['usable']} of {n['of']} Sunday hits (need {COURT_MIN_TEST_HITS})"
    g = report["gain"]
    return f"{g['value']:+.3f} (p {g['p_within_block_shuffle']:.3f}; {n['usable']} of {n['of']} hits)"


def format_report(report: dict[str, Any]) -> str:
    lines = [f"wristnet fit: {report['train_session']}" + (f" -> {report['test_session']}" if report["test_session"]
                                                           else "") + f", target {report['target']}",
             f"  inputs {report['inputs_label']}, scores {report['label']}, report only; {report['n_hits']} hits, "
             f"{report['n_held_out']} held out ({report['split']})",
             "  " + "; ".join(f"{name}: {c['usable']} of {c['of']} hits usable"
                              for name, c in report["usable"].items()),
             f"  {'model':<12} {'R^2':>8} {'MAE':>8}"]
    for name, m in report["models"].items():
        lines.append(f"  {name:<12} {m['r2']:>8.3f} {m['mae']:>8.3f}")
    g = report["gain"]
    lines.append(f"  gain {g['value']:+.3f} R^2, within-block shuffle p = {g['p_within_block_shuffle']:.3f} "
                 f"({g['shuffles']} shuffles)")
    b = report["beyond_nine"]
    if b.get("value") is not None:
        lines.append(f"  beyond the nine features: {b['value']:+.3f} R^2, p = {b['p_within_block_shuffle']:.3f}")
    else:
        lines.append(f"  beyond the nine features: {b['what']}")
    for col, t in report["teachers"].items():
        lines.append(f"  watch alone -> {col}: " + (f"R^2 {t['r2_minirocket']:.3f} (minirocket), "
                                                    f"{t['r2_summary']:.3f} (summary)" if t.get("r2_minirocket")
                                                    is not None else str(t.get("why"))))
    for m in report["missing"]:
        lines.append(f"  missing: {m}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score the watch window around contact against the three numbers "
                                             "(report only).")
    ap.add_argument("--session", required=True, help="the session to train on (data/processed/sessions/NAME)")
    ap.add_argument("--test-session", help="score on this session instead of leaving blocks out (the court test)")
    ap.add_argument("--target", default="wall_y_m", choices=OUTCOMES, help="the ball outcome (default wall_y_m)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the report here (default folder {wio.DEFAULT_OUT})")
    ap.add_argument("--shuffles", type=int, default=DEFAULT_SHUFFLES, help="within-block shuffles for the p value")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        train = wio.windows(args.session)
        test = wio.windows(args.test_session) if args.test_session else None
        report = score(train, args.target, test, shuffles=args.shuffles, seed=args.seed)
    except (wio.SessionDataError, FitError, ev.EvaluationError) as exc:
        if args.test_session:  # the court test, as validate --real reports it: no verdict, exit 3
            print(f"wristnet fit: NOT RUN: {exc}. Nothing was compared, so nothing passed.", file=sys.stderr)
            return 3
        print(f"wristnet fit: {exc}", file=sys.stderr)
        return 2
    code = 0
    if test is None:
        print(format_report(report))
    else:
        report["court_status"] = court_status(report)
        report["court_test"] = court_verdict(report)
        if report["court_status"] == "NOT RUN":
            code = 3  # too few test hits: the scores go to the JSON only, never to the screen as a result
        else:
            print(format_report(report))
        print(report["court_test"])
    if args.json is not None:
        to = f"-to-{args.test_session}" if args.test_session else ""
        name = f"fit-{args.session}{to}-{args.target}.json"
        path = wio.write_report(report, wio.DEFAULT_OUT / name if args.json == "" else args.json)
        print(f"wrote {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
