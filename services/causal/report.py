"""The causal report as text and JSON: python -m causal.report. Report only. Owner: aryan.

    python -m causal.report --synthetic                                  # the repo's made-up session, MOCK
    python -m causal.report --session 2026-12-08-data1 --session 2026-12-08-data2 [--json [PATH]]
    python -m causal.report --session NAME --plan plan.json              # blocks named B01, B02, ...

Run it from services/. It prints six tables per session and, last, the calibration across all sessions with
the pre-registered test. Every table carries its label (MOCK for made-up data) and the report-only line. It
writes nothing unless --json gives a path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from causal import analysis as an
from causal import io
from causal.core import PRIMARY_OUTCOME, REPORT_ONLY, REPORT_ONLY_LINE, CausalError
from causal.plan import TARGET_FEATURES

COMPOUND = ("An instruction is a compound treatment: it moves the feature it names and may move others with it. "
            "Whatever the ball did in that block is the effect of ALL of them together.")
EXCLUSION = ("Read each estimate as: the change in the ball per unit of the feature, IF the instruction reached the "
             "ball only through that feature (the exclusion restriction). The first-stage table lists what else "
             "moved; if any of that also moves the ball, the estimate is wrong by that much.")
MANY_WEAK = ("With several weak instruments 2SLS is pulled towards the within slope (least squares). LIML and JIVE "
             "are not, at the price of more scatter. Where they disagree, trust none of them much.")
SLOPE_WORDS = ("within = hits against hits inside blocks, the other features held fixed: what the model mostly "
               "learns. between = block means against block means: what the instructions did. A gap between them "
               "can come from a mishit that moves the measured swing and the ball together, from measurement noise "
               "(it flattens the within slope far more than a slope of block means), or from an instruction that "
               "moved several things. The gap alone cannot say which.")


def num(x: Any, spec: str = ".3g") -> str:
    return "-" if x is None else format(float(x), spec)


def rng_(low: Any, high: Any, spec: str = ".3g") -> str:
    return "-" if low is None or high is None else f"{num(low, spec)} to {num(high, spec)}"


def table(header: list[str], rows: list[list[str]], indent: str = "   ") -> list[str]:
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: indent + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()  # noqa: E731
    return [line(header), indent + "  ".join("-" * w for w in widths)] + [line(r) for r in rows]


def session_text(r: dict[str, Any]) -> list[str]:
    lab, lp, lf = r["labels"]["observed"], r["labels"]["predicted"], r["labels"]["fitted"]
    out = [f"=== Session {r['session']}: {r['hits']} usable drives in {len(r['blocks'])} blocks. Block means and "
           f"shifts are {lab}, slopes and verdicts fitted from them are {lf}, every model number is {lp}. ===",
           REPORT_ONLY_LINE,
           "   blocks: " + ", ".join(f"{b['name']} ({b['kind']}, {b['hits']})" for b in r["blocks"]), ""]

    out += [f"1. What each instruction did (the first stage). [{lab}] report only", "   " + COMPOUND]
    rows = []
    for s in r["first_stage"]:
        t = s.get("target")
        f = s.get("features", {}).get(t) if t else None
        rows.append([s["block"], s["instruction"], t or "-", num(f["shift"]) if f else "-",
                     rng_(f["low"], f["high"]) if f else "-", num(f["spreads"], "+.2f") if f else "-",
                     num(s.get("first_stage_F"), ".0f"), s["verdict"]])
    out += table(["block", "told", "target feature", "shift", "80% interval", "spreads", "F", "verdict"], rows)
    out += ["   shift = block mean minus the normal baseline at that time; interval = hits resampled inside each "
            "block (hit noise and", "   the drift's own uncertainty; NOT block noise); spreads = shift / spread of "
            "one hit inside a block.", ""]

    d = r["drift"]
    out.append(f"2. Drift across the session, from the normal blocks alone. [{lab}] report only")
    if not d["available"]:
        out.append("   " + d["why"])
    else:
        rows = [[c, num(v["change"]), num(v["se_hit_noise"]), num(v["z"], "+.2f"), num(v["spreads"], "+.2f")]
                for c, v in d["columns"].items()]
        out += table(["number", "last normal minus first", "hit-noise se", "z", "spreads"], rows)
    out += ["   " + d["limit"], ""]

    for o, s in r["slopes"].items():
        out.append(f"3. Two slopes: {o} per unit of each feature. [{lf}] report only")
        if not s["features"]:
            out += ["   " + s.get("why", "no slopes"), ""]
            continue
        rows = []
        for f, v in s["features"].items():
            rows.append([f + (" *" if f in TARGET_FEATURES else ""), num(v["within"]),
                         rng_(v["within_low"], v["within_high"]), num(v.get("between")),
                         rng_(v.get("between_low"), v.get("between_high")), num(v.get("difference")),
                         rng_(v.get("low"), v.get("high")), num(v.get("p_equal"), ".3f"),
                         num(v.get("within_noise_corrected")), num(v["within_share_of_variance"], ".2f")])
        out += table(["feature (* = an instruction's target)", "within", "80%", "between", "80%", "between-within",
                      "80%", "p equal", "within, noise taken out", "share inside blocks"], rows)
        if not s["noise_known_for"]:
            out.append("   No feature's measurement noise is known (the hit table has no uncertainty column for a "
                       "feature), so no within slope is corrected.")
        out.append("")
    out += ["   " + SLOPE_WORDS,
            "   The between slope means something only for a starred feature: the others barely differ between "
            "blocks.",
            "   The repo's own within-block slope of launch angle on forearm roll is scripts/physics_check.py; it is "
            "not repeated here.", ""]

    for o, s in r["instruments"].items():
        out.append(f"4. Instructions as instruments: {o} per unit of the targeted feature. [{lf}] report only")
        for block, why in s["no_estimate"].items():
            out.append(f"   {block}: {why}. No estimate from it.")
        if not s["available"]:
            out += ["   " + s.get("why", "no estimate"), ""]
            continue
        rows = []
        for f, v in s["features"].items():
            if v.get("2sls") is None:
                rows.append([f, "-", "-", "-", "-", "-", "-", v["why"]])
                continue
            rows.append([f, "+".join(v["blocks"]), num(v["first_stage_F"], ".0f"),
                         f"{num(v['2sls']['estimate'])} ({rng_(v['2sls']['low'], v['2sls']['high'])})",
                         f"{num(v['liml']['estimate'])} ({rng_(v['liml']['low'], v['liml']['high'])})",
                         f"{num(v['jive']['estimate'])} ({rng_(v['jive']['low'], v['jive']['high'])})",
                         num(v["least_squares_same_hits"]),
                         "2SLS, LIML and JIVE DISAGREE" if v["estimators_disagree"] else "the three agree"])
        out += table(["feature", "instruments", "first-stage F", "2SLS (80%)", "LIML (80%)", "JIVE (80%)",
                      "least squares", "note"], rows)
        ov = s["over_identification"]
        if ov["dof"] > 0:
            out.append(f"   Do the instruments agree? J = {num(ov['J'])} on {ov['dof']} d.o.f., "
                       f"p = {num(ov['p'], '.3f')}"
                       f" under hit noise alone; intervals widened {num(ov['widen'], '.2f')} times and read on "
                       f"{ov['dof']} d.o.f.")
        else:
            out.append("   As many instruments as features: nothing checks them against each other, and the "
                       "intervals hold hit noise only.")
        out.append(f"   {s['instruments']} instruments on {s['hits']} hits; weakest direction (Cragg-Donald) "
                   f"{num(s['cragg_donald'], '.1f')}; LIML k {num(s['liml_k'], '.3f')}.")
        out.append("")
    out += ["   " + EXCLUSION, "   " + MANY_WEAK, ""]

    cal = r["calibration"]
    out.append(f"5. Interventional calibration: does the model predict what each instruction did? "
               f"[observed shifts {lab}, predicted {lp}, slope {lf}] report only")
    for name, per in (("learned model (GP, fitted without the block)", cal["model"]),
                      ("RULES (assumed slopes, nothing fitted)", cal["rules"].get("outcomes", {}))):
        if not per:
            out.append(f"   {name}: {cal['rules'].get('why', 'not available')}")
            continue
        for o, c in per.items():
            out.append(f"   {name}, {o}:")
            rows = [[b["block"], num(b["predicted"]), rng_(b["predicted_low"], b["predicted_high"]),
                     num(b["observed"]), rng_(b["observed_low"], b["observed_high"]),
                     rng_(b["observed_low_block_noise"], b["observed_high_block_noise"]),
                     "same" if b["same_sign"] else "OPPOSITE"] for b in c["blocks"]]
            out += table(["block", "predicted shift", "stated 80% range", "observed shift", "80% (drift reading)",
                          "80% (block-noise reading)", "sign"], rows, "      ")
            out.append("      " + summary_text(c["summary"], lf))
            if c.get("gp_fit_at_grid_edge"):
                out.append("      The GP's settings sat at an end of its search grid when fitted without block(s) "
                           + ", ".join(c["gp_fit_at_grid_edge"]) + ": their stated ranges are less trustworthy.")
    out.append("")

    out.append(f"6. Per fix: is the change it asks for backed by an instructed block? [{lf}] report only")
    rows = [[f["fix"], f"{f['feature']} {f['direction']}", ", ".join(f["blocks"]) or "-",
             f["verdicts"].get("model", "-"), f["verdicts"].get("rules", "-")] for f in r["fixes"]]
    out += table(["fix", "asks for", "evidence block", "learned model", "RULES"], rows)
    out += ["   The block moved the feature AWAY from normal; the fix asks a faulty swing to move back. Reading one "
            "as the other", "   assumes the ball responds the same way in both directions. " + COMPOUND, ""]
    return out


def summary_text(s: dict[str, Any], label: str) -> str:
    if not s.get("available"):
        return "no slope: " + str(s.get("why"))
    cov = ""
    if "covered" in s:
        cov = f"; stated ranges hold {s['covered']} of {s['blocks']}"
        if "covered_with_ball_noise" in s:
            cov += f" ({s['covered_with_ball_noise']} of {s['blocks']} once widened by the balls' noise)"
    return (f"[{label}] slope of observed on predicted {num(s['slope'])} (80% interval "
            f"{rng_(s['low'], s['high'])}, 1 is perfect); p that it is above 0: {num(s['p_above_zero'], '.3g')} "
            f"({s['p_method']}); signs agree in "
            f"{s['sign_agree']} of {s['blocks']}{cov}. Verdict: {s['verdict']}.")


def pooled_text(p: dict[str, Any]) -> list[str]:
    out = [f"=== Across {len(p['sessions'])} session(s): {', '.join(p['sessions'])}. [{p['fitted_label']}] ===",
           REPORT_ONLY_LINE]
    for name, per in (("learned model", p["model"]), ("RULES", p["rules"])):
        for o, s in per.items():
            out.append(f"   {name}, {o}: {summary_text(s, p['fitted_label'])}")
    pre = p["pre_registered"]
    out += ["", f"Pre-registered test (docs/frontier/CAUSAL.md): {pre['hypothesis']}.",
            f"   Not supported if: {pre['not_supported_if']}.",
            f"   Block instances scored: {pre['instances']} (the registered test needs {pre['planned_instances']}, "
            f"from the two data days, and real recordings).",
            f"   Result on {PRIMARY_OUTCOME} [{p['fitted_label']}]: {pre['verdict']}.",
            "   " + ("This run IS the registered test." if pre["counts_as_the_registered_test"] else
                     f"This run is NOT the registered test (made-up data, or under {an.MIN_VERDICT_INSTANCES} scored "
                     "instructed blocks from real data sessions)."), "",
            "Per fix across sessions: " + "; ".join(
                f"{fix}: " + ", ".join(f"{m} {v}" for m, v in per.items()) for fix, per in p["fixes"].items()),
            "", REPORT_ONLY_LINE]
    return out


def build(tables: list[Any], plan: dict[str, str] | None = None, *, deals: int = an.DEALS, draws: int = an.DRAWS,
          seed: int = 0) -> dict[str, Any]:
    """The whole report for these hit tables, as one dict (private "_" keys hold arrays and are not written)."""
    results = []
    for t in tables:
        hits, rows = io.from_table(t, plan)
        results.append(an.analyse(hits, t, rows, deals=deals, draws=draws, seed=seed))
    pooled = an.pool(results, seed)
    return {"report": "causal", "report_only": REPORT_ONLY, "label": pooled["label"], "sessions": results,
            "across_sessions": pooled}


def text(report: dict[str, Any]) -> str:
    lines = [f"Ghost causal report: correlation against intervention. Label: {report['label']}.", REPORT_ONLY_LINE, ""]
    for r in report["sessions"]:
        lines += session_text(r)
    return "\n".join(lines + pooled_text(report["across_sessions"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m causal.report", description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", action="append", default=[], help="a data session's name (repeat for two days)")
    ap.add_argument("--synthetic", action="store_true", help="the repo's made-up session (model/synthetic.py), MOCK")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"also write the report as JSON here (default folder {io.DEFAULT_OUT})")
    ap.add_argument("--plan", type=Path, help='JSON {"block name": "instruction or normal"} for blocks named B01...')
    ap.add_argument("--sessions-dir", type=Path, help="where the session folders are (default data/processed/sessions)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deals", type=int, default=an.DEALS, help="re-deals in the refitted permutation test")
    args = ap.parse_args(argv)
    if bool(args.session) == bool(args.synthetic):
        ap.error("give --session NAME (once or twice) or --synthetic, not both and not neither")
    try:
        plan = io.read_plan(args.plan) if args.plan else None
        tables = [io.synthetic_table(args.seed)] if args.synthetic else \
            [io.load_session(s, args.sessions_dir) for s in args.session]
        if len({t.session for t in tables}) != len(tables):
            raise CausalError("a session is named twice, so its blocks would count twice")
        report = build(tables, plan, deals=args.deals, seed=args.seed)
        print(text(report))
        if args.json is not None:
            name = "report-synthetic.json" if args.synthetic else "report-" + "+".join(args.session) + ".json"
            path = io.DEFAULT_OUT / name if args.json == "" else Path(args.json)
            print(f"\nWrote {io.write_json(path, report)} (report_only: true).")
    except CausalError as exc:
        print(f"Can't make the causal report: {exc}\nNothing was written. {REPORT_ONLY_LINE}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
