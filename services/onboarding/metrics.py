"""M1, M2 and M3: how many hits a new player needs, computed the same way from any hit table. Owner: aryan.

Hits are taken in the order they were played (or dealt, in a replay), a whole block at a time. After every
block the model trains on the clean drives so far (n) and is scored on a held-out day (another session: the
gate only opens on swings the model never trained on, docs/showcase/TRIAL_RULES.md):

M1  hits to gate: the first n at which the repo's own gate passes (onboarding/engine.py: model/evaluate.py
    evaluate with the 1,000-shuffle test, then model/store.py; store.decide on MEASURED rows, store.verdicts on
    MOCK rows, which decide refuses by design). "never" is an answer.
M2  hits to direction: the first n at which model/fix.py search, on a model fitted to those n hits by
    model/store.py build, names a right fix (coach/trial_design.py FAULT_FIXES) on at least 7 in 10 of the
    held-out day's fault trials (5-ball runs of its late, early, open and closed blocks). A decline is wrong.
    search runs on a table alone, shifting a fix's column directly when a hit has no skeleton file.
M3  the learning curve: the held-out day's mean absolute error of the GP against n, beside the average's.

Intervals (90%, onboarding/boot.py): M2 from resampling the trials within each fault; M3 from resampling the
held-out day's blocks; M1 from resampling the held-out day's blocks and running the whole gate again on each
resample (Boot.gate times). The hits played stay fixed: an interval says how much the answer depends on which
held-out swings scored it, not how a different session would have gone.

    python -m onboarding.metrics --session NAME --test-session NAME [--features camera|watch|both] [--json [PATH]]
    python -m onboarding.metrics --synthetic [--seed N | --sim-player K --world standard|null] [--json [PATH]]

Labels: on two real sessions M1 to M3 are MEASURED for one player (code scores the model against measured balls);
on made-up days everything is MOCK. Exit 0 when the metrics were computed, 2 when the input can't be used.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from model.data import FEATURE_SETS, OUTCOME_NAMES
from onboarding import simulate
from onboarding.boot import (
    NEVER, Boot, band, block_counts, count_interval, first_n, m2_draws, mae_draws, resampled_rows, trial_draws,
)
from onboarding.engine import CHOOSER, OUTCOMES, Engine, Setup, Step, make_setup
from onboarding.io import OnboardingIOError, default_report, load_session, skeleton_folder, write_json
from onboarding.plan import CHANCE, DIRECTION_BAR, INTERVAL, NO_SKELETON, PlanError, needed_right, trial_cap
from onboarding.text import fit

SENSORS: tuple[str, ...] = ("camera", "watch", "both")
SENSOR_CHOICES = SENSORS
AS_PLAYED = "as played"
NO_TRIALS = "not measurable: the held-out day has no late, early, open or closed block"


def sensors_for(choice: str) -> tuple[str, ...]:
    """The sensor set a --features choice stands for."""
    if choice not in FEATURE_SETS:
        raise PlanError(f"unknown sensor set {choice!r}; choose camera, watch or both")
    return (choice,)


@dataclass
class Curve:
    """The steps along one order of blocks, under one sensor set."""

    policy: str
    sensor: str
    order: list[str]
    steps: list[Step]

    @property
    def ns(self) -> list[int]:
        return [s.n for s in self.steps]

    def m1(self) -> float:
        return first_n([s.gate.passes if s.gate else None for s in self.steps], self.ns)

    def m2(self, n_trials: int) -> float:
        return first_n([s.direction(n_trials) for s in self.steps], self.ns)

    def right(self) -> np.ndarray:
        return np.array([s.right for s in self.steps], dtype=bool)


def sensor_name(features: tuple[str, ...]) -> str:
    return next((k for k, v in FEATURE_SETS.items() if tuple(v) == tuple(features)), "custom")


def run_curve(engine: Engine, policy: str, order: list[str], gate: bool = True, trials: str = "all") -> Curve:
    """Every step along an order: train on the first k blocks, for k = 1 to all of them."""
    steps = [engine.step(order[:k], gate=gate, trials=trials) for k in range(1, len(order) + 1)]
    return Curve(policy=policy, sensor=sensor_name(engine.features), order=list(order), steps=steps)


def m1_bootstrap(engine: Engine, curves: list[Curve], boot: Boot) -> dict[str, np.ndarray]:
    """For each curve, M1 on each resampled held-out day (the gate run again in full), sharing every fit."""
    rows = resampled_rows(engine.test.groups, boot.gate, boot.seed)
    out = {c.policy: np.full(boot.gate, NEVER) for c in curves}
    for r, test_rows in enumerate(rows):
        for c in curves:
            for k, n in enumerate(c.ns):
                if engine.gate_on(c.order[:k + 1], test_rows, r):
                    out[c.policy][r] = float(n)
                    break
    return out


def _value(v: float) -> Any:
    return "never" if np.isinf(v) else int(v)


@dataclass
class Resamples:
    """The bootstrap draws every curve of one held-out day shares, so sensor sets and policies are paired."""

    idx: np.ndarray  # (draws, trials) trial resamples within each fault (M2)
    blocks: list[str]  # the held-out day's blocks
    counts: np.ndarray  # (draws, blocks) whole-block resamples (M3)
    member: np.ndarray  # (blocks, rows) which held-out rows are in each block


def resamples_for(setup: Setup, boot: Boot) -> Resamples:
    names, counts = block_counts(setup.test.groups, boot.blocks, boot.seed)
    member = np.array([[g == b for g in setup.test.groups] for b in names], dtype=float)
    return Resamples(idx=trial_draws(setup.trials, boot.trials, boot.seed), blocks=names, counts=counts,
                     member=member)


def summarise(engine: Engine, curve: Curve, boot: Boot, m1_draws: np.ndarray | None,
              rs: Resamples) -> dict[str, Any]:
    """Everything printed and saved for one curve, every number labelled."""
    setup = engine.setup
    label = setup.label
    G = len(setup.trials)
    R = curve.right()
    idx = rs.idx
    if G:
        shares = R[:, idx].mean(axis=2)
        share_lo, share_hi = band(shares, axis=1)
        m2_lo, m2_hi = count_interval(m2_draws(R, curve.ns, idx))
    else:
        share_lo = share_hi = np.zeros(len(R))
        m2_lo = m2_hi = NEVER
    m2 = curve.m2(G) if G else NEVER
    gate_run = any(s.gate is not None for s in curve.steps)
    m1 = curve.m1()
    m1_lo, m1_hi = count_interval(m1_draws) if m1_draws is not None else (m1, m1)
    sizes = rs.member.sum(axis=1)
    steps_out = []
    for k, st in enumerate(curve.steps):
        lo, hi = band(mae_draws(st.err, rs.member, rs.counts), axis=0)
        avg = (rs.member @ st.avg_err).sum(axis=0) / sizes.sum()
        gate = st.gate
        steps_out.append({
            "block": curve.order[k], "n": st.n,
            "gate": None if gate is None else {
                "passes": gate.passes, "route": gate.route, "why": gate.why,
                "p": gate.p, "mae_m": gate.mae, "average_mae_m": gate.average_mae, "label": label},
            "right": int(R[k].sum()), "trials": G,
            "share": {"value": float(R[k].mean()) if G else None,
                      "interval": [float(share_lo[k]), float(share_hi[k])], "label": label},
            "picks": list(st.picks),
            "mae_m": {c: {"value": float(st.err[:, j].mean()), "interval": [float(lo[j]), float(hi[j])],
                          "unit": "m", "label": label} for j, c in enumerate(OUTCOMES)},
            "average_mae_m": {c: {"value": float(avg[j]), "unit": "m", "label": label}
                              for j, c in enumerate(OUTCOMES)},
            "chooser_methods": sorted(st.methods),
        })
    last = steps_out[-1]
    m1_out: dict[str, Any] = {"value": "not run", "interval": ["not run", "not run"], "unit": "clean hits",
                              "label": label}
    if gate_run:
        m1_out = {"value": _value(m1), "interval": [_value(m1_lo), _value(m1_hi)], "unit": "clean hits",
                  "label": label,
                  "interval_from": (f"{boot.gate} resamples of the held-out day's blocks, gate run again"
                                    if m1_draws is not None else "no resamples (point only)")}
    return {
        "policy": curve.policy, "sensor": curve.sensor, "features": list(engine.features), "order": curve.order,
        "label": label, "report_only": True, "steps": steps_out,
        "m1": m1_out,
        "m2": {"value": _value(m2) if G else NO_TRIALS, "interval": [_value(m2_lo), _value(m2_hi)] if G else
               [NO_TRIALS, NO_TRIALS], "unit": "clean hits", "label": label,
               "bar": f"right on at least {needed_right(G)} of {G} held-out trials ({DIRECTION_BAR:.0%}; chance "
                      f"{CHANCE:.0%})", "cap": trial_cap(engine.features, setup.trials),
               "interval_from": f"{boot.trials} resamples of the trials within each fault"},
        "m3_final": {"n": last["n"], "mae_m": last["mae_m"], "average_mae_m": last["average_mae_m"],
                     "interval_from": f"{boot.blocks} resamples of the held-out day's blocks"},
    }


def measure_orders(setup: Setup, sensors: tuple[str, ...], orders: dict[str, list[str]], boot: Boot,
                   gate: bool = True) -> dict[str, Any]:
    """M1 to M3 after every block of every order, for every sensor set, on the same held-out day and trials.
    Returns {"curves": {sensor: {policy: summary}}, "notes": {...}}."""
    t0 = time.perf_counter()
    rs = resamples_for(setup, boot)
    curves_out: dict[str, dict[str, Any]] = {}
    fits = 0
    parts: dict[str, dict[str, float]] = {}
    for sensor in sensors:
        engine = Engine(setup, FEATURE_SETS[sensor])
        curves = [run_curve(engine, policy, order, gate=gate) for policy, order in orders.items()]
        m1d = m1_bootstrap(engine, curves, boot) if gate and boot.gate > 0 else {}
        curves_out[sensor] = {c.policy: summarise(engine, c, boot, m1d.get(c.policy), rs) for c in curves}
        fits += engine.fits
        for part, sec in engine.seconds.items():
            got = parts.setdefault(part, {"seconds": 0.0, "calls": 0})
            got["seconds"] += sec
            got["calls"] += engine.calls[part]
    methods = sorted({m for s in curves_out.values() for c in s.values() for st in c["steps"]
                      for m in st["chooser_methods"]})
    notes = {
        "label": setup.label, "report_only": True, "training_day": setup.sessions[0],
        "held_out_day": setup.sessions[1], "held_out_rows": int(setup.test.n), "trials": len(setup.trials),
        "trial_conditions": sorted({t.condition for t in setup.trials}),
        "gate": next((st["gate"]["route"] for s in curves_out.values() for c in s.values() for st in c["steps"]
                      if st["gate"]), "not run"),
        "shuffles": setup.shuffles, "chooser": CHOOSER,
        "chooser_method": methods or [NO_SKELETON],
        "stand_in": "none: model.fix.search ran on the table itself",
        "bootstrap": {"trials": boot.trials, "blocks": boot.blocks, "gate": boot.gate, "seed": boot.seed},
        "interval_level": INTERVAL, "fits": fits, "seconds": round(time.perf_counter() - t0, 1),
        "parts": {k: {"seconds": round(v["seconds"], 1), "calls": int(v["calls"])} for k, v in parts.items()},
    }
    return {"curves": curves_out, "notes": notes}


# ---- text ---------------------------------------------------------------------------------------------------

def fmt_count(v: Any) -> str:
    return "never" if v in ("never", None) else str(v)


ZERO_WIDTH = "zero width"  # every resample gave the same count: a statement about the resamples, not certainty
ZERO_WIDTH_NOTE = ("an interval marked zero width (* in the tables) means every resample gave the same value; it "
                   "resamples only what was played (the held-out day's trials or blocks, never the training day), so "
                   "for one player it is not certainty")


def fmt_interval(iv: list[Any], short: bool = False) -> str:
    """lo to hi; a zero-width interval says so (short: a trailing * for the tables, explained in the notes)."""
    lo, hi = fmt_count(iv[0]), fmt_count(iv[1])
    if lo != hi:
        return f"{lo} to {hi}"
    return f"{lo} to {hi}*" if short else f"{lo} to {hi}, {ZERO_WIDTH}"


def render_curve(s: dict[str, Any]) -> list[str]:
    """One curve's steps and its M1, M2 and M3 as text lines."""
    lines = [f"  policy: {s['policy']}   sensors: {s['sensor']} ({len(s['features'])} features)   "
             f"order: {' '.join(s['order'])}"]
    lines.append("   blk  block          n  gate  p height  p sideways   right [90%]          "
                 "MAE height m [90%]   MAE sideways m [90%]")
    for k, st in enumerate(s["steps"], start=1):
        g = st["gate"]
        if g is None:
            gate, ph, px = "  -", "  -", "  -"
        else:
            gate = "pass" if g["passes"] else "fail"
            ph, px = (f"{g['p'][c]:.3f}" if g["p"][c] is not None else "none" for c in OUTCOMES)
        sh = st["share"]
        lo, hi = f"{sh['interval'][0]:.2f}", f"{sh['interval'][1]:.2f}"
        right = (f"{st['right']:2d}/{st['trials']} [{lo}-{hi}]{'*' if lo == hi else ''}"
                 if st["trials"] else "no trials")
        h, x = (st["mae_m"][c] for c in OUTCOMES)
        lines.append(f"   {k:3d}  {st['block']:<10s} {st['n']:4d}  {gate}  {ph:>8s}  {px:>10s}   {right:<19s}  "
                     f"{h['value']:.3f} [{h['interval'][0]:.3f}-{h['interval'][1]:.3f}]  "
                     f"{x['value']:.3f} [{x['interval'][0]:.3f}-{x['interval'][1]:.3f}]")
    m1, m2, m3 = s["m1"], s["m2"], s["m3_final"]
    lines.append(f"   M1 hits to gate:      {fmt_count(m1['value'])} (90% interval {fmt_interval(m1['interval'])}) "
                 f"{m1['label']}")
    cap = "" if m2["cap"] >= DIRECTION_BAR else (f"; never by construction: these sensors can't name the fix for "
                                                  f"{1 - m2['cap']:.0%} of the trials")
    lines.append(f"   M2 hits to direction: {fmt_count(m2['value'])} (90% interval {fmt_interval(m2['interval'])}) "
                 f"{m2['label']}; bar: {m2['bar']}{cap}")
    h, x = (m3["mae_m"][c] for c in OUTCOMES)
    ah, ax = (m3["average_mae_m"][c] for c in OUTCOMES)
    lines.append(f"   M3 at {m3['n']} hits: {OUTCOME_NAMES['wall_y_m']} {h['value']:.3f} m "
                 f"({h['interval'][0]:.3f} to {h['interval'][1]:.3f}), {OUTCOME_NAMES['wall_x_m']} {x['value']:.3f} m "
                 f"({x['interval'][0]:.3f} to {x['interval'][1]:.3f}); predict-the-average {ah['value']:.3f} m and "
                 f"{ax['value']:.3f} m {h['label']}")
    return lines


def render_notes(notes: dict[str, Any]) -> list[str]:
    return [
        f"  label {notes['label']}, report_only true. Training day {notes['training_day']}, held-out day "
        f"{notes['held_out_day']} ({notes['held_out_rows']} clean drives, {notes['trials']} fault trials of 5 balls: "
        f"{', '.join(notes['trial_conditions']) or 'none'}).",
        f"  gate: {notes['gate']}, {notes['shuffles']} shuffles. chooser: {notes['chooser']} "
        f"({'; '.join(notes['chooser_method'])}); stand-in: {notes['stand_in']}.",
        f"  intervals: 90%, from {notes['bootstrap']['trials']} trial resamples (M2), {notes['bootstrap']['blocks']} "
        f"block resamples (M3) and {notes['bootstrap']['gate']} gate reruns on resampled held-out days (M1); the hits "
        f"played are held fixed. {notes['fits']} fits in {notes['seconds']} s.",
        f"  {ZERO_WIDTH_NOTE}.",
    ]


def render(result: dict[str, Any], title: str) -> str:
    lines = [title, *render_notes(result["notes"])]
    for by_policy in result["curves"].values():
        for s in by_policy.values():
            lines.append("")
            lines.extend(render_curve(s))
    return "\n".join(fit(lines))


# ---- inputs -------------------------------------------------------------------------------------------------

def synthetic_setup(seed: int = 0, sim_player: int | None = None, world: str = "standard",
                    per_block: int = simulate.PER_BLOCK, shuffles: int | None = None) -> Setup:
    """model/synthetic.py's session and its held-out twin, or one simulated player's two days. MOCK."""
    if sim_player is None:
        train, test = simulate.synthetic_days(seed, per_block)
    else:
        _, train, test = simulate.player_days(sim_player, seed, world, per_block)
    kw = {} if shuffles is None else {"shuffles": shuffles}
    return make_setup(train, test, **kw)


def session_setup(session: str, test_session: str | None, shuffles: int | None = None) -> Setup:
    """A real training day and held-out day, read through coach.hits.load_table. MEASURED."""
    if not test_session:
        raise PlanError("M1 to M3 need a held-out day: the gate only opens on swings from another session "
                        "(docs/showcase/TRIAL_RULES.md). Give --test-session, for example "
                        "--session 2026-12-05-data1 --test-session 2026-12-06-data2")
    train, test = load_session(session), load_session(test_session)
    kw = {} if shuffles is None else {"shuffles": shuffles}
    return make_setup(train, test, sessions_dir=skeleton_folder(test), **kw)


def add_input_args(ap: argparse.ArgumentParser) -> None:
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--session", help="the training day: a processed session with a hits.parquet")
    src.add_argument("--synthetic", action="store_true", help="model/synthetic.py's session (MOCK)")
    ap.add_argument("--test-session", help="the held-out day (another session) for --session")
    ap.add_argument("--seed", type=int, default=0, help="synthetic seed (the held-out day uses seed + 1)")
    ap.add_argument("--sim-player", type=int, default=None,
                    help="with --synthetic: a player from onboarding/simulate.py instead (MOCK)")
    ap.add_argument("--world", choices=simulate.WORLDS, default="standard", help="with --sim-player")
    ap.add_argument("--features", choices=SENSOR_CHOICES, default="both", help="sensor set (default both)")
    ap.add_argument("--shuffles", type=int, default=None, help="shuffles in the gate's test (default 1000)")
    ap.add_argument("--boot-gate", type=int, default=Boot.gate, help="gate reruns for M1's interval")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help="also write the report as JSON (default folder data/processed/frontier/onboarding/)")


def setup_from_args(args: argparse.Namespace) -> Setup:
    if args.sim_player is not None and not args.synthetic:
        raise PlanError("--sim-player needs --synthetic")
    if args.synthetic:
        return synthetic_setup(args.seed, args.sim_player, args.world, shuffles=args.shuffles)
    return session_setup(args.session, args.test_session, args.shuffles)


def save(args: argparse.Namespace, command: str, report: dict[str, Any]) -> str | None:
    if args.json is None:
        return None
    path = default_report(command) if args.json == "" else args.json
    return str(write_json(path, report))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m onboarding.metrics", description=__doc__.splitlines()[0])
    add_input_args(ap)
    args = ap.parse_args(argv)
    try:
        setup = setup_from_args(args)
        boot = Boot(gate=args.boot_gate)
        result = measure_orders(setup, sensors_for(args.features), {AS_PLAYED: setup.blocks}, boot)
    except (PlanError, OnboardingIOError, ValueError) as exc:
        print(f"onboarding.metrics: {exc}", file=sys.stderr)
        return 2
    title = (f"ONBOARDING METRICS ({setup.label}, report only): M1 hits to gate, M2 hits to direction, M3 held-out "
             "error, after every block as played")
    print(render(result, title))
    report = {"command": "metrics", "label": setup.label, "report_only": True, **result}
    try:
        path = save(args, "metrics", report)
    except OnboardingIOError as exc:
        print(f"onboarding.metrics: {exc}", file=sys.stderr)
        return 2
    if path:
        print(f"\nJSON report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
