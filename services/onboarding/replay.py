"""Offline replay: deal a recorded session's blocks in each policy's order and score M1 to M3 after every block. Owner: aryan.

The training day's blocks are cards. Each of the four policies (onboarding/policies.py: fixed, random, D-optimal,
decision-focused) deals them in its own order, the warm-up first and every other card once and whole, seeing
only the cards already dealt. After every card the model trains on the cards dealt so far and is scored on the
held-out day exactly as onboarding/metrics.py scores the order as played: M1 (the repo's gate), M2 (the repo's
fix chooser on the held-out fault trials) and M3 (held-out error), each with its interval.

CONFOUND, printed with every result: a replay cannot undo the order the hits were really played in. A card
dealt second still holds hits played wherever they fell in the real session, with that moment's warm-up,
fatigue and learning attached. A replay compares orders on the same hits; only a session played in the
policy's order can show what the order itself would change.

    python -m onboarding.replay --session NAME --test-session NAME [--features camera|watch|both|all] [--json [PATH]]
    python -m onboarding.replay --synthetic [--seed N | --sim-player K --world standard] [--json [PATH]]
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from onboarding.bayes import MC
from onboarding.boot import Boot
from onboarding.engine import Setup
from onboarding.io import OnboardingIOError
from onboarding.metrics import (
    add_input_args, fmt_count, fmt_interval, measure_orders, render_curve, render_notes, save, sensors_for,
    setup_from_args,
)
from onboarding import ladder as sensor_ladder
from onboarding.plan import CONFOUND, PlanError
from onboarding.policies import POLICIES, Deal, Planner, cards_from, deal_all


def deal_record(d: Deal) -> dict[str, Any]:
    return {"policy": d.policy, "order": d.order,
            "choices": [{"step": c.step, "chosen": c.chosen, "runner_up": c.runner_up, "unit": c.unit,
                         "scores": {k: round(float(v), 4) for k, v in c.scores.items()}, "detail": c.detail}
                        for c in d.choices]}


def replay(setup: Setup, sensors: tuple[str, ...] = ("both",), boot: Boot = Boot(), seed: int = 0,
           mc: MC = MC(), policies: tuple[str, ...] = POLICIES) -> dict[str, Any]:
    """Deal the training day's blocks in each policy's order and score every order after every block."""
    t0 = time.perf_counter()
    cards = cards_from(setup.train)
    planner = Planner(target=setup.target, mc=mc)
    deals = deal_all(cards, planner, seed, policies)
    t_deal = time.perf_counter() - t0
    result = measure_orders(setup, sensors, {p: d.order for p, d in deals.items()}, boot)
    result["deals"] = {p: deal_record(d) for p, d in deals.items()}
    result["confound"] = CONFOUND
    result["notes"]["policy_seed"] = int(seed)
    result["notes"]["deal_seconds"] = round(t_deal, 1)
    result["notes"]["seconds_total"] = round(time.perf_counter() - t0, 1)
    return result


def render_summary(by_policy: dict[str, dict[str, Any]], sensor: str) -> list[str]:
    """The four policies side by side for one sensor set."""
    lines = [f"  FOUR POLICIES, sensors: {sensor}. M1 and M2 in clean hits, M3 at the full session in metres; "
             "90% intervals in brackets.",
             f"   {'policy':<17s} {'M1 hits to gate':<22s} {'M2 hits to direction':<24s} {'M3 wall height':<24s} "
             f"{'M3 wall sideways':<24s} order"]
    for policy, s in by_policy.items():
        m1, m2, m3 = s["m1"], s["m2"], s["m3_final"]
        h, x = m3["mae_m"]["wall_y_m"], m3["mae_m"]["wall_x_m"]
        lines.append(
            f"   {policy:<17s} {fmt_count(m1['value']) + ' (' + fmt_interval(m1['interval']) + ')':<22s} "
            f"{fmt_count(m2['value']) + ' (' + fmt_interval(m2['interval']) + ')':<24s} "
            f"{h['value']:.3f} ({h['interval'][0]:.3f}-{h['interval'][1]:.3f}){'':<5s}"
            f"{x['value']:.3f} ({x['interval'][0]:.3f}-{x['interval'][1]:.3f}){'':<5s}{' '.join(s['order'])}")
    return lines


def render_deals(deals: dict[str, dict[str, Any]]) -> list[str]:
    lines = ["  HOW THE ADAPTIVE POLICIES CHOSE (one card ahead, from the cards already dealt):"]
    for policy, d in deals.items():
        if not d["choices"]:
            continue
        for c in d["choices"]:
            ent = c["detail"].get("entropy_now_bits")
            extra = ""
            if ent is not None:
                extra = f"; decision entropy now {sum(ent.values()):.3f} bits"
                if c["detail"].get("certain"):
                    extra += " (every draw agrees on every fault's best fix, so every card scores 0)"
            runner = (f", runner-up {c['runner_up']} ({c['scores'][c['runner_up']]:.3f})" if c["runner_up"] else "")
            lines.append(f"   {policy:<17s} card {c['step']:2d}: {c['chosen']} ({c['scores'][c['chosen']]:.3f} "
                         f"{c['unit']}){runner}{extra}")
    return lines


def render(result: dict[str, Any], label: str) -> str:
    lines = [f"ONBOARDING REPLAY ({label}, report only): four policies deal the training day's blocks; M1 to M3 "
             "after every block.", f"  {CONFOUND}", *render_notes(result["notes"])]
    for sensor, by_policy in result["curves"].items():
        lines.append("")
        lines.extend(render_summary(by_policy, sensor))
        lines.append(f"   {CONFOUND}")
        for s in by_policy.values():
            lines.append("")
            lines.extend(render_curve(s))
    lines.append("")
    lines.extend(render_deals(result["deals"]))
    for policy, lad in result["ladders"].items():
        lines.append("")
        lines.extend(sensor_ladder.render(lad, policy))
    lines.append("")
    lines.append(f"  {CONFOUND}")
    lines.append(f"  replay took {result['notes']['seconds_total']} s (dealing {result['notes']['deal_seconds']} s).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m onboarding.replay", description=__doc__.splitlines()[0])
    add_input_args(ap)
    ap.add_argument("--policy-seed", type=int, default=0, help="seed of the random policy and the Monte Carlo")
    args = ap.parse_args(argv)
    try:
        setup = setup_from_args(args)
        result = replay(setup, sensors_for(args.features), Boot(gate=args.boot_gate), seed=args.policy_seed)
    except (PlanError, OnboardingIOError, ValueError) as exc:
        print(f"onboarding.replay: {exc}", file=sys.stderr)
        return 2
    print(render(result, setup.label))
    report = {"command": "replay", "label": setup.label, "report_only": True, **result}
    try:
        path = save(args, "replay", report)
    except OnboardingIOError as exc:
        print(f"onboarding.replay: {exc}", file=sys.stderr)
        return 2
    if path:
        print(f"\nJSON report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
