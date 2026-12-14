"""Stage 1 from the command line: Claude proposes instruments on the discovery day. Owner: aryan.

    python -m discovery.run --session 2026-12-05-data1 --budget 12   # ON HOLD: refused, see LIVE_HOLD below
    python -m discovery.run --mock --budget 12          # a made-up day and scripted proposers: no key, all MOCK

Writes the registry (registry.jsonl and registry.jsonl.head) and a run log (run-N.json: tool calls, token
usage, Claude's summary) under --out, by default data/processed/frontier/discovery/ (git-ignored). The first
run fixes the gate's settings in the registry's first record; a later run on the same folder continues the
same registry and the same stream of tests. Report only: nothing the coach, the trials or the model use.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from discovery import io as dio
from discovery.errors import DiscoveryError
from discovery.gate import Gate, GateParams
from discovery.live import DECIDED_BY
from discovery.registry import Registry
from discovery.sandbox import SandboxRunner
from discovery.tools import DiscoveryTools

MOCK_SEED = 20261205

# The live run (Claude proposing on a real day) is refused until the sandbox has an operating-system boundary.
# Reviews on 8 Dec 2026 showed code that passes check_code can reach the os module through numpy's own imports,
# and can then read the contents of files outside the Python installation (docs/frontier/DISCOVERY.md, limit 6).
# Claude-written code must not run where it could read the outcomes, the trial folders or .env.local.
LIVE_HOLD = ("the live run is on hold: an 8 Dec 2026 review showed that an instrument can read files outside the "
             "Python installation through this sandbox (docs/frontier/DISCOVERY.md, limit 6). It stays refused "
             "until the sandbox has an operating-system boundary. --mock still runs.")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_registry(path: Path, session: str, budget: int, label: str) -> Registry:
    """The study's registry: opened and verified when it exists, started (settings fixed) when it does not."""
    if dio.file_size(path) < 0:
        params = GateParams(discovery_session=session, horizon=max(int(budget), 1))
        return Registry.create(path, params.as_params(label), durable=True, at=_now())
    registry = Registry.open(path, durable=True)
    if registry.frozen:
        raise DiscoveryError(f"{path} is frozen: stage 1 of this study is over. Use another --out folder for a "
                             "new study")
    if registry.params.get("discovery_session") != session:
        raise DiscoveryError(f"{path} belongs to the discovery day {registry.params.get('discovery_session')}, "
                             f"not {session}: one registry, one discovery day")
    return registry


def _next_log(out: Path) -> Path:
    n = 1
    while dio.file_size(out / f"run-{n}.json") >= 0:
        n += 1
    return out / f"run-{n}.json"


def run_mock(out: Path, budget: int, seed: int) -> dict[str, Any]:
    """Stage 1 on a made-up day with scripted proposers, every instrument through the real sandbox."""
    from discovery import proposers, study

    roles = list(proposers.MIX)[:min(max(budget, 1), len(proposers.MIX))]
    registry, _, result = study.stage_one(seed, out, roles=roles, sandbox=True, durable=True,
                                          drift_check=True, name="registry.jsonl")
    return {"label": "MOCK", "report_only": True, "session": registry.params["discovery_session"],
            "seed": seed, "proposals": result.rows, "registry": str(registry.path), "last_hash": registry.head}


def run_real(session: str, out: Path, budget: int, with_sound: bool, client: Any | None = None) -> dict[str, Any]:
    """Stage 1 on a real session with Claude proposing. Refused while LIVE_HOLD stands."""
    if LIVE_HOLD:
        raise DiscoveryError(LIVE_HOLD)
    from discovery.live import run_live

    day, outcomes = dio.load_session(session, "discovery", with_sound=with_sound)
    registry = open_registry(out / "registry.jsonl", day.session, budget, day.label)
    runner = SandboxRunner()
    gate = Gate(registry, day, outcomes, runner, drift_check=True, describe=True)
    for ticket in registry.pending():        # a run that stopped between logging and evaluating
        gate.evaluate(ticket, _now())
    tools = DiscoveryTools(day, registry, gate, runner, budget=budget, proposer="claude", clock=_now)
    log = run_live(tools, client)
    log.update(registry=str(registry.path), last_hash=registry.verify(), notes=list(day.notes),
               proposals=tools.registry_summary()["proposals"], written_at=_now())
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="the discovery day, for example 2026-12-05-data1")
    parser.add_argument("--budget", type=int, default=12, help="how many proposals this run may log (default 12)")
    parser.add_argument("--out", type=Path, default=None, help="folder for the registry and the run log")
    parser.add_argument("--mock", action="store_true", help="a made-up day with scripted proposers (MOCK, no key)")
    parser.add_argument("--seed", type=int, default=MOCK_SEED, help="seed of the made-up day (--mock only)")
    parser.add_argument("--no-sound", action="store_true", help="do not cut sound snippets from the clips")
    args = parser.parse_args(argv)
    if args.budget < 1:
        parser.error("--budget must be at least 1")
    if not args.mock and not args.session:
        parser.error("give --session (the discovery day) or --mock")
    if not args.mock:
        print(f"discovery.run: {LIVE_HOLD}", file=sys.stderr)
        return 2
    out = (dio.default_out_dir() / ("mock" if args.mock else "")) if args.out is None else args.out
    try:
        log = run_mock(out, args.budget, args.seed) if args.mock else \
            run_real(args.session, out, args.budget, not args.no_sound)
    except (DiscoveryError, RuntimeError) as exc:
        print(f"discovery.run: {exc}", file=sys.stderr)
        return 1
    path = _next_log(out)
    dio.write_json(path, log)
    label = log["label"]
    print(f"Stage 1 on {log['session']} [{label}, report only]")
    who = DECIDED_BY if not args.mock else "Scripted proposers (MOCK) proposed; the gate's statistics decided."
    print(textwrap.fill(who, width=118, initial_indent="  ", subsequent_indent="  "))
    for row in log["proposals"]:
        why = f": {row['reason']}" if row.get("reason") else ""
        print(f"  {row['proposal']:>2}  {row['status']:<17} {row['name']}{why}")
    if log.get("usage"):
        print("  tokens: " + ", ".join(f"{k} {v}" for k, v in sorted(log["usage"].items())))
    if log.get("summary_withheld"):
        print("  Claude's summary quoted numbers no tool returned, so it is withheld; the run log keeps it under "
              "withheld_summary with those numbers.")
    print(f"registry: {log['registry']}")
    print(f"run log:  {path}")
    print("screened_in is a screen, not a discovery. Next, after the confirmation day is recorded:")
    print("  python -m discovery.confirm --session <confirmation day>" + (" --mock" if args.mock else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
