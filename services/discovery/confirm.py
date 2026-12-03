"""Stage 2 from the command line: freeze the registry, then confirm on a day stage 1 never saw. Owner: aryan.

    python -m discovery.confirm --session 2026-12-06-data2
    python -m discovery.confirm --mock                  # day 2 of the made-up study that run --mock started

Order of events, which is the point of this command:
  1. the registry is verified (pass --expect HASH to check it against a hash you wrote down);
  2. it is frozen and the freeze's hash is printed. Write it down;
  3. only then is the confirmation day read, and only if stage 1 let something through;
  4. every survivor gets the same statistic, one-sided in the direction stage 1 saw, Holm at 0.05;
  5. the one confirmation record is appended. A study is confirmed once: running this again only reprints.
Report only: an admitted instrument changes nothing in the coach, the trials or the model.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from discovery import io as dio
from discovery.errors import DiscoveryError
from discovery.gate import close_without_survivors, confirm
from discovery.registry import Registry
from discovery.sandbox import SandboxRunner


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _mock_seed(registry: Registry) -> int:
    name = str(registry.params.get("discovery_session", ""))
    try:
        return int(name.split("-")[2])
    except (IndexError, ValueError):
        raise DiscoveryError(f"{registry.path} is not a made-up study (its discovery day is {name}): "
                             "run confirm with --session, not --mock") from None


def run_confirm(out: Path, session: str | None, mock: bool, expect: str | None, with_sound: bool,
                say: Any = print) -> dict[str, Any]:
    """Everything the command does. `say` prints the lines that must appear before the next step happens."""
    registry = Registry.open(out / "registry.jsonl", durable=True, expected_head=None)
    if registry.confirmation is not None:
        say(f"This study was already confirmed on {registry.confirmation['session']}: nothing is computed again.")
        return registry.confirmation
    if expect is not None:
        registry.verify(expected_head=expect)
    for ticket in registry.pending():
        raise DiscoveryError(f"proposal {ticket.proposal} was logged but never evaluated. Run "
                             "python -m discovery.run once more on the discovery day (a budget of 1 will do)")
    discovery_day = str(registry.params.get("discovery_session"))
    is_mock = str(registry.params.get("label")) == "MOCK"
    if mock != is_mock:
        raise DiscoveryError(f"{registry.path} is a {'made-up' if is_mock else 'real'} study: "
                             f"{'add' if is_mock else 'drop'} --mock")
    if not mock and (not session or session == discovery_day):
        raise DiscoveryError(f"give --session a confirmation day that is not the discovery day ({discovery_day})")
    head = registry.freeze(_now())
    say(f"REGISTRY FROZEN: {len(registry.proposals())} proposals, {len(registry.survivors())} screened in.")
    say(f"last hash: {head}")
    say("Write this hash down now (a commit message will do). The confirmation day has not been read yet.")
    survivors = registry.survivors()
    if not survivors:
        return close_without_survivors(registry, session or "mock day 2", _now())
    if mock:
        from discovery import simulate
        day, outcomes = simulate.simulate_day(_mock_seed(registry), 2)
    else:
        day, outcomes = dio.load_session(str(session), "confirmation", with_sound=with_sound)
    return confirm(registry, day, outcomes, SandboxRunner(), drift_check=True, at=_now())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="the confirmation day, for example 2026-12-06-data2")
    parser.add_argument("--out", type=Path, default=None, help="the folder discovery.run wrote the registry to")
    parser.add_argument("--mock", action="store_true", help="confirm the made-up study (MOCK)")
    parser.add_argument("--expect", help="a last hash you wrote down: the registry must still end in it")
    parser.add_argument("--no-sound", action="store_true", help="do not cut sound snippets from the clips")
    args = parser.parse_args(argv)
    out = (dio.default_out_dir() / ("mock" if args.mock else "")) if args.out is None else args.out
    try:
        payload = run_confirm(out, args.session, args.mock, args.expect, not args.no_sound)
    except DiscoveryError as exc:
        print(f"discovery.confirm: {exc}", file=sys.stderr)
        return 1
    label = payload.get("label") or "PREDICTED"
    print(f"Stage 2 on {payload['session']} [{label}, report only]: Holm at {payload['alpha']}")
    if payload.get("note"):
        print("  " + payload["note"])
    for row in payload["results"]:
        verdict = "ADMITTED" if row["admitted"] else "not admitted"
        detail = row["reason"] or f"p {row['p_value']:.3g} against a bar of {row['holm_bar']:.3g}"
        drift = row.get("p_value_drift_removed")
        flag = ""
        if drift is not None and row["admitted"] and drift > row["holm_bar"]:
            flag = f"  WARNING: with a drift inside each block removed, p is {drift:.3g}: this may be a clock"
        print(f"  {row['proposal']:>2}  {verdict:<12} {row['name']} ({row['outcome']}): {detail} [{label}]{flag}")
    print(f"admitted: {len(payload['admitted'])} of {len(payload['results'])} screened-in instruments")
    report = out / "confirmation.json"
    dio.write_json(report, {**payload, "registry": str(out / 'registry.jsonl'), "report_only": True})
    print(f"report: {report}")
    print("An admitted instrument stays report only until after the showcase.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
