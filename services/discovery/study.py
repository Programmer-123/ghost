"""One simulated two-day study from start to finish, for validate and the tests. All MOCK. Owner: aryan.

Day 1: scripted proposers take turns in random order; each proposal goes through the same tools, registry
and gate as a live run. Then the registry is frozen. Day 2 is only simulated if something survived stage 1.
The result says, for every proposal, what it really was and what the gate did with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from discovery import proposers, simulate
from discovery.gate import Gate, GateParams, close_without_survivors, confirm
from discovery.registry import Registry
from discovery.sandbox import Limits, SandboxRunner, ScriptedRunner
from discovery.tools import DiscoveryTools


@dataclass
class StudyResult:
    """What happened in one simulated study. Every number in it is MOCK."""
    seed: int
    rows: list[dict[str, Any]] = field(default_factory=list)   # one per proposal: role, truth, status, admitted
    head: str = ""
    label: str = "MOCK"

    def count(self, **want: Any) -> int:
        return sum(all(r.get(k) == v for k, v in want.items()) for r in self.rows)

    @property
    def false_admission(self) -> bool:
        """True when stage 2 admitted at least one instrument that carries nothing real."""
        return self.count(truth="null", admitted=True) > 0

    def admitted(self, role: str) -> bool:
        return self.count(role=role, admitted=True) > 0


def stage_one(seed: int, folder: Path, roles: Sequence[str] = proposers.MIX, level: int = 1,
              config: simulate.SimConfig = simulate.SimConfig(), sandbox: bool = False, shuffle: bool = True,
              drift_check: bool = False, limits: Limits = Limits(), durable: bool = False,
              name: str | None = None) -> tuple[Registry, Any, StudyResult]:
    """Day 1 of a made-up study: every scripted proposal goes through the tools, the registry and the gate.
    Returns (the registry, still open, the runner, the result so far)."""
    day1, outcomes1 = simulate.simulate_day(seed, 1, config)
    params = GateParams(discovery_session=day1.session, horizon=max(len(roles), 1))
    registry = Registry.create(Path(folder) / (name or f"study-{int(seed)}.jsonl"), params.as_params("MOCK"),
                               durable=durable)
    runner = SandboxRunner(limits) if sandbox else ScriptedRunner(limits=limits)
    gate = Gate(registry, day1, outcomes1, runner, drift_check=drift_check)
    tools = DiscoveryTools(day1, registry, gate, runner, budget=len(roles), proposer="scripted")
    rng = np.random.default_rng([int(seed), 77])
    order = [roles[i] for i in rng.permutation(len(roles))] if shuffle else list(roles)
    bench = proposers.Bench(day=day1, tools=tools, rng=rng, level=level,
                            peek_registry=registry if level >= 2 else None,
                            peek_outcomes=outcomes1 if level >= 3 else None)
    result = StudyResult(seed=int(seed))
    for turn, role in enumerate(order):
        left = sum(r == "adversary" for r in order[turn + 1:])
        made = proposers.propose(role, bench, left)
        if isinstance(runner, ScriptedRunner):
            runner.add(made.instrument.code, lambda d, spec=made.spec: proposers.spec_values(spec, d))
        ins = made.instrument
        verdict = tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
        bench.book[verdict["proposal"]] = made
        result.rows.append({"proposal": verdict["proposal"], "role": made.role, "truth": made.truth,
                            "kind": made.kind, "name": ins.name, "status": verdict["status"],
                            "reason": verdict["reason"], "admitted": False})
    return registry, runner, result


def stage_two(seed: int, registry: Registry, runner: Any, result: StudyResult,
              config: simulate.SimConfig = simulate.SimConfig(), drift_check: bool = False) -> dict[str, Any]:
    """Freeze, then day 2 of the made-up study (only simulated when something survived stage 1)."""
    result.head = registry.freeze()
    if not registry.survivors():
        return close_without_survivors(registry, f"mock-discovery-{int(seed)}-day2")
    day2, outcomes2 = simulate.simulate_day(seed, 2, config)
    payload = confirm(registry, day2, outcomes2, runner, drift_check=drift_check)
    for row in result.rows:
        row["admitted"] = row["proposal"] in payload["admitted"]
    return payload


def run_study(seed: int, folder: Path, roles: Sequence[str] = proposers.MIX, level: int = 1,
              config: simulate.SimConfig = simulate.SimConfig(), sandbox: bool = False, shuffle: bool = True,
              drift_check: bool = False, limits: Limits = Limits()) -> StudyResult:
    """Run one made-up study. `level` is the adversary's strength (see proposers). sandbox=True runs every
    instrument in the real child process instead of through its array formula (slower, same answers)."""
    registry, runner, result = stage_one(seed, folder, roles, level, config, sandbox, shuffle, drift_check, limits)
    stage_two(seed, registry, runner, result, config, drift_check)
    return result
