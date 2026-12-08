"""Made-up days, registries and runners shared by the discovery tests. All MOCK. Owner: aryan."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from discovery import proposers, simulate
from discovery.gate import Gate, GateParams
from discovery.registry import Registry
from discovery.sandbox import ScriptedRunner
from discovery.tools import DiscoveryTools


def run_in_process(code: str, day: Any) -> np.ndarray:
    """Run TRUSTED scripted instrument code (written by proposers.py, never by Claude) in this process, on every
    hit of a day. Only for checking the scripted codes against their array formulas quickly."""
    scope: dict[str, Any] = {"__name__": "instrument"}
    exec(compile(code, "<scripted>", "exec"), scope)
    fn = scope["instrument"]
    swings, watch, sound = day.materialised()
    out = []
    for s, w, a in zip(swings, watch, sound):
        try:
            out.append(float(fn(s, w, a)))
        except Exception:  # noqa: BLE001 - a missing sensor raises nothing here, but be safe
            out.append(float("nan"))
    return np.array(out)


class Setup:
    """One made-up discovery day with its registry, gate, scripted runner and tools."""

    def __init__(self, folder: Path, seed: int = 7, per_block: int = 19, budget: int = 20,
                 config: simulate.SimConfig | None = None) -> None:
        cfg = config or simulate.SimConfig(per_block=per_block)
        self.day, self.outcomes = simulate.simulate_day(seed, 1, cfg)
        self.params = GateParams(discovery_session=self.day.session)
        self.registry = Registry.create(Path(folder) / "registry.jsonl", self.params.as_params("MOCK"),
                                        durable=False)
        self.runner = ScriptedRunner()
        self.gate = Gate(self.registry, self.day, self.outcomes, self.runner)
        self.tools = DiscoveryTools(self.day, self.registry, self.gate, self.runner, budget=budget,
                                    proposer="test")
        self.bench = proposers.Bench(day=self.day, tools=self.tools, rng=np.random.default_rng(seed))

    def scripted(self, role: str, turns_left: int = 0) -> proposers.Scripted:
        """A scripted proposal whose fast formula is registered with the runner."""
        made = proposers.propose(role, self.bench, turns_left)
        self.runner.add(made.instrument.code, lambda d, spec=made.spec: proposers.spec_values(spec, d))
        return made

    def propose(self, role: str) -> dict[str, Any]:
        made = self.scripted(role)
        ins = made.instrument
        verdict = self.tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
        self.bench.book[verdict["proposal"]] = made
        return verdict


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


@pytest.fixture(scope="session")
def small_day() -> tuple[Any, Any]:
    """A made-up day of 40 hits (4 per block), arrays built. MOCK."""
    day, outcomes = simulate.simulate_day(4, 1, simulate.SimConfig(per_block=4))
    day.materialised()
    return day, outcomes
