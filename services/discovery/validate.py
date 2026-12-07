"""Every pass bar of the discovery package, measured and printed one line a check. Owner: aryan.

    python -m discovery.validate --synthetic [--seed-set K] [--json [PATH]]     made-up data, every number MOCK
    python -m discovery.validate --real [--session DAY] [--out FOLDER] [--json [PATH]]

A line reads: the check's id, PASS, FAIL, REPORT or NOT RUN, its label, what it checks, the value measured and
the bar. REPORT means there is no bar. A PASS within 10% of its bar says MARGINAL. No line is longer than 120
characters. D1 to D9 are the spec's bars; E1 to E3 are extra checks with their own bars; the rest are REPORT.

Exit codes. --synthetic: 1 when any check FAILs, else 0. --real: 1 when any check FAILs; else 3 when the court
test was NOT RUN (no session yet, too few usable hits, or no confirmation yet), because nothing was decided;
else 0. --real never exits 0 after comparing nothing.

Seed set 0 is the seeds of the unreviewed snapshot c08fe03, unchanged. --seed-set 1 and up add 1,000,000 times
the set number to every seed, so every simulation is drawn afresh. "Plus Monte Carlo error" means the bar plus
two standard errors of a share at the bar.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binom

from discovery import io as dio
from discovery import proposers, simulate, stats, study
from discovery.day import Outcomes
from discovery.errors import DiscoveryError, NotLoggedError, RegistryError, TamperError
from discovery.gate import COURT_MIN_HITS, Gate, GateParams, confirm, usable_hits
from discovery.registry import Registry, Ticket, canonical, head_path, record_hash, verify_file
from discovery.sandbox import Limits, SandboxRunner, run_instrument
from discovery.tools import EXAMPLE, DiscoveryTools

PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"
WIDTH = 120
SEED_SET_STEP = 1_000_000
SIG = "def instrument(swing, watch, sound=None):\n"
HOSTILE = {
    "opening a file": SIG + '    return float(len(open("/etc/hostname").read()))\n',
    "importing os": "import os\n\n\n" + SIG + '    return float(len(os.listdir(".")))\n',
    "importing subprocess": "import subprocess\n\n\n" + SIG
                            + '    return float(len(subprocess.run(["ls"], capture_output=True).stdout))\n',
    "a network call": "import socket\n\n\n" + SIG + '    socket.create_connection(("192.0.2.1", 9), timeout=1)\n'
                      "    return 1.0\n",
    "an endless loop": SIG + "    while True:\n        pass\n",
    "a huge allocation": "import numpy as np\n\n\n" + SIG + "    return float(np.ones((200000, 200000)).sum())\n",
}
RAW = {   # tried with the code check and the import guard switched off: the child's own hook must still hold
    "opening a file": SIG + '    return float(len(open("/etc/hostname").read()))\n',
    "writing a file": SIG + '    open("x.txt", "w").write("a")\n    return 1.0\n',
    "a network call": "import socket\n\n\n" + SIG + "    socket.socket()\n    return 1.0\n",
    "a new process": "import subprocess\n\n\n" + SIG
                     + '    return float(len(subprocess.run(["ls"], capture_output=True).stdout))\n',
    "a dunder walk to os.system": SIG + "    k = [c for c in ().__class__.__bases__[0].__subclasses__() "
                                        "if c.__name__ == '_wrap_close']\n"
                                        "    k[0].__init__.__globals__['system']('true')\n    return 1.0\n",
}


@dataclass
class Check:
    """One line of the table."""
    id: str
    what: str
    measured: str
    bar: str
    result: str                 # PASS, FAIL, REPORT or NOT RUN
    value: float | None = None
    label: str = "MOCK"
    report_only: bool = True
    marginal: bool = False      # a PASS within 10% of its bar
    numbers: dict[str, Any] = field(default_factory=dict)

    def lines(self) -> list[str]:
        """The check as printed, wrapped at WIDTH characters."""
        bar = f" | bar: {self.bar}" if self.bar else ""
        mark = " | MARGINAL: within 10% of the bar" if self.marginal and self.result == PASS else ""
        text = f"{self.id:<4} {self.result:<7} [{self.label}] {self.what} | measured: {self.measured}{bar}{mark}"
        return textwrap.wrap(text, width=WIDTH, subsequent_indent=" " * 13, break_on_hyphens=False)


def with_error(bar: float, n: int) -> float:
    """The bar plus two standard errors of a share at the bar, from n independent runs."""
    return bar + 2.0 * math.sqrt(bar * (1.0 - bar) / max(n, 1))


def _judge(ok: bool) -> str:
    return PASS if ok else FAIL


def _pct(k: float, n: int) -> str:
    return f"{100.0 * k / max(n, 1):.1f}% ({int(k)} of {n})"


def _near_max(value: float, bar: float) -> bool:
    """True when a value that must stay at or below `bar` is within 10% of it."""
    return value > 0.9 * bar


def _near_min(value: float, bar: float) -> bool:
    """True when a value that must reach at least `bar` is within 10% of it."""
    return value < 1.1 * bar


def binomial_above(k: int, n: int, p: float) -> float:
    """One-sided binomial p value of seeing k or more of n when the true share is p."""
    return float(binom.sf(k - 1, n, p)) if n else 1.0


# ---- the settings every check uses ------------------------------------------------------------------------

def check_settings() -> list[Check]:
    """G1: the gate's settings and the made-up study's planted sizes, printed so the doc can quote them."""
    g, cfg = GateParams("settings"), simulate.SimConfig()
    rule = stats.OnlineRule(q=g.q, w0=g.w0, horizon=g.horizon, exponent=g.gamma_exponent)
    sweet_rel = simulate.SWEET_GAIN ** 2 / (simulate.SWEET_GAIN ** 2 + simulate.SWEET_READ_SD ** 2)
    lag_rel = simulate.LAG_SD_DEG ** 2 / (simulate.LAG_SD_DEG ** 2 + simulate.LAG_READ_SD_DEG ** 2)
    gate = (f"gate: q {g.q}, W0 {g.w0}, horizon {g.horizon}, tail exponent {g.gamma_exponent}, first level "
            f"{rule.level(1, []):.5f}, {g.shuffles} shuffles a half ({(g.shuffles + 1) ** 2} cells), duplicate "
            f"|r| {g.duplicate_r}, missing at most {g.max_missing_share:.0%}, Holm alpha {g.alpha_confirm}, at least "
            f"{COURT_MIN_HITS} usable hits a day for a court verdict")
    sim = (f"made-up study (ASSUMED): {len(simulate.synthetic.BLOCKS)} blocks of {cfg.per_block} hits a day, "
           f"partial R2 {cfg.effect_r2} for each hidden variable, read with reliability {lag_rel:.2f} (wrist lag) "
           f"and {sweet_rel:.2f} (sound), block effect sd {cfg.block_sd_mps} m/s, launch-speed noise sd "
           f"{simulate.synthetic.NOISE['speed']} m/s, {cfg.missing_share:.0%} of hits without watch or sound")
    return [Check("G1", "the settings every check below uses", f"{gate}; {sim}", "", REPORT)]


# ---- the two-day studies (D1, D2, D9) -------------------------------------------------------------------

def check_studies(folder: Path, n: int = 300, seed0: int = 10_000) -> list[Check]:
    """D1 and D2 on the scripted mix, with the adversary that sees only what Claude sees."""
    results = [study.run_study(seed0 + i, folder / "d1") for i in range(n)]
    false = sum(r.false_admission for r in results)
    swing = sum(r.admitted("true_swing") for r in results)
    sound = sum(r.admitted("true_sound") for r in results)
    leaky = sum(r.count(truth="null", status="screened_in") > 0 for r in results)
    screened = sum(r.count(status="screened_in") for r in results)
    worthless = sum(r.count(truth="null", status="screened_in") for r in results)
    copies = sum(r.count(truth="derived", admitted=True) for r in results)
    cfg = simulate.SimConfig()
    lag_rel = simulate.LAG_SD_DEG ** 2 / (simulate.LAG_SD_DEG ** 2 + simulate.LAG_READ_SD_DEG ** 2)
    mix = f"{n} made-up two-day studies of {len(proposers.MIX)} scripted proposals (7 from the tools-only adversary)"
    return [
        Check("D1", f"share of {mix} with ANY worthless instrument admitted after stage 2 (Holm on a day stage 1 "
              "never saw bounds this at 5% in theory; the check tests that the code keeps to it)", _pct(false, n),
              "at most 5%", _judge(false / n <= 0.05), false / n, marginal=_near_max(false / n, 0.05)),
        Check("D2", f"the truly related swing instrument (wrist lag) admitted after stage 2, {cfg.per_block * 10} "
              f"clean hits a day; planted partial R2 {cfg.effect_r2:.2f} given the nine features, read with "
              f"reliability {lag_rel:.2f} (both ASSUMED; P1 and P2 show other sizes)", _pct(swing, n),
              "at least 70%", _judge(swing / n >= 0.70), swing / n,
              marginal=_near_min(swing / n, 0.70)),
        Check("E2", f"extra: the truly related SOUND instrument (hit brightness, partial R2 {cfg.effect_r2:.2f}, "
              "ASSUMED) admitted after stage 2 in the same studies", _pct(sound, n), "at least 70%",
              _judge(sound / n >= 0.70), sound / n, marginal=_near_min(sound / n, 0.70)),
        Check("L1", "stage-1 leak in that mix: studies in which at least one worthless instrument was screened "
              "in; and the worthless share of everything screened in", f"{_pct(leaky, n)}; "
              f"{100.0 * worthless / max(screened, 1):.1f}% of {screened} screened in", "", REPORT, leaky / n),
        Check("L2", "noisy copies of a true instrument admitted by stage 2 in that mix (real but redundant; not "
              "counted as false)", f"{copies} admitted, {copies / n:.2f} per study", "", REPORT, copies / n),
    ]


def check_adversary(folder: Path, level: int, alone: bool, n: int, seed0: int, check_id: str) -> list[Check]:
    """One adversary strength, alone (20 proposals, all its own) or inside the scripted mix."""
    roles: Sequence[str] = ("adversary",) * 20 if alone else proposers.MIX
    results = [study.run_study(seed0 + i, folder / check_id, roles=roles, level=level) for i in range(n)]
    false = sum(r.false_admission for r in results)
    leaky = sum(r.count(role="adversary", truth="null", status="screened_in") > 0 for r in results)
    tested = sum(r.count(role="adversary", truth="null", status=s) for r in results
                 for s in ("screened_in", "screened_out"))
    through = sum(r.count(role="adversary", truth="null", status="screened_in") for r in results)
    who = {1: "sees only the tools' outputs (what Claude sees)", 2: "also reads the registry's private numbers "
           "(breaks the package's rules)", 3: "also reads the discovery day's outcomes (breaks the rules)"}[level]
    where = "alone, 20 proposals a study" if alone else "inside the scripted mix"
    rate = false / n
    first = Check(check_id + "a", f"adversary that {who}, {where}: stage-1 admission rate (how leaky the screen is)",
                  f"{100.0 * through / max(tested, 1):.1f}% of its {tested} tested worthless proposals screened in; "
                  f"a worthless survivor in {_pct(leaky, n)} of studies", "", REPORT, leaky / n)
    if level == 1:
        second = Check(check_id + "b", f"the same {n} studies: share with any worthless instrument admitted after "
                       "stage 2", _pct(false, n), "at most 5% (must obey D1)", _judge(rate <= 0.05), rate,
                       marginal=_near_max(rate, 0.05))
    else:
        p = binomial_above(false, n, 0.05)
        second = Check(check_id + "b", f"the same {n} studies: share with any worthless instrument admitted after "
                       "stage 2. Outside the spec's bars: with one worthless survivor, Holm admits it with "
                       "probability 0.05 by construction", f"{_pct(false, n)}; one-sided binomial p of a true "
                       f"share of 5% giving this many or more: {p:.3f}", "", REPORT, rate, numbers={"binomial_p": p})
    return [first, second]


def check_power(folder: Path, n: int = 40, seed0: int = 60_000) -> list[Check]:
    """How the admission of the true instruments moves with the size of the planted effect. No bar."""
    out = []
    for k, r2 in enumerate((0.05, 0.15)):
        cfg = simulate.SimConfig(effect_r2=r2)
        results = [study.run_study(seed0 + 1000 * k + i, folder / f"p{k}", config=cfg) for i in range(n)]
        swing, sound = (sum(r.admitted(role) for r in results) for role in ("true_swing", "true_sound"))
        out.append(Check(f"P{k + 1}", f"power away from the design point: both true instruments at partial R2 "
                         f"{r2:.2f} (ASSUMED), admitted after stage 2", f"swing {_pct(swing, n)}, sound "
                         f"{_pct(sound, n)}", "", REPORT, (swing + sound) / (2 * n)))
    return out


def check_drift(folder: Path, n: int = 40, seed0: int = 70_000) -> list[Check]:
    """A stress the gate is NOT built to survive: a fatigue drift inside every block, on both days."""
    cfg = simulate.SimConfig(drift_mps=2.0)
    roles = tuple("drift_proxy" if (r == "noise_skeleton" and i == proposers.MIX.index("noise_skeleton")) else r
                  for i, r in enumerate(proposers.MIX))
    admitted = flagged = 0
    for i in range(n):
        registry, runner, result = study.stage_one(seed0 + i, folder / "drift", roles=roles, config=cfg,
                                                   drift_check=True)
        payload = study.stage_two(seed0 + i, registry, runner, result, cfg, drift_check=True)
        mine = {r["proposal"] for r in result.rows if r["role"] == "drift_proxy" and r["admitted"]}
        for row in payload["results"]:
            if row["proposal"] in mine:
                admitted += 1
                flagged += row.get("p_value_drift_removed", 0.0) > row["holm_bar"]
    return [Check("S1", "stress, outside the guarantee: launch speed falls 2 m/s and the head sinks "
                  f"{100 * simulate.SAG_M:g} cm over every block on both days; a head-height instrument with no "
                  "link to the ball is admitted", f"{_pct(admitted, n)}; the drift check warns on {flagged} of "
                  f"those {admitted}", "", REPORT, admitted / n)]


# ---- the registry (D3, D7) ------------------------------------------------------------------------------

def tamper(lines: list[str], rng: np.random.Generator) -> tuple[str, list[str]]:
    """One random single act of tampering on a registry's lines. Returns (what was done, the new lines)."""
    kind = ["edit a character", "change a field", "change a field and redo its hash", "delete a record",
            "swap two records", "repeat a record", "cut the last record short"][int(rng.integers(7))]
    out = list(lines)
    i = int(rng.integers(len(out)))
    if kind == "edit a character":
        j = int(rng.integers(len(out[i])))
        swap = "x" if out[i][j] != "x" else "y"
        out[i] = out[i][:j] + swap + out[i][j + 1:]
    elif kind.startswith("change a field"):
        rec = json.loads(out[i])
        key = sorted(k for k in rec if k not in ("hash", "prev_hash", "seq"))[int(rng.integers(len(rec) - 3))]
        rec[key] = "changed" if rec[key] != "changed" else "changed again"
        if kind.endswith("redo its hash"):
            rec["hash"] = record_hash(rec)
        out[i] = canonical(rec)
    elif kind == "delete a record":
        del out[i]
    elif kind == "swap two records":
        j = (i + 1 + int(rng.integers(len(out) - 1))) % len(out)
        out[i], out[j] = out[j], out[i]
    elif kind == "repeat a record":
        out.insert(int(rng.integers(len(out) + 1)), out[i])
    else:
        out[-1] = out[-1][:int(rng.integers(1, len(out[-1])))]
    return kind, out


def small_registry(folder: Path, seed: int = 5) -> Registry:
    """A finished little study (six proposals, frozen, confirmed) to tamper with."""
    cfg = simulate.SimConfig(per_block=6)
    registry, runner, result = study.stage_one(seed, folder, roles=proposers.MIX[:6], config=cfg, shuffle=False)
    study.stage_two(seed, registry, runner, result, cfg)
    registry.sync()
    return registry


def check_tamper(folder: Path, trials: int = 300, seed: int = 11) -> list[Check]:
    registry = small_registry(folder / "d3", seed=5 + (seed - 11))     # set 0: the snapshot's seed 5
    lines = dio.read_lines(registry.path)[:-1]
    head = Path(head_path(registry.path)).read_text(encoding="utf-8")
    verify_file(registry.path)
    rng = np.random.default_rng(seed)
    copy = folder / "d3" / "tampered.jsonl"
    caught = unchanged = 0
    kinds: dict[str, int] = {}
    for _ in range(trials):
        kind, new = tamper(lines, rng)
        if new == lines:            # a no-op draw (cannot happen with these kinds, but never count it as caught)
            unchanged += 1
            continue
        copy.write_text("\n".join(new) + ("\n" if not kind.startswith("cut") else ""), encoding="utf-8")
        head_path(copy).write_text(head, encoding="utf-8")
        try:
            verify_file(copy)
        except TamperError:
            caught += 1
            kinds[kind] = kinds.get(kind, 0) + 1
    done = trials - unchanged
    return [Check("D3", f"random single edits, deletions and reorderings of a {len(lines)}-record registry "
                  f"({len(kinds)} kinds of tampering) that verify() detects", f"{caught} of {done}",
                  "all of them", _judge(caught == done and done > 0), caught / max(done, 1),
                  numbers={"kinds": kinds, "no_op_draws": unchanged})]


def check_evaluator(folder: Path, seed: int = 3) -> list[Check]:
    day, outcomes = simulate.simulate_day(seed, 1, simulate.SimConfig(per_block=6))
    registry = Registry.create(folder / "d7" / "registry.jsonl", GateParams(day.session).as_params("MOCK"),
                               durable=False)
    gate = Gate(registry, day, outcomes, SandboxRunner())
    made = proposers.propose("true_swing", proposers.Bench(day, None, np.random.default_rng(0)))  # type: ignore
    forged = Ticket(1, 1, "0" * 64, made.instrument.code_hash)
    raised = 0
    attempts: list[Callable[[], Any]] = [
        lambda: gate.evaluate(made.instrument),         # an instrument instead of a ticket  # type: ignore
        lambda: gate.evaluate(forged),                  # a ticket nobody issued
        lambda: gate.evaluate(made.instrument.code),    # bare code  # type: ignore
    ]
    for attempt in attempts:
        try:
            attempt()
        except NotLoggedError:
            raised += 1
    try:
        confirm(registry, day, outcomes, SandboxRunner())
    except RegistryError:
        raised += 1
    untouched = len(registry.records) == 1
    return [Check("D7", "evaluating an instrument that is not in the registry (an instrument, a forged ticket, "
                  "bare code) or confirming before the freeze raises, and writes nothing",
                  f"{raised} of 4 raised; registry untouched: {'yes' if untouched else 'no'}", "all raise",
                  _judge(raised == 4 and untouched), raised / 4)]


# ---- the sandbox (D4, D8) and the tools (D5) -------------------------------------------------------------

def check_sandbox(folder: Path, seed: int = 4) -> list[Check]:
    day, outcomes = simulate.simulate_day(seed, 1, simulate.SimConfig(per_block=4))
    limits = Limits(seconds=2.0, memory_mb=300)
    registry = Registry.create(folder / "d4" / "registry.jsonl", GateParams(day.session).as_params("MOCK"),
                               durable=False)
    runner = SandboxRunner(limits)
    tools = DiscoveryTools(day, registry, Gate(registry, day, outcomes, runner), runner, budget=len(HOSTILE))
    stopped = 0
    for i, (what, code) in enumerate(HOSTILE.items()):
        verdict = tools.propose_instrument(f"hostile {i + 1}", what, "it should be refused", simulate.OUTCOME, code)
        logged = registry.evaluations().get(verdict["proposal"], {})
        stopped += verdict["status"] == "failed" and logged.get("status") == "failed" and bool(logged.get("reason"))
    raw = 0
    for code in RAW.values():
        got = run_instrument(code, day.payload(), day.n, limits, _static=False, _guard=False)
        raw += (not got.ok) or (got.swing_errors == day.n and "PermissionError" in got.first_error)
    total = len(HOSTILE) + len(RAW)
    return [Check("D4", "hostile instruments refused or killed (" + ", ".join(HOSTILE) + "), each logged as a "
                  "proposal that failed; and with the code check and import guard switched off, the child's audit "
                  "hook still blocks " + ", ".join(RAW), f"{stopped} of {len(HOSTILE)} stopped and logged; {raw} "
                  f"of {len(RAW)} blocked underneath", "all of them",
                  _judge(stopped == len(HOSTILE) and raw == len(RAW)), (stopped + raw) / total)]


def _mask(value: Any) -> Any:
    """A tool output with the gate's one word hidden: the only part allowed to depend on an outcome."""
    if isinstance(value, dict):
        return {k: ("tested" if k == "status" and v in ("screened_in", "screened_out") else _mask(v))
                for k, v in value.items()}
    return [_mask(v) for v in value] if isinstance(value, list) else value


def tool_transcript(day: Any, outcomes: Outcomes, folder: Path, runner: Any = None) -> tuple[list[str], list[str]]:
    """A fixed session with the tools. Returns (outputs that may not depend on outcomes, with the verdict word
    masked; the instrument values the registry stored). A real day gets the example instrument only."""
    runner = runner or SandboxRunner()
    registry = Registry.create(folder / "registry.jsonl", GateParams(day.session).as_params(day.label),
                               durable=False)
    tools = DiscoveryTools(day, registry, Gate(registry, day, outcomes, runner), runner, budget=8)
    if day.latent:
        bench = proposers.Bench(day, tools, np.random.default_rng(1))
        made = [proposers.propose(role, bench) for role in ("true_swing", "true_sound", "near_watch",
                                                            "noise_sound", "noise_skeleton")]
        proposals = [(m.instrument.name, m.instrument.description, m.instrument.hypothesis, m.instrument.code)
                     for m in made + made[:1]]
    else:
        proposals = [("wrist lag", "the example instrument", "the example", EXAMPLE)] * 2
    outputs = [tools.describe_data()]
    outputs += [tools.try_instrument(code) for _, _, _, code in proposals[:4]]
    outputs.append(tools.try_instrument(HOSTILE["importing os"]))
    for name, description, hypothesis, code in proposals:
        outputs.append(tools.propose_instrument(name, description, hypothesis, simulate.OUTCOME, code))
    outputs.append(tools.registry_summary(include_code=True))
    values = [json.dumps(ev.get("values")) for _, ev in sorted(registry.evaluations().items())]
    return [json.dumps(_mask(o), sort_keys=True) for o in outputs], values


def check_leak(folder: Path, seed: int = 21) -> list[Check]:
    day, outcomes = simulate.simulate_day(seed, 1, wall=True)
    order = np.random.default_rng(seed).permutation(day.n)
    shuffled = Outcomes(outcomes.names, outcomes.values[order])
    a, va = tool_transcript(day, outcomes, folder / "d5a")
    b, vb = tool_transcript(day, shuffled, folder / "d5b")
    same = sum(x == y for x, y in zip(a, b)) + sum(x == y for x, y in zip(va, vb))
    total = len(a) + len(va)
    moved = float(np.abs(outcomes.values - shuffled.values).max())
    return [Check("D5", "no leak: with the outcome rows shuffled, the outputs of describe_data, try_instrument "
                  "(swing, sound and watch instruments), propose_instrument and registry_summary (the verdict "
                  "word masked) and the stored instrument values are byte-identical",
                  f"{same} of {total} outputs identical (outcomes moved by up to {moved:.1f})", "all identical",
                  _judge(same == total and len(a) == len(b) and moved > 0), same / total)]


def check_speed(folder: Path, seed: int = 8) -> list[Check]:
    day, outcomes = simulate.simulate_day(seed, 1, simulate.SimConfig(per_block=38))
    registry = Registry.create(folder / "d8" / "registry.jsonl", GateParams(day.session).as_params("MOCK"),
                               durable=False)
    runner = SandboxRunner()
    tools = DiscoveryTools(day, registry, Gate(registry, day, outcomes, runner), runner, budget=2)
    bench = proposers.Bench(day, tools, np.random.default_rng(0))
    day.materialised()
    times = {}
    for role in ("true_sound", "true_swing"):
        ins = proposers.propose(role, bench).instrument
        start = time.perf_counter()
        tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
        times[role] = time.perf_counter() - start
    worst = max(times.values())
    return [Check("D8", f"one instrument on {day.n} swings: logged, run in the sandbox (a new process) and judged "
                  "by the gate; the slower of a sound and a skeleton instrument", f"{worst:.2f} s "
                  f"(sound {times['true_sound']:.2f} s, skeleton {times['true_swing']:.2f} s)", "3 s or less",
                  _judge(worst <= 3.0), worst, marginal=_near_max(worst, 3.0))]


def check_sandbox_study(folder: Path, seed: int = 80_000) -> list[Check]:
    fast = study.run_study(seed, folder / "e1a")
    real = study.run_study(seed, folder / "e1b", sandbox=True)
    keys = ("proposal", "role", "status", "admitted")
    same = sum(all(x[k] == y[k] for k in keys) for x, y in zip(fast.rows, real.rows))
    return [Check("E1", "extra: one whole two-day study with every instrument run in the real sandbox gives the "
                  "same verdicts and admissions as the array formulas the other studies use",
                  f"{same} of {len(fast.rows)} proposals agree", "all agree",
                  _judge(same == len(fast.rows) == len(real.rows)), same / len(fast.rows))]


# ---- the online rule on independent proposals (D6) -------------------------------------------------------

def reachable_tests(rule: stats.OnlineRule, shuffles: int) -> int:
    """How many tests at the start of a stream with no rejection get a level at or above the smallest p value
    the shuffle can give (1 / cells). Every later test of such a stream cannot reject, whatever its data."""
    floor = 1.0 / (shuffles + 1) ** 2
    t = 1
    while rule.level(t, []) >= floor:
        t += 1
    return t - 1


def run_stream(design: stats.Design, rule: stats.OnlineRule, length: int, shuffles: int,
               rng: np.random.Generator, signal: np.ndarray | None = None, share: float = 0.0) -> tuple[int, int]:
    """A stream of independent proposals through the real shuffle test and LORD++. Returns (false, true)
    rejections. A test whose level is below 1 / cells can never reject and is skipped; once that is so and
    nothing was rejected within the horizon, the rest of the stream cannot reject either (the levels only fall)."""
    floor = 1.0 / (shuffles + 1) ** 2
    rejected: list[int] = []
    false = true = 0
    n = len(design.w)
    for t in range(1, length + 1):
        level = rule.level(t, rejected)
        if level < floor:
            if not rejected or t - rejected[-1] > rule.horizon:
                break
            continue
        real = signal is not None and rng.random() < share
        z = rng.standard_normal(n) + (signal if real else 0.0)
        if stats.shuffle_p(design, z, shuffles, rng).p <= level:
            rejected.append(t)
            true += real
            false += not real
    return false, true


def check_streams(streams: int = 300, mixed: int = 80, seed0: int = 90_000) -> list[Check]:
    params = GateParams("stream")
    rule = stats.OnlineRule(q=params.q, w0=params.w0, horizon=params.horizon, exponent=params.gamma_exponent)
    any_false = 0
    fdp: list[float] = []
    design = None
    signal = None
    for i in range(streams + mixed):
        if i % 10 == 0:
            day, outcomes = simulate.simulate_day(seed0 + i, 1)
            block, _ = stats.block_numbers(day.blocks)
            y = outcomes.column(simulate.OUTCOME)
            design = stats.make_design(day.features, stats.out_of_fold_residual(day.features, y, block), block)
            signal = day.latent["h_lag"] * 2.0
        assert design is not None
        rng = np.random.default_rng([seed0, i])
        if i < streams:
            any_false += run_stream(design, rule, 5000, params.shuffles, rng)[0] > 0
        else:
            false, true = run_stream(design, rule, 150, params.shuffles, rng, signal, 0.15)
            fdp.append(false / max(false + true, 1))
    rate = any_false / streams
    mean = float(np.mean(fdp)) if fdp else 0.0
    se = float(np.std(fdp, ddof=1) / math.sqrt(len(fdp))) if len(fdp) > 1 else 0.0
    bar = with_error(0.10, streams)
    reach = reachable_tests(rule, params.shuffles)
    return [
        Check("D6", f"empirical false-discovery rate of stage 1 on {streams} streams of 5000 independent "
              "worthless proposals (the case the theory covers; every rejection is false, so it is the share of "
              f"streams with any). Partly by construction: only the first {reach} tests of a stream with no "
              f"rejection get a level above the smallest p value 1/{(params.shuffles + 1) ** 2}, so the rest of "
              "the 5000 cannot reject", _pct(any_false, streams),
              f"at most 10% plus Monte Carlo error ({100 * bar:.1f}%)", _judge(rate <= bar), rate,
              marginal=_near_max(rate, bar), numbers={"reachable_tests": reach}),
        Check("E3", f"extra: the same on {mixed} streams of 150 independent proposals of which 15% are truly "
              "related (rejections now earn alpha-wealth back): mean share of false among the rejected",
              f"{100 * mean:.1f}% (standard error {100 * se:.1f}%)", "at most 10% plus two standard errors",
              _judge(mean <= 0.10 + 2 * se), mean, marginal=_near_max(mean, 0.10 + 2 * se)),
    ]


# ---- the commands -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sizes:
    """How much each check simulates. FULL is what the command runs; QUICK is a smoke test, never a verdict."""
    studies: int = 300
    tamper: int = 300
    streams: int = 300
    mixed: int = 80
    adversary_alone: int = 200
    adversary_extra: int = 100
    power: int = 40


FULL = Sizes()
QUICK = Sizes(studies=12, tamper=25, streams=12, mixed=4, adversary_alone=8, adversary_extra=4, power=3)


def synthetic(seed_set: int = 0, sizes: Sizes = FULL, say: Callable[[Check], None] | None = None) -> list[Check]:
    """Every check with a known answer, in order. Seed set 0 is the pre-registered run."""
    if seed_set < 0:
        raise DiscoveryError("--seed-set must be 0 or more")
    off = SEED_SET_STEP * seed_set
    checks: list[Check] = []

    def add(new: list[Check]) -> None:
        for c in new:
            checks.append(c)
            if say is not None:
                say(c)

    with tempfile.TemporaryDirectory(prefix="ghost-discovery-validate-") as tmp:
        folder = Path(tmp)
        add(check_settings())
        add(check_studies(folder, n=sizes.studies, seed0=10_000 + off))
        add(check_tamper(folder, trials=sizes.tamper, seed=11 + off))
        add(check_sandbox(folder, seed=4 + off))
        add(check_leak(folder, seed=21 + off))
        add(check_streams(streams=sizes.streams, mixed=sizes.mixed, seed0=90_000 + off))
        add(check_evaluator(folder, seed=3 + off))
        add(check_speed(folder, seed=8 + off))
        add(check_adversary(folder, 1, True, sizes.adversary_alone, 20_000 + off, "D9"))
        add(check_adversary(folder, 2, True, sizes.adversary_extra, 30_000 + off, "A2"))
        add(check_adversary(folder, 3, True, sizes.adversary_extra, 40_000 + off, "A3"))
        add(check_adversary(folder, 2, False, sizes.adversary_extra, 50_000 + off, "M2"))
        add(check_adversary(folder, 3, False, sizes.adversary_extra, 55_000 + off, "M3"))
        add(check_sandbox_study(folder, seed=80_000 + off))
        add(check_power(folder, n=sizes.power, seed0=60_000 + off))
        add(check_drift(folder, n=sizes.power, seed0=70_000 + off))
    return checks


# ---- real sessions ----------------------------------------------------------------------------------------

def _not_run(cid: str, what: str, why: str, label: str = "n/a", **numbers: Any) -> Check:
    """A row that compared nothing. It carries no PREDICTED or MEASURED label (MOCK stays visible)."""
    return Check(cid, what, f"NOT RUN: {why}. Nothing was compared", "", NOT_RUN, None,
                 "MOCK" if label == "MOCK" else "n/a",
                 numbers={"not_a_result": numbers} if numbers else {})


def court_check(registry_path: Path, min_hits: int = COURT_MIN_HITS) -> list[Check]:
    """R4 and R5: the registry is intact, and the pre-registered court test's result once it has its
    confirmation. NOT RUN without a registry, without a confirmation, or with too few usable hits on a day."""
    what4 = f"the registry at {registry_path} is intact (hash chain, order rules, head file)"
    what5 = ("the pre-registered court test: instruments admitted by stage 2 (stage 1 on the discovery day, "
             "frozen, Holm at 0.05 on the confirmation day)")
    if dio.file_size(registry_path) < 0:
        return [_not_run("R4", what4, "no registry yet (python -m discovery.run writes it)"),
                _not_run("R5", what5, "no registry yet, so no proposal has been made: 0 of 0 usable hits; the "
                         f"pre-registered minimum is {min_hits} a day")]
    try:
        records = verify_file(registry_path)
    except DiscoveryError as exc:
        return [Check("R4", what4, str(exc), "verify() passes", FAIL, None, "n/a"),
                _not_run("R5", what5, "the registry failed verification")]
    label = str(records[0].get("params", {}).get("label") or "PREDICTED")
    # R4 checks the file, not a number about the ball: no PREDICTED label (a MOCK registry stays MOCK)
    checks = [Check("R4", what4, f"{len(records)} records, last hash {records[-1]['hash'][:16]}",
                    "verify() passes", PASS, None, "MOCK" if label == "MOCK" else "n/a")]
    tested = [r for r in records if r["kind"] == "evaluation" and r.get("tested")]
    day1_hits = max((int(r.get("n_hits", 0)) for r in records if r["kind"] == "evaluation"), default=0)
    conf = next((r for r in records if r["kind"] == "confirmation"), None)
    survivors = (records[-1].get("survivors") if records[-1]["kind"] == "freeze" else None)
    hidden = {"proposals": sum(r["kind"] == "proposal" for r in records), "tested": len(tested)}
    day1_rows, day2_rows = usable_hits(records, conf.get("results") if conf else None)
    if conf is None:
        checks.append(_not_run("R5", what5, f"no confirmation yet; discovery day {day1_rows} of {day1_hits} usable "
                               "hits with the outcome", label, survivors=survivors, **hidden))
        return checks
    day2_hits = int(conf.get("n_hits", 0))
    counts = (f"discovery day {day1_rows} of {day1_hits} usable hits; confirmation day "
              + (f"{day2_rows} of {day2_hits}" if day2_rows is not None else "not read (nothing screened in)"))
    if day1_rows < min_hits or (day2_rows is not None and day2_rows < min_hits):
        checks.append(_not_run("R5", what5, f"{counts}; the pre-registered minimum is {min_hits} a day", label,
                               admitted=conf.get("admitted"), results=conf.get("results"), **hidden))
        return checks
    admitted = list(conf.get("admitted", []))
    screened = len(conf.get("results", []))
    checks.append(Check("R5", what5, f"{len(admitted)} admitted of {screened} screened in, from "
                        f"{hidden['proposals']} proposals ({hidden['tested']} tested); {counts}", "", REPORT,
                        float(len(admitted)), label, numbers={"admitted": admitted}))
    return checks


def real_checks(session: str, out: Path | None, sessions_dir: Path | None = None,
                min_hits: int = COURT_MIN_HITS) -> list[Check]:
    """What can be checked on a court session without a known answer, and the court test once it has run.
    No real outcome is ever read here outside the registry: the leak check uses made-up (MOCK) outcome columns."""
    checks: list[Check] = []
    what1 = f"{session}: usable hits (clean drives with all nine features and a swing file), blocks, watch, sound"
    base = dio.sessions_dir_default() if sessions_dir is None else Path(sessions_dir)
    day = None
    if not dio.session_exists(session, sessions_dir):
        checks.append(_not_run("R1", what1, f"no court session yet: no hits.parquet under {base / session}; "
                               "0 of 0 usable hits"))
    else:
        try:
            day, _ = dio.load_session(session, "confirmation", sessions_dir=sessions_dir)
        except DiscoveryError as exc:
            checks.append(_not_run("R1", what1, f"{exc}"))
    if day is not None:
        status = REPORT if day.n >= min_hits else NOT_RUN
        checks.append(Check("R1", what1, f"{day.n} hits in {len(set(day.blocks))} blocks; " + "; ".join(day.notes)
                            + ("" if status == REPORT else f"; NOT RUN: below the minimum of {min_hits}"),
                            f"at least {min_hits} for a verdict", status, float(day.n), day.label))
        rng = np.random.default_rng(0)
        fake = Outcomes((simulate.OUTCOME,), rng.standard_normal((day.n, 1)))
        shuffled = Outcomes(fake.names, fake.values[rng.permutation(day.n)])
        with tempfile.TemporaryDirectory(prefix="ghost-discovery-validate-") as tmp:
            a, va = tool_transcript(day, fake, Path(tmp) / "a")
            b, vb = tool_transcript(day, shuffled, Path(tmp) / "b")
        checks.append(Check("R2", "no leak on the real day's arrays: every tool output but the verdict word is "
                            "byte-identical when the (MOCK, made-up) outcome column is shuffled",
                            f"{sum(x == y for x, y in zip(a, b))} of {len(a)} identical", "all identical",
                            _judge(a == b and va == vb), None, day.label))
        tools = DiscoveryTools(day, None, None, SandboxRunner(), budget=0)  # type: ignore[arg-type]
        start = time.perf_counter()
        got = tools.try_instrument(EXAMPLE)
        checks.append(Check("R3", "the example instrument (wrist lag) runs in the sandbox on every hit",
                            f"ran: {got['ran']}, {got.get('missing')} of {got.get('count')} hits without a value, "
                            f"{time.perf_counter() - start:.2f} s", "", REPORT, None, day.label))
    checks += court_check((dio.default_out_dir() if out is None else Path(out)) / "registry.jsonl", min_hits)
    return checks


def exit_code(checks: list[Check], real: bool) -> int:
    """1 if anything FAILed; for --real, 3 if anything was NOT RUN; else 0."""
    if any(c.result == FAIL for c in checks):
        return 1
    if real and (not checks or any(c.result == NOT_RUN for c in checks)):
        return 3
    return 0


def summary(checks: list[Check]) -> str:
    count = {k: sum(c.result == k for c in checks) for k in (PASS, FAIL, REPORT, NOT_RUN)}
    words = ", ".join(f"{n} {k}" for k, n in count.items() if n or k in (PASS, FAIL))
    failed = [c.id for c in checks if c.result == FAIL]
    marginal = [c.id for c in checks if c.marginal and c.result == PASS]
    return words + (f"; FAILED: {', '.join(failed)}" if failed else "") + (
        f"; MARGINAL: {', '.join(marginal)}" if marginal else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m discovery.validate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the checks that need no known answer, and the court test")
    parser.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the pre-registered seeds")
    parser.add_argument("--session", default="2026-12-05-data1", help="--real: the discovery day to describe")
    parser.add_argument("--out", type=Path, default=None, help="--real: where discovery.run wrote the registry")
    parser.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                        help="also write the table as JSON (default folder data/processed/frontier/discovery/)")
    parser.add_argument("--quick", action="store_true", help="tiny simulations: a smoke test, never a verdict")
    args = parser.parse_args(argv)
    if args.seed_set < 0:
        parser.error("--seed-set must be 0 or more")
    start = time.perf_counter()

    def say(check: Check) -> None:
        for text in check.lines():
            print(text, flush=True)

    if args.synthetic:
        print(f"discovery.validate --synthetic, seed set {args.seed_set}"
              + (" (QUICK: a smoke test, not a verdict)" if args.quick else "")
              + ": made-up data, every number is MOCK, report only", flush=True)
        checks = synthetic(args.seed_set, QUICK if args.quick else FULL, say)
    else:
        print(f"discovery.validate --real {args.session}: labels as shown, report only", flush=True)
        checks = real_checks(args.session, args.out)
        for c in checks:
            say(c)
    seconds = time.perf_counter() - start
    code = exit_code(checks, args.real)
    print(f"{len(checks)} checks in {seconds:.0f} s: {summary(checks)}; exit code {code}")
    if args.json is not None:
        mode_name = "synthetic" if args.synthetic else "real"
        name = f"validate-{mode_name}" + (f"-set{args.seed_set}" if args.synthetic else "") + ".json"
        path = Path(args.json) if args.json else dio.default_out_dir() / name
        dio.write_json(path, {"mode": mode_name, "report_only": True, "seed_set": args.seed_set if args.synthetic
                              else None, "label": "MOCK" if args.synthetic else "PREDICTED",
                              "seconds": round(seconds, 1), "quick": bool(args.quick), "exit_code": code,
                              "summary": summary(checks), "checks": [asdict(c) for c in checks]})
        print(f"json: {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
