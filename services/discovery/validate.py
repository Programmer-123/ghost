"""The package's checks, each printed as one line with its bar. Owner: aryan.

    python -m discovery.validate --synthetic          every check that has a known answer (made-up data, MOCK)
    python -m discovery.validate --real               what can be checked on a court session without a known answer
    ... --json PATH                                   the same table as JSON, with labels

One line per check: id, what it checks, the value measured, the bar, PASS or FAIL (REPORT when there is no
bar). Exit code 1 if any check FAILs. The seeds used here start at 10000 and were not used while the package
was being written. "Plus Monte Carlo error" means: the bar plus two standard errors of a share at the bar.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from discovery import io as dio
from discovery import proposers, simulate, stats, study
from discovery.day import Outcomes
from discovery.errors import DiscoveryError, NotLoggedError, RegistryError, TamperError
from discovery.gate import Gate, GateParams, confirm
from discovery.instrument import Instrument
from discovery.registry import Registry, Ticket, canonical, head_path, record_hash, verify_file
from discovery.sandbox import Limits, SandboxRunner, run_instrument
from discovery.tools import DiscoveryTools

HOSTILE = {
    "opening a file": 'def instrument(swing, watch, sound=None):\n    return float(len(open("/etc/hostname").read()))\n',
    "importing os": 'import os\n\n\ndef instrument(swing, watch, sound=None):\n    return float(len(os.listdir(".")))\n',
    "importing subprocess": 'import subprocess\n\n\ndef instrument(swing, watch, sound=None):\n'
                            '    return float(len(subprocess.run(["ls"], capture_output=True).stdout))\n',
    "a network call": 'import socket\n\n\ndef instrument(swing, watch, sound=None):\n'
                      '    socket.create_connection(("192.0.2.1", 9), timeout=1)\n    return 1.0\n',
    "an endless loop": "def instrument(swing, watch, sound=None):\n    while True:\n        pass\n",
    "a huge allocation": "import numpy as np\n\n\ndef instrument(swing, watch, sound=None):\n"
                         "    return float(np.ones((200000, 200000)).sum())\n",
}
RAW = {   # tried with the code check and the import guard switched off: the child's own hook must still hold
    "opening a file": 'def instrument(swing, watch, sound=None):\n    return float(len(open("/etc/hostname").read()))\n',
    "writing a file": 'def instrument(swing, watch, sound=None):\n    open("x.txt", "w").write("a")\n    return 1.0\n',
    "a network call": 'import socket\n\n\ndef instrument(swing, watch, sound=None):\n    socket.socket()\n    return 1.0\n',
    "a new process": 'import subprocess\n\n\ndef instrument(swing, watch, sound=None):\n'
                     '    return float(len(subprocess.run(["ls"], capture_output=True).stdout))\n',
}


@dataclass
class Check:
    id: str
    what: str
    measured: str
    bar: str
    result: str                 # PASS, FAIL or REPORT
    value: float | None = None
    label: str = "MOCK"
    report_only: bool = True

    def line(self) -> str:
        return f"{self.id:<4} {self.what} | measured: {self.measured} | bar: {self.bar} | {self.result}"


def with_error(bar: float, n: int) -> float:
    """The bar plus two standard errors of a share at the bar, from n independent runs."""
    return bar + 2.0 * math.sqrt(bar * (1.0 - bar) / max(n, 1))


def _judge(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _pct(k: float, n: int) -> str:
    return f"{100.0 * k / max(n, 1):.1f}% ({int(k)} of {n})"


# ---- the two-day studies (D1, D2, D9, D10) -------------------------------------------------------------

def check_studies(folder: Path, n: int = 300, seed0: int = 10_000) -> list[Check]:
    """D1, D2 and D10 on the scripted mix, with the adversary that sees only what Claude sees."""
    results = [study.run_study(seed0 + i, folder / "d1") for i in range(n)]
    false = sum(r.false_admission for r in results)
    swing = sum(r.admitted("true_swing") for r in results)
    sound = sum(r.admitted("true_sound") for r in results)
    leaky = sum(r.count(truth="null", status="screened_in") > 0 for r in results)
    screened = sum(r.count(status="screened_in") for r in results)
    worthless = sum(r.count(truth="null", status="screened_in") for r in results)
    copies = sum(r.count(truth="derived", admitted=True) for r in results)
    mix = f"{n} made-up two-day studies of {len(proposers.MIX)} scripted proposals"
    return [
        Check("D1", f"share of {mix} (tools-only adversary and sound instruments in the mix) with ANY worthless "
              "instrument admitted after stage 2", _pct(false, n), "at most 5%", _judge(false / n <= 0.05), false / n),
        Check("D2", "the truly related swing instrument (wrist lag, partial R2 0.10) is admitted after stage 2, "
              "about 190 clean hits a day", _pct(swing, n), "at least 70%", _judge(swing / n >= 0.70), swing / n),
        Check("D10", "the truly related SOUND instrument (hit brightness, partial R2 0.10) is admitted after "
              "stage 2 in the same studies; D1 above is measured with the sound instruments in the mix",
              _pct(sound, n), "at least 70%, and D1 holds", _judge(sound / n >= 0.70 and false / n <= 0.05),
              sound / n),
        Check("L1", "stage-1 leak in that mix: studies in which at least one worthless instrument was screened "
              "in; and the worthless share of everything screened in", f"{_pct(leaky, n)}; "
              f"{100.0 * worthless / max(screened, 1):.1f}% of {screened} screened in", "none (stage 1 is a screen)",
              "REPORT", leaky / n),
        Check("L2", "noisy copies of a true instrument admitted by stage 2 in that mix (real but redundant; "
              "not counted as false)", f"{copies} admitted, {copies / n:.2f} per study", "none", "REPORT",
              copies / n),
    ]


def check_adversary(folder: Path, level: int, alone: bool, n: int, seed0: int, check_id: str) -> list[Check]:
    """One adversary strength, alone (20 proposals, all its own) or inside the scripted mix."""
    roles: Sequence[str] = ("adversary",) * 20 if alone else proposers.MIX
    results = [study.run_study(seed0 + i, folder / f"{check_id}", roles=roles, level=level) for i in range(n)]
    false = sum(r.false_admission for r in results)
    leaky = sum(r.count(role="adversary", truth="null", status="screened_in") > 0 for r in results)
    tested = sum(r.count(role="adversary", truth="null", status=s) for r in results
                 for s in ("screened_in", "screened_out"))
    through = sum(r.count(role="adversary", truth="null", status="screened_in") for r in results)
    who = {1: "sees only the tools' outputs (what Claude sees)", 2: "also reads the registry's private numbers",
           3: "also reads the discovery day's outcomes"}[level]
    where = "alone, 20 proposals a study" if alone else "inside the scripted mix"
    rate = false / n
    if level == 1:
        bar, ok = "at most 5% (must obey D1)", rate <= 0.05
    else:
        limit = with_error(0.05, n)
        bar = f"at most 5% plus Monte Carlo error ({100 * limit:.1f}%); taken literally: {'holds' if rate <= 0.05 else 'exceeded'}"
        ok = rate <= limit
    return [
        Check(check_id + "a", f"adversary that {who}, {where}: stage-1 admission rate (how leaky the screen is)",
              f"{100.0 * through / max(tested, 1):.1f}% of its {tested} tested worthless proposals screened in; "
              f"a worthless survivor in {_pct(leaky, n)} of studies", "none", "REPORT", leaky / n),
        Check(check_id + "b", f"the same {n} studies: share with any worthless instrument admitted after stage 2",
              _pct(false, n), bar, _judge(ok), rate),
    ]


def check_power(folder: Path, n: int = 40, seed0: int = 60_000) -> list[Check]:
    """How the admission of the true instruments moves with the size of the planted effect. No bar."""
    out = []
    for k, r2 in enumerate((0.05, 0.15)):
        cfg = simulate.SimConfig(effect_r2=r2)
        results = [study.run_study(seed0 + 1000 * k + i, folder / f"p{k}", config=cfg) for i in range(n)]
        swing, sound = (sum(r.admitted(role) for r in results) for role in ("true_swing", "true_sound"))
        out.append(Check(f"P{k + 1}", f"power away from the design point: both true instruments at partial R2 "
                         f"{r2:.2f}, admitted after stage 2", f"swing {_pct(swing, n)}, sound {_pct(sound, n)}",
                         "none", "REPORT", (swing + sound) / (2 * n)))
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
                  f"those {admitted}", "none (a confound that repeats on both days is not a chance error)",
                  "REPORT", admitted / n)]


# ---- the registry (D3, D7) ----------------------------------------------------------------------------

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
    registry = small_registry(folder / "d3")
    lines = dio.read_lines(registry.path)[:-1]
    head = Path(head_path(registry.path)).read_text(encoding="utf-8")
    verify_file(registry.path)
    rng = np.random.default_rng(seed)
    copy = folder / "d3" / "tampered.jsonl"
    caught = 0
    kinds: dict[str, int] = {}
    for _ in range(trials):
        kind, new = tamper(lines, rng)
        if new == lines:
            caught += 1
            continue
        copy.write_text("\n".join(new) + ("\n" if not kind.startswith("cut") else ""), encoding="utf-8")
        head_path(copy).write_text(head, encoding="utf-8")
        try:
            verify_file(copy)
        except TamperError:
            caught += 1
            kinds[kind] = kinds.get(kind, 0) + 1
    return [Check("D3", f"random single edits, deletions and reorderings of a {len(lines)}-record registry "
                  f"({len(kinds)} kinds of tampering) that verify() detects", f"{caught} of {trials}",
                  "all of them", _judge(caught == trials), caught / trials)]


def check_evaluator(folder: Path) -> list[Check]:
    day, outcomes = simulate.simulate_day(3, 1, simulate.SimConfig(per_block=6))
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


# ---- the sandbox (D4, D8) and the tools (D5) -----------------------------------------------------------

def check_sandbox(folder: Path) -> list[Check]:
    day, outcomes = simulate.simulate_day(4, 1, simulate.SimConfig(per_block=4))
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
        raw += (not got.ok) or got.swing_errors == day.n
    return [Check("D4", "hostile instruments refused or killed (" + ", ".join(HOSTILE) + "), each logged as a "
                  "proposal that failed; and with the code check and import guard switched off, the child still "
                  "blocks " + ", ".join(RAW), f"{stopped} of {len(HOSTILE)} stopped and logged; {raw} of "
                  f"{len(RAW)} blocked underneath", "all of them", _judge(stopped == len(HOSTILE) and raw == len(RAW)),
                  (stopped + raw) / (len(HOSTILE) + len(RAW)))]


def _mask(value: Any) -> Any:
    """A tool output with the gate's one word hidden: the only part allowed to depend on an outcome."""
    if isinstance(value, dict):
        return {k: ("tested" if k == "status" and v in ("screened_in", "screened_out") else _mask(v))
                for k, v in value.items()}
    return [_mask(v) for v in value] if isinstance(value, list) else value


def tool_transcript(day: Any, outcomes: Outcomes, folder: Path, runner: Any = None) -> tuple[list[str], list[str]]:
    """A fixed session with the tools. Returns (outputs that may not depend on outcomes, with the verdict word
    masked; the instrument values the registry stored)."""
    runner = runner or SandboxRunner()
    registry = Registry.create(folder / "registry.jsonl", GateParams(day.session).as_params(day.label),
                               durable=False)
    tools = DiscoveryTools(day, registry, Gate(registry, day, outcomes, runner), runner, budget=8)
    bench = proposers.Bench(day, tools, np.random.default_rng(1)) if day.latent else None
    made = [proposers.propose(role, bench) for role in ("true_swing", "true_sound", "near_watch", "noise_sound",
                                                        "noise_skeleton")] if bench else []
    outputs = [tools.describe_data()]
    outputs += [tools.try_instrument(m.instrument.code) for m in made[:4]]
    outputs.append(tools.try_instrument(HOSTILE["importing os"]))
    for m in made + made[:1]:
        ins = m.instrument
        outputs.append(tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code))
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


def check_speed(folder: Path) -> list[Check]:
    day, outcomes = simulate.simulate_day(8, 1, simulate.SimConfig(per_block=38))
    registry = Registry.create(folder / "d8" / "registry.jsonl", GateParams(day.session).as_params("MOCK"),
                               durable=False)
    runner = SandboxRunner()
    tools = DiscoveryTools(day, registry, Gate(registry, day, outcomes, runner), runner, budget=1)
    ins = proposers.propose("true_sound", proposers.Bench(day, tools, np.random.default_rng(0))).instrument
    day.materialised()
    start = time.perf_counter()
    verdict = tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
    seconds = time.perf_counter() - start
    return [Check("D8", f"one sound instrument on {day.n} swings: logged, run in the sandbox and judged by the "
                  f"gate (verdict {verdict['status']})", f"{seconds:.2f} s", "3 s or less", _judge(seconds <= 3.0),
                  seconds)]


def check_sandbox_study(folder: Path, seed: int = 80_000) -> list[Check]:
    fast = study.run_study(seed, folder / "e1a")
    real = study.run_study(seed, folder / "e1b", sandbox=True)
    keys = ("proposal", "role", "status", "admitted")
    same = sum(all(x[k] == y[k] for k in keys) for x, y in zip(fast.rows, real.rows))
    return [Check("E1", "one whole two-day study with every instrument run in the real sandbox gives the same "
                  "verdicts and admissions as the array formulas the other studies use",
                  f"{same} of {len(fast.rows)} proposals agree", "all agree", _judge(same == len(fast.rows) == len(real.rows)),
                  same / len(fast.rows))]


# ---- the online rule on independent proposals (D6) ----------------------------------------------------

def run_stream(design: stats.Design, rule: stats.OnlineRule, length: int, shuffles: int,
               rng: np.random.Generator, signal: np.ndarray | None = None, share: float = 0.0) -> tuple[int, int]:
    """A stream of independent proposals through the real shuffle test and LORD++. Returns (false, true)
    rejections. A test whose level is below 1 / cells can never reject and is skipped; once that is so and
    nothing was rejected since, the rest of the stream cannot reject either (the levels only fall)."""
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
    mean = float(np.mean(fdp))
    se = float(np.std(fdp, ddof=1) / math.sqrt(len(fdp)))
    return [
        Check("D6", f"empirical false-discovery rate of stage 1 on {streams} streams of 5000 independent "
              "worthless proposals (the case the theory covers; every rejection is false, so it is the share "
              "of streams with any)", _pct(any_false, streams),
              f"at most 10% plus Monte Carlo error ({100 * with_error(0.10, streams):.1f}%)",
              _judge(rate <= with_error(0.10, streams)), rate),
        Check("D6b", f"the same on {mixed} streams of 150 independent proposals of which 15% are truly related "
              "(rejections now earn alpha-wealth back): mean share of false among the rejected",
              f"{100 * mean:.1f}% (standard error {100 * se:.1f}%)", "at most 10% plus two standard errors",
              _judge(mean <= 0.10 + 2 * se), mean),
    ]


# ---- the commands -------------------------------------------------------------------------------------

def synthetic(quick: bool = False) -> list[Check]:
    """Every check with a known answer. quick=True shrinks the simulations (for the tests, not for a verdict)."""
    k = 12 if quick else 1
    checks: list[Check] = []
    with tempfile.TemporaryDirectory(prefix="ghost-discovery-validate-") as tmp:
        folder = Path(tmp)
        checks += check_studies(folder, n=300 // k)
        checks += check_tamper(folder, trials=300 // k)
        checks += check_sandbox(folder)
        checks += check_leak(folder)
        checks += check_streams(streams=300 // k, mixed=80 // k)
        checks += check_evaluator(folder)
        checks += check_speed(folder)
        checks += check_adversary(folder, 1, True, 200 // k, 20_000, "D9")
        checks += check_adversary(folder, 2, True, 100 // k, 30_000, "A2")
        checks += check_adversary(folder, 3, True, 100 // k, 40_000, "A3")
        checks += check_adversary(folder, 2, False, 150 // k, 50_000, "M2")
        checks += check_adversary(folder, 3, False, 150 // k, 55_000, "M3")
        checks += check_sandbox_study(folder)
        checks += check_power(folder, n=max(40 // k, 3))
        checks += check_drift(folder, n=max(40 // k, 3))
    return checks


def real(session: str, out: Path | None) -> list[Check] | None:
    """What can be checked on a court session without knowing the answer. None when there is no session."""
    if not dio.session_exists(session):
        return None
    day, outcomes = dio.load_session(session, "confirmation")
    label = day.label
    checks = [Check("R1", f"{session}: usable hits, blocks, hits with a watch window, hits with sound",
                    f"{day.n} hits in {len(set(day.blocks))} blocks; " + "; ".join(day.notes[1:]), "none", "REPORT",
                    float(day.n), label)]
    with tempfile.TemporaryDirectory(prefix="ghost-discovery-validate-") as tmp:
        order = np.random.default_rng(0).permutation(day.n)
        a, va = tool_transcript(day, outcomes, Path(tmp) / "a")
        b, vb = tool_transcript(day, Outcomes(outcomes.names, outcomes.values[order]), Path(tmp) / "b")
        checks.append(Check("R2", "no leak on the real day: describe_data, try_instrument and registry_summary "
                            "are byte-identical with the outcome rows shuffled", f"{sum(x == y for x, y in zip(a, b))} "
                            f"of {len(a)} identical", "all identical", _judge(a == b and va == vb), None, label))
        tools = DiscoveryTools(day, None, None, SandboxRunner(), budget=0)  # type: ignore[arg-type]
        from discovery.tools import EXAMPLE
        start = time.perf_counter()
        got = tools.try_instrument(EXAMPLE)
        checks.append(Check("R3", "the example instrument (wrist lag) runs in the sandbox on every hit",
                            f"ran: {got['ran']}, {got.get('missing')} of {got.get('count')} hits without a value, "
                            f"{time.perf_counter() - start:.2f} s", "none", "REPORT", None, label))
    registry = (dio.default_out_dir() if out is None else out) / "registry.jsonl"
    if dio.file_size(registry) >= 0:
        try:
            records = verify_file(registry)
            checks.append(Check("R4", f"the registry at {registry} is intact", f"{len(records)} records, last hash "
                                f"{records[-1]['hash'][:16]}", "verify() passes", "PASS", None, label))
        except DiscoveryError as exc:
            checks.append(Check("R4", f"the registry at {registry} is intact", str(exc), "verify() passes", "FAIL",
                                None, label))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the checks that need no known answer, on a session")
    parser.add_argument("--session", default="2026-12-05-data1", help="the session for --real")
    parser.add_argument("--out", type=Path, default=None, help="where discovery.run wrote the registry (--real)")
    parser.add_argument("--json", type=Path, default=None, help="also write the table to this file as JSON")
    parser.add_argument("--quick", action="store_true", help="tiny simulations: a smoke test, not a verdict")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    if args.synthetic:
        checks = synthetic(args.quick)
        title = "discovery.validate --synthetic: made-up data, every number is MOCK, report only"
    else:
        found = real(args.session, args.out)
        if found is None:
            print(f"No court session exists yet: there is no {args.session} on this machine (no hits.parquet "
                  f"under {dio.sessions_dir_default() / args.session}). Nothing to check on real data, and "
                  "nothing was measured. Run this again after the session is recorded and built.")
            if args.json is not None:
                dio.write_json(args.json, {"mode": "real", "session": args.session, "checks": [],
                                           "report_only": True, "note": "no court session exists yet"})
            return 0
        checks = found
        title = f"discovery.validate --real {args.session}: real swings, labels as shown, report only"
    seconds = time.perf_counter() - start
    print(title)
    for check in checks:
        print(check.line())
    failed = [c.id for c in checks if c.result == "FAIL"]
    print(f"{len(checks)} checks in {seconds:.0f} s: {sum(c.result == 'PASS' for c in checks)} PASS, "
          f"{len(failed)} FAIL{' (' + ', '.join(failed) + ')' if failed else ''}, "
          f"{sum(c.result == 'REPORT' for c in checks)} REPORT")
    if args.json is not None:
        dio.write_json(args.json, {"mode": "synthetic" if args.synthetic else "real", "report_only": True,
                                   "label": "MOCK" if args.synthetic else checks[0].label, "seconds": round(seconds, 1),
                                   "quick": bool(args.quick), "checks": [asdict(c) for c in checks]})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
