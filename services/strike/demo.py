"""python -m strike.demo [--json [PATH]]: one kernel, every sport pack, in one table (MOCK). Owner: aryan.

For each pack it prints what the pack declares and its lines of code beside the kernel's, and how much of today's code
the kernel itself stands on (the repo modules it imports by name, and every repo module importing it loads); how well
the kernel's GP predicts held-out blocks of the pack's synthetic world against predict-the-average, with the shuffle
test; and the smallest fix the kernel finds for one simulated player, beside the fix planted in that player's last
strikes. Every result is MOCK: the worlds are made up. Nothing is MEASURED. --json writes the same as a report
(report_only), by default to data/processed/frontier/strike/.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from strike import io as strike_io
from strike.kernel.data import build
from strike.kernel.event import MOCK
from strike.kernel.learn import evaluate, learn, shuffle
from strike.kernel.pack import SportPack
from strike.kernel.search import Candidate, search
from strike.packs import packs

SEED = 0
SHUFFLES = 200
DEFAULT_JSON = strike_io.REPORT_DIR / "demo.json"
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def code_lines(source: str) -> int:
    """Lines that hold code: not blank, not only a comment, not part of a docstring."""
    tree = ast.parse(source)
    docs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and \
                    isinstance(first.value.value, str):
                docs.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    lines: set[int] = set()
    for tok in tokenize.generate_tokens(iter(source.splitlines(keepends=True)).__next__):
        if tok.type not in SKIP:
            lines.update(n for n in range(tok.start[0], tok.end[0] + 1) if n not in docs)
    return len(lines)


def fix_name(key: tuple[str, int] | None) -> str:
    """A fix as "feature +" or "feature -", or "none"."""
    return "none" if key is None else f"{key[0]} {'+' if key[1] > 0 else '-'}"


def reused_code() -> dict[str, int]:
    """Each repo module (outside strike) a kernel file imports by name, as services/<path>: its code lines. The whole
    file is counted, though the kernel may call only part of it."""
    out: dict[str, int] = {}
    for p in strike_io.kernel_files():
        for node in ast.walk(ast.parse(strike_io.read_source(p))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            for name in names:
                path = strike_io.module_file(name)
                if path is not None:
                    out[str(path.relative_to(strike_io.SERVICES_DIR))] = code_lines(strike_io.read_source(path))
    return dict(sorted(out.items()))


def kernel_imports() -> list[str]:
    """Every repo module (outside strike) that importing all the kernel's modules loads, from a fresh process."""
    names = ", ".join(f"strike.kernel.{p.stem}" for p in strike_io.kernel_files() if p.stem != "__init__")
    probe = (f"import json, sys; before = set(sys.modules); import {names}; "
             f"print(json.dumps(sorted(set(sys.modules) - before)))")
    done = subprocess.run([sys.executable, "-c", probe], cwd=strike_io.SERVICES_DIR, capture_output=True, text=True,
                          timeout=120, check=True)
    tops = strike_io.repo_packages()
    return [m for m in json.loads(done.stdout) if m.split(".")[0] in tops]


def lines_of_code() -> dict[str, Any]:
    """The kernel's code lines, the repo code it stands on, and each pack's (its declaration and its world)."""
    reused = reused_code()
    out: dict[str, Any] = {"kernel": sum(code_lines(strike_io.read_source(p)) for p in strike_io.kernel_files()),
                           "reused": reused, "reused_total": sum(reused.values()), "loads": kernel_imports()}
    for name in packs():
        out[name] = {"pack": code_lines(strike_io.read_source(strike_io.pack_file(name))),
                     "world": code_lines(strike_io.read_source(strike_io.pack_file(name, world=True)))}
    return out


def _candidate(c: Candidate | None, unit: str) -> dict[str, Any] | None:
    return None if c is None else {"fix": fix_name(c.key), "cue": c.cue, "size": c.size, "gain": dict(c.gain),
                                   "unit": unit, "loss_now": c.loss_now}


def pack_result(pack: SportPack, seed: int = SEED, shuffles: int = SHUFFLES) -> dict[str, Any]:
    """One simulated player of the pack's world (its first fault): held-out scores on their ten blocks, the
    shuffle test, and the smallest fix for their last strikes. Everything MOCK."""
    fault = pack.world.faults[0]
    player = pack.world.player(seed, fault)
    data = build(pack, player.training)
    held = evaluate(data, ("average", "gp"), shuffles=0)
    test = shuffle(data, "gp", shuffles, seed)
    found = search(pack, learn(data), player.target, player.strikes)
    outcomes = []
    for c in data.outcomes:
        gp, avg = held.table["gp"][c], held.table["average"][c]
        outcomes.append({"outcome": c, "unit": next(o.unit for o in pack.outcomes if o.name == c), "n": gp["n"],
                         "gp_mae": gp["mae"], "average_mae": avg["mae"], "beats_average": gp["beats_average"],
                         "p": test[c]["p"], "shuffles": shuffles})
    return {"pack": pack.name, "title": pack.title, "label": MOCK, "features": len(pack.features),
            "changeable": sum(f.changeable for f in pack.features), "outcomes": len(pack.outcomes),
            "sensors": pack.sensors(), "strikes": data.n, "folds": len(held.split.folds), "held_out": outcomes,
            "fix": {"fault": fault, "seed": seed, "strikes": len(player.strikes), "planted": fix_name(player.planted),
                    "found": _candidate(found.best, found.unit), "target": found.target, "label": found.label,
                    "right": found.best is not None and found.best.key == player.planted}}


def run(seed: int = SEED, shuffles: int = SHUFFLES) -> dict[str, Any]:
    return {"report_only": True, "label": MOCK, "seed": seed, "lines": lines_of_code(),
            "packs": [pack_result(p, seed, shuffles) for p in packs().values()]}


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    cells = [[str(h) for h in header]] + [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in cells) for i in range(len(header))]
    numeric = [all(_is_number(r[i]) for r in cells[1:]) for i in range(len(header))]
    return ["  ".join(c.rjust(w) if num else c.ljust(w) for c, w, num in zip(r, width, numeric)).rstrip()
            for r in cells]


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", "").split(" ")[0])
    except ValueError:
        return False
    return True


def _num(x: float | None, digits: int = 3) -> str:
    return "none" if x is None else f"{x:.{digits}g}"


def render(result: dict[str, Any]) -> str:
    """The demo's printed table."""
    lines = result["lines"]
    loads = lines["loads"]
    tops = sorted({m.split(".")[0] for m in loads})
    out = [f"strike: one kernel, {len(result['packs'])} sports. Report only. Every result below is MOCK (made-up "
           "worlds); none is MEASURED. Line counts, modules and sensors are read from the code.", "",
           f"Lines of code (not blank, comments or docstrings): the kernel {lines['kernel']}, shared by every pack.",
           f"The kernel stands on {lines['reused_total']} code lines of today's code it imports by name (whole files: "
           + ", ".join(f"{k} {v}" for k, v in lines["reused"].items()) + ").",
           f"Importing the kernel loads {len(loads)} of the repo's modules, squash code included "
           f"(packages: {', '.join(tops)}).",
           *_table(["pack", "features", "changeable", "outcomes", "pack lines", "world lines", "title"],
                   [[p["pack"], p["features"], p["changeable"], p["outcomes"], lines[p["pack"]]["pack"],
                     lines[p["pack"]]["world"], p["title"]] for p in result["packs"]]),
           "", "Sensors each pack needs:"]
    out += [f"  {p['pack']}: {', '.join(p['sensors'])}" for p in result["packs"]]
    out += ["", "Held out by block (leave one block out): the GP against predict-the-average, MOCK"]
    out += _table(["pack", "outcome", "unit", "strikes", "folds", "GP MAE", "average MAE", "GP beats it",
                   "shuffle p"],
                  [[p["pack"], o["outcome"], o["unit"], o["n"], p["folds"], _num(o["gp_mae"]),
                    _num(o["average_mae"]), "yes" if o["beats_average"] else "no", _num(o["p"], 2)]
                   for p in result["packs"] for o in p["held_out"]])
    shuffles = {o["shuffles"] for p in result["packs"] for o in p["held_out"]}
    out += [f"(shuffle p: {', '.join(str(s) for s in sorted(shuffles))} shuffles, the whole fit redone on each)", ""]
    out += ["The smallest fix for one simulated player, the fault planted in their last strikes, MOCK"]
    rows = []
    for p in result["packs"]:
        f = p["fix"]
        found = f["found"]
        gain = "none" if found is None else \
            f"{found['gain']['low']:.3g} / {found['gain']['mid']:.3g} / {found['gain']['high']:.3g} {found['unit']}"
        size = "" if found is None else f"{found['size']:.3g}"
        rows.append([p["pack"], f["fault"], f["planted"], "none" if found is None else found["fix"], size, gain,
                     "yes" if f["right"] else "no"])
    out += _table(["pack", "fault", "planted fix", "fix found", "size", "gain low / mid / high", "right"], rows)
    out += ["(gain: the predicted drop in the target's loss, 10th / 50th / 90th percentile over the GP's draws)"]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m strike.demo", description=__doc__.split("\n")[0])
    parser.add_argument("--json", nargs="?", const=str(DEFAULT_JSON), default=None, metavar="PATH",
                        help=f"write the result as JSON (default path {DEFAULT_JSON})")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--shuffles", type=int, default=SHUFFLES)
    args = parser.parse_args(argv)
    result = run(args.seed, args.shuffles)
    print(render(result))
    if args.json:
        print(f"\nwrote {strike_io.write_json(Path(args.json), result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
