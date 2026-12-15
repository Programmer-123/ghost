"""The shot gate is fixpolicy's, word for word, and the hit rate's interval is Wilson's. Owner: aryan."""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import pytest

from groundtarget import gate

SERVICES = Path(__file__).resolve().parents[2]


def _funcs(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {n.name: ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.FunctionDef)}


def test_the_gate_is_fixpolicys():
    path = SERVICES / "fixpolicy" / "stats.py"
    text = path.read_text(encoding="utf-8")
    assert float(re.search(r"^GATE_K = ([\d.]+)", text, re.M).group(1)) == gate.GATE_K == 15.7
    assert int(re.search(r"^MAX_NEEDED = (\d+)", text, re.M).group(1)) == gate.MAX_NEEDED
    ours, theirs = _funcs(SERVICES / "groundtarget" / "gate.py"), _funcs(path)
    for name in ("per_group_needed", "cohens_d"):
        assert ours[name] == theirs[name], name


def test_the_gate_counts():
    assert gate.per_group_needed(1.0) == 16
    assert gate.per_group_needed(0.5) == 63
    assert gate.per_group_needed(0.0) == gate.MAX_NEEDED
    big = gate.compare([1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1, 0.9] * 3, [0.0, 0.1, -0.1, 0.2, -0.2, 0.0, 0.1, -0.1] * 3)
    assert big["called"] and big["need"] == gate.MIN_PER_GROUP
    small = gate.compare([1.0, 2.0, 3.0] * 4, [1.1, 2.1, 3.1] * 4)
    assert not small["called"] and small["why"] == "below the shot gate"
    flat = gate.compare([1.0] * 10, [1.0] * 10)
    assert not flat["called"] and flat["d"] is None


def test_wilson():
    lo, hi = gate.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert gate.wilson(0, 5)[0] == 0.0 and gate.wilson(5, 5)[1] == 1.0
    assert all(math.isnan(v) for v in gate.wilson(0, 0))
