"""The gate is fixpolicy's word for word; the interval, the exact test and Benjamini-Hochberg. Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tactics import gate

SERVICES = Path(__file__).resolve().parents[2]
COPIED = ("GATE_K", "MAX_NEEDED", "per_group_needed")


def _defs(path: Path) -> dict[str, str]:
    """Each top-level function's and constant's source text, read as text (fixpolicy is never imported)."""
    text = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.get_source_segment(text, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = text.splitlines()[node.lineno - 1]
    return out


def test_the_gate_is_fixpolicys_word_for_word():
    theirs = _defs(SERVICES / "fixpolicy" / "stats.py")
    ours = _defs(SERVICES / "tactics" / "gate.py")
    for name in COPIED:
        assert name in theirs, f"fixpolicy/stats.py no longer has {name}: look again at the copy"
        assert ours[name] == theirs[name], f"{name} differs from fixpolicy's"
    assert gate.per_group_needed(0.5) == 63 and gate.per_group_needed(1.0) == 16


def test_wilson_and_h():
    lo, hi = gate.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert gate.wilson(0, 0)[0] != gate.wilson(0, 0)[0]
    assert gate.cohens_h(0.5, 0.5) == 0.0 and gate.cohens_h(0.8, 0.2) > 1.0


def test_benjamini_hochberg():
    q = gate.bh([0.01, 0.04, 0.03, 0.005, float("nan")])
    assert q[3] == pytest.approx(0.02) and q[0] == pytest.approx(0.02)
    assert q[2] == pytest.approx(0.04) and q[1] == pytest.approx(0.04)
    assert q[4] != q[4]
    assert gate.bh([0.5, 0.9]) == [0.9, 0.9]


def test_compare_describes_below_the_gate_and_never_calls_there():
    small = gate.compare(5, 6, 2, 6)
    assert small["passes_gate"] is False and "described" in small["why"]
    big = gate.compare(40, 50, 15, 50)
    assert big["passes_gate"] is True and big["p"] < 0.001
    assert gate.compare(0, 0, 3, 5)["passes_gate"] is False
