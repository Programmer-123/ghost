"""The statistics: the copy of fixpolicy's functions is word for word, and this package's own additions.
Owner: aryan."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from equiplab import stats

SERVICES = Path(__file__).resolve().parents[2]
COPIED_FUNCS = ("per_group_needed", "cohens_d", "d_se", "d_ci", "block_perm_p")
COPIED_CONSTS = ("GATE_K", "CI_LEVEL", "MAX_NEEDED")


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


def test_the_copy_is_fixpolicys_word_for_word():
    theirs = _defs(SERVICES / "fixpolicy" / "stats.py")
    ours = _defs(SERVICES / "equiplab" / "stats.py")
    for name in COPIED_FUNCS + COPIED_CONSTS:
        assert name in theirs, f"fixpolicy/stats.py no longer has {name}: look again at the copy"
        assert ours[name] == theirs[name], f"{name} differs from fixpolicy's"


def test_gate_and_d():
    assert stats.per_group_needed(0.5) == 63 and stats.per_group_needed(1.0) == 16
    assert stats.per_group_needed(0.0) == stats.MAX_NEEDED
    d = stats.cohens_d([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])
    assert d == pytest.approx(1.0)
    lo, hi = stats.d_ci(d, 3, 3)
    assert lo < d < hi


def test_two_sided_p_and_its_floor():
    arms = ["A", "B"] * 4
    means = [0, 1, 0, 1, 0, 1, 0, 1]
    diff, p, perms = stats.two_sided_p(arms, means)
    assert diff == pytest.approx(1.0) and perms == 70
    assert p == pytest.approx(2 / 70) == pytest.approx(stats.smallest_p(8, 4))
    diff, p, _ = stats.two_sided_p(arms, [-v for v in means])
    assert diff == pytest.approx(-1.0) and p == pytest.approx(2 / 70)
    _, p, _ = stats.two_sided_p(arms, [0, 0, 1, 1, 0, 0, 1, 1])
    assert p == pytest.approx(1.0)


def test_noise_floor_is_the_block_tests_own_80_percent():
    c = stats.floor_multiplier(4, 4)
    assert stats.block_test_power(c, 4, 4) == pytest.approx(0.80, abs=0.01)
    # with 4 and 4 blocks the test calls only when every B block beats every A block: check that by hand
    z = np.random.default_rng(5).standard_normal((20000, 8))
    z[:, :4] += c
    separated = (z[:, :4].min(axis=1) > z[:, 4:].max(axis=1)).mean()
    assert separated == pytest.approx(0.80, abs=0.015)
    assert c > stats.FLOOR_K * math.sqrt(1 / 4 + 1 / 4)  # coarser than the normal formula
    assert stats.floor_multiplier(6, 6) < c and stats.floor_multiplier(3, 4) == math.inf
    sd, m, k = 2.0, 18, 4
    fl = stats.noise_floor({"A": [0.0] * k, "B": [0.0] * k}, sd, m)
    assert fl["ok"] and fl["shot_noise_only"] and fl["floor"] == pytest.approx(c * sd / math.sqrt(m))
    wide = stats.noise_floor({"A": [0, 3, 0, 3], "B": [1, 2, 1, 2]}, sd, m)
    assert not wide["shot_noise_only"] and wide["floor"] > fl["floor"]
    assert stats.noise_floor({"A": [1.0], "B": [1.0, 2.0]}, sd, m) == {"ok": False}
    assert stats.noise_floor({"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0, 4.0]}, sd, m) == {"ok": False}


def test_intervals():
    x = np.arange(100, dtype=float)
    med, lo, hi = stats.median_ci(x)
    assert lo < med < hi and med == pytest.approx(49.5)
    p, lo, hi = stats.wilson(0, 20)
    assert p == 0 and lo == 0 and 0 < hi < 0.2
    sd, lo, hi = stats.spread_ci(2.0 * 50, 100)
    assert sd == pytest.approx(math.sqrt(2.0)) and lo < sd < hi
    assert stats.ols([1, 2, 3, 4], [[0, 1, 2, 3]]) == pytest.approx([1.0, 1.0])
    assert stats.ols([1, 2], [[0, 1]]) is None
