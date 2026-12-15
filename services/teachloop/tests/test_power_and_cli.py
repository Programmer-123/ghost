"""Tests for the power study (on a hand-made pool and a tiny simulated one), the CLI and isolation. Owner: aryan."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from teachloop.__main__ import main
from teachloop.episode import unlabelled
from teachloop.experiment import rng_for
from teachloop.params import Params
from teachloop.power import Pool, run_power, simulate

P = Params()
TINY = replace(P, learner=replace(P.learner, eval_starts=30))
SERVICES = Path(__file__).resolve().parents[2]
PACKAGE = SERVICES / "teachloop"
DOC = SERVICES.parent / "docs" / "frontier" / "TEACHLOOP.md"


def handmade(m: int = 5000, effect: float = 10.0, sd: float = 8.0) -> Pool:
    """Practice that slows down (+5 then +3 points), a cue worth `effect` that lasts, and noise."""
    r = np.random.default_rng(0)
    s1 = 50 + r.normal(0, sd, m)
    s2 = s1 + 5 + r.normal(0, sd, m)
    s3 = s2 + 3 + r.normal(0, sd, m)
    e = effect + r.normal(0, sd, m)
    return Pool(s1=s1, s2=s2, s3=s3, c22=s2 + e, c23=s3 + e, c33=s3 + effect + r.normal(0, sd, m))


def test_false_detections_stay_near_alpha_and_big_effects_are_found():
    pool = handmade()
    for design in ("between", "crossover"):
        _, p0 = simulate(pool, design, 10, 0.0, 2000, rng_for(1))
        _, p20 = simulate(pool, design, 20, 20.0, 2000, rng_for(2))
        assert (p0 < 0.05).mean() <= 0.08, design
        assert (p20 < 0.05).mean() >= 0.9, design


def test_the_bar_is_a_coin_flip_when_the_true_effect_equals_it():
    est, _ = simulate(handmade(), "between", 3, 10.0, 4000, rng_for(3))
    assert 0.4 <= (est >= 10.0).mean() <= 0.6


def test_crossover_is_unbiased_and_aab_is_biased_by_slowing_practice():
    pool = handmade()
    est_x, _ = simulate(pool, "crossover", 30, 10.0, 2000, rng_for(4))
    est_w, _ = simulate(pool, "within_aab", 30, 10.0, 2000, rng_for(5))
    assert abs(est_x.mean() - 10.0) < 1.0
    assert abs(est_w.mean() - 8.0) < 1.0  # 10 + 3 - 5: the slower second block of practice


def test_a_tiny_power_report_is_labelled_and_studies_repeat():
    report = run_power(pool_size=3, studies=40, sizes=[2, 3], deltas=[0.0, 10.0], demos=10, params=TINY)
    assert report["report_only"] is True and unlabelled(report) == []
    assert {r["design"] for r in report["table"]} == {"between", "crossover", "within_aab"}
    assert 0 <= report["calibration"]["robot_success_block1_mean"] <= 100
    a = simulate(handmade(50), "crossover", 4, 5.0, 30, rng_for(9))
    b = simulate(handmade(50), "crossover", 4, 5.0, 30, rng_for(9))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_the_run_command_writes_a_labelled_report_and_valid_episodes(tmp_path, capsys):
    assert main(["run", "--people-per-arm", "1", "--demos", "10", "--seeds", "3", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "verdict" in out and "MOCK" in out
    report = json.loads((tmp_path / "run_report.json").read_text())
    assert report["report_only"] is True and unlabelled(report) == []
    assert main(["check", str(tmp_path / "run_episodes.jsonl")]) == 0
    assert main(["run", "--people-per-arm", "1", "--demos", "10", "--seeds", "3", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "run_report-2.json").exists()  # never overwrites


def _imports(text: str) -> list[str]:
    return re.findall(r"^\s*(?:from|import)\s+([\w.]+)", text, re.M)


def test_nothing_outside_imports_it_and_it_imports_only_numpy_scipy_sklearn():
    users = [p for p in SERVICES.rglob("*.py") if PACKAGE not in p.parents and ".venv" not in p.parts
             and any(m == "teachloop" or m.startswith("teachloop.") for m in _imports(p.read_text(errors="replace")))]
    assert users == []
    allowed = ("__future__", "teachloop", "numpy", "scipy", "sklearn", "pytest", "argparse", "dataclasses",
               "datetime", "hashlib", "json", "os", "pathlib", "re", "shutil", "subprocess", "sys", "typing")
    for p in PACKAGE.rglob("*.py"):
        for m in _imports(p.read_text()):
            assert m.split(".")[0] in allowed, (p.name, m)


def test_style_no_em_dashes_short_lines_owner_lines():
    files = list(PACKAGE.rglob("*.py")) + ([DOC] if DOC.exists() else [])
    for p in files:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            assert chr(0x2014) not in line and chr(0x2013) not in line, (p.name, i)
            if p.suffix == ".py":
                assert len(line) <= 120, (p.name, i)
    for p in list(PACKAGE.glob("*.py")) + list((PACKAGE / "tests").glob("test_*.py")):
        if p.name == "__init__.py":
            continue
        assert "Owner: aryan." in p.read_text().split('"""')[1], p.name
