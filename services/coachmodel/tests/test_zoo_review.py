"""The reviewer's post-hoc rows: paired differences, the strict rows it adds, and its check that it repeats the
run's own loop rows. No torch is needed for these tests. Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from coachmodel import baselines as B
from coachmodel import params as P
from coachmodel import zoo_review as R

PKG = Path(__file__).resolve().parents[1]


def test_paired_diff_known_answers():
    a = np.array([1.0, 2.0, 4.0, 8.0])
    idx = np.array([[0, 1, 2, 3], [0, 0, 0, 0], [3, 3, 3, 3]])
    d = R.paired_diff(a + 0.25, a, idx)  # a constant shift: the difference has no spread
    assert d["diff"] == 0.25 and d["lo"] == 0.25 and d["hi"] == 0.25 and d["share_above_0"] == 1.0
    e = R.paired_diff(a, np.zeros(4), idx)  # resample means 3.75, 1 and 8
    assert e["diff"] == 3.75 and 1.0 < e["lo"] < 3.75 < e["hi"] < 8.0
    assert R.paired_diff(np.zeros(4), a, idx)["share_above_0"] == 0.0


def test_pairs_cover_each_validated_variant_under_both_rules():
    p = R.pairs(["TWIN"])
    assert ("TWIN", "trees") in p and ("TWIN_strict", "trees_strict") in p and ("TWIN_strict", R.M0) in p
    assert len(p) == len(set(p)) and all(a != b for a, b in p)
    assert R.pairs([]) == [("trees", "NET"), ("NET", R.M0), ("NET_strict", R.M0), ("trees_strict", R.M0),
                           ("NETD_strict", R.M0)]


def test_review_rows_repeat_old_rows_and_add_only_missing_ones(spec_world, test_world):
    ridge = B.PooledRidge().fit(spec_world, 3)
    models = {"NET": ridge, "TWIN": B.PopLevel().fit(spec_world, 3)}
    tests = {"wall_drive": test_world}
    rows, gains, rep = R.review_rows(models, tests, 7, [], log=lambda s: None)
    names = {r["method"] for r in rows}
    assert names == {R.M0, "NET", "NET_strict", "TWIN", "TWIN_strict"} and rep == {"rows": 0, "identical": False}
    assert all(r["added_after_zoo_results"] and r["world"] == "wall_drive" for r in rows)
    assert {r["level"] for r in rows} == {"all", *P.LEVELS}
    assert gains[("wall_drive", "TWIN_strict")].shape == (len(test_world),)
    old = [r for r in rows if r["method"] != "TWIN_strict"]  # a run that lacks the variant's strict row
    new, _, rep2 = R.review_rows(models, tests, 7, old, log=lambda s: None)
    assert {r["method"] for r in new} == {"TWIN_strict"} and rep2 == {"rows": len(old), "identical": True}
    bad = [dict(r, mean_G=r["mean_G"] + 0.01) if r["method"] == "NET" and r["level"] == "all" else r for r in old]
    assert R.review_rows(models, tests, 7, bad, log=lambda s: None)[2]["identical"] is False
    lv = {"wall_drive": np.asarray(test_world.level)}
    pr = R.paired_rows(gains, lv, R.pairs(["TWIN"]), 7)
    row = next(r for r in pr if r["a"] == "TWIN_strict" and r["b"] == R.M0)
    assert abs(row["diff"] - (row["mean_a"] - row["mean_b"])) < 1e-12 and row["lo"] <= row["diff"] <= row["hi"]
    assert all(r["world"] == "wall_drive" for r in pr) and not any("trees" in (r["a"], r["b"]) for r in pr)


def test_the_review_module_needs_torch_only_when_it_runs():
    tree = ast.parse((PKG / "zoo_review.py").read_text(encoding="utf-8"))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top |= {f"{node.module}.{a.name}" for a in node.names}
    assert not top & {"torch", "coachmodel.net", "coachmodel.zoo_net", "coachmodel.zoo"}
