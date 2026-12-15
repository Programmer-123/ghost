"""The reviewer's post-hoc rows: paired differences, strict rows, the repeat of the run's own loop rows, and
phase 1's bars read for other models. No torch is needed for these tests. Owner: aryan."""

from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path

import numpy as np

from coachmodel import baselines as B
from coachmodel import data
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import zoo_review as R

PKG = Path(__file__).resolve().parents[1]


class _WithBody:
    """A fitted baseline plus a body-shift forecast, as the networks give through forecast()."""

    def __init__(self, base, body):
        self.base, self.body = base, body

    def predict(self, x):
        return self.base.predict(x)

    def forecast(self, x):
        return {"body_mu": self.body}


GOOD = {"crps_k0": 0.08, "crps_k1_tested": 0.07, "crps_k0_same": 0.1, "cover": 0.80, "cover_k0": 0.79,
        "cover_k3": 0.81, "cover_level": {"rec": 0.80, "club": 0.80, "elite": 0.80}, "body_mae": 0.8,
        "prior_body_mae": 1.0, "warp_crps_k0": 0.10, "warp_cover_k0": 0.70}
B5 = {"wall_drive": 0.1, "wall_drive_warp": 0.15}
IDS = ["P1", "P2", "P3", "P4", "P5", "P7", "P8", "P3_strict", "P4_strict", "P5_strict", "P7_strict", "P8_strict",
       "P9", "P10"]


def _lp(gain=0.120, strict_gain=0.110, elite_shift=0.15, elite_keeps=30, harm_rec=0.0, null_keep=0.05, trap=0.0,
        warp_harm=0.0):
    """Loop rows for a model X, its strict loop X_strict and M0 (mean G 0.100), as lp(world, method, level)."""
    def row(world, method, level="all"):
        g = {"X": gain, "X_strict": strict_gain, R.M0: 0.100}[method]
        r = {"mean_G": g, "mean_G_lo": g - 0.01, "mean_G_hi": g + 0.01, "keeps": 30, "players": 1200,
             "mean_kept_shift_nu": 0.6, "harm_rate": 0.0, "keep_rate": 0.25, "trap_keep_rate": trap,
             "trap_players": 466}
        if world == "wall_drive_null":
            r |= {"keep_rate": null_keep, "keeps": round(null_keep * 1200)}
        if world == "wall_drive_warp":
            r["harm_rate"] = warp_harm
        if world == "wall_drive" and level == "elite":
            r |= {"mean_kept_shift_nu": elite_shift, "keeps": elite_keeps}
        if world == "wall_drive" and level == "rec":
            r["harm_rate"] = harm_rec
        return r
    return row


def _read(parts=None, **kw):
    return {r["id"]: r["reading"] for r in R.bar_rows("X", GOOD | (parts or {}), B5, _lp(**kw))}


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


def test_bar_rows_read_the_phase1_formulas():
    got = {r["id"]: r for r in R.bar_rows("X", GOOD, B5, _lp())}
    assert list(got) == IDS and all(r["model"] == "X" and "status" not in r for r in got.values())
    # 0.110 is under 1.15 x M0's 0.100 and 0.120 is over it; everything else sits inside its bar
    assert {k: r["reading"] for k, r in got.items()} == {i: "FAIL" if i == "P3_strict" else "PASS" for i in IDS}
    assert got["P1"]["value"] == "CRPS X 0.0800, B5 0.1000, ratio 0.800"
    assert got["P2"]["value"] == "overall 0.800; rec 0.800, club 0.800, elite 0.800 (alone: k0 0.790, k3 0.810)"
    assert got["P4"]["value"] == "elite 0.150 (30 keeps), rec 0.600 (30 keeps)"
    assert got["P5"]["value"] == "0.050 (60 of 1200)" and got["P7"]["value"] == "0.000 of 466 trap players"
    assert got["P8"]["value"] == "coverage 0.700; harm rec 0.000, club 0.000, elite 0.000; CRPS X 0.1000, B5 0.1500"
    assert got["P9"]["value"] == "X 0.8000, prior 1.0000, ratio 0.800"
    assert got["P10"]["value"] == "CRPS at k=1 0.0700, same candidates at k=0 0.1000, ratio 0.700"
    assert _read({"crps_k0": 0.095})["P1"] == "FAIL"
    assert _read({"cover": 0.87})["P2"] == "FAIL"
    assert _read({"cover_level": {"rec": 0.69, "club": 0.80, "elite": 0.80}})["P2"] == "FAIL"
    assert _read(harm_rec=0.11, gain=0.2)["P3"] == "FAIL"  # the gain is there, the rec harm cap of 0.10 is broken
    big = _read(elite_shift=0.25)
    assert big["P4"] == "FAIL" and big["P4_strict"] == "FAIL"  # 0.25 is over rec 0.6 / 3
    few = _read(elite_keeps=19)
    assert few["P4"] == "REPORT" and few["P4_strict"] == "REPORT"  # under 20 elite keeps the bar is not judged
    assert _read(null_keep=0.11)["P5"] == "FAIL" and _read(trap=0.06)["P7"] == "FAIL"
    assert _read({"warp_cover_k0": 0.64})["P8"] == "FAIL" and _read({"warp_crps_k0": 0.16})["P8"] == "FAIL"
    assert _read(warp_harm=0.08)["P8"] == "FAIL"  # over the elite cap of 1.5 x 0.05
    assert _read({"body_mae": 0.9})["P9"] == "FAIL" and _read({"crps_k1_tested": 0.09})["P10"] == "FAIL"
    no_body = {k: v for k, v in GOOD.items() if "body" not in k}
    assert {r["id"]: r["reading"] for r in R.bar_rows("X", no_body, B5, _lp())}["P9"] == R.NOT_MEASURED


def test_same_as_phase1_compares_value_text_and_verdict():
    mine = [{"id": "P1", "value": "a", "reading": "PASS"}, {"id": "P3_strict", "value": "b", "reading": "FAIL"}]
    assert R.same_as_phase1(mine, [{"id": "P1", "value": "a", "status": "PASS"}]) == {"rows": 1, "identical": True}
    assert R.same_as_phase1(mine, [{"id": "P1", "value": "a", "status": "FAIL"}])["identical"] is False
    assert R.same_as_phase1(mine, [{"id": "P1", "value": "c", "status": "PASS"}])["identical"] is False
    assert R.same_as_phase1(mine, []) == {"rows": 0, "identical": False}


def test_forecast_parts_match_the_bakeoff_arithmetic(spec_world, test_world):
    ridge = B.PooledRidge().fit(spec_world, 3)
    comp = B.compliance_by_level(spec_world, np.flatnonzero(spec_world.split != 2))
    x = {k: B.make_inputs(test_world, ctx=k) for k in ("k0", "k1", "k3")}
    got = R.forecast_parts(ridge, {"wall_drive": test_world}, comp)
    assert set(got) == {"crps_k0", "crps_k1_tested", "crps_k0_same", "cover", "cover_k0", "cover_k3",
                        "cover_level"}  # a table model forecasts no body shift, and no warp world was given
    c0, c1 = M.crps_gauss(*ridge.predict(x["k0"]), test_world.G), M.crps_gauss(*ridge.predict(x["k1"]), test_world.G)
    tested = x["k1"].query[:, :, R.F.QUERY_NAMES.index("tested_exact")] > 0
    assert tested.any() and not tested.all()
    assert got["crps_k0"] == float(c0.mean()) and got["crps_k1_tested"] == float(c1[tested].mean())
    assert got["crps_k0_same"] == float(c0[tested].mean())
    cov = [M.covered(*ridge.predict(x[k]), test_world.G) for k in ("k0", "k3")]
    assert got["cover_k0"] == float(cov[0].mean()) and got["cover_k3"] == float(cov[1].mean())
    assert abs(got["cover"] - (got["cover_k0"] + got["cover_k3"]) / 2) < 1e-12
    n = np.bincount(test_world.level, minlength=3)
    assert abs(sum(got["cover_level"][lv] * n[i] for i, lv in enumerate(P.LEVELS)) / n.sum() - got["cover"]) < 1e-12
    exact = R.forecast_parts(_WithBody(ridge, test_world.body), {"wall_drive": test_world}, comp)
    assert exact["body_mae"] == 0.0 and exact["prior_body_mae"] > 0.0
    prior = B.prior_body(x["k0"], comp)
    same = R.forecast_parts(_WithBody(ridge, prior), {"wall_drive": test_world, "wall_drive_warp": test_world}, comp)
    assert same["body_mae"] == same["prior_body_mae"] == exact["prior_body_mae"]
    assert same["warp_crps_k0"] == got["crps_k0"] and same["warp_cover_k0"] == got["cover_k0"]


def test_phase1_bars_for_every_model_and_the_check_against_phase1(spec_world, test_world, tmp_path):
    ridge = B.PooledRidge().fit(spec_world, 3)
    models = {"NET": ridge, "TWIN": B.PopLevel().fit(spec_world, 3)}
    tests = {"wall_drive": test_world} | {wn: data.test_world(wn, P.SIZES["tiny"], 11, procs=1)
                                          for wn in ("wall_drive_warp", "wall_drive_null")}
    rows, _, _ = R.review_rows(models, tests, 11, [], log=lambda s: None)
    models["NET"] = _WithBody(ridge, test_world.body)  # the same forecasts, now with a (perfect) body shift
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "B5.pkl").write_bytes(pickle.dumps(ridge))
    res = {"mode": "tiny", "seed": 11}
    out = R.phase1_bars(models, tmp_path, res, tests, rows, procs=1)
    assert out["reproduced"] == {"rows": 0, "identical": False} and out["note"] == R.BARS_NOTE
    assert out["second_seed"] == []  # no seed-1 model is cached yet
    (tmp_path / "models" / "NET_s1.pkl").write_bytes(pickle.dumps(models["NET"]))
    (tmp_path / "models" / "TWIN_s1.pkl").write_bytes(pickle.dumps(models["TWIN"]))
    s1 = R.phase1_bars(models, tmp_path, res, tests, rows, procs=1)["second_seed"]
    assert [(r["model"], r["seed"]) for r in s1] == [("NET", 1), ("TWIN", 1)]
    assert s1[0]["p9_ratio"] == 0.0 and "p9_ratio" not in s1[1] and abs(s1[0]["p1_ratio"] - 1.0) < 1e-12
    assert s1[0]["p10_ratio"] == s1[0]["parts"]["crps_k1_tested"] / s1[0]["parts"]["crps_k0_same"]
    (tmp_path / "models" / "NET_s1.pkl").unlink()
    (tmp_path / "models" / "TWIN_s1.pkl").unlink()
    assert [r["model"] for r in out["rows"]] == ["NET"] * 14 + ["TWIN"] * 14
    assert [r["id"] for r in out["rows"]] == IDS * 2
    net = {r["id"]: r for r in out["rows"] if r["model"] == "NET"}
    twin = {r["id"]: r for r in out["rows"] if r["model"] == "TWIN"}
    assert net["P1"]["value"].endswith("ratio 1.000") and net["P9"]["value"].startswith("NET 0.0000, prior ")
    assert net["P9"]["reading"] == "PASS" and twin["P9"]["reading"] == R.NOT_MEASURED
    comp = B.compliance_by_level(spec_world, np.flatnonzero(spec_world.split != 2))
    assert out["compliance_by_level"] == comp.tolist()  # rebuilt from the same training players as the fixture
    p1 = tmp_path / "phase1"
    p1.mkdir()
    old = [{"id": r["id"], "value": r["value"], "status": r["reading"]} for r in net.values()
           if "strict" not in r["id"]]  # phase 1 has no strict rows
    (p1 / "results.json").write_text(json.dumps({"bars": old}), encoding="utf-8")
    again = R.phase1_bars(models, tmp_path, res | {"phase1_dir": str(p1)}, tests, rows, procs=1)
    assert again["reproduced"] == {"rows": 9, "identical": True} and again["rows"] == out["rows"]
    old[0]["value"] = "CRPS NET 9.9999, B5 9.9999, ratio 1.000"
    (p1 / "results.json").write_text(json.dumps({"bars": old}), encoding="utf-8")
    worse = R.phase1_bars(models, tmp_path, res | {"phase1_dir": str(p1)}, tests, rows, procs=1)
    assert worse["reproduced"] == {"rows": 9, "identical": False}


def test_add_review_stops_before_the_work_when_its_file_is_there(tmp_path):
    (tmp_path / "zoo_results_with_review.json").write_text("{}", encoding="utf-8")
    try:
        R.add_review(tmp_path, log=lambda s: None)
    except P.CoachModelError as e:
        assert "already exists" in str(e)
    else:
        raise AssertionError("an existing review file must stop the review")
