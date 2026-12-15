"""Scoring: the verdicts on the four MOCK cases, the refusals, the order checks and confirmation. Owner: aryan."""

from __future__ import annotations

import copy
import json
import re
import shutil

import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
import pytest
import yaml

from equiplab import analysis, data, mock, plan as pl
from equiplab.__main__ import score_files

VERDICT = re.compile(r"^(B is better|A is better|no difference bigger than \d+(\.\d+)? \S.*|not enough shots yet "
                     r"\(need about \d+\))$")


@pytest.mark.parametrize("sport", ["squash", "tennis"])
def test_b_really_faster_is_called_and_confirmed(written, sport):
    sc = written[(sport, "faster")]["score"]
    assert [s["verdict"] for s in sc["sessions"]] == ["B is better", "B is better"]
    assert sc["overall"]["verdict"] == "B is better" and sc["overall"]["status"] == analysis.CONFIRMED
    for s in sc["sessions"]:
        res = s["goals"]["pace"]
        assert res["test"]["p"] <= 0.05 and res["d"]["d"] > 0 and res["d"]["enough"]
        for goal in ("zone", "depth", "consistency"):  # described, never called
            assert not s["goals"][goal]["primary"]


@pytest.mark.parametrize("sport", ["squash", "tennis"])
def test_no_difference_says_so_with_the_floor(written, sport):
    sc = written[(sport, "same")]["score"]
    for s in sc["sessions"]:
        assert s["kind"] == "none" and s["verdict"].startswith("no difference bigger than ")
        assert s["verdict"].endswith(" m/s") and VERDICT.match(s["verdict"])
        floor = s["goals"]["pace"]["floor"]["floor"]
        assert s["verdict"] == f"no difference bigger than {floor:.1f} m/s"
    assert sc["overall"]["status"] == analysis.CONFIRMED


def test_every_verdict_is_one_of_the_four(written):
    for case in written.values():
        for s in case["score"]["sessions"]:
            for res in s["goals"].values():
                if res.get("measured"):
                    assert VERDICT.match(res["verdict"]), res["verdict"]


def test_squash_zone_and_depth_come_from_shotqs_labels(written):
    s = written[("squash", "same")]["score"]["sessions"][0]
    for goal in ("zone", "depth", "consistency"):
        assert s["goals"][goal]["measured"], goal
    zone = s["goals"]["zone"]["kits"]["A"]["summary"]
    assert zone["kind"] == "share" and 0 < zone["judged"] <= 72
    t = written[("tennis", "same")]["score"]["sessions"][0]
    assert t["order_checked"] is False and any("no clock across clips" in n for n in t["notes"])
    assert any("not the speed off the racket" in n for n in t["notes"])


def test_the_score_json_is_report_only_and_mock(written):
    out = written[("squash", "faster")]["json"]
    assert out["report_only"] and out["mock"] and out["label"] == "MOCK"
    assert out["schema"] == analysis.SCORE_SCHEMA and out["plan_seal"] == written[("squash", "faster")]["plan"]["seal"]
    assert out["numbers"] and all(v["label"] for v in out["numbers"].values())


# ---- refusals ---------------------------------------------------------------------------------------------------

def _json_session(tmp_path, plan, name, order=None, block_of=None, effect=0.0, seed=1):
    """A MOCK hit table (.json, coach fixture shape) for plan, blocks in plan order unless order is given."""
    shots = mock.draws(plan, effect, np.random.default_rng(seed))
    blocks = order or [b["block"] for b in plan["blocks"]]
    shots = [s for b in blocks for s in shots if s["block"] == b]
    rows = mock.squash_rows(plan, name, shots)
    for r in rows:
        if block_of:
            r["block"] = block_of(r["block"])
    from coach.hits import MOCK_FIXTURE
    fx = json.loads(MOCK_FIXTURE.read_text())
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"label": "MOCK", "note": "equiplab test", "session": dict(fx["session"], session=name),
                                "rows": rows}))
    return str(path)


def test_refuses_a_tampered_plan(written, tmp_path):
    case = written[("squash", "faster")]
    plan = copy.deepcopy(case["plan"])
    plan["blocks"][0]["shots"] = 5
    with pytest.raises(pl.PlanError, match="changed after it was sealed"):
        score_files(plan, case["sessions"][:1], None, tmp_path / "o")


def test_refuses_blocks_that_do_not_match_the_plan(tmp_path):
    plan = mock.make_plan("squash")
    names = [b["block"] for b in plan["blocks"]]
    ok = _json_session(tmp_path, plan, "mock-2026-12-17-ok")
    assert data.load(ok, plan).name == "mock-2026-12-17-ok"
    unknown = _json_session(tmp_path, plan, "mock-2026-12-17-unknown", block_of=lambda b: "C9" if b == "A1" else b)
    with pytest.raises(data.DataError, match="not in the plan"):
        data.load(unknown, plan)
    swapped = names[:]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    out_of_order = _json_session(tmp_path, plan, "mock-2026-12-17-order", order=swapped)
    with pytest.raises(data.DataError, match="not the plan's"):
        data.load(out_of_order, plan)
    split = _json_session(tmp_path, plan, "mock-2026-12-17-split",
                          block_of=lambda b: names[0] if b == names[2] else b)
    with pytest.raises(data.DataError, match="split"):
        data.load(split, plan)


def test_refuses_a_session_played_before_the_plan_and_the_same_session_twice(tmp_path):
    plan = mock.make_plan("squash")
    early = data.load(_json_session(tmp_path, plan, "mock-2026-12-01-early"), plan)
    with pytest.raises(data.DataError, match="before the plan was sealed"):
        analysis.score(plan, [early])
    ok = data.load(_json_session(tmp_path, plan, "mock-2026-12-17-ok"), plan)
    with pytest.raises(data.DataError, match="twice"):
        analysis.score(plan, [ok, ok])
    undated = data.load(_json_session(tmp_path, plan, "mock-equiplab-undated"), plan)
    assert any("no date" in n for n in analysis.score(plan, [undated])["notes"])


def test_refuses_mock_mixed_with_real(written, tmp_path):
    case = written[("squash", "same")]
    src = case["sessions"][0]
    folder = tmp_path / "sessions" / "mock-2026-12-17-equiplab-squash-same"
    shutil.copytree(src, folder)
    t = pq.read_table(folder / "hits.parquet").to_pylist()
    for r in t[: len(t) // 2]:
        r["flags"] = ""
    pq.write_table(pa.Table.from_pylist(t), folder / "hits.parquet")
    with pytest.raises(data.DataError, match="MOCK and real rows are mixed"):
        data.load(str(folder), case["plan"])
    # a whole session of real serve tables beside a MOCK one
    tcase = written[("tennis", "same")]
    real = tmp_path / "real" / "sess-2026-12-20"
    shutil.copytree(tcase["sessions"][1], real)
    for p in real.rglob("table.json"):
        tb = json.loads(p.read_text())
        tb["label"] = "MEASURED"
        p.write_text(json.dumps(tb))
    info = yaml.safe_load((real / "session.yaml").read_text())
    info.update(mock=False, session="sess-2026-12-20")
    (real / "session.yaml").write_text(yaml.safe_dump(info))
    sessions = [data.load(tcase["sessions"][0], tcase["plan"]), data.load(str(real), tcase["plan"])]
    assert sessions[1].mock is False
    with pytest.raises(data.DataError, match="MOCK and real sessions are mixed"):
        analysis.score(tcase["plan"], sessions)
    one = next(real.rglob("table.json"))
    tb = json.loads(one.read_text())
    tb["label"] = "MOCK"
    one.write_text(json.dumps(tb))
    with pytest.raises(data.DataError, match="mixed in one session"):
        data.load(str(real), tcase["plan"])


# ---- not enough shots, the checks, confirmation -------------------------------------------------------------------

def test_too_few_blocks_says_not_enough_shots():
    plan = mock.make_plan("squash")
    sess = mock.session(plan, 0.0, np.random.default_rng(1))
    sess.shots = [s for s in sess.shots if s.block not in ("B3", "B4")]
    res = analysis.analyse(plan, sess, "pace")
    assert res["kind"] == "more" and res["verdict"] == "not enough shots yet (need about 126)"


def test_a_gap_too_small_for_the_shots_asks_for_more():
    plan = mock.make_plan("squash", per_block=5)
    found = []
    for seed in range(60):
        res = analysis.analyse(plan, mock.session(plan, 1.2, np.random.default_rng(seed), block_sd=0.0), "pace")
        if res["kind"] == "more" and res["test"]["p"] <= 0.05:
            found.append(res)
    assert found, "no seed gave a passing test with too few shots"
    res = found[0]
    need = 2 * res["d"]["need_per_kit"]
    assert res["verdict"] == f"not enough shots yet (need about {need})" and need > 40


def test_order_checks():
    plan = mock.make_plan("squash")
    used = [{"kit": k, "position": i + 1, "pair": i // 2 + 1, "score": float(i)}
            for i, k in enumerate("AAAABBBB")]
    c = analysis.checks(plan, used, 4.0, 2.0)
    assert c["order"]["b_later_by"] == pytest.approx(4.0) and c["order"]["explains"] and c["order_explains"]
    assert c["warmup"]["early"] and c["warmup"]["first_minutes"] == 2.0
    flat = [dict(u, kit=k, score=1.0 if k == "B" else 0.0) for u, k in zip(used, "ABBAABBA")]
    c = analysis.checks(plan, flat, 1.0, 9.0)
    assert not c["order_explains"] and not c["warmup"]["early"] and not c["warmup"]["carries"]


def _s(name, kind):
    return {"name": name, "kind": kind, "verdict": {"A": "A is better", "B": "B is better",
                                                     "none": "no difference bigger than 1.0 m/s",
                                                     "more": "not enough shots yet (need about 126)"}[kind]}


def test_confirmation():
    one = analysis.overall([_s("d1", "B")])
    assert one["status"] == analysis.FIRST_ONLY and one["verdict"] == "B is better"
    assert analysis.overall([_s("d1", "B"), _s("d2", "B")])["status"] == analysis.CONFIRMED
    held = analysis.overall([_s("d1", "B"), _s("d2", "none")])
    assert held["status"] == analysis.NOT_HELD and held["kind"] == "none" and held["previous"]["kind"] == "B"
    assert analysis.overall([_s("d1", "B"), _s("d2", "more")])["status"] == analysis.FIRST_ONLY
    assert analysis.overall([_s("d1", "more")])["verdict"].startswith("not enough shots yet")


def test_did_not_hold_end_to_end(tmp_path):
    plan = mock.make_plan("squash")
    first = data.load(_json_session(tmp_path, plan, "mock-2026-12-17-a", effect=2.0, seed=5), plan)
    later = data.load(_json_session(tmp_path, plan, "mock-2026-12-19-b", effect=0.0, seed=6), plan)
    sc = analysis.score(plan, [later, first])  # given out of order: scored in date order
    assert [s["name"] for s in sc["sessions"]] == ["mock-2026-12-17-a", "mock-2026-12-19-b"]
    assert [s["kind"] for s in sc["sessions"]] == ["B", "none"]
    assert sc["overall"]["status"] == analysis.NOT_HELD
