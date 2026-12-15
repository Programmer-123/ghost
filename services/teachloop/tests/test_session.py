"""Tests for the real-study commands: session new, cue, score, pool, and the CLI. Owner: aryan.

The page is stood in for by simulated people (demonstrators.py) whose demos are written in the page's
teachloop-demos-v1 format, with times from a pretend clock. Tiny settings: 4 attempts per block, 20 test starts.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from teachloop import io
from teachloop.__main__ import main
from teachloop.demonstrators import block, draw_person
from teachloop.episode import Log, validate
from teachloop.experiment import rng_for
from teachloop.params import Params
from teachloop.session import (DEMOS_SCHEMA, SessionError, coin, crossover_test, episode_id, first_seals,
                               make_cue, new_session, pool_scores, pool_text, rule, score_session)
from teachloop.task import Batch

P = Params()
TINY = replace(P, learner=replace(P.learner, eval_starts=20))
N = 4


class Clock:
    def __init__(self) -> None:
        self.t = datetime(2027, 3, 1, 9, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.t += timedelta(seconds=10)
        return self.t


def page_block(session: dict, k: int, person_seed: int, clock: Clock, cue: dict | None = None) -> dict:
    """What the page writes for block k: simulated person's attempts from the session's start states."""
    s = np.asarray(session["starts"][k - 1])
    starts = Batch(pusher=s[:, :2].copy(), box=s[:, 2:].copy(), motion=np.zeros((len(s), 3)))
    person = draw_person("x", rng_for(person_seed, 0), P.population)
    d, _ = block(person, len(s), rng_for(person_seed, k), P, starts=starts)
    atts = []
    for i in range(len(s)):
        t0, t1 = clock(), clock()
        atts.append({"index": i, "label": "MEASURED", "start": s[i].tolist(), "started_at": t0.isoformat(),
                     "ended_at": t1.isoformat(), "input": "mouse", "done_at_step": None,
                     "states": d.states[i].tolist(), "actions": d.actions[i].tolist(),
                     "final_box": d.final_box[i].tolist(), "in_goal": False})
    return {"block": k, "cued": cue is not None, "cue_id": cue["cue_id"] if cue else None,
            "cue_seal_hash": cue["seal_hash"] if cue else None, "attempts": atts}


def doc(session: dict, blocks: list[dict]) -> dict:
    return {"schema": DEMOS_SCHEMA, "label": "MEASURED", "participant": session["participant"],
            "session_id": session["session_id"], "task": session["task_name"], "dt": 0.05, "steps": 160,
            "complete": len(blocks) == 3, "blocks": blocks}


def full_session(code: str, seed: int, person_seed: int) -> tuple[dict, Log, dict, list[dict]]:
    """A whole session through the functions: (session, episode log, score report, the blocks)."""
    clock = Clock()
    sess = new_session(code, seed, N)
    log = first_seals(sess, clock)
    k = sess["cue_before"]
    blocks = [page_block(sess, b, person_seed, clock) for b in range(1, k)]
    cue, entry, _ = make_cue(sess, log.lines, [doc(sess, blocks[-1:])], TINY, clock)
    cue["seal_hash"] = log.add(entry)["hash"]
    blocks.append(page_block(sess, k, person_seed, clock, cue))
    if k == 2:
        blocks.append(page_block(sess, 3, person_seed, clock))
    report, entries = score_session(sess, log.lines, [doc(sess, blocks)], TINY, clock)
    for e in entries:
        log.add(e)
    return sess, log, report, blocks


def test_session_new_is_deterministic_and_refuses_names():
    a, b = new_session("P01", 7, N), new_session("P01", 7, N)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert new_session("P01", 8, N)["starts"] != a["starts"]
    assert len(a["starts"]) == 3 and all(len(blk) == N for blk in a["starts"])
    for bad in ("aryan", "Aryan Smith", "P 01", "", "p01"):
        with pytest.raises(SessionError):
            new_session(bad, 1, N)


def test_the_crossover_coin_is_balanced():
    orders = [coin(s) for s in range(4000)]
    assert set(orders) == {2, 3}
    assert orders.count(2) == 2000  # permuted blocks of four: exactly balanced
    for g in range(0, 4000, 4):
        assert sorted(orders[g:g + 4]) == [2, 2, 3, 3]
    first26 = [coin(s) for s in range(1, 27)]
    assert abs(first26.count(2) - first26.count(3)) <= 2
    assert orders[:40] != [coin(s) for s in range(1, 41)]  # it really depends on the seed


@pytest.mark.parametrize("seed", [1, 2])
def test_a_whole_session_seals_before_results_and_chains(seed):
    sess, log, report, _ = full_session("P01", seed, 30 + seed)
    assert validate(log.lines) == []
    kinds = [(e["kind"], e["episode_id"]) for e in log.lines]
    k = sess["cue_before"]
    cued = episode_id(sess, k)
    assert kinds.index(("seal", cued)) < kinds.index(("result", cued))
    seal = next(e for e in log.lines if e["kind"] == "seal" and e["episode_id"] == cued)
    assert seal["forecast"]["label"] == "PREDICTED" and seal["instruction"]["id"] in P.population.faults
    results = [e for e in log.lines if e["kind"] == "result"]
    assert len(results) == 3 and all(r["measured"]["label"] == "MEASURED" for r in results)
    assert all("simulated" in r["measured"]["unit"] for r in results)
    g = report["gains"]
    assert g["cued_minus_uncued"] == pytest.approx(g["cued"] - g["uncued"], abs=1e-6)
    sign = 1 if k == 2 else -1
    assert g["period_difference"] == pytest.approx(sign * g["cued_minus_uncued"], abs=1e-6)
    assert report["parity"]["max_final_gap_m"] < 1e-12
    assert report["report_only"] is True


def test_the_same_inputs_give_the_same_scores():
    r1 = full_session("P02", 3, 40)[2]
    r2 = full_session("P02", 3, 40)[2]
    assert r1 == r2


def test_cue_refuses_once_the_cued_block_was_played_or_twice():
    clock = Clock()
    sess = new_session("P03", 1, N)
    log = first_seals(sess, clock)
    k = sess["cue_before"]
    blocks = [page_block(sess, b, 5, clock) for b in range(1, 4)]
    with pytest.raises(SessionError, match="before"):
        make_cue(sess, log.lines, [doc(sess, blocks)], TINY, clock)
    _, entry, _ = make_cue(sess, log.lines, [doc(sess, blocks[:k - 1])], TINY, clock)
    log.add(entry)
    with pytest.raises(SessionError, match="already sealed"):
        make_cue(sess, log.lines, [doc(sess, blocks[:k - 1])], TINY, clock)


def test_score_refuses_without_a_sealed_forecast_or_with_a_late_seal():
    clock = Clock()
    sess = new_session("P04", 1, N)
    log = first_seals(sess, clock)
    blocks = [page_block(sess, b, 6, clock) for b in range(1, 4)]
    with pytest.raises(SessionError, match="no forecast"):
        score_session(sess, log.lines, [doc(sess, blocks)], TINY, clock)
    # a forecast sealed after the cued block was already played is refused at scoring
    k = sess["cue_before"]
    _, entry, _ = make_cue(sess, log.lines, [doc(sess, blocks[:k - 1])], TINY, clock)
    h = log.add(entry)["hash"]
    blocks[k - 1]["cued"], blocks[k - 1]["cue_seal_hash"] = True, h
    with pytest.raises(SessionError, match="started before its seal"):
        score_session(sess, log.lines, [doc(sess, blocks)], TINY, clock)


def test_score_refuses_a_cue_file_that_does_not_match_the_seal():
    sess, log, _, blocks = full_session("P05", 2, 7)
    bad = Log(log.lines[:3])  # the seals only
    k = sess["cue_before"]
    blocks[k - 1]["cue_seal_hash"] = "0" * 64
    with pytest.raises(SessionError, match="does not match"):
        score_session(sess, bad.lines, [doc(sess, blocks)], TINY, Clock())


def test_a_tampered_episode_file_is_caught():
    _, log, _, _ = full_session("P06", 1, 8)
    lines = [dict(e) for e in log.lines]
    lines[2] = {**lines[2], "forecast": {**lines[2]["forecast"], "value": 99.0}}
    assert any("hash" in p for p in validate(lines))


def test_crossover_test_matches_power_py():
    from teachloop.power import _welch_p
    r = np.random.default_rng(0)
    e, l = r.normal(20, 10, 13), r.normal(0, 10, 13)
    t = crossover_test(e, l)
    assert t.p_one_sided == pytest.approx(float(_welch_p(e[None], l[None])[0]), rel=1e-9)
    assert t.estimate == pytest.approx((e.mean() - l.mean()) / 2)
    assert t.ci95[0] < t.ci90[0] < t.estimate < t.ci90[1] < t.ci95[1]
    assert rule(t) == "PASS"
    assert rule(crossover_test(r.normal(0, 4, 13), r.normal(0, 4, 13))) in ("KILL", "NOT ENOUGH EVIDENCE")


def fake_score(code: str, cue_before: int, d: float) -> dict:
    return {"schema": "teachloop-score-v1", "participant": code, "cue_before": cue_before, "ceiling": False,
            "gains": {"period_difference": d, "cued_minus_uncued": d if cue_before == 2 else -d},
            "forecast_score": {"error": 1.0, "inside_interval": True}}


def test_pool_warns_pilot_below_26_and_claims_a_verdict_from_26():
    r = np.random.default_rng(1)
    small = [fake_score(f"P{i:02d}", 2 + i % 2, (30 if i % 2 == 0 else -30) + r.normal(0, 5)) for i in range(6)]
    rep = pool_scores(small)
    assert rep["pilot"] and rep["verdict"].startswith("PILOT") and rep["rule_output"] == "PASS"
    assert "PILOT" in pool_text(rep).splitlines()[0]
    big = [fake_score(f"P{i:02d}", 2 + i % 2, (30 if i % 2 == 0 else -30) + r.normal(0, 5)) for i in range(26)]
    rep = pool_scores(big)
    assert not rep["pilot"] and rep["verdict"] == "PASS"
    assert rep["test"]["ci95"][0] < rep["test"]["estimate"] < rep["test"]["ci95"][1]
    assert pool_scores(small[:3])["test"] is None  # one order has fewer than 2 people
    with pytest.raises(SessionError, match="twice"):
        pool_scores(small + small[:1])


def test_cli_end_to_end(tmp_path, capsys, monkeypatch):
    """new, cue, score, pool through the command line, with demo files as the page would download them."""
    import teachloop.session as study
    clock = Clock()
    monkeypatch.setattr(study, "utc_now", clock)
    folders = []
    for i, seed in enumerate((1, 2)):
        f = tmp_path / f"P1{i}"
        code = f"P1{i}"
        assert main(["session", "new", "--participant", code, "--seed", str(seed), "--demos", str(N),
                     "--out", str(f)]) == 0
        assert main(["session", "new", "--participant", code, "--seed", "1", "--out", str(f)]) == 1  # no overwrite
        sess = io.read_json(f / "session.json")
        k = sess["cue_before"]
        blocks = [page_block(sess, b, 50 + i, clock) for b in range(1, k)]
        (tmp_path / f"{code}-pre.json").write_text(json.dumps(doc(sess, blocks[-1:])))
        assert main(["session", "cue", "--session", str(f), "--demos", str(tmp_path / f"{code}-pre.json")]) == 0
        cue = io.read_json(f / "cue.json")
        assert cue["before_block"] == k and len(cue["seal_hash"]) == 64 and "forecast" not in cue
        assert main(["session", "cue", "--session", str(f), "--demos", str(tmp_path / f"{code}-pre.json")]) == 1
        blocks.append(page_block(sess, k, 50 + i, clock, cue))
        if k == 2:
            blocks.append(page_block(sess, 3, 50 + i, clock))
        (tmp_path / f"{code}-all.json").write_text(json.dumps(doc(sess, blocks)))
        assert main(["session", "score", "--session", str(f), "--demos", str(tmp_path / f"{code}-all.json")]) == 0
        assert main(["session", "score", "--session", str(f), "--demos", str(tmp_path / f"{code}-all.json")]) == 1
        assert main(["check", str(f / "episodes.jsonl")]) == 0
        folders.append(str(f))
    out = capsys.readouterr().out
    assert "cued minus uncued" in out and "SIMULATED ROBOT" in out
    assert main(["session", "pool", "--sessions", *folders]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PILOT") and "CANNOT TEST" in out
    assert main(["page-check"]) == 0
    assert "TeachPhysics.replay" in capsys.readouterr().out
