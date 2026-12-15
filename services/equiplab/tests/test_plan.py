"""The sealed plan: blocks in a balanced order from the seed, the gate, the seal, the session.yaml lines.
Owner: aryan."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone

import pytest

from equiplab import plan as pl

NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)


def _plan(**kw):
    args = dict(a="Frame X, strung at 25 lb", b="Frame X, strung at 28 lb", sport="squash", shot="drive", now=NOW)
    args.update(kw)
    return pl.make(**args)


def test_blocks_balanced_and_fixed_by_the_seed():
    p = _plan()
    kits = [b["kit"] for b in p["blocks"]]
    assert len(kits) == 8 and kits.count("A") == kits.count("B") == 4
    pairs = [kits[i:i + 2] for i in range(0, 8, 2)]
    assert all(sorted(x) == ["A", "B"] for x in pairs)
    assert sum(x[0] == "A" for x in pairs) == 2  # as many pairs start with A as with B
    assert [b["block"] for b in p["blocks"]] == [b["block"] for b in _plan()["blocks"]]  # same seed, same order
    orders = {tuple(b["kit"] for b in _plan(seed=s)["blocks"]) for s in range(12)}
    assert len(orders) > 1
    pos = [b["position"] for b in p["blocks"]]
    a, b = ([x for x, k in zip(pos, kits) if k == w] for w in "AB")
    assert sum(a) == sum(b)  # a steady drift falls equally on both kits
    assert pl.block_order(3, 10)[-1]["pair"] == 5


def test_gate_and_shots():
    p = _plan()
    assert p["gate"]["per_kit_needed"] == 63 and p["gate"]["shots_needed"] == 126
    assert p["per_block"] == 18 and p["gate"]["meets_gate"] and p["per_block_auto"]
    assert p["rule"]["min_scored_per_block"] == 12 and p["min_d_label"] == "ASSUMED"
    small = _plan(per_block=15)
    assert small["gate"]["planned_per_kit"] == 60 and not small["gate"]["meets_gate"]
    assert _plan(min_d=1.0)["gate"]["per_kit_needed"] == 16


def test_seal_and_tamper():
    p = _plan()
    assert len(p["seal"]) == 64 and pl.check(copy.deepcopy(p)) == p
    assert pl.check(json.loads(json.dumps(p))) is not None  # survives a round trip through JSON
    for change in (lambda q: q["blocks"][0].update(kit="A" if q["blocks"][0]["kit"] == "B" else "B"),
                   lambda q: q.update(min_d=0.3),
                   lambda q: q["kit"].update(B="something else"), lambda q: q["rule"].update(alpha=0.1)):
        q = copy.deepcopy(p)
        change(q)
        with pytest.raises(pl.PlanError, match="changed after it was sealed"):
            pl.check(q)
    with pytest.raises(pl.PlanError, match="not an equiplab plan"):
        pl.check({"schema": "something"})


def test_refusals():
    with pytest.raises(pl.PlanError):
        _plan(n_blocks=6)
    with pytest.raises(pl.PlanError):
        _plan(n_blocks=9)
    with pytest.raises(pl.PlanError):
        _plan(b="Frame X, strung at 25 lb")
    with pytest.raises(pl.PlanError, match="Ghost measures only"):
        _plan(shot="boast")
    with pytest.raises(pl.PlanError):
        _plan(a="x" * 200)
    with pytest.raises(pl.PlanError):
        _plan(per_block=2)
    assert pl.shot_name("tennis", "First Serve") == ("first", "first serve")


def test_kit_is_assumed_and_the_snippet_names_each_block():
    p = _plan()
    assert p["kit"]["label"] == "ASSUMED" and "no string tension" in p["kit"]["note"]
    assert _plan(mock=True)["kit"]["label"] == "ASSUMED (MOCK)"
    snip = p["session_yaml"]
    assert "blocks:" in snip and "Kit A: Frame X, strung at 25 lb" in snip
    for b in p["blocks"]:
        assert f"CLIP_FOR_{b['block']}: {b['block']}    # block {b['position']} of 8: kit {b['kit']}, 18 shots" in snip
    tennis = _plan(sport="tennis", shot="first")
    assert "python -m serve table" in tennis["session_yaml"]
    assert tennis["how_to_run"][0].startswith("Warm up fully first")
    assert any("Swap the kit between blocks" in s for s in p["how_to_run"])
