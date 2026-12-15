"""The block contrast: shotq contrast's answer (run as a subprocess), and honest below the minimum. Owner: aryan.

MOCK: the two-block MOCK session. In block `deep` the in-zone drives were made with more shoulder turn.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from coach.hits import read_parquet
from targetmode import mock, stats, zone
from targetmode.targets import parse_entry
from targetmode.tests.conftest import shotq

SERVICES = Path(__file__).resolve().parents[2]


def _drives(mock_session, labels, block):
    rows = {r["hit_id"]: r for r in read_parquet(mock_session["proc"] / "hits.parquet")}
    present = [m for m in stats.MEASURES if m in next(iter(rows.values()))]
    js = zone.judge_block(labels, parse_entry(block, mock.TARGETS[block], block))
    return [stats.Drive(j.hit_id, j.zone == zone.IN, {m: rows[j.hit_id].get(m) for m in present})
            for j in js if j.zone in (zone.IN, zone.MISS)]


def test_same_d_p_and_verdict_as_shotq_contrast_on_its_box(mock_session, block_labels):
    m = mock_session
    theirs = shotq("contrast", m["tmp"], m["raw"], m["proc"], "deep", mock.TARGETS["deep"], m["tmp"] / "con-deep")
    mine = stats.contrast(_drives(m, block_labels["deep"], "deep"))
    assert (mine["n_in"], mine["n_miss"]) == (theirs["n_good"], theirs["n_bad"])
    assert mine["status"] == theirs["status"] == "ok"
    by = {r["measure"]: r for r in theirs["measures"]}
    for r in mine["measures"]:
        t = by[r["measure"]]
        assert r["verdict"] == t["verdict"], r["measure"]
        if "p_perm" in r:
            # shotq writes six decimals
            assert r["d"] == pytest.approx(t["d"], abs=1e-6)
            assert r["p_perm"] == pytest.approx(t["p_perm"], abs=1e-6)
    sep = stats.separating(mine)
    assert [s["measure"] for s in sep] == ["shoulder_turn_deg"] and sep[0]["direction"] == "higher"


def test_below_the_minimum_nothing_is_tested_and_leads_are_untested(mock_session, block_labels):
    res = stats.contrast(_drives(mock_session, block_labels["low"], "low"))
    assert res["status"] == stats.NOT_ENOUGH and res["measures_tested"] == 0
    assert (res["n_in"], res["n_miss"]) == (4, 8)
    assert stats.separating(res) == []
    leads = stats.leads(res)
    assert 1 <= len(leads) <= 2 and all(ld["verdict"] == stats.NOT_ENOUGH for ld in leads)
    few = stats.contrast([d for d in _drives(mock_session, block_labels["low"], "low")][:6])
    assert stats.leads(few) == [] or all(ld["n_in"] >= stats.LEAD_MIN for ld in stats.leads(few))


def test_no_clear_difference_when_nothing_differs():
    rng = np.random.default_rng(3)
    drives = [stats.Drive(f"h{i}", i % 2 == 0, {"elbow_deg": float(rng.normal(140, 5))}) for i in range(24)]
    res = stats.contrast(drives, measures=("elbow_deg",))
    assert res["status"] == "ok" and res["measures"][0]["verdict"] == stats.NO_CLEAR


def test_constants_still_match_shotq_contrast():
    """Copied, never imported: shotq/contrast.py's own text must still say the same."""
    text = (SERVICES / "shotq" / "contrast.py").read_text()
    for name in ("MIN_PER_GROUP", "BOOT", "PERM", "HOLDOUT_K", "MIN_FOLD_PER_GROUP"):
        assert int(re.search(rf"^{name} = (\d+)", text, re.M).group(1)) == getattr(stats, name), name
    for name in ("ALPHA", "POWER"):
        assert float(re.search(rf"^{name} = ([\d.]+)", text, re.M).group(1)) == getattr(stats, name), name
    measures = re.search(r"^MEASURES = \((.*?)\)", text, re.M | re.S).group(1)
    assert tuple(re.findall(r'"(\w+)"', measures)) == stats.MEASURES
