"""The squash pack when a session left the hand speed out on purpose (coach/hit_table.py LEFT_OUT: a 4K60 session).
Owner: aryan.

The kernel builds the strikes on the features every gated strike has, as model/data.py's dataset does, so K1 still
matches model/evaluate.py to 1e-9 on a 60 fps table. On 120 and 240 fps tables the features are the nine they always
were. Every table here is MOCK (model/synthetic.py's session and the fixture).
"""

from __future__ import annotations

import copy
from dataclasses import replace

from coach.hit_table import FEATURE_COLUMNS, LEFT_OUT
from coach.hits import HitTable
from strike.checks import k1
from strike.packs import squash

WHY = LEFT_OUT["hand_speed_mps"]
EIGHT = tuple(c for c in FEATURE_COLUMNS if c != "hand_speed_mps")


def at_60(table: HitTable, every: int = 1) -> HitTable:
    rows = copy.deepcopy(table.rows)
    for i, r in enumerate(rows):
        if i % every == 0:
            r["hand_speed_mps"] = None
            r["flags"] = "; ".join(f for f in (r.get("flags"), WHY) if f)
    return replace(table, rows=rows)


def test_120_and_240_fps_strikes_keep_the_nine_features(table: HitTable, fixture_table: HitTable) -> None:
    for t in (table, fixture_table):
        assert squash.features_for(squash.events_from_table(t)) == FEATURE_COLUMNS


def test_60_fps_strikes_are_built_without_hand_speed_and_k1_still_matches(table: HitTable) -> None:
    for t in (at_60(table), at_60(table, every=3)):  # every hit 4K60, or a mix with 240 fps hits
        events = squash.events_from_table(t)
        assert squash.features_for(events) == EIGHT
        c = k1(t, shuffles=5)
        assert c.status == "PASS", c.line()
        assert c.data["strikes"] == 184 and c.data["largest_difference"] <= 1e-9  # no strike dropped


def test_an_unclean_strike_never_decides_the_features(table: HitTable) -> None:
    rows = copy.deepcopy(table.rows)
    odd = next(r for r in rows if not r["clean"])
    odd.update(hand_speed_mps=None, flags=f"{odd['flags']}; {WHY}")
    assert squash.features_for(squash.events_from_table(replace(table, rows=rows))) == FEATURE_COLUMNS
