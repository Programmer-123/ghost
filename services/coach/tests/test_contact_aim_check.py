"""The report-only check of the ASSUMED contact slope (coach/contact_aim_check.py) on made-up hits.

What is checked: it finds a slope that was put in, it stays quiet with too few hits or a contact point that
barely moves, it never opens a trial session, and it writes nothing and changes nothing in the coach.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import random
from pathlib import Path

import pytest

from coach import contact_aim_check as cac
from coach import rules_fix
from coach.hits import HitTable, HitTableError, load_mock

SESSION = "2026-12-03-pilot"


def table_of(hits: list[tuple[str, float, float]], *, session: str = SESSION, hand: str = "right") -> HitTable:
    """A made-up real table: one clean drive per (block, contact point in m, aim in degrees towards the
    forehand wall). Each hit is launched that far off the line from the hitting spot to the target."""
    base = load_mock()
    geo = dataclasses.replace(base.geometry, hand=hand)
    side = 1.0 if hand == "right" else -1.0
    on_line = math.degrees(math.atan2(geo.target[0] - geo.contact[0], geo.contact[2]))
    rows = [{"hit_id": f"{session}-{i:03d}", "session": session, "block": block, "event": "drive", "clean": True,
             "player_id": base.player, cac.COLUMN: x, "launch_dir_deg": on_line + side * aim}
            for i, (block, x, aim) in enumerate(hits, start=1)]
    return HitTable(session=session, rows=rows, source="test", mock=False, geometry=geo, geometry_label="MEASURED",
                    player=base.player)


def early_and_late(slope: float, *, noise_deg: float = 0.0, seed: int = 4, block: str = "P4") -> list[tuple]:
    """Five early and five late contacts in one recording: the contact point 12 cm either side of 20 cm."""
    rng = random.Random(seed)
    xs = [0.20 + s * 0.12 + rng.gauss(0.0, 0.015) for s in (+1,) * 5 + (-1,) * 5]
    return [(block, x, 1.0 + slope * (x - 0.20) + rng.gauss(0.0, noise_deg)) for x in xs]


def test_it_reads_the_coachs_own_assumption() -> None:
    assert cac.ASSUMED_SLOPE == -rules_fix.CONTACT_AIM_DEG_PER_M == rules_fix.AIM_MODELS[cac.COLUMN][0]


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("slope", [-60.0, -40.0])
def test_it_finds_the_slope_that_was_put_in(slope: float, hand: str) -> None:
    out = cac.check([table_of(early_and_late(slope), hand=hand)])
    for found in (out["across_hits"], out["within_blocks"]):
        assert found["reported"] and found["hits"] == 10
        assert found["slope_deg_per_m"] == pytest.approx(slope) and found["interval"] == pytest.approx((slope, slope))
    assert out["across_hits"]["assumed_inside"] is False or slope == -60.0
    assert out["label"] == "MEASURED" and out["blocks"] == [f"{SESSION}/P4"] and out["rows"]["used"] == 10


def test_the_interval_widens_with_the_scatter_of_the_balls() -> None:
    quiet = cac.check([table_of(early_and_late(-40.0, noise_deg=0.5))])["across_hits"]
    loud = cac.check([table_of(early_and_late(-40.0, noise_deg=3.0))])["across_hits"]
    for found in (quiet, loud):
        low, high = found["interval"]
        assert low < found["slope_deg_per_m"] < high and low < -40.0 < high  # the slope put in is inside
    assert loud["interval"][1] - loud["interval"][0] > 3 * (quiet["interval"][1] - quiet["interval"][0])
    assert quiet["assumed_inside"] is False  # ten quiet balls can tell 40 from 60
    assert cac.check([table_of(early_and_late(-60.0, noise_deg=0.5))])["across_hits"]["assumed_inside"] is True


def test_a_gap_between_blocks_is_in_the_first_line_and_not_the_second() -> None:
    """A late block and an early block, each wandering 3 cm from ball to ball. Every ball follows 40 degrees a
    metre, and the late block is also 5 degrees further towards the forehand wall for some other reason."""
    wander = (-0.06, -0.03, 0.0, 0.03, 0.06, -0.045, -0.015, 0.015, 0.045)
    late = [("late", 0.08 + w, 1.0 - 40.0 * (0.08 + w - 0.20) + 5.0) for w in wander]
    early = [("early", 0.32 + w, 1.0 - 40.0 * (0.32 + w - 0.20)) for w in wander]
    out = cac.check([table_of(late + early)])
    assert out["across_hits"]["reported"] and out["across_hits"]["slope_deg_per_m"] < -50.0  # the gap reads as slope
    assert out["within_blocks"]["reported"] and out["within_blocks"]["slope_deg_per_m"] == pytest.approx(-40.0)
    assert out["blocks"] == [f"{SESSION}/early", f"{SESSION}/late"]


def test_it_stays_quiet_with_too_few_hits_or_a_contact_point_that_barely_moves() -> None:
    few = cac.check([table_of(early_and_late(-40.0)[:6])])
    assert not few["across_hits"]["reported"] and "needs 8" in few["across_hits"]["why"]
    still = cac.check([table_of([("normal", 0.20 + 0.001 * i, 1.0) for i in range(12)])])
    assert not still["across_hits"]["reported"] and "spreads only" in still["across_hits"]["why"]
    text = cac.render(still)
    assert "not reported" in text and "REPORT ONLY" in text
    none = cac.check([table_of([("normal", 0.2, 1.0)])], blocks=["P4"])
    assert none["rows"]["used"] == 0 and not none["across_hits"]["reported"] and not none["within_blocks"]["reported"]


def test_only_the_players_clean_drives_with_both_numbers_are_used() -> None:
    table = table_of(early_and_late(-60.0) + early_and_late(-60.0, block="REF-1") + early_and_late(-60.0, block="P5"))
    rows = [r for r in table.rows if r["block"] == "P4"]
    rows[0]["clean"] = False
    rows[1]["event"] = "shadow"
    rows[2]["launch_dir_deg"] = None  # no wall point yet, so no launch direction
    rows[3][cac.COLUMN] = None
    out = cac.check([table], blocks=["P4", "REF-1"])
    assert out["rows"] == {"rows": 30, "used": 6, "dropped": {
        "not a clean drive of the player's": 12, "in another block": 10,
        f"no {cac.COLUMN} or no measured launch direction": 2}}
    assert not out["across_hits"]["reported"]


def test_a_trial_session_is_never_read(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    def opened(session: str) -> HitTable:
        raise AssertionError(f"{session} was opened")

    monkeypatch.setattr(cac, "load_table", opened)
    assert cac.main(["2026-12-05-data1", "2026-12-09-trial"]) == 2  # refused before any table is opened
    assert "never reads trial data" in capsys.readouterr().err
    with pytest.raises(cac.ContactAimError, match="trial"):
        cac.check([table_of(early_and_late(-60.0), session="2026-12-09-trial")])
    with pytest.raises(cac.ContactAimError, match="blind"):
        cac.check([table_of(early_and_late(-60.0, block="T07"))])  # trial blocks under another session name
    with pytest.raises(cac.ContactAimError, match="mixed"):
        cac.check([table_of(early_and_late(-60.0)), load_mock()])


def test_it_prints_and_changes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                       capsys: pytest.CaptureFixture) -> None:
    made = table_of(early_and_late(-40.0, noise_deg=1.0))
    monkeypatch.setattr(cac, "load_table", lambda session: made)
    monkeypatch.chdir(tmp_path)
    models, rows = copy.deepcopy(rules_fix.AIM_MODELS), copy.deepcopy(made.rows)
    assert cac.main([SESSION, "--block", "P4"]) == 0
    text = capsys.readouterr().out
    assert "REPORT ONLY" in text and "MEASURED" in text and "Across the hits: -" in text and "ASSUMED -60" in text
    assert os.listdir(tmp_path) == []  # no file written
    assert rules_fix.AIM_MODELS == models and rules_fix.CONTACT_AIM_DEG_PER_M == 60.0 and made.rows == rows


def test_the_command_line_says_what_is_wrong(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    assert cac.main([]) == 2 and "name the sessions" in capsys.readouterr().err
    assert cac.main([SESSION, "--mock"]) == 2 and "--mock by itself" in capsys.readouterr().err

    def missing(session: str) -> HitTable:
        raise HitTableError(f"no hits.parquet for session {session!r}")

    monkeypatch.setattr(cac, "load_table", missing)
    assert cac.main([SESSION]) == 2 and "no hits.parquet" in capsys.readouterr().err
    assert cac.main(["--mock"]) == 0 and "Hits: MOCK" in capsys.readouterr().out
