"""The smallest fix (MOCK worlds): the same search as model/fix.py, and small versions of K4. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

from coach.hit_table import FEATURE_COLUMNS
from coach.hits import HitTable
from strike.checks import ALL_SHIFTS_SEED, fix_trials, k4, k4_all, k4_matches_repo, true_gain
from strike.kernel.data import build
from strike.kernel.learn import learn
from strike.kernel.search import search, truth_changes
from strike.packs import golf_iron, squash, tennis_serve
from strike.packs.squash_world import SquashWorld


def test_k4_the_search_is_model_fix_search(table: HitTable) -> None:
    c = k4_matches_repo([table], draws=50, blocks=2)
    assert c.status == "PASS", c.line()
    assert c.data["blocks"] == 2 and c.data["numbers"] > 50


def test_k4_small_squash(table: HitTable) -> None:
    world = SquashWorld(to_event=squash.to_event, target=squash.miss_target, features=FEATURE_COLUMNS,
                        kept={0: squash.events_from_table(table)})  # seed 0's session is the shared fixture
    pack = replace(squash.PACK, world=world)
    trials = fix_trials(pack, per_fault=1, draws=100)
    assert [t["found"] for t in trials] == [t["planted"] for t in trials]
    assert k4(pack, trials, "K4a", players=1)[0].status == "PASS"


def test_k4_small_golf_and_tennis_with_the_perfect_predictor() -> None:
    golf = fix_trials(golf_iron.PACK, per_fault=1, oracle_per_fault=1, draws=100)
    assert all(t["found"] == t["planted"] == t["oracle"] for t in golf)
    tennis = fix_trials(tennis_serve.PACK, per_fault=1, draws=100)
    assert [t["found"] for t in tennis] == [t["planted"] for t in tennis]
    checks = k4(golf_iron.PACK, golf, "K4b")
    assert [c.status for c in checks] == ["PASS", "REPORT"]
    assert "4 of 9 shifts (oracle-filtered)" in checks[0].what


def test_the_squash_k4_line_is_not_called_oracle_filtered() -> None:
    trials = [{"fault": f, "found": "x", "planted": "x"} for f in squash.PACK.world.faults]
    assert "oracle-filtered" not in k4(squash.PACK, trials, "K4a", players=1)[0].what


def test_true_gain_of_the_perfect_pick_is_its_own_gain() -> None:
    player = golf_iron.PACK.world.player(3, "toe")
    model = learn(build(golf_iron.PACK, player.training))
    perfect = search(golf_iron.PACK, model, player.target, player.strikes,
                     changes=truth_changes(player.truth, player.target.outcomes))
    assert perfect.best is not None
    for c in perfect.tried:  # every feature and way at its best size: the true gain is what the oracle saw
        assert abs(true_gain(model, player, c) - c.gain["mid"]) < 1e-9


def test_k4_all_small_reports_every_shift_against_the_perfect_predictor() -> None:
    shifts = ("faster", "toe", "steeper")  # one K4 fault and two shifts the oracle filter leaves out
    trials = fix_trials(golf_iron.PACK, per_fault=1, oracle_per_fault=1, draws=100, first_seed=ALL_SHIFTS_SEED,
                        faults=shifts)
    assert [t["fault"] for t in trials] == list(shifts) and all("oracle" in t for t in trials)
    c = k4_all(golf_iron.PACK, trials, "K4ba")
    assert c.status == "REPORT" and c.data["players"] == 3 and set(c.data["by_shift"]) == set(shifts)
    assert all(r <= 1 + 1e-9 for r in c.data["gain_ratio"])  # nothing beats the best true gain on offer
    assert c.data["same_fix"] == sum(t["found"] == t["oracle"] for t in trials)
    assert f"seeds {ALL_SHIFTS_SEED} to {ALL_SHIFTS_SEED}" in c.what


def test_a_fix_stays_inside_the_own_range_and_the_step() -> None:
    player = golf_iron.PACK.world.player(7, "slower")
    model = learn(build(golf_iron.PACK, player.training))
    result = search(golf_iron.PACK, model, player.target, player.strikes, draws=100)
    assert result.tried and result.label == "MOCK" and result.used == len(player.strikes)
    for c in result.tried:
        low, high = c.own_range
        assert low - 1e-9 <= c.after <= high + 1e-9
        assert 0 < c.size <= golf_iron.PACK.feature(c.feature).max_step
    assert result.best is not None and result.best.key == player.planted
    assert all(why for why in result.not_checked.values())
