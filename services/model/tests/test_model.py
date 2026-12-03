"""The model on a made-up session with known relations (model/synthetic.py, all MOCK). No real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from model import store, synthetic
from model.data import FEATURES, OUTCOMES, ModelDataError, dataset, present_features
from model.evaluate import LEARNED, combine, evaluate, held_out_predictions, lobo, shuffle_test
from model.learners import GP, Ridge

MODELS = ("average", "ridge", "gp", "grey box")


@pytest.fixture(scope="module")
def ds():
    return dataset(synthetic.session(seed=0))


@pytest.fixture(scope="module")
def ev(ds):
    return evaluate(ds, lobo(ds), shuffles=19, models=MODELS, seed=0)


@pytest.fixture(scope="module")
def null_ev():
    d = dataset(synthetic.session(seed=0, null=True))
    return evaluate(d, lobo(d), shuffles=19, models=MODELS, do_ablation=False, seed=0)


def test_only_clean_drives_with_every_number_are_used(ds) -> None:
    assert ds.label == "MOCK"
    assert ds.counts["drives"] == 190 and ds.counts["clean"] == 184 and ds.n == 184
    assert ds.counts["dropped"] == {"not clean": 6}
    assert ds.features == FEATURES and ds.outcomes == OUTCOMES
    loose = dataset(synthetic.session(seed=0), require_clean=False)
    assert loose.label == "MOCK" and loose.counts["used"] == 184  # the six unclean ones have no roll either
    assert loose.counts["dropped"]["no forearm_roll_deg"] == 6


def test_too_few_rows_is_an_error() -> None:
    with pytest.raises(ModelDataError, match="usable rows"):
        dataset(synthetic.session(seed=0, per_block=2), min_rows=50)


def test_present_features_drops_an_empty_one() -> None:
    t = synthetic.session(seed=0)
    for r in t.rows:
        r["forearm_roll_deg"] = None
    assert "forearm_roll_deg" not in present_features(t)
    assert "elbow_deg" in present_features(t)


def test_leave_one_block_out_rotates_through_all_ten_blocks(ds) -> None:
    split = lobo(ds)
    assert [name for _, _, name in split.folds] == list(synthetic.BLOCKS)
    for train, test, name in split.folds:
        assert set(ds.groups[test]) == {name} and name not in set(ds.groups[train])


def test_learned_models_beat_the_average_when_the_swing_sets_the_ball(ev) -> None:
    t = ev["table"]
    for c in OUTCOMES:
        for m in ("ridge", "gp"):
            assert t[m][c]["mae"] < 0.5 * t["average"][c]["mae"], (m, c)
            assert t[m][c]["r2"] > 0.6 and t[m][c]["beats_average"]
        assert t["average"][c]["r2"] < 0.05
    assert t["grey box"]["wall_y_m"]["mae"] < 0.5 * t["average"]["wall_y_m"]["mae"]


def test_nothing_beats_the_average_when_the_ball_is_given_to_another_swing(null_ev) -> None:
    t = null_ev["table"]
    for c in OUTCOMES:
        assert t["gp"][c]["mae"] > 0.95 * t["average"][c]["mae"], c
    for c in store.FIX_OUTCOMES:
        assert null_ev["shuffle"]["gp"][c]["p"] > 0.1
    learned, why = store.decide(store.held_out_summary(null_ev))
    assert not learned


def test_80_percent_ranges_hold_about_80_percent(ev) -> None:
    for m in ("ridge", "gp", "grey box"):
        for c in OUTCOMES:
            cov = ev["table"][m][c]["coverage"]
            assert 0.65 < cov < 0.95, (m, c, cov)


def test_shuffle_p_is_the_share_of_shuffles_scoring_as_well(ev, ds) -> None:
    for c in OUTCOMES:
        r = ev["shuffle"][LEARNED][c]
        assert r["shuffles"] == 19 and r["p"] == pytest.approx(1 / 20)  # the real fit beat every shuffle
        assert r["real_mae"] < r["shuffled_mae_median"]
    again = shuffle_test(ds, lobo(ds), "ridge", 19, seed=0)
    assert again == ev["shuffle"]["ridge"]  # same seed, same answer


def test_ablation_camera_watch_both(ev) -> None:
    ab, avg = ev["ablation"], ev["table"]["average"]
    assert len(ab["camera"]["features"]) == 6 and len(ab["watch"]["features"]) == 3 and len(ab["both"]["features"]) == 9
    # ball speed follows hand speed (camera) only; wall height needs the roll (watch) and the contact height
    assert ab["watch"][LEARNED]["speed_launch_mps"]["mae"] > 0.95 * avg["speed_launch_mps"]["mae"]
    assert ab["camera"][LEARNED]["speed_launch_mps"]["mae"] < 0.4 * avg["speed_launch_mps"]["mae"]
    assert ab["both"][LEARNED]["wall_y_m"]["mae"] < ab["watch"][LEARNED]["wall_y_m"]["mae"] < ab["camera"][LEARNED]["wall_y_m"]["mae"]


def test_one_session_on_another_is_one_fold_with_a_separate_recentre_row(ds) -> None:
    other = dataset(synthetic.session(seed=1, name="mock-synthetic-2026-12-06"))
    both, split = combine(ds, other)
    assert len(split.folds) == 1 and split.name.startswith("train on mock-synthetic-2026-12-05, test on")
    train, test, _ = split.folds[0]
    assert len(train) == ds.n and len(test) == other.n
    ev = evaluate(both, split, shuffles=0, models=("average", "gp"), do_ablation=False)
    assert "shuffle" not in ev and ev["table"]["gp"]["wall_y_m"]["n"] == other.n
    r = ev["recentre"]
    assert r["first_hits"] == 10 and r["scored_hits"] == other.n - 10
    assert {"plain", "recentred", "shift"} <= set(r["wall_y_m"])


def test_gp_range_widens_away_from_the_data(ds) -> None:
    fit = GP().fit(ds.X, ds.y("wall_y_m"))
    near = ds.X[:1]
    far = near + 6 * ds.X.std(axis=0)
    _, lo_n, hi_n = fit.predict(near)
    _, lo_f, hi_f = fit.predict(far)
    assert (hi_f - lo_f)[0] > 1.5 * (hi_n - lo_n)[0]


def test_ridge_recovers_the_written_speed_rule(ds) -> None:
    fit = Ridge().fit(ds.X, ds.y("speed_launch_mps"))
    j = FEATURES.index("hand_speed_mps")
    per_unit = fit.coef[j] / fit.sd[j]
    assert per_unit == pytest.approx(synthetic.SPEED_PER_HAND, rel=0.1)


def held(y: dict | None = None, x: dict | None = None, **top) -> dict:
    """A stored held-out result on unseen real swings, with these wall height (y) and sideways (x) scores."""
    outcomes = {"wall_y_m": {"mae": 1, "average_mae": 2, "p": 0.01}, "wall_x_m": {"mae": 1, "average_mae": 2, "p": 0.01}}
    for c, o in (("wall_y_m", y), ("wall_x_m", x)):
        if o == {}:
            del outcomes[c]
        elif o:
            outcomes[c].update(o)
    return {"test": "t", "label": "MEASURED", "held_out_rows": 10, "seen_in_training": 0, "outcomes": outcomes,
            **top}


@pytest.mark.parametrize("result,ok,phrases", [
    (None, False, ["no held-out result"]),
    (held(), True, ["wall height passes and wall sideways passes", "shuffle p < 0.025", "never trained on"]),
    (held(x={}), False, ["wall height passes", "wall sideways fails: no held-out score", "Both must pass"]),
    (held(x={"mae": 2}), False, ["wall sideways fails: does not beat predict-the-average"]),
    (held(x={"p": 0.025}), False, ["wall sideways fails: the shuffle test does not back it (p 0.025, not below 0.025)"]),
    (held(x={"p": 0.03}), False, ["wall height passes", "wall sideways fails"]),  # passed the old 0.05 bar
    (held(y={"p": 0.03}), False, ["wall height fails", "wall sideways passes"]),
    (held(x={"p": None}), False, ["wall sideways fails: the shuffle test does not back it (p none"]),
    (held(y={"p": 0.024}, x={"p": 0.024}), True, ["wall height passes and wall sideways passes"]),
    (held(label="MOCK"), False, ["labelled 'MOCK', not MEASURED"]),
    (held(label="DRY RUN"), False, ["not MEASURED"]),
    (held(label="MEASURED + MOCK"), False, ["not MEASURED"]),
    (held(seen_in_training=3), False, ["3 of its 10 held-out rows are among its own training rows", "not unseen"]),
    (held(seen_in_training=None), False, ["does not show that its held-out rows are swings the model never trained"]),
])
def test_decide_needs_unseen_real_swings_and_each_wall_outcome_at_0_025(result, ok, phrases) -> None:
    learned, why = store.decide(result)
    assert learned is ok, why
    for phrase in phrases:
        assert phrase in why


def test_each_wall_outcome_gets_its_own_verdict() -> None:
    assert store.ALPHA == 0.025
    assert store.verdicts(held(y={"p": 0.024}))["wall_y_m"]["why"] == (
        "wall height passes (held-out MAE 1.000 m against 2.000 m, shuffle p 0.024 < 0.025)")
    each = store.verdicts(held(y={"p": 0.2}))
    assert list(each) == ["wall_y_m", "wall_x_m"]
    assert each["wall_y_m"]["passes"] is False and each["wall_y_m"]["why"].startswith("wall height fails")
    assert each["wall_x_m"]["passes"] is True and each["wall_x_m"]["why"].startswith("wall sideways passes")
    assert store.decide(held(y={"p": 0.2}))[0] is False  # one passing is not enough: the miss needs both


def test_the_held_out_day_is_unseen_and_held_out_blocks_are_not(ds) -> None:
    other = dataset(synthetic.session(seed=1, name="mock-synthetic-2026-12-06"))
    both, split = combine(ds, other)
    ev = evaluate(both, split, shuffles=0, models=("average", "gp"), do_ablation=False)
    assert [store.row_key(r) for r in ev["_held_out_rows"]] == [store.row_key(r) for r in other.rows]
    day = store.held_out_summary(ev, ds)
    assert day["held_out_rows"] == other.n and day["seen_in_training"] == 0
    blocks = store.held_out_summary(evaluate(ds, lobo(ds), shuffles=0, models=("average", "gp"), do_ablation=False), ds)
    assert blocks["seen_in_training"] == blocks["held_out_rows"] == ds.n  # the stored model is refitted on every block
    same, split = combine(ds, ds)  # the same session given as its own test
    again = store.held_out_summary(evaluate(same, split, shuffles=0, models=("average", "gp"), do_ablation=False),
                                   ds)
    assert again["seen_in_training"] == ds.n
    assert "seen_in_training" not in store.held_out_summary(ev)  # not checked: decide() refuses it


def test_nothing_is_chosen_on_the_rows_a_fold_holds_out(ds) -> None:
    """The GP's settings and ridge's penalty come from each fold's training rows: scrambling the held-out
    outcomes leaves every held-out prediction as it was."""
    other = dataset(synthetic.session(seed=1, name="mock-synthetic-2026-12-06"))
    both, split = combine(ds, other)
    test = split.folds[0][1]
    scrambled = both.take(np.arange(both.n))
    scrambled.Y[test] = np.random.default_rng(0).permutation(scrambled.Y[test])
    a = held_out_predictions(both, split, ("ridge", "gp"))
    b = held_out_predictions(scrambled, split, ("ridge", "gp"))
    for m in ("ridge", "gp"):
        for part in ("mean", "low", "high"):
            np.testing.assert_array_equal(a[m][part], b[m][part])


def test_speed_alone_never_switches_the_finder() -> None:
    held = {"test": "t", "outcomes": {"speed_launch_mps": {"mae": 0.1, "average_mae": 5, "p": 0.001}}}
    assert store.decide(held)[0] is False


def test_the_stored_model_round_trips_as_plain_json(ds, ev, tmp_path: Path) -> None:
    m = store.build(ds, ev, "player1")
    assert m.label == "MOCK" and m.rows == ds.n and m.sessions == (synthetic.SESSION,)
    lo, hi = m.own_ranges["elbow_deg"]
    assert lo < np.median(ds.X[:, FEATURES.index("elbow_deg")]) < hi
    path = store.save(m, tmp_path)
    assert path == tmp_path / "player1.json" and not list(tmp_path.glob("*.tmp"))
    back = store.load("player1", tmp_path)
    assert back.held_out == json.loads(json.dumps(m.held_out))
    for c in OUTCOMES:
        a, b = m.gps[c].predict(ds.X[:5]), back.gps[c].predict(ds.X[:5])
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-9)
    assert store.decide(back.held_out) == store.decide(m.held_out)
    assert store.load("player2", tmp_path) is None


def test_a_broken_or_old_stored_model_is_an_error_not_a_crash(tmp_path: Path) -> None:
    (tmp_path / "player1.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(store.ModelStoreError):
        store.load("player1", tmp_path)
    (tmp_path / "player1.json").write_text(json.dumps({"format": 0}), encoding="utf-8")
    with pytest.raises(store.ModelStoreError, match="format"):
        store.load("player1", tmp_path)
    with pytest.raises(store.ModelStoreError):
        store.path_for("../player1", tmp_path)
