"""Packing, measurements, splits and scores: each checked against an answer worked out by hand. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coachyt import features, fixture, files, folds, pack, score, simple, vocab


def _pose(world: np.ndarray, fps: float = 30.0) -> dict:
    n = len(world)
    return {"fps": fps, "t": np.arange(n) / fps + 4.0, "world": world.astype(np.float32), "vis": np.ones((n, 33))}


def _still(n: int = 90, yaw: float = 0.0) -> np.ndarray:
    p = np.zeros((33, 3))
    for i, q in fixture._BASE.items():
        p[i] = q
    c, s = np.cos(yaw), np.sin(yaw)
    return np.repeat((p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]))[None], n, 0)


def test_packing_gives_the_same_pose_whichever_way_the_player_faces():
    x0, m0 = pack.pack_clip(_pose(_still()))
    assert m0.sum() == 45 and x0[0, pack.AT[0], 1] > 1 and x0[0, pack.AT[23], 0] > 0  # head up, left hip at +x
    assert x0[0, pack.AT[31], 2] > 0.2  # toes point forward
    for yaw in (0.7, 2.0, -2.8):
        x, m = pack.pack_clip(_pose(_still(yaw=yaw)))
        assert (m == m0).all() and np.abs(x - x0).max() < 1e-4


def test_a_cut_starts_a_new_piece_and_is_not_a_movement():
    two = np.concatenate([_still(60), _still(60, yaw=1.5) * 1.02])
    two[60:, :, 1] += 0.4
    x, m = pack.pack_clip(_pose(two))
    assert m.sum() >= 55
    assert np.abs(pack.velocity(x, m)).max() < 0.05  # the jump itself never counts as speed


def test_a_fast_swing_is_not_mistaken_for_a_cut():
    w = _still(60)
    arm = [12 + 2, 16, 18, 20, 22, 13, 15, 17, 19, 21]
    w[30:, arm] += (1.2, -0.9, 0.0)  # both arms move 1.5 m between two frames, the rest of the body stays put
    x, m = pack.pack_clip(_pose(w, fps=15.0))
    assert m.sum() == 60 and np.abs(pack.velocity(x, m)).max() > 20


def test_long_gaps_stay_masked_and_too_little_movement_is_dropped():
    w = _still(150)
    w[45:90] = np.nan
    x, m = pack.pack_clip(_pose(w))
    assert not m[24:44].any() and m[:22].all() and (x[~m] == 0).all()
    w[20:] = np.nan
    assert not pack.pack_clip(_pose(w))[1].any()


def test_mirroring_twice_changes_nothing_and_a_left_hander_measures_the_same_as_a_right_hander():
    rng = np.random.default_rng(1)
    x, m = pack.pack_clip(_pose(fixture._clip(rng, "hips", False, 1, 1.0, 150), fps=15.0))
    assert np.allclose(features.mirrored(features.mirrored(x)), x)
    a, b = features.clip_features(x, m), features.clip_features(features.mirrored(x), m)
    assert np.allclose(a, b, atol=0.02, equal_nan=True) and len(a) == len(features.NAMES)
    both = features.busy_right(np.stack([x, features.mirrored(x)]), np.stack([m, m]))
    assert np.allclose(both[0], both[1])


def test_the_named_part_is_measured_in_the_same_columns_for_left_and_right_handers():
    assert set(vocab.PART_JOINTS) == set(vocab.BODY_GROUPS)
    assert all(j in pack.JOINTS for js in vocab.PART_JOINTS.values() for j in js)
    x, m = pack.pack_clip(_pose(fixture._clip(np.random.default_rng(1), "arms", False, 1, 1.0, 150), fps=15.0))
    for g in vocab.BODY_GROUPS:
        a, b = features.named_part(x, m, g), features.named_part(features.mirrored(x), m, g)
        assert a.shape == (28,) and np.isfinite(a).all() and np.allclose(a, b, atol=0.02)
    head, feet = features.named_part(x, m, "head"), features.named_part(x, m, "feet")
    assert head[8] > 1 > -1 > feet[8]  # middle height: the head is above the hips, the feet below
    assert np.isnan(features.named_part(x, np.zeros_like(m), "head")).all()


def test_joint_angles_are_right():
    p = np.zeros((1, len(pack.JOINTS), 3))
    p[0, pack.AT[12]], p[0, pack.AT[14]], p[0, pack.AT[16]] = (0, 1, 0), (0, 0, 0), (1, 0, 0)
    assert features.series(p)["elbow_busy"][0] == pytest.approx(90)


def test_no_channel_is_ever_on_two_sides():
    rng = np.random.default_rng(0)
    groups = [f"g{int(i)}" for i in rng.zipf(1.6, 3000) % 300]
    heavy = list(rng.random(3000) < 0.15)
    f = folds.assign(groups, heavy)
    where = {}
    for g, k in zip(groups, f):
        assert where.setdefault(g, k) == k
    train = f != 0
    held = folds.held_back(groups, train)
    assert not (held & ~train).any() and 0.05 < held.sum() / train.sum() < 0.3
    assert not {g for g, h in zip(groups, held) if h} & {g for g, a, h in zip(groups, train, held) if a and not h}
    assert (folds.held_back(groups, train, salt="1") != held).any()


def test_shares_move_from_general_to_specific():
    y, w = np.array([0] * 90 + [1] * 10 + [1] * 200), np.ones(300)
    k1 = np.array([0] * 100 + [1] * 200)
    p = simple.shares([k1], y, w, [np.array([0, 1])], 2)
    assert p[0, 0] > 0.8 and p[1, 1] > 0.9 and np.allclose(p.sum(1), 1)


def test_auc_counts_ties_as_half():
    y = np.array([0, 0, 1, 1])
    assert score.auc(np.array([0.1, 0.4, 0.35, 0.8]), y) == 0.75
    assert score.auc(np.zeros(4), y) == 0.5 and np.isnan(score.auc(np.zeros(2), np.ones(2, int)))


def test_ten_cues_is_ten_percent_for_a_method_that_ignores_the_movement_and_full_marks_for_a_perfect_one():
    rng = np.random.default_rng(0)
    n, kinds = 600, 30
    kind, place, group = rng.integers(0, kinds, n), np.zeros(n, int), np.arange(n)
    assert np.nanmean(score.ten_cues(np.zeros((n, kinds)), kind, place, group)) == pytest.approx(0.1)
    popular = np.tile(rng.normal(size=kinds), (n, 1))  # always prefers the same cues: no better than chance
    assert abs(np.nanmean(score.ten_cues(popular, kind, place, group)) - 0.1) < 0.03
    assert np.nanmean(score.ten_cues(np.eye(kinds)[kind], kind, place, group)) > 0.8
    assert np.isnan(score.ten_cues(np.zeros((5, kinds)), kind[:5], place[:5], group[:5])).all()


def test_the_verdict_follows_the_frozen_bars():
    s = {"sport": {"top1": .7, "common": .25}, "body": {"gain": .06, "gain_range": [.01, .1]},
         "body_playing": {"gain": .02, "gain_range": [.001, .1]}, "fault_learners": {"rows": 75, "auc": .9},
         "fault": {"auc": .7, "gain": .05, "gain_range": [.01, .1], "surest_tenth_right": .85},
         "ten_cues": {"hit": .16, "range": [.13, .2]},
         "k1": {"body": {"gain": .02, "range": [-.01, .05]}, "fault": {"gain": .02, "range": [.01, .05]}}}
    v = score.verdict(s)
    assert v["Y4"] is None and not v["may_speak_to_a_player"]  # 75 learners are too few, however good the rest is
    assert v["may_order_checks"] and v["words"] == "good enough to order what gets checked first"
    assert not v["network_needed_body"] and v["network_needed_fault"]
    s["fault_learners"]["rows"] = 250
    assert score.verdict(s)["words"] == "good enough to speak to a player"
    s["body"]["gain"], s["fault"]["surest_tenth_right"] = .04, .7
    assert score.verdict(s)["words"] == "not good enough to help a player yet"


def test_weights_trust_sure_and_uncrowded_clips_more():
    row = {"confidence": "high", "on_screen": "coach_demo", "agreed": None}
    w = folds.row_weights([row, row | {"confidence": "low"}, row | {"on_screen": "several_people"},
                           row | {"agreed": False}])
    assert w.tolist() == [1.0, 0.5, 0.5, 0.5]


def test_the_second_look_wins_and_says_whether_it_agreed(tmp_path, mock_root):
    import json
    import shutil

    root = tmp_path / "yt"
    shutil.copytree(mock_root, root, ignore=shutil.ignore_patterns("pose"))
    first = files.load_rows(root)
    a, b = first[0], first[1]
    base = {r["key"]: r for r in files.read_jsonl(root / "judged.jsonl")}
    other = {"fault": "fix", "fix": "fault"}[a["frames_show"]]
    looks = [base[a["key"]] | {"frames_show": other}, base[b["key"]]]
    (root / "judged_opus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in looks))
    now = {r["key"]: r for r in files.load_rows(root)}
    assert now[a["key"]]["frames_show"] == other and now[a["key"]]["agreed"] is False
    assert now[b["key"]]["agreed"] is True and now[first[2]["key"]]["agreed"] is None
