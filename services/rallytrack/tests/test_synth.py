"""The MOCK (SPEC 6): same seed, same world; Inputs holds no truth; planted shares; the list world's centroid; the
draw rules. Owner: aryan."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from rallytrack import camera as cm
from rallytrack import core
from rallytrack import court as ct
from rallytrack import synth as sy

TRUTH_TYPES = (sy.Truth, sy.Scene, sy.RallyTruth)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_same_seed_same_world(mock_session, regenerated):
    assert _same(mock_session[0], regenerated)


def _walk(obj, seen=None):
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v, seen)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _walk(getattr(obj, f.name), seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in vars(obj).values():
            yield from _walk(v, seen)


def test_inputs_hold_no_truth(mock_session):
    inputs, truth = mock_session
    names = {f.name for f in dataclasses.fields(inputs)}
    assert not names & {"cam", "scene", "rallies", "bounces", "hits", "ball_frames", "truth", "d_clip", "wearer"}
    for obj in _walk(inputs):
        assert not isinstance(obj, TRUTH_TYPES)
        assert not isinstance(obj, cm.Camera)  # the estimator solves its own camera from the clicks
    assert inputs.label == core.MOCK
    # the candidates do not say which of them is the ball
    assert set(inputs.cand) == {"f", "u", "v", "strength", "area", "length", "angle"}
    assert truth.cam is not None


def test_the_planted_shares_are_in_range(mock_session):
    inputs, truth = mock_session
    w = sy.VERDICT
    bf = truth.ball_frames
    live = bf["rally"] >= 0
    hidden = float(np.mean(bf["hidden"][live]))
    assert 0.0 < hidden < 0.3
    # found against the planted chance, frame by frame (a binomial, 4 SDs)
    p, got = bf["p"][live], bf["found"][live]
    assert abs(float(got.sum() - p.sum())) <= 4.0 * math.sqrt(float((p * (1 - p)).sum())) + 1.0
    # heard: onsets within 3 ms of a true arrival, against the heard laws
    on = np.asarray(inputs.onsets["t"])
    want, var, n_heard = 0.0, 0.0, 0
    for r in truth.rallies:
        for e in r.events:
            dist = float(np.linalg.norm(e["p"] - truth.mic))
            if e["kind"] == "hit":
                q = w.heard_hit_near if e["p"][1] < ct.NET_Y_M else w.heard_hit_far
            elif e["kind"] == "bounce":
                fr = min(max((dist - 12.0) / 18.0, 0.0), 1.0)
                q = w.heard_bounce_12m + fr * (w.heard_bounce_30m - w.heard_bounce_12m)
            else:
                continue
            want, var = want + q, var + q * (1 - q)
            n_heard += int(np.any(np.abs(on - (e["t"] + dist / truth.c_sound)) < 0.003))
    assert abs(n_heard - want) <= 4.0 * math.sqrt(var) + 1.0
    # near-line: every edge draw lands within NEAR_LINE_M of a painted edge of its area
    rng = np.random.default_rng(40)
    for name in ("far_half", "near_half", "far_deuce", "near_ad"):
        a = ct.AREAS[name]
        xy = np.array([sy.draw_on_edges(rng, a) for _ in range(300)])
        d, _ = ct.painted_edge_distance(xy, a)
        assert np.all(d <= core.NEAR_LINE_M + 1e-9)


def test_the_list_world_s_centroid_is_the_exposure_mean(mock_session):
    inputs, truth = mock_session
    bf = truth.ball_frames
    sc = truth.scene
    fs = np.flatnonzero((bf["rally"] >= 0) & np.isfinite(bf["tr"]))[::25][:12]
    for f in fs:
        rally = truth.rallies[int(bf["rally"][f])]
        sub = bf["tr"][f] + sc.exposure_s * (np.arange(9) / 8.0 - 0.5)
        mean = truth.cam.project(rally.pos(sub)).mean(axis=0)
        assert np.hypot(mean[0] - bf["u"][f], mean[1] - bf["v"][f]) < 1e-6
    # a found ball's candidate is that mean, the clip's shift and noise of the planted SD
    k = np.flatnonzero(bf["found"] & (bf["cand"] >= 0))
    c = bf["cand"][k].astype(int)
    du = inputs.cand["u"][c] - (bf["u"][k] + sc.shift[0])
    dv = inputs.cand["v"][c] - (bf["v"][k] + sc.shift[1])
    z = np.r_[du, dv] / np.r_[bf["sig"][k], bf["sig"][k]]
    assert abs(float(np.std(z)) - 1.0) < 0.1 and abs(float(np.mean(z))) < 0.1


def test_the_draw_rules_hold(mock_session):
    _, truth = mock_session
    for b in truth.bounces:
        a = ct.AREAS[b["area"]]
        assert b["in_true"] == bool(ct.is_in(np.array([[b["x"], b["y"]]]), a)[0])
        assert b["near_line"] == (b["edge_dist"] <= core.NEAR_LINE_M)
        assert b["half"] == ("near" if b["y"] < ct.NET_Y_M else "far")
    for r in truth.rallies:
        hits = [e for e in r.events if e["kind"] == "hit"]
        assert hits[0]["is_serve"] and not any(e["is_serve"] for e in hits[1:])
        assert all(a["end"] != b["end"] for a, b in zip(hits[:-1], hits[1:]))  # the ends alternate
        assert all(a["t"] < b["t"] for a, b in zip(r.events[:-1], r.events[1:]))
