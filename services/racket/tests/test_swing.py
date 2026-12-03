"""The swing-level estimator on MOCK swings: hand-over (R3), clipping (R4), timing (R10). Owner: aryan."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from racket import sim, swing, validate


@pytest.fixture(scope="module")
def session():
    ses = sim.make_session(5, 4, replace(sim.SimConfig(), second_camera=False))
    res = swing.estimate_session([s.data for s in ses.swings], ses.model, swing.Config(use_gyro=True))
    return ses, res


def test_readoffs_are_report_only_and_within_their_stated_sd(session):
    ses, res = session
    for o, s in zip(res.readoffs, ses.swings):
        assert o.report_only and o.label == "MOCK" and not o.clipped
        z = (o.face - s.truth.face) / o.face_sd
        assert np.all(np.abs(z) < 4.0), (o.face, s.truth.face, o.face_sd)
        assert np.all(o.face_sd < 3.0)


def test_r10_one_hit_with_held_constants_is_fast(session):
    ses, res = session
    t0 = time.perf_counter()
    out = swing.estimate_hit(ses.swings[0].data, res, ses.model)
    assert time.perf_counter() - t0 <= 2.0
    assert np.all(np.isfinite(out.face))


def test_r4_clipping_is_flagged_and_the_stated_sd_grows(session):
    _, clear = session
    ses = sim.make_session(6, 2, replace(sim.SimConfig(), clip=True))
    res = swing.estimate_session([s.data for s in ses.swings], ses.model, swing.Config(use_gyro=True))
    for o, s in zip(res.readoffs, ses.swings):
        assert s.truth.clipped_ms > 0 and o.clipped and o.clipped_fraction_50ms > 0.0
    sd_clip = np.median([o.face_sd[0] for o in res.readoffs])
    sd_clear = np.median([o.face_sd[0] for o in clear.readoffs])
    assert sd_clip > sd_clear


@pytest.mark.xfail(reason="R3 FAILS in simulation: with the plan's camera spot the back camera sees the face about "
                          "27 deg off its normal at contact, so the camera alone is already near 1 deg (see the doc)",
                   strict=False)
def test_r3_hand_over_halves_the_camera_only_error(session):
    ses, res = session
    cam = swing.estimate_session([s.data for s in ses.swings], ses.model, swing.Config(use_gyro=False))
    a, b = validate.face_stats(cam, ses), validate.face_stats(res, ses)
    assert b["median_abs_open_deg"] <= 0.5 * a["median_abs_open_deg"]
