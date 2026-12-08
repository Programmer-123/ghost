"""The made-up world: the planted lead reads back, plants nothing at contact, and moves the ball. Owner: aryan."""

from __future__ import annotations

import numpy as np

from discovery import simulate
from discovery.sandbox import run_instrument
from visionprops import stub, world
from visionprops.tests.conftest import canary_in, run_in_process


def test_every_canned_formula_matches_its_code(small_day, tmp_path):
    day, _ = small_day
    client = stub.StubClient(canary_in(tmp_path))
    pairs = client.formulas()
    assert len(pairs) == 6
    for code, formula in pairs:
        want = formula(day)
        got = np.array(run_in_process(code, day))
        ok = np.isfinite(want)
        assert ok.sum() >= 30
        assert np.allclose(got[ok], want[ok], rtol=1e-6, atol=1e-6)
        assert np.isnan(got[~ok]).all()


def test_every_canned_code_in_the_real_sandbox_matches_its_formula(small_day, tmp_path):
    day, _ = small_day
    pairs = stub.StubClient(canary_in(tmp_path)).formulas()
    assert len(pairs) == 6
    for code, formula in pairs:
        run = run_instrument(code, day.payload(), day.n)
        assert run.ok, run.error
        want = formula(day)
        ok = np.isfinite(want)
        assert ok.sum() >= 30 and np.array_equal(np.isfinite(run.values), ok)
        assert np.allclose(run.values[ok], want[ok], rtol=1e-6, atol=1e-6)
    good = run_instrument(stub.GOOD_CODE, day.payload(), day.n)
    assert np.allclose(good.values, world.lead_values(day), rtol=1e-6, atol=1e-6)


def test_the_good_instrument_reads_the_planted_lead():
    day, _ = world.vis_day(12, 1)
    lead = world.lead_ms(day.latent)
    got = world.lead_values(day)
    assert np.max(np.abs(got - lead)) < 0.1          # milliseconds
    assert np.corrcoef(got, lead)[0, 1] > 0.999


def test_the_pushes_change_nothing_at_contact(small_day):
    day, _ = small_day
    planted = day.materialised()[0]
    plain = simulate.materialise(day.latent)[0]
    c = simulate.CONTACT
    for a, b in zip(planted, plain):
        assert np.array_equal(a["joints"][c], b["joints"][c])
        assert not np.allclose(a["joints"][c - 8, world.ELBOW], b["joints"][c - 8, world.ELBOW])


def test_the_planted_effect_has_the_partial_r2_it_says():
    cfg = world.WorldConfig(per_block=300)
    day, out = world.vis_day(13, 1, cfg)
    block = np.array([hash(b) for b in day.blocks])
    def within(v):
        v = np.asarray(v, float).copy()
        for b in np.unique(block):
            v[block == b] -= v[block == b].mean(axis=0)
        return v
    X = within(day.features)
    y = within(out.values[:, 0])
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    h = within(day.latent["h_vis"])
    r2 = np.corrcoef(resid, h)[0, 1] ** 2
    assert abs(r2 - cfg.effect_r2) < 0.03


def test_a_null_world_cuts_the_ball_loose():
    plain, out = world.vis_day(14, 1)
    _, null = world.vis_day(14, 1, world.WorldConfig(null=True))
    assert not np.allclose(out.values, null.values)
    assert np.allclose(np.sort(out.values[:, 0]), np.sort(null.values[:, 0]))


def test_same_seed_same_day_and_days_differ():
    a, oa = world.vis_day(15, 1)
    b, ob = world.vis_day(15, 1)
    c, _ = world.vis_day(15, 2)
    assert np.array_equal(oa.values, ob.values) and np.array_equal(world.lead_ms(a.latent), world.lead_ms(b.latent))
    assert a.session != c.session and not np.allclose(a.features, c.features)
    assert a.label == "MOCK"
