"""Every predictor fits and forecasts on a tiny world; CRPS is right; the ORACLE has zero regret. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coachmodel import baselines as B
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import protocol as L
from coachmodel import validate as V


def test_gaussian_crps_against_numerical_integration_and_point_mass():
    assert V.check_crps()[0]["status"] == "PASS"
    y = np.array([0.3, -0.2])
    assert np.allclose(M.crps_gauss(np.zeros(2), np.full(2, 1e-9), y), np.abs(y))
    assert M.wilson(0, 10)[1] == 0.0 and M.wilson(10, 10)[2] == 1.0


def test_oracle_has_zero_regret(test_world):
    recs = L.run_loop(B.Oracle(), test_world)
    gain = L.kept_gain(recs, test_world)
    rows = L.summarise(recs, test_world, 1, gain)
    assert all(abs(r["regret"]) < 1e-12 for r in rows) and np.all(gain >= 0)


@pytest.mark.parametrize("make", [B.PopLevel, B.OwnRidge, B.OwnBlock, B.PooledRidge, lambda: B.Trees(max_iter=15)])
def test_each_baseline_fits_and_predicts(spec_world, test_world, make):
    p = make().fit(spec_world, 3)
    for k in ("k0", "k3"):
        mu, sd = p.predict(B.make_inputs(test_world, ctx=k))
        assert mu.shape == sd.shape == (len(test_world), P.N_CAND)
        assert np.all(np.isfinite(mu)) and np.all(sd > 0)


def test_no_change_and_prior_body(spec_world, test_world):
    x = B.make_inputs(test_world, ctx="k0")
    mu, sd = B.NoChange().predict(x)
    assert np.all(mu == 0) and np.all(sd == P.B0_SD)
    comp = B.compliance_by_level(spec_world, np.flatnonzero(spec_world.split != 2))
    pb = B.prior_body(x, comp)
    assert pb.shape == (len(test_world), P.N_CAND, P.K) and np.all((comp > 0.2) & (comp < 1.3))
    with pytest.raises(P.CoachModelError):
        B.Oracle().predict(x)


def test_network_trains_saves_and_reloads(spec_world, test_world, tmp_path):
    pytest.importorskip("torch")
    from coachmodel import net
    from coachmodel.__main__ import main
    net.set_threads(1)
    cfg = dict(net.NET_QUICK, d=16, max_epochs=2, cal_epochs=3, batch=32, queries=8)
    p = net.NetPredictor(cfg, log=lambda s: None).fit(spec_world, 5)
    x = B.make_inputs(test_world, ctx="k3")
    mu, sd = p.predict(x)
    q = net.NetPredictor.from_bytes(p.to_bytes())
    mu2, sd2 = q.predict(x)
    assert np.allclose(mu, mu2) and np.allclose(sd, sd2) and np.all(sd > 0)
    d = net.NetDirect(cfg, log=lambda s: None).fit(spec_world, 5)
    assert d.predict(x)[0].shape == (len(test_world), P.N_CAND)
    (tmp_path / "specialist_wall_drive.pt").write_bytes(p.to_bytes())
    assert main(["card", "--pack", "wall_drive", "--player-seed", "4", "--weights", str(tmp_path)]) == 0
