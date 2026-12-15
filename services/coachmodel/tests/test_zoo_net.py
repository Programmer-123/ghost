"""The zoo's networks: every option off is NET bit for bit, the options' known answers, the parameter budget,
expert-head fine-tuning and the kal loadings. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from coachmodel import baselines as B  # noqa: E402
from coachmodel import net as N  # noqa: E402
from coachmodel import params as P  # noqa: E402
from coachmodel import update as U  # noqa: E402
from coachmodel import zoo_net as Z  # noqa: E402

CFG = dict(N.NET_QUICK, d=16, max_epochs=2, cal_epochs=3, batch=32, queries=8)
QUIET = dict(log=lambda s: None)


@pytest.fixture(autouse=True)
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_every_option_off_is_net_bit_for_bit(spec_world):
    same, err = Z.check_options_off()
    assert same and err == 0.0
    tr, _, va = B.split_idx(spec_world)
    for direct in (False, True):
        _, _, a = N.train_stage1(spec_world, tr, va, CFG, 5, direct=direct, **QUIET)
        _, _, _, b = Z.train_stage1(spec_world, tr, va, CFG, 5, Z.ZooOpts(direct=direct), **QUIET)
        assert a["val_loss"] == b["val_loss"]


def test_option_known_answers():
    assert Z.check_twin_formula() <= 1e-5
    assert Z.check_pair_bias_zero() <= 1e-6


def test_parameter_budget_at_full_size():
    c = N.NET_DEFAULT
    base = Z.n_params(N.CoachNet(c["d"], c["layers"], c["heads"], c["cross"], False))
    for o in (Z.ZooOpts(syn=True), Z.ZooOpts(twin=True), Z.ZooOpts(raw=True),
              Z.ZooOpts(syn=True, twin=True, raw=True, direct=True)):
        extra = Z.n_params(Z.ZooNet(c["d"], c["layers"], c["heads"], c["cross"], o)) / base - 1.0
        assert 0.0 < extra <= P.ZOO_MAX_EXTRA_PARAMS, (o, extra)


def test_variants_fit_predict_and_reload(spec_world, test_world):
    x = B.make_inputs(test_world, ctx="k3")
    for o in (Z.ZooOpts(syn=True, twin=True, raw=True), Z.ZooOpts(syn=True, direct=True)):
        p = Z.ZooPredictor("v", o, CFG, **QUIET).fit(spec_world, 3)
        mu, sd = p.predict(x)
        q = Z.ZooPredictor.from_bytes(p.to_bytes())
        assert mu.shape == (len(x), P.N_CAND) and np.all(np.isfinite(mu)) and np.all(sd > 0)
        assert np.allclose(q.predict(x)[0], mu, rtol=1e-5, atol=1e-6)  # float32 weights; the norm reloads as float64


def test_raw_inputs_are_own_z_scores(test_world):
    z = Z.raw_inputs(B.make_inputs(test_world, ctx="k0"))
    assert z.shape == (len(test_world), P.N_OBS_SHOTS, Z.RAW_IN)
    assert np.allclose(z[:, :, :8].mean(1), 0.0, atol=1e-5) and np.allclose(z[:, :, 9:12].std(1), 1.0, atol=1e-4)


def test_expert_head_trains_only_the_heads(spec_world):
    tr, s2, va = B.split_idx(spec_world)
    base = N.NetPredictor(CFG, **QUIET).fit(spec_world, 2)
    p = Z.xpert(base, spec_world, tr[:20], s2[:5], va, "head", CFG, 2, **QUIET)
    a, b = base.model.state_dict(), p.model.state_dict()
    changed = {k.split(".")[0] for k in a if not torch.equal(a[k], b[k])}
    assert changed and changed <= set(Z.XPERT_HEADS)


def test_kal_loadings_numpy_forward_matches_and_learns():
    r = np.random.default_rng(3)
    n, nt = 120, 7
    rows = r.normal(0, 1, (n, P.N_CAND, nt))
    common = r.normal(0, 1, (n, 1))
    e = (0.8 * common * np.sign(rows[:, :, :1])[..., 0] + 0.6 * r.normal(0, 1, (n, P.N_CAND))).astype(float)
    kal, info = Z.train_kal(rows[:90], e[:90], rows[90:], e[90:], 1, log=lambda s: None, max_epochs=20)
    assert info["val_nll"] < info["val_nll_start"]
    rho = kal.rho(rows[:2])
    assert np.allclose(np.diagonal(rho, axis1=1, axis2=2), 1.0) and np.linalg.eigvalsh(rho).min() > 1e-6
    assert isinstance(kal, U.KalLoadings)
