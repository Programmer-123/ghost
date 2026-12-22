"""The zoo's numpy parts: raw arrays leave phase 1's worlds unchanged, synergy features, the exact update.
Owner: aryan."""

from __future__ import annotations

import hashlib

import numpy as np

from coachmodel import baselines as B
from coachmodel import data
from coachmodel import params as P
from coachmodel import sim
from coachmodel import synergy as Y
from coachmodel import update as U
from coachmodel import zoo_checks as ZC
from coachmodel.packs import make_named_pack

# sha256 of G, f_player, f_slots and every context array of the tiny worlds below, recorded with phase 1's code
# (commit 71f0b2d) before the raw arrays were added
PHASE1_FINGERPRINT = {"spec": "58067225d82ee0ec37756516310dc953dcdedc4c0a364574fa00b1da7d32f265",
                      "test": "f9c3f0c898bee29e282d48d907ebac34732cc68a60dc1b71afd66242803fda64"}


def _fp(w) -> str:
    h = hashlib.sha256()
    for a in [w.G, w.f_player, w.f_slots] + [x for k in sorted(w.ctx) for x in w.ctx[k]]:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_raw_arrays_change_nothing_and_are_the_observed_shots(spec_world, test_world):
    assert _fp(spec_world) == PHASE1_FINGERPRINT["spec"]
    assert _fp(test_world) == PHASE1_FINGERPRINT["test"]
    pack = make_named_pack("wall_drive")
    pl, _ = sim.make_player(pack, test_world.seeds[0], "nominal", P.LEVELS[test_world.level[0]], P.SIZES["tiny"][
        "n_mc_test"])
    sh = sim.observed_baseline(pack, pl)
    assert np.array_equal(test_world.raw_w[0], sh.w.astype(np.float32))
    assert np.array_equal(test_world.raw_miss[0][:, 1], sh.miss_v.astype(np.float32))
    assert test_world.raw_w.shape == (len(test_world), P.N_OBS_SHOTS, P.K) and test_world.raw_w.dtype == np.float32
    sub = test_world.subset(np.array([1, 0]))
    assert np.array_equal(sub.raw_c[1], test_world.raw_c[0])
    x = B.make_inputs(test_world, ctx="k1")
    assert np.array_equal(x.raw_in, test_world.raw_in)


def test_validation_world_is_disjoint_and_stratified():
    w = data.validation_world(2, 40, 11, procs=1)
    assert len(w) == 6 and list(w.level) == [0, 0, 1, 1, 2, 2]
    assert all(s[1] == P.PURPOSE["zoo_val"] for s in w.seeds) and set(w.ctx) == {"k0", "k1", "k3", "k1x4"}
    assert P.PURPOSE["zoo_val"] not in {v for k, v in P.PURPOSE.items() if k != "zoo_val"}


def test_synergy_recovers_a_planted_quiet_subspace():
    r = np.random.default_rng(5)
    worst = []
    for _ in range(30):
        x, u = Y.planted_shots(r, 60, 0.1)
        est = np.linalg.eigh(Y.low_projector(Y.correlation(x[None]))[0])[1][:, -2:]
        worst.append(Y.principal_angles_deg(est, u).max())
    assert np.mean(np.array(worst) < 15.0) >= 0.9 and np.median(worst) < 12.0


def test_synergy_shapes_and_zero_variance_slot():
    r = np.random.default_rng(6)
    w = r.normal(0, 1, (2, 60, 8))
    w[0, :, 3] = 0.7  # a slot that never moves
    f = Y.features(w, w.std(1), r.normal(0, 1, (2, 2, 8)), r.normal(0, 1, (2, 8, 8)))
    assert f["slot"].shape == (2, 8, 3) and f["player"].shape == (2, 2) and f["pair"].shape == (2, 8, 8, 6)
    assert np.all(f["C"][0, 3, np.arange(8) != 3] == 0.0) and f["C"][0, 3, 3] == 1.0
    assert np.allclose(np.linalg.norm(f["At"], axis=2), 1.0)
    cols = Y.trees_columns(f, np.repeat(np.arange(8), 8))
    assert cols.shape == (2, 64, Y.N_TREES_SYN) and np.all(np.isfinite(cols))


def test_exact_update_known_answers():
    assert ZC.conditioning_error(12) <= 1e-9
    assert ZC.conj_error() <= 1e-12
    diag, lo = ZC.rho_checks()
    assert diag <= 1e-12 and lo > 1e-6
    assert ZC.no_blocks_error() == 0.0


def test_strip_blocks_and_the_wrapper_with_no_blocks_returns_the_prior(test_world):
    x3, x0 = B.make_inputs(test_world, ctx="k3"), B.make_inputs(test_world, ctx="k0")
    s = U.strip_blocks(x3)
    assert np.array_equal(s.query, x0.query) and np.array_equal(s.summaries, x0.summaries)
    m, sd = np.random.default_rng(1).normal(0, 0.2, (len(x0), 64)), np.full((len(x0), 64), 0.3)
    mu, sdd = U.posterior(m, sd, x0, "conj", np.ones(3))
    assert np.array_equal(mu, m) and np.array_equal(sdd, sd)
    mu3, sd3 = U.posterior(m, sd, x3, "emp", np.ones(3), emp=np.stack([np.eye(64)] * 3))
    tested = x3.blk_cand[:, 0]
    assert np.all(sd3[np.arange(len(x3)), tested] < sd[np.arange(len(x3)), tested])


def test_phi_is_chosen_from_the_grid_per_level():
    r = np.random.default_rng(2)
    n = 300
    G = r.normal(0, 0.4, (n, 64))
    m, s = G + r.normal(0, 0.3, (n, 64)), np.full((n, 64), 0.3)
    cand = np.where(r.random((n, 3)) < 0.5, r.integers(0, 64, (n, 3)), -1)
    cand = np.sort(cand, axis=1)[:, ::-1]
    se = np.full((n, 3), 0.2)
    y = np.take_along_axis(G, np.maximum(cand, 0), 1) + r.normal(0, 1, (n, 3)) * 0.2 * 1.5
    phi, tab = U.phi_by_level(m, s, G, r.integers(0, 3, n), cand, y, se)
    assert set(phi) <= set(P.ZOO_PHI_GRID) and np.all(phi >= 1.25) and set(tab) == set(P.LEVELS)
