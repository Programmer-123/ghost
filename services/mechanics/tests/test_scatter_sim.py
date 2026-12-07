"""The scatter simulator: planted slips reach the wall, the power table's cells and the watch that sees the slip.
Owner: aryan."""

from __future__ import annotations

import numpy as np

from mechanics import scatter as sc
from mechanics import scatter_sim as ss


def test_a_design_is_mock_and_keeps_its_planted_spread(wide_design):
    assert wide_design.table.mock is True and wide_design.n == 190
    spread = np.std(wide_design.rho_dps) / np.mean(wide_design.rho_dps)
    assert 0.2 < spread < 0.4
    assert 3.0 < wide_design.k_launch < 8.0  # metres of wall height per radian of launch, from the repo's flight


def test_a_larger_jitter_scatters_the_wall_more(wide_design):
    rng = np.random.default_rng(1)
    quiet = ss.planted_heights(wide_design, 0.0, 20, rng)
    loud = ss.planted_heights(wide_design, 0.004, 20, rng)
    assert np.isfinite(quiet).all() and loud.std(axis=1).mean() > quiet.std(axis=1).mean()


def test_the_simulator_uses_the_analysis_split_and_learner(mock_data):
    held = ss.held_out_residuals(mock_data.ds.X, mock_data.ds.y(sc.OUTCOME), mock_data.ds.groups)[:, 0]
    assert np.allclose(held, sc.out_of_fold_residuals(mock_data.ds), atol=1e-9)


def test_a_roll_rate_block_adds_its_hits(world):
    cell = ss.power_cell(2.0, 0.06, 190, world, runs=10, perms=29, seed=1, extra_block=(40, 0.30))
    assert cell["n"] == 230 and cell["extra_block"] == {"hits": 40, "spread": 0.30}
    lines = ss.format_power_table([cell])
    assert "2 ms" in lines[0] and len(lines) == 2


def test_a_watch_that_reads_the_true_angle_hides_the_players_jitter(wide_design):
    found = ss.identification(2.0, 0.0, [wide_design], runs=4, seed=2)
    assert found["nine_features_median_ms"] < found["roll_blind_median_ms"]


def test_watch_windows_are_seeded():
    a, b = ss.watch_windows(1.0, hits=12), ss.watch_windows(1.0, hits=12)
    assert all(np.array_equal(x["roll_rate_dps"], y["roll_rate_dps"]) for x, y in zip(a, b))
