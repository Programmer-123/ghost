"""Made-up swings and sessions shared by the mechanics tests, built once. All MOCK. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mechanics import chain as ch
from mechanics import chain_sim as cs
from mechanics import scatter as sc
from mechanics import scatter_sim as ss
from model import synthetic

UP = np.array([0.0, 1.0, 0.0])
QUICK = replace(sc.DEFAULT, perms=199, boot=100, power_runs=40, power_perms=99, speed_perms=99, seed=7)


@pytest.fixture(scope="session")
def nominal() -> dict:
    """The nominal made-up swing at 240 fps: frame times, the six chain joints and the full joints."""
    t = cs.frame_times(240.0)
    J = cs.joints_at(cs.RIGID, t)
    return {"t": t, "J": J, "C": ch.chain_joints(J, "R"), "params": cs.RIGID}


@pytest.fixture(scope="session")
def swings() -> list:
    """Six made-up swings drawn around the nominal one."""
    return cs.population(4242, 6)


@pytest.fixture(scope="session")
def mock_table():
    """model.synthetic's made-up session (MOCK)."""
    return synthetic.session(seed=0)


@pytest.fixture(scope="session")
def mock_data(mock_table):
    return sc.scatter_data(mock_table)


@pytest.fixture(scope="session")
def mock_report(mock_table) -> dict:
    return sc.scatter_report(mock_table, QUICK)


@pytest.fixture(scope="session")
def wide_design():
    """One made-up session of 190 clean drives with a 30% spread of roll rate."""
    return ss.design(909, 19, 0.30)


@pytest.fixture(scope="session")
def world(mock_data) -> dict:
    return {"s0_m": float(np.sqrt(np.mean(mock_data.e ** 2))), "rho_mean_rad_s": float(mock_data.rho.mean()),
            "k_launch_m_per_rad": float(mock_data.k_launch), "spread_within_blocks": 0.06}
