"""Shared fixtures: small MOCK clips rendered in memory once per package run. Owner: aryan.

Nothing here patches global state (no monkeypatching, no environment, no working directory), so a package-scoped
fixture cannot leak into another package's tests.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from synthview.render import render_clip
from synthview.settings import TRAIN, RenderSettings, dev_seeds

SMALL = RenderSettings(width=320, height=180, n_frames=16, contact_lo=4, contact_hi=12)
QUIET = replace(TRAIN, name="quiet", noise_sd=(0.0, 0.0), jpeg_quality=(100.0, 100.0), vignette=(0.0, 0.0))


@pytest.fixture(scope="package")
def small_clips():
    """Ten small MOCK clips from development seeds (320x180, 16 frames)."""
    return [render_clip(s, TRAIN, SMALL) for s in dev_seeds(10, offset=500)]
