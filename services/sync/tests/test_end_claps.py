"""Claps at both ends of a block fit the drift (audit M11); one run of claps, or a short block, holds it."""

from __future__ import annotations

import numpy as np
import pytest

from sync.clocks import ends_pinned, fit_clocks

OFFSET_S, DRIFT_PPM = 7.25, 30.0


def _claps(starts: list[float], per_run: int = 3, noise_ms: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    phone = np.concatenate([s + 0.45 * np.arange(per_run) + rng.uniform(-0.05, 0.05, per_run) for s in starts])
    watch = OFFSET_S + (1 + DRIFT_PPM * 1e-6) * phone + rng.normal(0, noise_ms / 1000, phone.size)
    return phone, watch


def test_three_claps_at_each_end_of_a_four_minute_block_fit_the_drift():
    phone, watch = _claps([2.0, 240.0])
    r = fit_clocks(phone, watch, guess=OFFSET_S)
    f = r["fit"]
    assert f.drift_fitted and f.n == 6
    assert f.drift_ppm == pytest.approx(DRIFT_PPM, abs=3 * f.drift_unc_ppm)
    assert f.drift_unc_ppm < 10.0
    held = fit_clocks(phone, watch, guess=OFFSET_S, fit_drift=False)["fit"]
    assert abs(held.residuals_s()).max() > 2 * abs(f.residuals_s()).max()  # holding 0 ppm leaves ~3.6 ms at the ends


def test_one_run_of_claps_or_a_short_block_holds_the_drift():
    phone, watch = _claps([2.0])
    assert not fit_clocks(phone, watch, guess=OFFSET_S)["fit"].drift_fitted
    phone, watch = _claps([2.0, 37.0])  # 35 s apart: under the 60 s the drift needs
    assert not fit_clocks(phone, watch, guess=OFFSET_S)["fit"].drift_fitted
    phone, watch = _claps([2.0, 240.0], per_run=2)  # only two at each end
    assert not fit_clocks(phone, watch, guess=OFFSET_S)["fit"].drift_fitted


def test_ends_pinned_counts_each_end_quarter():
    assert ends_pinned(np.array([0, 0.5, 1, 100, 100.5, 101]))
    assert not ends_pinned(np.array([0, 0.5, 1, 50, 100.5, 101]))
    assert not ends_pinned(np.array([0, 0.5, 1, 40, 40.5, 41]))


def test_the_ghostcapture_sidecar_clock_gives_the_clip_start(tmp_path):
    """GhostCapture nests the first sound sample's UTC time under "clock"; the sync's first guess must find it."""
    import json

    from sync.run import phone_start_unix_s

    clip = tmp_path / "GC_20261202T190000Z_B01.mov"
    clip.write_bytes(b"")
    (tmp_path / "GC_20261202T190000Z_B01.json").write_text(json.dumps({"clock": {"first_audio_sample_utc_ms": 1764702000135.789}}))
    t, basis = phone_start_unix_s(clip, {"created_unix_s": 1764702000.0, "created_basis": "creation_time"})
    assert t == pytest.approx(1764702000.135789) and "GhostCapture sidecar" in basis
