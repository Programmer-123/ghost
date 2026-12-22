"""The registered bars: BARS.md as committed, the constants that read it, the seeds and the sizes. Owner: aryan."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from deliverytrack import core
from deliverytrack import synth as sy
from deliverytrack import validate as vd

PKG = Path(__file__).resolve().parents[1]
BARS = PKG / "BARS.md"
BARS_COMMIT = "c201568"


def _row(cid: str) -> str:
    text = BARS.read_text(encoding="utf-8")
    m = re.search(rf"^\| {re.escape(cid)} .*\|$", text, re.M)
    assert m, cid
    return m.group(0)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not on this machine")
def test_the_bars_file_is_the_one_in_the_bars_commit():
    out = subprocess.run(["git", "show", f"{BARS_COMMIT}:services/deliverytrack/BARS.md"], cwd=PKG,
                         capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("the bars commit is not in this clone")
    assert out.stdout == BARS.read_text(encoding="utf-8")


def test_the_constants_say_what_the_bars_say():
    assert "at least 90%" in _row("C1 Found") and core.C1_MIN == 0.90
    assert "At most 5%" in _row("C1f") and "0.5 m" in _row("C1f") and (core.C1F_MAX, core.C1F_NEAR_M) == (0.05, 0.5)
    assert "at most 8 cm" in _row("C2a") and core.C2A_MAX_CM == 8.0
    assert "at most 20 cm" in _row("C2b") and core.C2B_MAX_CM == 20.0
    assert "2 SD ellipse" in _row("C3") and "at least 90%" in _row("C3") and core.C3_MIN == 0.90
    assert core.C3_CHI2 == core.ZONE_K ** 2 == 4.0
    c4 = _row("C4")
    assert "10 cm" in c4 and "6.00 to 8.00 m" in c4 and "at most 3% wrong" in c4 and "at most 25%" in c4
    assert (core.C4_EDGE_M, core.C4_WRONG_MAX, core.C4_UNSURE_MAX) == (0.10, 0.03, 0.25)
    assert "within 4 ms" in _row("C5") and "at least 90%" in _row("C5") and (core.C5_MS, core.C5_MIN) == (4.0, 0.9)
    assert "within 2 km/h" in _row("C6 Speed") and (core.C6_KPH, core.C6_MIN) == (2.0, 0.90)
    assert "2 SD speed interval" in _row("C6s") and (core.C6S_MIN, core.C6S_K) == (0.90, 2.0)
    assert "90th percentile" in _row("C7 The") and "excludes 0" in _row("C7 The") and core.C7_PCT == 90.0
    assert "0.5 km/h" in _row("C7m") and core.C7M_MAX_KPH == 0.5
    assert "at least 60 pitches" in _row("G2") and vd.SIZES["windows"] >= 60
    text = BARS.read_text(encoding="utf-8")
    assert "2000 resamples" in text and core.BOOT_N == 2000
    assert "default_rng(20261216)" in text and core.BOOT_SEED == 20261216
    assert "every 4th frame" in text and sy.VERDICT.seen_every == 4 and sy.FPS120.seen_every == 2
    assert "|x| <= 1.525 m, 0 <= y <= 20.12 m" in text and (core.PITCH_HALF_M, core.PITCH_LEN_M) == (1.525, 20.12)
    assert "at least 3 tracker frames" in text and "within 0.10 s" in text
    assert (core.SEEN_MIN_FRAMES, core.SEEN_WINDOW_S) == (3, 0.10)


def test_the_three_seed_families_never_meet():
    text = BARS.read_text(encoding="utf-8")
    assert "SeedSequence([20261216, 0, w, i])" in text and "base\n  51515" in text and "6262" in text
    assert (core.VALIDATE_BASE, core.DEV_BASE, core.TEST_BASE) == (20261216, 51515, 6262)
    assert core.session_seed(core.VALIDATE_BASE, 0, "verdict", 3).entropy == [20261216, 0, 1, 3]
    assert len({core.family_base(f) for f in ("dev", "test", "validate")}) == 3
    with pytest.raises(core.DeliveryError):
        core.family_base("holdout")
    with pytest.raises(core.DeliveryError):
        core.session_seed(core.TEST_BASE, 0, "nowhere", 0)
    a = np.random.default_rng(core.session_seed(core.DEV_BASE, 0, "verdict", 0)).random(4)
    b = np.random.default_rng(core.session_seed(core.VALIDATE_BASE, 0, "verdict", 0)).random(4)
    assert not np.allclose(a, b)


def test_the_validate_sizes_meet_bars_section_4():
    n = vd.SIZES["verdict"] * sy.VERDICT.deliveries
    assert n >= core.MIN_VALIDATE_DELIVERIES == 300
    spin = sum((i % 10) in (2, 5, 8) for i in range(vd.SIZES["verdict"]))
    assert spin / vd.SIZES["verdict"] == pytest.approx(1 - core.SEAM_SHARE)
    assert sy.VERDICT.nets_share == 0.5 and sy.VERDICT.render_fps == 240.0 and sy.VERDICT.size == (1920, 1080)
    assert vd.SIZES["fps120"] > 0 and vd.SIZES["mismatch"] > 0


def test_marginal_means_a_pass_whose_interval_crosses_the_bar():
    assert core.crosses_min(0.89, 0.90) and not core.crosses_min(0.91, 0.90)
    assert core.crosses_max(0.06, 0.05) and not core.crosses_max(0.04, 0.05)
    ln = vd.bar_min("C1", "found", np.array([True] * 46 + [False] * 4), core.C1_MIN)
    assert ln["status"] == core.PASS and ln["marginal"]
    ln = vd.bar_min("C1", "found", np.array([True] * 80 + [False] * 20), core.C1_MIN)
    assert ln["status"] == core.FAIL and not ln["marginal"]
