"""Feeds in the sync: the watch feels the taps too, so they help the fit, and its turning speed labels them. MOCK only."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.synth import court_audio
from sync.run import sync_files
from sync.synth import watch_recording, write_export
from sync.tests.test_sync import _write_wav

OFFSET, DRIFT, DELAY = 4.5, 20.0, 3.0 / 343.0


def _session(folder, fed: bool) -> dict:
    """Drives with a wall sound each; with fed=True, two taps (1.4 s and 0.55 s before) lead into every other drive."""
    rng = np.random.default_rng(11)
    drives = 4 + np.cumsum(rng.uniform(4.0, 6.5, 20))
    drives = drives[drives < 110.0]
    taps = np.array([d - lead for d in drives[::2] for lead in (1.4, 0.55)]) if fed else np.zeros(0)
    sounds = [(d + DELAY, 0.4) for d in drives] + [(d + DELAY + 0.12 + rng.normal(0, 0.01), 0.3) for d in drives]
    sounds += [(t + DELAY, 0.08 if i % 2 == 0 else 0.14) for i, t in enumerate(taps)]
    sounds.sort()
    wav = _write_wav(folder / "clip.wav", court_audio([t for t, _ in sounds], [lv for _, lv in sounds],
                                                      duration_s=113.0, seed=8))
    true = np.r_[drives, taps]
    kinds = ["swing"] * drives.size + ["still"] * taps.size  # the arm swings at a drive, hardly turns at a tap
    order = np.argsort(true)
    rec = watch_recording(OFFSET + (1 + DRIFT * 1e-6) * true[order], kinds=[kinds[i] for i in order], seed=9)
    return {"wav": wav, "export": write_export(folder / "watch", rec), "drives": drives, "taps": taps}


@pytest.fixture(scope="module")
def fed(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _session(tmp_path_factory.mktemp("fed"), fed=True)


def test_the_watch_labels_the_taps_as_feeds_and_they_help_the_fit(fed: dict) -> None:
    out = sync_files(fed["wav"], fed["export"], distance_m=3.0, events="auto", guess_s=OFFSET)
    n_drives, n_taps = fed["drives"].size, fed["taps"].size
    assert out["events"]["phone_labels"]["feed"] == n_taps  # the sound rule: each tap is 9 dB or more quieter
    assert out["n_impacts"] == n_drives + n_taps  # every tap was felt and matched
    assert out["events"]["phone_labels_with_watch"]["feed"] == n_taps
    assert out["events"]["phone_labels_with_watch"]["racket"] == n_drives
    rows = [r for r in out["feeds"] if r["label"] == "feed"]
    assert len(rows) == n_taps and all(r["rule"] == "watch" and r["turn_dps"] < 360 for r in rows)
    assert {round(r["drive_s"] - DELAY, 2) for r in rows} == {round(d, 2) for d in fed["drives"][::2]}
    assert out["rms_ms"] < 3.0


def test_impacts_mode_leaves_the_feeds_out(fed: dict) -> None:
    out = sync_files(fed["wav"], fed["export"], distance_m=3.0, events="impacts", guess_s=OFFSET)
    assert out["n_impacts"] == fed["drives"].size


def test_no_feed_is_invented_when_there_are_none(tmp_path) -> None:
    plain = _session(tmp_path, fed=False)
    out = sync_files(plain["wav"], plain["export"], distance_m=3.0, events="auto", guess_s=OFFSET)
    assert out["feeds"] == [] and out["events"]["phone_labels_with_watch"]["feed"] == 0
    assert out["n_impacts"] == plain["drives"].size
