"""scripts/review_pack.py with MOCK sound and no video: the page, the CSVs and the clips it leaves out."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from acoustic.synth import court_audio
from acoustic.tests.test_run import _write_wav

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "review_pack.py"


@pytest.fixture(scope="module")
def pack():
    spec = importlib.util.spec_from_file_location("review_pack", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def _fed_wav(path: Path) -> Path:
    times, levels = [], []
    for d in (3.0, 7.5, 12.0, 16.4):
        times += [d - 1.4, d - 0.55, d, d + 0.12]
        levels += [0.05, 0.12, 0.4, 0.3]
    audio = court_audio(times, levels, duration_s=19.0, seed=4)
    _write_wav(path, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    return path


def _page_data(page: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))


def test_the_page_lists_every_label_and_leaves_out_slowed_clips(pack, tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    _fed_wav(audio / "IMG_9001.wav")
    _fed_wav(audio / "IMG_2110.wav")  # known slow-motion export: left out by name
    out = tmp_path / "review"
    assert pack.main(["--audio", str(audio), "--out", str(out), "--no-video"]) == 0
    data = _page_data((out / "index.html").read_text(encoding="utf-8"))
    assert [c["id"] for c in data["clips"]] == ["IMG_9001"]
    assert data["skipped"][0]["id"] == "IMG_2110" and "slow-motion" in data["skipped"][0]["why"]
    kinds = [e["kind"] for e in data["clips"][0]["events"]]
    assert kinds.count("hit") == 4 and kinds.count("feed") >= 4
    assert data["clips"][0]["video"] is None  # no --videos: the labels are still listed
    feed = next(e for e in data["clips"][0]["events"] if e["kind"] == "feed")
    assert "before the hit at" in feed["nums"] and "dB quieter" in feed["nums"]
    rows = (out / "events" / "IMG_9001.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("time_s,time,shown,label") and len(rows) == 1 + len(kinds)


def _tapped_wav(path: Path) -> Path:
    """Four drives, each fed by a tap to the front wall (the tap, the ball on the wall, its bounce), and a pickup at 6 s."""
    times, levels = [6.0], [0.3]
    for d in (3.0, 9.0, 15.0, 21.0):
        times += [d - 1.9, d - 1.4, d - 0.55, d, d + 0.12]
        levels += [0.04, 0.08, 0.16, 0.4, 0.3]
    order = np.argsort(times)
    audio = court_audio(list(np.array(times)[order]), list(np.array(levels)[order]), duration_s=23.0, seed=9)
    _write_wav(path, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    return path


def test_the_page_shows_the_feed_and_the_sounds_nothing_fed(pack, tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    _tapped_wav(audio / "IMG_9002.wav")
    out = tmp_path / "review"
    assert pack.main(["--audio", str(audio), "--out", str(out), "--no-video"]) == 0  # --feed tap is the default
    page = (out / "index.html").read_text(encoding="utf-8")
    clip = _page_data(page)["clips"][0]
    assert clip["feed_type"] == "tap" and clip["counts"]["not_fed"] == 1

    def kind(k: str) -> list[dict]:
        return [e for e in clip["events"] if e["kind"] == k]

    assert len(kind("hit")) == 4 and len(kind("feed")) == 4
    (pickup,) = kind("notfed")
    assert pickup["t"] == pytest.approx(6.0, abs=0.01) and pickup["nums"] == "no wall sound, and no feed in the 2.5 s before it"
    assert sum(e["nums"].startswith("the fed ball on the front wall, ") for e in kind("wall")) == 4
    assert sum(e["nums"].startswith("the fed ball's bounce, ") for e in kind("floor")) == 4
    assert '"NOT A HIT"' in page and '"ghost-hit-check:v2"' in page


def test_nothing_is_written_without_sound_files(pack, tmp_path: Path) -> None:
    assert pack.main(["--audio", str(tmp_path / "none"), "--out", str(tmp_path / "review")]) == 2
    assert not (tmp_path / "review").exists()


def test_the_data_cannot_close_the_script_tag(pack) -> None:
    clip = {"id": "x", "video": None, "device": None, "fps": None, "duration_s": 1.0, "filmed": None, "counts": {},
            "events": [{"t": 0.5, "kind": "other", "label": "unknown", "nums": "</script><b>", "why": "", "level": 1.0}]}
    page = pack.build_page([clip], [], "now")
    assert page.count("</script>") == 2  # the data block's own and the code block's
    assert _page_data(page)["clips"][0]["events"][0]["nums"] == "</script><b>"
