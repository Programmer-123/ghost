"""measure.check_speed60: 60 fps hand speed against full rate, on a session's own skeleton files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from measure import check_speed60
from measure.body import pose_plan
from measure.hit_files import swing_record
from measure.tests.test_body import V, skeleton


def _session(folder: Path, fps: float, n_hits: int = 3, rates: list[float] | None = None) -> Path:
    """A processed session folder with one skeleton file per hit, as measure.build writes them (test_body's
    synthetic swing: the wrist at V m/s), and a hit table holding the speeds. rates: each hit's own frame rate
    (default fps for all)."""
    swings = folder / "swings"
    swings.mkdir(parents=True)
    rows = []
    for k in range(n_hits):
        rate = fps if rates is None else rates[k]
        t = 100.0 + np.arange(int(8 * rate)) / rate
        tc = float(t[int((1.5 + 2 * k) * rate)] + 0.37 / rate)
        plan = pose_plan(t, tc, follow_s=0.4)
        W, _ = skeleton(t[plan], tc)
        hid = f"2026-12-05-sat-{k + 1:03d}"
        rec = swing_record(hid, t[plan], W, t_contact_s=tc + 0.02, sound_travel_s=0.02, fps=rate, hand="R",
                           clip_frames=plan, visibility=np.full((plan.size, 33), 0.9),
                           metadata={"scale": 1.0, "scale_source": "assumed"})
        (swings / f"{hid}.json").write_text(json.dumps(rec))
        rows.append({"hit_id": hid, "hand_speed_mps": V})
    (folder / "summary.json").write_text(json.dumps({"label": "MOCK"}))
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), folder / "hits.parquet")
    return folder


@pytest.mark.parametrize("fps, phases", [(240.0, 4), (120.0, 2)])
def test_it_compares_every_phase_with_the_full_rate(tmp_path, capsys, fps, phases):
    folder = _session(tmp_path / "2026-12-05-sat", fps)
    assert check_speed60.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert f"3 skeleton files at {fps:g} fps; 60 fps = every {phases}th frame, {phases} phases" in out
    assert "windows: full rate contact +-12.5 ms; 60 fps contact +-29.17 ms" in out
    assert "against hits.parquet's hand_speed_mps: 3 hits, largest difference 0.00" in out
    assert f"60 fps fits with no speed: 0 of {3 * phases}" in out
    assert f"v60 against v_full, {3 * phases} pairs: median |rel| 0.0" in out and ": PASS" in out
    hit = check_speed60.hit_speeds(json.loads(next((folder / "swings").glob("*.json")).read_text()))
    assert hit["v_full"] == pytest.approx(V, abs=0.01)
    assert len(hit["v60"]) == phases and all(v == pytest.approx(V, abs=0.05) for v in hit["v60"].values())


def test_a_trials_folder_is_refused_before_anything_is_read(tmp_path, monkeypatch, capsys):
    folder = _session(tmp_path / "data" / "processed" / "trials" / "2026-12-05-sat", 240.0, n_hits=1)

    def never(*a, **k):
        raise AssertionError("the held-out folder was touched")

    for name in ("glob", "iterdir", "read_text", "is_dir", "is_file", "open", "rglob"):
        monkeypatch.setattr(Path, name, never)
    assert check_speed60.main([str(folder)]) == 2
    assert "held out and never read" in capsys.readouterr().err
    monkeypatch.undo()
    link = tmp_path / "session-link"
    link.symlink_to(folder)  # a link into it is refused too
    assert check_speed60.main([str(link)]) == 2


def test_a_60_fps_session_has_nothing_to_cut(tmp_path, capsys):
    folder = _session(tmp_path / "2026-12-20-data1", 60.0, n_hits=1)
    assert check_speed60.main([str(folder)]) == 2
    assert "60 fps is every n-th frame only of 120 or 240 fps" in capsys.readouterr().err
    assert check_speed60.main([str(tmp_path / "nothing")]) == 2


def test_rates_a_frame_time_apart_are_one_rate_and_rates_001_fps_apart_are_two(tmp_path, capsys):
    """Two clips of one session read 239.4843 and 239.4844 fps on aryan's Mac (frame times, not a nominal rate), and
    check_speed60 refused the session as two rates. Rates less than 0.01 fps apart are now one rate."""
    folder = _session(tmp_path / "2026-12-03-pilot-test", 240.0, n_hits=2, rates=[239.4843, 239.4844])
    assert check_speed60.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert "2 skeleton files at 239.484 fps; 60 fps = every 4th frame, 4 phases" in out and ": PASS" in out
    for k, rates in enumerate(([239.4843, 239.4943], [239.48, 239.50], [240.0, 120.0])):
        folder = _session(tmp_path / f"2026-12-0{k + 4}-two", 240.0, n_hits=2, rates=rates)
        assert check_speed60.main([str(folder)]) == 2
        assert "more than one frame rate" in capsys.readouterr().err, rates


def test_a_session_whose_skeleton_files_cannot_be_read_says_so(tmp_path, capsys):
    folder = _session(tmp_path / "2026-12-05-sat", 240.0, n_hits=1)
    for f in (folder / "swings").glob("*.json"):
        f.write_text("{}")
    assert check_speed60.main([str(folder)]) == 2
    assert "could be read" in capsys.readouterr().err
