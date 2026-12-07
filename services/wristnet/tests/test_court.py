"""The court test on small MOCK sessions written to tmp_path: labels, the 20-hit minimum, refusals. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from coach.hit_table import HIT_TABLE_COLUMNS
from sync.synth import write_watch_export
from wrist.load import Recording
from wristnet import fit as wfit
from wristnet import io as wio
from wristnet import simulate as sim
from wristnet import validate
from wristnet.windows import G


def _make(root: Path, name: str, seed: int, blocks: tuple[str, ...], per_block: int) -> None:
    """A MOCK session as measure/build.py would leave it: hit table, one clock fit and one watch export per hit."""
    s = sim.simulate_session(seed, blocks=blocks, hits_per_block=per_block)
    wall = sim.planted_wall(s, 0.5, np.random.default_rng(seed))
    sync_dir = root / "processed" / name / "sync"
    sync_dir.mkdir(parents=True)
    rows = []
    for k, h in enumerate(s.hits):
        rec = h.recording
        assert rec is not None
        export = root / "raw" / name / "watch" / f"export{k}"
        with_gravity = Recording(t=rec.t, acc=rec.acc + np.array([0.0, 0.0, G]), gyro=rec.gyro, quat=rec.quat,
                                 rate_hz=rec.rate_hz, orientation="quaternion", mock=True, source="test",
                                 device="watch")
        write_watch_export(export, with_gravity, units="g")
        sync = {"label": "MOCK", "offset_s": 0.0, "drift_ppm": 0.0, "drift_fitted": False, "t_mid_s": 0.0,
                "offset_mid_unc_ms": 1.0, "sound_delay_ms": 0.0, "pairs": [],
                "source": {"clip": f"clip{k}.mov", "watch": str(export)}}
        (sync_dir / f"clip{k}.json").write_text(json.dumps(sync))
        row = {c: None for c in HIT_TABLE_COLUMNS}
        row.update({"hit_id": h.hit_id, "block": h.block, "clip": f"clip{k}.mov", "t_contact_s": h.t_contact_s,
                    "player_id": "player1", "event": "drive", "clean": True, "wall_y_m": float(wall[k]),
                    **h.scalars, **h.camera})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), root / "processed" / name / "hits.parquet")


@pytest.fixture(scope="module")
def court(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("court")
    _make(root, "SAT", 11, ("normal", "early"), 12)  # 24 hits in two blocks
    _make(root, "SUN12", 12, ("normal", "late"), 6)  # 12 hits: under the 20-hit minimum
    _make(root, "SUN4", 13, ("normal",), 4)  # 4 hits: too few to score at all
    _make(root, "SAT1", 15, ("normal",), 24)  # one block: no penalty search possible
    return root


@pytest.fixture
def sessions(court: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(wio, "PROCESSED_SESSIONS", court / "processed")
    monkeypatch.setattr(wio, "RAW_SESSIONS", court / "raw")
    return court


def test_model_output_on_mock_inputs_is_labelled_mock(sessions: Path):
    report = wfit.score(wio.windows("SAT"), "wall_y_m", wio.windows("SUN12"), shuffles=19)
    assert report["inputs_label"] == "MOCK"
    assert report["label"] == "MOCK" and report["scores_label"] == "MOCK"
    assert all(t.get("label", "MOCK") == "MOCK" for t in report["teachers"].values())
    assert "scores MOCK" in wfit.format_report(report) and "PREDICTED" not in wfit.format_report(report)


def test_under_twenty_sunday_hits_the_court_row_shows_no_gain_or_p(sessions: Path, tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture[str]):
    out_json = tmp_path / "real.json"
    assert validate.main(["--real", "--session", "SAT", "--test-session", "SUN12", "--json", str(out_json)]) == 3
    captured = capsys.readouterr()
    text = captured.out
    assert "no verdict: 12 of 12 Sunday hits (need 20)" in text
    assert "only 12 usable Sunday hits" in text and "the scores in the JSON are not a result" in text
    assert "Nothing was compared" not in text and "R^2" not in text and "(p " not in text
    assert "gain" not in captured.err  # the scores are not logged either
    report = json.loads(out_json.read_text())
    assert report["exit_code"] == 3 and report["label"] == "MOCK" and report["inputs_label"] == "MOCK"
    court = report["checks"][0]["details"]["report"]
    assert np.isfinite(court["gain"]["value"])  # kept, in the JSON only
    assert wfit.main(["--session", "SAT", "--test-session", "SUN12"]) == 3
    assert "R^2" not in capsys.readouterr().out


def test_one_training_block_is_not_run_with_n_of_m(sessions: Path, capsys: pytest.CaptureFixture[str]):
    assert validate.main(["--real", "--session", "SAT1", "--test-session", "SUN12"]) == 3
    text = capsys.readouterr().out
    assert "could not score: 12 of 12 Sunday hits" in text and "at least 2 blocks" in text
    assert "SAT1: 24 of 24 hits usable" in text


def test_fit_with_too_few_test_hits_is_not_run(sessions: Path, capsys: pytest.CaptureFixture[str]):
    assert wfit.main(["--session", "SAT", "--test-session", "SUN4"]) == 3
    assert "NOT RUN" in capsys.readouterr().err
    assert validate.main(["--real", "--session", "SAT", "--test-session", "SUN4"]) == 3
    assert "could not score: 4 of 4 Sunday hits" in capsys.readouterr().out
