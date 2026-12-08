"""validate on a small plan, and the court check on MOCK sessions written to tmp_path. Owner: aryan."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from acoustic.audio import Audio
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets
from coach.hit_table import HIT_TABLE_COLUMNS
from soundprint import synth, validate

SMALL = validate.Plan(main_seeds=(900500, 900501), blocks=4, per_block=12, null_draws=3, null_pair_draws=1,
                      mismatch_seeds=(900502,), grid_seeds=(900503,), grid_contacts=2, speeds_mps=(20.0, 60.0),
                      distances_m=(3.0, 9.0), wall_swaps=3, run_tests=False)


@pytest.fixture(scope="module")
def small_checks() -> dict[str, validate.Check]:
    return {c.id: c for c in validate.synthetic_checks(SMALL, log=lambda _m: None)}


def test_every_bar_has_a_row_and_the_wall_swap_is_refused(small_checks):
    for cid in ("U", "S1", "S2", "S2p", "S3", "S4", "S5", "S5a", "S5b", "S5c", "S5p", "S6", "S7", "M1", "M2", "R0",
                "A1", "A10", "P1", "P2", "W1", "W2", "W3"):
        assert cid in small_checks
    s6 = small_checks["S6"]
    assert s6.result == "PASS" and s6.details["refused"] == s6.details["tried"] == 3 * s6.details["racket_accepted"]
    assert small_checks["S7"].result == "NOT RUN"
    assert small_checks["U"].details["used"] >= 0.9 * small_checks["U"].details["total"]


def test_the_small_run_finds_the_planted_contact_signal(small_checks):
    r2 = small_checks["S1"].details["per_session"]
    auc = small_checks["S2"].details["per_session"]
    assert np.mean(auc) > 0.75 and np.mean(r2) > 0.2  # 48 hits a session: far from S1's 640, but clearly there
    null_auc = small_checks["S5"].details["auc"]
    assert np.all(np.abs(null_auc - 0.5) < 0.35)


def test_seed_sets_change_every_simulation_seed():
    a, b = validate.seed_set(0), validate.seed_set(1)
    assert not set(a.main_seeds) & set(b.main_seeds) and not set(a.grid_seeds) & set(b.grid_seeds)
    assert min(a.main_seeds) < 900000 and min(SMALL.main_seeds) >= 900000
    with pytest.raises(ValueError):
        validate.seed_set(-1)


def test_real_with_no_session_says_not_run_and_exits_3(capsys, tmp_path: Path):
    assert validate.main(["--real", "--json", str(tmp_path / "r.json")]) == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "0 of 0 hits with a label" in out
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["report_only"] is True and report["exit_code"] == 3


def test_real_on_a_trial_session_is_an_input_error(capsys):
    assert validate.main(["--real", "--session", "2026-12-09-trial1"]) == 2


def test_real_on_a_missing_session_is_not_run(tmp_path: Path):
    checks, code, _ = validate.real_checks("2026-12-08-data7", sessions_dir=tmp_path)
    assert code == 3 and checks[0].result == "NOT RUN" and "0 of 0" in checks[0].value


def _write_wav(path: Path, x: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled = np.clip(x / (np.max(np.abs(x)) * 1.1), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((scaled * 32767).astype("<i2").tobytes())


def _session(root: Path, name: str, blocks: int, per: int, labelled: int) -> None:
    """A MOCK session as measure.build would leave it: one clip per block of MOCK hits, their racket and wall
    onsets found by the repo's acoustic.events, a hit table, and a contact-label file for `labelled` hits."""
    rows, labels = [], []
    for b in range(blocks):
        block = synth.draw_block(synth.MAIN, 900600, b)
        specs = [synth.draw_hit(synth.MAIN, 900600, block, k) for k in range(per)]
        audio = Audio(samples=np.concatenate([synth.render(synth.MAIN, s).samples for s in specs]),
                      rate=synth.RATE, source="mock", original_rate=synth.RATE)
        clip = f"clipB{b:02d}.wav"
        _write_wav(root / "raw" / name / "phone" / clip, audio.samples, synth.RATE)
        hits = [h for h in hits_from_events(label_events(onsets(audio), audio=audio)) if h.wall is not None]
        for h in hits:
            k = int(round((h.racket.t - synth.RACKET_AT_S) / synth.CLIP_S))
            hid = f"{name}-B{b:02d}-{k:03d}"
            row = {c: None for c in HIT_TABLE_COLUMNS}
            row.update({"hit_id": hid, "session": name, "block": f"B{b:02d}", "clip": clip, "player_id": "player1",
                        "event": "drive", "t_contact_s": h.racket.t, "t_wall_s": h.wall.t, "clean": True})
            rows.append(row)
            if len(labels) < labelled:
                labels.append({"hit_id": hid, "u_m": specs[k].label_u_m, "v_m": specs[k].label_v_m})
    (root / "processed" / name).mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "processed" / name / "hits.parquet")
    lab = root / "frontier" / "racket" / "contact" / f"{name}.json"
    lab.parent.mkdir(parents=True)
    lab.write_text(json.dumps({"label": "MOCK", "hits": labels}))


def test_real_with_too_few_labels_shows_n_of_m_and_no_effect_size(tmp_path: Path):
    _session(tmp_path, "2026-12-08-data8", blocks=3, per=8, labelled=10)
    checks, code, info = validate.real_checks("2026-12-08-data8", sessions_dir=tmp_path / "processed",
                                              raw_dir=tmp_path / "raw", frontier_dir=tmp_path / "frontier")
    assert code == 3 and checks[0].result == "NOT RUN"
    assert info["n_rows"] >= 18 and f"10 of {info['n_rows']} hits" in checks[0].value
    assert "need 40" in checks[0].value
    assert "p " not in checks[0].value and "0." not in checks[0].value
    assert info["n_used"] == 10


def test_real_with_enough_labels_gives_a_verdict_labelled_mock(tmp_path: Path):
    _session(tmp_path, "2026-12-08-data9", blocks=3, per=15, labelled=45)
    checks, code, info = validate.real_checks("2026-12-08-data9", sessions_dir=tmp_path / "processed",
                                              raw_dir=tmp_path / "raw", frontier_dir=tmp_path / "frontier",
                                              shuffles=19)
    assert code in (0, 1) and checks[0].result in ("PASS", "FAIL")
    assert checks[0].details["label"] == "MOCK" and info["n_used"] == info["n_labelled"] >= 40
    assert 0.0 <= checks[0].details["auc"] <= 1.0
