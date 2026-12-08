"""validate on a small plan, and the court check on MOCK sessions written to tmp_path. Owner: aryan."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import acoustic.audio
import coach.hits
from acoustic.audio import Audio
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets
from coach.hit_table import HIT_TABLE_COLUMNS
from soundprint import io as sio
from soundprint import synth, validate
from soundprint.core import SoundprintError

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
    null_auc, null_r2 = small_checks["S5"].details["auc"], small_checks["S5"].details["r2"]
    # 6 null runs of 48 hits: AUC sd about 0.1 each, so the mean sits within 0.15 of 0.5 unless labels leak
    assert abs(float(np.mean(null_auc)) - 0.5) < 0.15 and np.all(null_r2 < 0.05)


def test_speed_and_distance_barely_move_the_prediction_in_the_small_run(small_checks):
    for cid in ("S3", "S4"):
        moves = small_checks[cid].details["moves_m"]
        assert len(moves) == 2 and np.all(np.isfinite(moves))
        assert 0.0 < float(np.median(moves)) <= validate.S3_BAR_M and small_checks[cid].result == "PASS"
    assert "row R0" in small_checks["S1"].note and "row R0" in small_checks["S2"].note
    assert small_checks["A11"].value.startswith("0.6, 0.08, 2.5; 0.5, 0.05; 0.75, 0.6; 0.6; 3, 0.5, 0.3; 0.95")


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
    assert report["label"] == validate.NOT_COMPARED and report["checks"][0]["label"] == validate.NOT_COMPARED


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


NAME = "2026-12-08-data9"


@pytest.fixture(scope="module")
def court(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("court")
    _session(root, NAME, blocks=3, per=15, labelled=45)
    return root


def _copy(court: Path, tmp_path: Path) -> Path:
    import shutil

    shutil.copytree(court, tmp_path / "r", symlinks=True)
    return tmp_path / "r"


def _court(root: Path, **kw):
    return validate.real_checks(NAME, sessions_dir=root / "processed", raw_dir=root / "raw",
                                frontier_dir=root / "frontier", **kw)


def _relabel(root: Path, scale: float) -> None:
    p = root / "frontier" / "racket" / "contact" / f"{NAME}.json"
    d = json.loads(p.read_text())
    for h in d["hits"]:
        h["u_m"] *= scale
        h["v_m"] *= scale
    p.write_text(json.dumps(d))


def test_real_with_enough_labels_gives_a_pass_labelled_mock(court: Path):
    checks, code, info = _court(court)
    assert code == 0 and checks[0].result == "PASS"
    assert checks[0].details["label"] == "MOCK" and info["n_used"] == info["n_labelled"] >= 40
    assert checks[0].details["auc"] >= validate.COURT_AUC_BAR and checks[0].details["p"] < validate.COURT_P_BAR


def test_real_with_labels_that_do_not_follow_the_sound_fails(court: Path, tmp_path: Path):
    root = _copy(court, tmp_path)
    p = root / "frontier" / "racket" / "contact" / f"{NAME}.json"
    d = json.loads(p.read_text())
    marks = [(h["u_m"], h["v_m"]) for h in d["hits"]]
    for h, (u, v) in zip(d["hits"], marks[::-1]):
        h["u_m"], h["v_m"] = u, v
    p.write_text(json.dumps(d))
    checks, code, _ = _court(root)
    assert code == 1 and checks[0].result == "FAIL"


@pytest.mark.parametrize("scale", [100.0, 0.01])  # centimetres written as metres; every hit within 4 cm
def test_real_with_labels_on_one_side_of_4_cm_is_not_run(court: Path, tmp_path: Path, scale: float):
    root = _copy(court, tmp_path)
    _relabel(root, scale)
    checks, code, _ = _court(root)
    assert code == 3 and checks[0].result == "NOT RUN" and "need 5 each" in checks[0].value
    assert "p " not in checks[0].value and "nan" not in checks[0].value


def test_real_when_no_labelled_hit_can_be_read_is_an_input_error(court: Path, tmp_path: Path, monkeypatch, capsys):
    import shutil

    root = _copy(court, tmp_path)
    shutil.rmtree(root / "raw" / NAME)
    with pytest.raises(SoundprintError, match=r"none of the \d+ labelled hits .* FileNotFoundError"):
        _court(root)
    monkeypatch.setattr(sio, "PROCESSED_SESSIONS", root / "processed")
    monkeypatch.setattr(sio, "RAW_SESSIONS", root / "raw")
    monkeypatch.setattr(sio, "FRONTIER_DIR", root / "frontier")
    assert validate.main(["--real", "--session", NAME]) == 2
    assert "labelled hits of 2026-12-08-data9 could be read" in capsys.readouterr().err


def test_a_malformed_session_yaml_is_an_input_error(court: Path, tmp_path: Path, monkeypatch, capsys):
    root = _copy(court, tmp_path)
    (root / "raw" / NAME / "session.yaml").write_text("phone: [unclosed\n  : bad: : yaml\n")
    monkeypatch.setattr(coach.hits, "RAW_SESSIONS", root / "raw")
    monkeypatch.setattr(sio, "PROCESSED_SESSIONS", root / "processed")
    monkeypatch.setattr(sio, "RAW_SESSIONS", root / "raw")
    monkeypatch.setattr(sio, "FRONTIER_DIR", root / "frontier")
    assert validate.main(["--real", "--session", NAME]) == 2
    assert "input error" in capsys.readouterr().err


def _move_and_link(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    src.symlink_to(dst, target_is_directory=dst.is_dir())


@pytest.mark.parametrize("case", ["R1 session folder", "R2 label file", "R3 raw folder", "clip with ..",
                                  "phone folder"])
def test_a_trial_reached_through_a_symlink_is_refused_before_any_file_is_opened(court: Path, tmp_path: Path,
                                                                                 monkeypatch, case: str):
    root = _copy(court, tmp_path)
    if case.startswith("R1"):
        _move_and_link(root / "processed" / NAME, root / "processed" / "trials" / "2026-12-09-trial1")
    elif case.startswith("R2"):
        lab = root / "frontier" / "racket" / "contact" / f"{NAME}.json"
        _move_and_link(lab, root / "processed" / "trials" / "secret_order.json")
    elif case.startswith("R3"):
        _move_and_link(root / "raw" / NAME, root / "raw" / "2026-12-09-Trial1")
    elif case.startswith("phone"):
        _move_and_link(root / "raw" / NAME / "phone", root / "raw" / "2026-12-09-trial1" / "phone")
    else:
        table = pq.read_table(root / "processed" / NAME / "hits.parquet").to_pylist()
        for r in table:
            r["clip"] = "../../2026-12-09-trial1/phone/" + r["clip"]
        pq.write_table(pa.Table.from_pylist(table), root / "processed" / NAME / "hits.parquet")
    opened: list[str] = []
    monkeypatch.setattr(coach.hits, "RAW_SESSIONS", root / "raw")
    monkeypatch.setattr(acoustic.audio, "load_audio", lambda p, *a, **k: opened.append(str(p)))
    if not case.startswith("clip"):
        monkeypatch.setattr(sio, "load_table", lambda *a, **k: opened.append("hit table"))
        monkeypatch.setattr(sio.json, "loads", lambda *a, **k: opened.append("label file"))
    with pytest.raises(SoundprintError, match="trial|path separator"):
        _court(root, shuffles=19)
    assert opened == []
