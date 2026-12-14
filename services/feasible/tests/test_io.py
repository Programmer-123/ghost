"""Tests for feasible.io: the write guard, the session guard and the swing readers. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from feasible import io, sim
from feasible.core import SwingInputError


def payload() -> dict:
    return {"report_only": True, "x": 1}


def root_with_data(tmp_path: Path) -> Path:
    for d in ("data/raw", "data/processed/trials", "data/processed/sessions", "docs/showcase"):
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


def test_the_default_folder_is_written_once_and_never_overwritten(tmp_path):
    root = root_with_data(tmp_path)
    p = io.own_dir(root) / "r.json"
    assert io.write_json(p, payload(), root) == p.resolve()
    assert json.loads(p.read_text())["report_only"] is True
    with pytest.raises(io.WriteRefused):
        io.write_json(p, payload(), root)


@pytest.mark.parametrize("rel", ["data/raw/r.json", "data/processed/trials/r.json", "data/processed/r.json",
                                 "data/processed/sessions/r.json", "Data/Raw/r.json", "DATA/processed/FRONTIER/x.json",
                                 "docs/showcase/results.json", "data/processed/frontier/feasible2/r.json"])
def test_forbidden_places_are_refused_in_any_letter_case(tmp_path, rel):
    root = root_with_data(tmp_path)
    with pytest.raises(io.WriteRefused):
        io.check_json_path(root / rel, root)


def test_a_symlinked_folder_into_data_raw_is_refused(tmp_path):
    root = root_with_data(tmp_path)
    (tmp_path / "out").symlink_to(root / "data" / "raw")
    with pytest.raises(io.WriteRefused):
        io.write_json(tmp_path / "out" / "r.json", payload(), root)
    assert not any((root / "data" / "raw").iterdir())


def test_a_symlinked_final_file_is_refused_even_dangling(tmp_path):
    root = root_with_data(tmp_path)
    link = tmp_path / "r.json"
    link.symlink_to(root / "data" / "raw" / "new.json")
    with pytest.raises(io.WriteRefused):
        io.write_json(link, payload(), root)
    assert not (root / "data" / "raw" / "new.json").exists()


def test_an_own_folder_symlinked_into_trials_is_refused(tmp_path):
    root = root_with_data(tmp_path)
    (root / "data" / "processed" / "frontier").mkdir()
    (root / "data" / "processed" / "frontier" / "feasible").symlink_to(root / "data" / "processed" / "trials")
    with pytest.raises(io.WriteRefused):
        io.write_json(io.own_dir(root) / "h.json", payload(), root)
    assert not any((root / "data" / "processed" / "trials").iterdir())


def test_the_own_folder_in_another_letter_case_is_refused_and_nothing_is_made(tmp_path):
    root = root_with_data(tmp_path)
    with pytest.raises(io.WriteRefused):
        io.write_json(root / "data" / "processed" / "Frontier" / "Feasible" / "b.json", payload(), root)
    assert not (root / "data" / "processed" / "Frontier").exists()


def test_a_dotdot_path_into_trials_is_refused(tmp_path):
    root = root_with_data(tmp_path)
    p = io.own_dir(root) / ".." / ".." / "trials" / "r.json"
    with pytest.raises(io.WriteRefused):
        io.check_json_path(p, root)


def test_a_report_without_report_only_is_refused(tmp_path):
    with pytest.raises(io.WriteRefused):
        io.write_json(tmp_path / "r.json", {"x": 1}, tmp_path)


def test_outside_the_repo_data_folder_a_new_file_is_fine(tmp_path):
    root = root_with_data(tmp_path / "repo")
    out = io.write_json(tmp_path / "elsewhere" / "r.json", payload(), root)
    assert out.is_file()


# ---- sessions --------------------------------------------------------------------------------------------------

def test_trial_names_dotdot_and_other_roles_are_refused_before_opening(tmp_path):
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    for name in ("2026-12-09-trial", "../trials", "2026-12-05-data1/../x", "2026-12-03-pilot", "2026-12-05-sat",
                 "2026-12-05-data1-trial", ""):
        with pytest.raises(SwingInputError):
            io.session_folder(name, sessions)


def test_a_data_named_link_to_a_trial_folder_is_refused(tmp_path):
    sessions = tmp_path / "sessions"
    trials = tmp_path / "trials" / "2026-12-09-trial"
    sessions.mkdir()
    trials.mkdir(parents=True)
    (trials / "hits.parquet").write_bytes(b"secret")
    (sessions / "2026-12-05-data1").symlink_to(trials)
    with pytest.raises(SwingInputError):
        io.session_folder("2026-12-05-data1", sessions)
    assert io.data_sessions(sessions) == []


def test_a_symlinked_hit_table_is_refused_before_load_table(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    trial = tmp_path / "trials" / "2026-12-09-trial1"
    trial.mkdir(parents=True)
    (trial / "hits.parquet").write_bytes(b"secret trial table")
    (sessions / "2026-12-06-data1" / "swings").mkdir(parents=True)
    (sessions / "2026-12-06-data1" / "hits.parquet").symlink_to(trial / "hits.parquet")  # straight at the trial's
    (sessions / "2026-12-07-data1" / "swings").mkdir(parents=True)
    (sessions / "2026-12-07-data1" / "inner.parquet").write_bytes(b"x")
    (sessions / "2026-12-07-data1" / "hits.parquet").symlink_to("inner.parquet")  # a link, even one inside

    def never(*a, **k):
        raise AssertionError("load_table was reached")
    monkeypatch.setattr(io, "load_table", never)
    assert io.data_sessions(sessions) == []
    for name in ("2026-12-06-data1", "2026-12-07-data1"):
        with pytest.raises(SwingInputError):
            io.session_swings(name, sessions)


def test_a_broken_session_yaml_through_the_real_load_table_is_an_input_error(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    import coach.hits as ch
    name = "2026-12-05-data1"
    sessions, raw = tmp_path / "sessions", tmp_path / "raw"
    (sessions / name / "swings").mkdir(parents=True)
    pd.DataFrame(ch.load_mock().rows).to_parquet(sessions / name / "hits.parquet")
    (raw / name).mkdir(parents=True)
    (raw / name / "session.yaml").write_text("hand: [right\nbody_mass_kg: 70\n")
    monkeypatch.setattr(ch, "RAW_SESSIONS", raw)
    monkeypatch.setattr(io, "RAW_SESSIONS", raw)
    assert io.data_sessions(sessions) == [name]
    with pytest.raises(SwingInputError):
        io.session_swings(name, sessions)
    (raw / name / "session.yaml").unlink()
    hits, rows = io.session_swings(name, sessions)  # the real load_table with no session.yaml: rows, no swing files
    assert hits == [] and rows > 0


def test_a_missing_session_folder_is_an_input_error(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(SwingInputError):
        io.session_folder("2026-12-05-data1", tmp_path / "s")
    assert io.data_sessions(tmp_path / "nowhere") == []


def test_session_mass_reads_yaml_and_refuses_a_broken_file(tmp_path):
    d = tmp_path / "2026-12-05-data1"
    d.mkdir()
    assert io.session_mass("2026-12-05-data1", tmp_path) is None
    (d / "session.yaml").write_text("hand: right\nbody_mass_kg: 72.5\n")
    assert io.session_mass("2026-12-05-data1", tmp_path) == 72.5
    (d / "session.yaml").write_text("hand: [right\n")
    with pytest.raises(SwingInputError):
        io.session_mass("2026-12-05-data1", tmp_path)
    (d / "session.yaml").write_text("body_mass_kg: heavy\n")
    with pytest.raises(SwingInputError):
        io.session_mass("2026-12-05-data1", tmp_path)
    with pytest.raises(SwingInputError):
        io.session_mass("2026-12-09-trial", tmp_path)


# ---- swing files -----------------------------------------------------------------------------------------------

def _mock_swing() -> dict:
    rng = np.random.default_rng(2)
    player = sim.draw_player(rng)
    P, contact = sim.swing_array(sim.draw_swing(player, rng), player.body)
    return sim.to_swing(P, contact, "m")


def test_damaged_and_null_swing_files_are_input_errors(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SwingInputError):
        io.read_swing(bad)
    with pytest.raises(SwingInputError):
        io.read_swing(tmp_path / "missing.json")
    sw = _mock_swing()
    sw["frames"][3]["joints"][14] = None
    p = tmp_path / "null.json"
    p.write_text(json.dumps(sw))
    with pytest.raises(SwingInputError):
        io.read_swing(p)


@pytest.mark.parametrize("damage", ["metadata list", "racket dict", "racket two numbers", "racket string",
                                    "racket nan"])
def test_damaged_metadata_and_racket_points_are_input_errors(damage):
    sw = _mock_swing()
    if damage == "metadata list":
        sw["metadata"] = [1]
    else:
        bad = {"racket dict": {"x": 1}, "racket two numbers": [1.0, 2.0], "racket string": "abc",
               "racket nan": [1.0, float("nan"), 0.0]}[damage]
        for f in sw["frames"]:
            f["racketTip"] = bad
    with pytest.raises(SwingInputError):
        io.check_swing(sw, "test")
    ok = _mock_swing()
    ok["frames"][0]["racketTip"] = None
    io.check_swing(ok, "test")  # a null racket point is allowed


def test_even_run_uses_the_full_rate_frames_and_refuses_uneven_times():
    sw = _mock_swing()
    P, fps, contact, hand = io.even_run(sw)
    assert len(P) == len(sw["frames"]) and fps == pytest.approx(240.0) and hand == "R"
    sw2 = json.loads(json.dumps(sw))
    sw2["metadata"]["full_rate_frames"] = [50, 160]
    P2, _, c2, _ = io.even_run(sw2)
    assert len(P2) == 111 and c2 == sw["contactFrame"] - 50
    for f in sw2["frames"][:50]:
        f["t"] = f["t"] * 4  # thinned frames outside the run do not matter
    io.even_run(sw2)
    sw2["frames"][100]["t"] += 0.002
    with pytest.raises(SwingInputError):
        io.even_run(sw2)


def test_the_committed_swings_are_read_once_per_swing_id():
    swings, notes = io.committed_swings()
    ids = [s["id"] for _, s in swings]
    assert len(ids) == len(set(ids)) == 2
    assert any("counted once" in n for n in notes)


def test_no_module_imports_the_reference_package_or_its_coach_tools():
    here = Path(io.__file__).parent
    for f in list(here.glob("*.py")) + list((here / "tests").glob("*.py")):
        for line in f.read_text(encoding="utf-8").splitlines():
            words = line.strip().split()
            if words[:1] in (["import"], ["from"]) and len(words) > 1:
                mod = words[1]
                assert not (mod == "reference" or mod.startswith("reference.")), (f.name, line)
                assert mod not in ("coach.reference_tools", "coach.watch_both"), (f.name, line)


def test_nothing_outside_this_package_imports_it():
    """feasible is report only: no other file may import it (ghostgen's isolation tests allow feasible to import
    ghostgen on that condition). A plain mention of the name does not count."""
    import re

    pkg = Path(io.__file__).resolve().parent
    services = pkg.parent
    importer = re.compile(r"^\s*(from\s+feasible\b|import\s+[^#\n]*\bfeasible\b)|import_module\(\s*['\"]feasible",
                          re.MULTILINE)
    users = [p.relative_to(services) for p in services.rglob("*.py")
             if pkg not in p.parents and ".venv" not in p.parts
             and importer.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []
    assert importer.search("from feasible import io") and importer.search("import numpy, feasible")
