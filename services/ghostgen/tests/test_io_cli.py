"""File fences and the three commands, on MOCK sessions in a temporary folder. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from ghostgen import MOCK, fit, io, make, synthetic, validate


def test_guard_keeps_writes_out_of_recordings_trials_and_the_showcase(tmp_path):
    for bad in ("data/raw/x.json", "data/processed/trials/x.json", "docs/showcase/results.json"):
        with pytest.raises(io.GhostIOError, match="never writes under"):
            io.guard(io.REPO_ROOT / bad)
    for bad in ("data/processed/sessions/new-file.json", "data/processed/pro_shape/x.json",
                "data/processed/frontier/other/x.json"):
        with pytest.raises(io.GhostIOError, match="never writes under|belongs to the rest of Ghost"):
            io.guard(io.REPO_ROOT / bad)
    with pytest.raises(io.GhostIOError, match="env file"):
        io.guard(tmp_path / ".env.local")
    with pytest.raises(io.GhostIOError, match="never reads an env file"):
        io.read_json(tmp_path / ".env")
    assert io.guard(io.OUT_DIR / "s" / "model.json") == (io.OUT_DIR / "s" / "model.json").resolve()
    assert io.model_path("s").parent == io.ghost_path("s", "h1").parent
    path = io.write_json(tmp_path / "a" / "b.json", {"x": 1.5})
    assert io.read_json(path) == {"x": 1.5}
    with pytest.raises(ValueError):
        io.write_json(tmp_path / "nan.json", {"x": float("nan")})
    with pytest.raises(io.GhostIOError, match="no file at"):
        io.read_json(tmp_path / "missing.json")
    with pytest.raises(io.GhostIOError, match="already exists"):  # never overwrites a file outside its folder
        io.write_json(path, {"x": 2.0})
    assert io.read_json(path) == {"x": 1.5}


def test_guard_refuses_the_data_folder_the_pro_link_points_into(tmp_path, monkeypatch):
    elsewhere = tmp_path / "ghost-data" / "processed"
    (elsewhere / "pro_shape").mkdir(parents=True)
    link = tmp_path / "repo-processed" / "pro_shape"
    link.parent.mkdir()
    link.symlink_to(elsewhere / "pro_shape")
    monkeypatch.setattr(io, "PRO_DIR", link)
    for bad in (elsewhere / "pro_shape" / "x.json", elsewhere / "x.json", elsewhere / "trials" / "x.json"):
        with pytest.raises(io.GhostIOError, match="never writes under|belongs to the rest of Ghost"):
            io.guard(bad)
    assert io.guard(tmp_path / "fine.json") == (tmp_path / "fine.json").resolve()


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("sessions")
    pl = synthetic.planted()
    for name, seed in (("mock-sat", 1), ("mock-sun", 2)):
        io.write_mock_session(root, name, synthetic.mock_swings(pl, 30, seed)[0], synthetic.HEIGHT_M)
    return root


def test_mock_session_is_read_back_by_the_repos_loaders(sessions):
    sess = io.load_session("mock-sat", sessions)
    assert len(sess["swings"]) == 30 and sess["hand"] == "R" and not sess["left_out"]
    swing, t_hit = sess["swings"]["mock-sat-001"]
    assert swing["metadata"]["label"] == MOCK and abs(t_hit - swing["metadata"]["t_hit_s"]) < 1e-9
    with pytest.raises(io.GhostIOError, match="already holds a session"):
        io.write_mock_session(sessions, "mock-sat", [])
    with pytest.raises(io.GhostIOError, match="can't be read"):
        io.load_session("no-such-session", sessions)


def test_fit_then_make_then_court_commands(sessions, tmp_path, capsys):
    model = tmp_path / "model.json"
    assert fit.main(["--session", "mock-sat", "--sessions-dir", str(sessions), "--out", str(model)]) == 0
    out = capsys.readouterr().out
    assert "MOCK" in out and "report only" in out and "rank: 3" in out and "MEASURED" not in out
    saved = json.loads(model.read_text())
    assert saved["label"] == MOCK and saved["report_only"] is True and saved["swings"] == 30

    ghost = tmp_path / "ghost.json"
    args = ["--session", "mock-sat", "--hit", "mock-sat-004", "--sessions-dir", str(sessions), "--model", str(model)]
    assert make.main(args + ["--change", "hand_vs_front_foot_m=+0.02", "--out", str(ghost)]) == 0
    out = capsys.readouterr().out
    assert "asked +0.02" in out and "habit:" in out and "MEASURED" not in out
    g = json.loads(ghost.read_text())
    assert g["metadata"]["label"] == MOCK and g["metadata"]["report_only"] is True
    assert g["id"] == "mock-sat-004-ghostgen"

    assert make.main(args + ["--change", "shoulder_turn_deg=+5", "--out", str(tmp_path / "x.json")]) == 2
    assert "top of the backswing" in capsys.readouterr().err
    assert make.main(args[:3] + ["nope", "--sessions-dir", str(sessions), "--model", str(model), "--change",
                                 "elbow_deg=1", "--out", str(tmp_path / "x.json")]) == 2
    assert "is not a clean drive" in capsys.readouterr().err
    assert make.main(args + ["--change", "elbow_deg", "--out", str(tmp_path / "x.json")]) == 2
    assert "write it as name=+0.05" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()

    table = tmp_path / "court.json"
    code = validate.main(["--court", "--train", "mock-sat", "--test", "mock-sun", "--sessions-dir", str(sessions),
                          "--json", str(table)])
    out = capsys.readouterr().out
    assert code == 0 and "C1   PASS" in out and "[MOCK]" in out
    rows = json.loads(table.read_text())
    assert rows["report_only"] is True and rows["checks"][0]["label"] == MOCK
    assert rows["checks"][0]["numbers"]["p"] < 0.05
    assert validate.main(["--court"]) == 2 and "--court needs" in capsys.readouterr().err


def test_fit_says_why_when_a_session_has_too_few_swings(tmp_path, capsys):
    io.write_mock_session(tmp_path, "tiny", synthetic.mock_swings(synthetic.planted(), 5, 3)[0], synthetic.HEIGHT_M)
    assert fit.main(["--session", "tiny", "--sessions-dir", str(tmp_path), "--out", str(tmp_path / "m.json")]) == 2
    assert "12 or more are needed" in capsys.readouterr().err
