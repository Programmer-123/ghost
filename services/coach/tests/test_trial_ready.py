"""scripts/trial_ready.py: the read-only "is the data ready for the blind trials" check."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from coach import trial_court as tc
from measure.build import write_table

ROOT = Path(__file__).resolve().parents[3]
DATA1, DATA2 = "2026-12-08-data1", "2026-12-08-data2"


def _load_script():
    spec = importlib.util.spec_from_file_location("trial_ready", ROOT / "scripts" / "trial_ready.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trial_ready"] = mod
    spec.loader.exec_module(mod)
    return mod


tr = _load_script()


def _training(tmp_path: Path, session: str = DATA1, seed: int = 5) -> tuple[Path, Path]:
    sessions, baselines = tmp_path / "sessions", tmp_path / "baselines"
    tc.make_training(session, sessions, baselines, seed=seed)
    return sessions, baselines


def _rewrite(sessions: Path, session: str, change) -> None:
    rows = tc.read_rows(sessions, session)
    for r in rows:
        change(r)
    write_table(rows, tc.table_path(sessions, session))


def _files(folder: Path) -> dict[str, float]:
    return {str(p): p.stat().st_mtime for p in folder.rglob("*") if p.is_file()}


def test_condition_from_block_name():
    assert tr.condition_of("normal") == "normal"
    assert tr.condition_of("Normal-2") == "normal"
    assert tr.condition_of("late") == "late"
    assert tr.condition_of("Late-2") == "late"
    assert tr.condition_of("open face") == "open"
    assert tr.condition_of("closed_face") == "closed"
    assert tr.condition_of("B01") is None
    assert tr.condition_of("warmup") is None


def test_good_training_day_is_ready_and_names_each_fault_in_sample(tmp_path):
    sessions, baselines = _training(tmp_path)
    before = _files(tmp_path)
    rep = tr.run([DATA1], sessions_dir=sessions, baselines_dir=baselines, heldout_path=tmp_path / "none.json")
    assert _files(tmp_path) == before  # it only reads: no file added or changed
    s = rep["sessions"][0]
    assert s["drives"] == s["clean"] == 72 and not s["advice"]
    b = rep["baseline"]
    assert b["normal_drives"] == 32 and all(b["usual"][c] is not None for c in tr.FAULT_COLUMNS)
    assert b["saved"]["matches"] is True  # make_training froze the same baseline
    smp = rep["in_sample"]
    assert smp["label"] == "IN-SAMPLE"
    for cond in ("late", "early", "open", "closed"):
        assert smp["by_condition"][cond]["named"] == smp["by_condition"][cond]["windows"] == 2
    assert smp["by_condition"]["normal"]["declined"] == 6
    assert rep["verdict"] == {"blockers": [], "risks": []}
    assert "READY" in tr.format_report(rep) and "NOT READY" not in tr.format_report(rep)


def test_no_wall_points_means_no_clean_drive_and_says_what_to_change(tmp_path):
    sessions, baselines = _training(tmp_path)

    def no_wall(r):
        r["wall_x_m"] = r["wall_y_m"] = None
        r["clean"] = False

    _rewrite(sessions, DATA1, no_wall)
    rep = tr.run([DATA1], sessions_dir=sessions, baselines_dir=baselines, heldout_path=tmp_path / "none.json")
    s = rep["sessions"][0]
    assert s["clean"] == 0 and s["missing"] == {"wall_y_m": 72, "wall_x_m": 72}
    assert any("wall_points: auto" in a["advice"] for a in s["advice"])
    assert rep["in_sample"] is None
    blockers = rep["verdict"]["blockers"]
    assert any("none of its 72 drives is clean" in b for b in blockers)
    assert any("baseline can't be built" in b for b in blockers)
    assert tr.main([DATA1, "--sessions-dir", str(sessions), "--baselines-dir", str(baselines)]) == 1


def test_missing_feet_and_watch_get_their_own_advice(tmp_path):
    sessions, baselines = _training(tmp_path)

    def blind_spots(r):
        if r["hit_no"] % 2:
            r["hand_vs_front_foot_m"] = r["stance_deg"] = None
            r["clean"] = False
        if r["hit_no"] % 3 == 0:
            r["forearm_roll_deg"] = None
            r["clean"] = False

    _rewrite(sessions, DATA1, blind_spots)
    rep = tr.run([DATA1], sessions_dir=sessions, baselines_dir=baselines, heldout_path=tmp_path / "none.json")
    advice = {tuple(a["columns"]): a["advice"] for a in rep["sessions"][0]["advice"]}
    assert any("feet and the floor in frame" in v for v in advice.values())
    assert any("calibration pose" in v for v in advice.values())
    assert rep["verdict"]["blockers"] == []


def test_blocks_not_named_for_conditions_are_a_risk(tmp_path):
    sessions, baselines = _training(tmp_path)
    names: dict[str, str] = {}

    def rename(r):
        r["block"] = names.setdefault(r["block"], f"B{len(names) + 1:02d}")

    _rewrite(sessions, DATA1, rename)
    rep = tr.run([DATA1], sessions_dir=sessions, baselines_dir=baselines, heldout_path=tmp_path / "none.json")
    risks = " | ".join(rep["verdict"]["risks"])
    assert "0 clean drives in blocks named normal" in risks
    assert "no block is named for a fault" in risks
    assert rep["in_sample"]["by_condition"] == {}


def test_a_stale_frozen_baseline_is_named(tmp_path):
    sessions, baselines = _training(tmp_path)
    _rewrite(sessions, DATA1, lambda r: r.update(clean=False) if r["hit_no"] <= 3 else None)
    rep = tr.run([DATA1], sessions_dir=sessions, baselines_dir=baselines, heldout_path=tmp_path / "none.json",
                 check_sample=False)
    assert rep["baseline"]["saved"]["matches"] is False
    assert any("build it again" in r for r in rep["verdict"]["risks"])


def test_the_held_out_day_must_be_kept_from_the_analysis_tool(tmp_path):
    sessions, baselines = _training(tmp_path)
    tc.make_training(DATA2, sessions, tmp_path / "other-baselines", seed=6)
    held = tmp_path / "heldout.json"
    rep = tr.run([DATA1, DATA2], sessions_dir=sessions, baselines_dir=baselines, heldout_path=held,
                 check_sample=False)
    assert rep["heldout"]["held_out"] is False
    assert any(f"python -m coach.analysis heldout {DATA2}" in r for r in rep["verdict"]["risks"])
    held.write_text(json.dumps({"sessions": [DATA2], "dates": [], "test_run": False}))
    rep = tr.run([DATA1, DATA2], sessions_dir=sessions, baselines_dir=baselines, heldout_path=held,
                 check_sample=False)
    assert rep["heldout"] == {"test": DATA2, "held_out": True, "basis": str(held), "training_held_out": []}
    assert not any("held out" in r for r in rep["verdict"]["risks"])
    held.write_text(json.dumps({"sessions": [], "dates": ["2026-12-08"], "test_run": False}))
    rep = tr.run([DATA1, DATA2], sessions_dir=sessions, baselines_dir=baselines, heldout_path=held,
                 check_sample=False)
    assert any("training day 2026-12-08-data1 is held out too" in r for r in rep["verdict"]["risks"])


def test_unreadable_session_exits_2_and_json_parses(tmp_path, capsys):
    sessions, baselines = _training(tmp_path)
    assert tr.main(["2026-12-08-nothing", "--sessions-dir", str(sessions)]) == 2
    capsys.readouterr()
    assert tr.main([DATA1, "--sessions-dir", str(sessions), "--baselines-dir", str(baselines), "--json",
                    "--no-sample"]) in (0, 1)
    rep = json.loads(capsys.readouterr().out)
    assert rep["sessions"][0]["session"] == DATA1 and rep["in_sample"] is None


def test_trial_preflight_problems_block(tmp_path, monkeypatch):
    sessions, baselines = _training(tmp_path)
    import coach.trial_run as trun

    monkeypatch.setattr(trun, "preflight", lambda paths, session, offline: ["there is no secret order yet"])
    rep = tr.run([DATA1], trial="2026-12-09-trial", sessions_dir=sessions, baselines_dir=baselines,
                 heldout_path=tmp_path / "none.json", check_sample=False)
    assert rep["verdict"]["blockers"] == ["trial preflight: there is no secret order yet"]


@pytest.mark.parametrize("value, ok", [(0.0, True), (1.5, True), (None, False), (float("nan"), False),
                                       (float("inf"), False), ("x", False), (True, False)])
def test_finite(value, ok):
    assert tr.finite(value) is ok
