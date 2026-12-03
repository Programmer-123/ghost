"""scripts/model_report.py on made-up sessions in temporary folders. Its default paths (docs/showcase, the
real stored model) are pointed at a temporary folder for every test, so no test can write the real ones."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from coach.hits import REPO_ROOT
from model import store
from model.tests.conftest import write_session

SCRIPT = REPO_ROOT / "scripts" / "model_report.py"
TEMPLATE = REPO_ROOT / "docs" / "showcase" / "model-report.md"
BLOCKS = ("verdict", "data", "table", "coverage", "shuffle", "ablation", "cross", "lobo", "recentre", "plots", "model")


@pytest.fixture(scope="module")
def mr():
    spec = importlib.util.spec_from_file_location("model_report_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def defaults(mr, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    d = tmp_path / "defaults"
    (d / "img").mkdir(parents=True)
    shutil.copy(TEMPLATE, d / "model-report.md")
    paths = {"report": d / "model-report.md", "img": d / "img", "results": d / "results.json", "models": d / "models"}
    monkeypatch.setattr(mr, "REPORT", paths["report"])
    monkeypatch.setattr(mr, "IMG", paths["img"])
    monkeypatch.setattr(mr, "RESULTS", paths["results"])
    monkeypatch.setattr(store, "MODELS_DIR", paths["models"])
    return paths


@pytest.fixture(scope="module")
def sessions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("report-sessions")
    write_session(d, "2026-12-05-syn", seed=0)
    write_session(d, "2026-12-06-syn", seed=1)
    write_session(d, "2026-11-14-old", seed=2)
    write_session(d, "mock-synthetic-2026-12-05", seed=0)
    return d


def run(mr, sessions: Path, *args: str, shuffles: int = 0) -> int:
    return mr.main([*args, "--sessions-dir", str(sessions), "--shuffles", str(shuffles)])


def untouched(defaults: dict[str, Path]) -> bool:
    return (defaults["report"].read_text(encoding="utf-8") == TEMPLATE.read_text(encoding="utf-8")
            and not any(defaults["img"].iterdir()) and not defaults["results"].exists()
            and not defaults["models"].exists())


@pytest.mark.parametrize("name,ok", [("2026-12-05-data1", True), ("2026-12-06-data2", True), ("2027-01-02-x", True),
                                     ("2026-12-04-x", False), ("2026-11-14-morning", False),
                                     ("mock-synthetic-2026-12-05", False), ("2026-13-05-x", False), ("2026-12-05", False)])
def test_claim_days_start_on_5_december(mr, name: str, ok: bool) -> None:
    assert mr.claim_session(name) is ok


def test_the_template_has_every_block_and_no_numbers(mr) -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    for key in BLOCKS:
        assert f"<!-- numbers:{key} -->\n_Not filled yet" in text and f"<!-- /numbers:{key} -->" in text
    assert "TEMPLATE" in text


def test_a_claim_day_fills_the_report_and_results_keeping_other_entries(mr, sessions: Path, defaults) -> None:
    defaults["results"].write_text(json.dumps({
        "c1": {"claim": "C1", "result": "not measured yet"},
        "c3": {"claim": "C3", "sync_rms_ms_bench": 1.2,
               "result": "bench: rms 1.20 ms; with/without-watch prediction error not measured yet"}}), encoding="utf-8")
    assert run(mr, sessions, "2026-12-05-syn", "--test", "2026-12-06-syn", shuffles=9) == 0
    report = defaults["report"].read_text(encoding="utf-8")
    assert "_Not filled yet" not in report.split("## What the model predicts well")[0]
    assert "**train on 2026-12-05-syn, test on 2026-12-06-syn, 368 drives. Label: MEASURED.**" in report
    assert "## How this file is filled in" in report  # hand-written text is kept
    assert sorted(p.name for p in defaults["img"].iterdir()) == sorted(mr.PLOTS.values())
    model = store.load("player1", defaults["models"])
    assert model.label == "MEASURED" and model.sessions == ("2026-12-05-syn",)
    assert model.held_out["test"] == "train on 2026-12-05-syn, test on 2026-12-06-syn"
    res = json.loads(defaults["results"].read_text(encoding="utf-8"))
    assert res["c1"] == {"claim": "C1", "result": "not measured yet"}
    assert res["c3"]["sync_rms_ms_bench"] == 1.2 and res["c3"]["result"].startswith("bench: rms 1.20 ms; prediction error")
    assert set(res["c3"]["with_without_watch"]["mae"]["wall_y_m"]) == {"camera", "watch", "both"}
    c4 = res["c4"]
    assert c4["test"] == "train on 2026-12-05-syn, test on 2026-12-06-syn" and c4["script"] == "scripts/model_report.py"
    # 9 shuffles can't reach p < 0.025, so a lower error alone is not counted as beating the average
    assert c4["result"].startswith("does not beat predict-the-average on the held-out day for any outcome")
    for c, o in c4["outcomes"].items():
        assert o["mae"] < o["average_mae"] and o["shuffle_p"] == pytest.approx(0.1) and o["beats_average"] is False
        assert o["beats_physics"] is None and 0.6 < o["coverage80"] < 0.95
    assert "the hackathon physics was not scored" in c4["result"] and "80% ranges held" in c4["result"]
    assert c4["fix_finder"] == "RULES, not learned"
    gate = c4["fix_finder_gate"]
    assert gate["p_bar_each"] == mr.P_BAR == store.ALPHA == 0.025 and gate["unseen_real_swings"] is True
    assert set(gate["outcomes"]) == {"wall_y_m", "wall_x_m"}
    assert all(v["passes"] is False and "not below 0.025" in v["why"] for v in gate["outcomes"].values())
    assert "wall height fails" in c4["fix_finder_why"] and "wall sideways fails" in c4["fix_finder_why"]
    assert "- Gate, each outcome on its own at shuffle p < 0.025: wall height fails" in report
    assert "shuffled over all rows 9 times" in report
    assert c4["recentre_separate_row"]["first_hits"] == 10


def test_leave_one_block_out_alone_says_the_held_out_day_has_not_run(mr, sessions: Path, defaults) -> None:
    assert run(mr, sessions, "2026-12-05-syn") == 0
    assert "_No shuffle test in this run._" in defaults["report"].read_text(encoding="utf-8")
    c4 = json.loads(defaults["results"].read_text(encoding="utf-8"))["c4"]
    assert c4["result"].startswith("not measured yet") and "test" not in c4
    assert "_Not run yet: add `--test" in defaults["report"].read_text(encoding="utf-8")
    model = store.load("player1", defaults["models"])  # refitted on every block it held out: never unseen
    assert model.held_out["seen_in_training"] == model.held_out["held_out_rows"] > 0
    assert store.decide(model.held_out)[0] is False and "not unseen" in c4["fix_finder_why"]
    assert c4["fix_finder_gate"]["unseen_real_swings"] is False
    assert "- Gate, unseen real swings only: no" in defaults["report"].read_text(encoding="utf-8")


def test_old_recordings_never_reach_the_default_paths(mr, sessions: Path, defaults, tmp_path: Path) -> None:
    assert run(mr, sessions, "2026-11-14-old") == 3
    assert untouched(defaults)
    out = tmp_path / "dry"
    assert run(mr, sessions, "2026-11-14-old", "--report", str(out / "r.md"), "--img", str(out / "img"),
               "--models", str(out / "models"), "--results", str(out / "results.json")) == 0
    assert (out / "r.md").exists() and (out / "models" / "player1.json").exists()
    assert not (out / "results.json").exists() and untouched(defaults)


def test_a_dry_run_on_a_claim_day_never_writes_results(mr, sessions: Path, defaults, tmp_path: Path) -> None:
    out = tmp_path / "dry"
    assert run(mr, sessions, "2026-12-05-syn", "--any-row") == 3 and untouched(defaults)
    assert run(mr, sessions, "2026-12-05-syn", "--any-row", "--outcomes", "speed_launch_mps", "--report",
               str(out / "r.md"), "--img", str(out / "img"), "--models", str(out / "models")) == 0
    assert untouched(defaults)
    model = store.load("player1", out / "models")
    assert model.label == "DRY RUN" and store.decide(model.held_out)[0] is False
    assert "Label: DRY RUN" in (out / "r.md").read_text(encoding="utf-8")


def test_a_mock_session_never_reaches_the_default_paths(mr, sessions: Path, defaults) -> None:
    assert run(mr, sessions, "mock-synthetic-2026-12-05") == 3 and untouched(defaults)


def test_a_dry_run_can_not_point_its_model_at_the_real_folder(mr, sessions: Path, defaults, tmp_path: Path) -> None:
    assert run(mr, sessions, "2026-11-14-old", "--report", str(tmp_path / "r.md"), "--img", str(tmp_path / "img"),
               "--models", str(defaults["models"])) == 3
    assert untouched(defaults)


def test_a_report_without_the_blocks_is_refused_before_anything_is_written(mr, sessions: Path, defaults) -> None:
    defaults["report"].write_text("# someone's own notes\n", encoding="utf-8")
    assert run(mr, sessions, "2026-12-05-syn") == 4
    assert defaults["report"].read_text(encoding="utf-8") == "# someone's own notes\n"
    assert not defaults["results"].exists() and not defaults["models"].exists()


def test_bad_input_writes_nothing(mr, sessions: Path, defaults) -> None:
    assert run(mr, sessions, "2026-12-05-nothing") == 2 and untouched(defaults)
    with pytest.raises(SystemExit):
        run(mr, sessions, "2026-12-05-syn", "--features", "elbow_deg")
    assert untouched(defaults)
