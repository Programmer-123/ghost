"""scripts/results_table.py: the claims table from results.json, on tiny made-up entries in a temp folder.

The C1, C3 and C5 entries come from their writers' own functions (trial_score.summarise, sync_report.c3_entry,
agent_eval.c5), so a writer that renames a key breaks these tests, not the README."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from coach.trial_score import Trial, summarise

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


@pytest.fixture(scope="module")
def rt() -> ModuleType:
    return load("results_table")


@pytest.fixture(scope="module")
def cn() -> ModuleType:
    return load("check_numbers")


CLAIMS_MD = """# Claims

## C1 The ghost was right

- Result: not measured yet

## C2 Measured, not assumed

## C3 Three sensors, one moment

## C5 Claude runs the session

## C6 It works every time
"""


def c1_entry() -> dict[str, Any]:
    """trial_score.summarise on 16 fault trials (9 named, 10 shrank) and 4 play-normally trials, all RULES."""
    trials = []
    for i in range(16):
        named = i < 9
        trials.append(Trial(f"T{i + 1:02d}", ("late", "early", "open", "closed")[i % 4], "fix", fix="x",
                            named_fault=named, basis="RULES, not learned", predicted_gain_cm=5.0,
                            naive_gain_cm=8.0, measured_gain_cm=4.0 if i < 10 else -1.0, miss_shrank=i < 10))
    trials += [Trial(f"T{i:02d}", "normal", "decline", basis="RULES, not learned") for i in range(17, 21)]
    entry = summarise(trials, played_from="hit table")
    entry["session"] = "2026-12-09-trial"
    return entry


def c3_entry() -> dict[str, Any]:
    sync_report = load("sync_report")
    sync = {"rms_ms": 1.2345, "worst_ms": 2.1, "n_impacts": 10, "events": {"kind": "claps"}, "method": "knocks"}
    entry = sync_report.c3_entry(sync, {"sync_rms_ms_home": 1.6, "home_claps": 30,
                                        "home_scored_at": "2026-12-02T20:00:00+00:00"})
    entry["bench_scored_at"] = "2026-12-04T09:30:00+00:00"
    return entry


def c5_entry() -> dict[str, Any]:
    agent_eval = load("agent_eval")
    entry = agent_eval.c5([])  # the writer's own shape, then a finished evaluation's numbers
    entry.update(result="met", turns=24, scored_at="2026-12-08T18:00:00+00:00")
    entry["first_draft"].update(turns_caught=3, catch_rate=0.12)
    entry["blind_check"].update(sentences=50, checked=50, wrong=0)
    entry["declines"].update(nothing_backed=2, declined_when_nothing_backed=2)
    return entry


@pytest.fixture()
def files(tmp_path: Path) -> tuple[Path, Path]:
    claims = tmp_path / "CLAIMS.md"
    claims.write_text(CLAIMS_MD, encoding="utf-8")
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c1": c1_entry(), "c3": c3_entry(), "c5": c5_entry()}), encoding="utf-8")
    return claims, results


def test_claims_come_from_the_headings_in_order(rt: ModuleType, files: tuple[Path, Path]) -> None:
    assert rt.read_claims(files[0]) == [("C1", "The ghost was right"), ("C2", "Measured, not assumed"),
                                        ("C3", "Three sensors, one moment"), ("C5", "Claude runs the session"),
                                        ("C6", "It works every time")]


def test_no_claim_headings_is_an_error(rt: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "c.md").write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(rt.TableError, match="no '## C1"):
        rt.read_claims(tmp_path / "c.md")


def test_the_committed_results_give_one_row_per_claim(rt: ModuleType) -> None:
    """The committed results.json, whatever it holds on the day: one row per claim, and a row that is not measured
    yet says so with no label or date. (It used to assert that nothing was measured, which fails as soon as the
    data days write real results.)"""
    rows = rt.rows(rt.read_results(), rt.read_claims())
    assert [r.claim[:2] for r in rows] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    for r in rows:
        if r.result.startswith("not measured yet"):
            assert r.label == "—" and r.measured == "—", r
        else:
            assert r.result and r.label != "—", r


def test_c1_reads_named_fault_then_miss_shrank_and_error(rt: ModuleType) -> None:
    r = rt.rows({"c1": c1_entry()}, [("C1", "The ghost was right")])[0]
    assert r.result.startswith("met: named the injected fault in 9 of 16 fault trials (bar 8, p = ")
    assert "miss shrank in 10 of 16 (bar 12)" in r.result
    assert "error 2.9 cm against the naive guess's 5.9 cm over 16 trials" in r.result
    assert r.label == "MEASURED (RULES baseline)" and r.measured == "2026-12-09"


def test_c1_before_any_trial_is_not_measured_yet(rt: ModuleType) -> None:
    from coach.trial_score import not_measured
    r = rt.rows({"c1": not_measured("no trial order yet")}, [("C1", "x")])[0]
    assert (r.result, r.label, r.measured) == ("not measured yet", "—", "—")


def test_c3_reads_the_bench_then_the_home_rehearsal(rt: ModuleType) -> None:
    r = rt.rows({"c3": c3_entry()}, [("C3", "x")])[0]
    assert r.result == ("bench: rms 1.23 ms, worst 2.10 ms, over 10 matched claps; home rehearsal: rms 1.60 ms "
                        "over 30 claps")
    assert r.label == "MEASURED" and r.measured == "2026-12-04"


def test_c3_home_only_says_the_bench_is_not_measured(rt: ModuleType) -> None:
    r = rt.rows({"c3": {"sync_rms_ms_home": 1.6, "home_claps": 30, "home_scored_at": "2026-12-02T20:00:00Z"}},
                [("C3", "x")])[0]
    assert r.result == "bench: not measured yet; home rehearsal: rms 1.60 ms over 30 claps"
    assert r.measured == "2026-12-02"


def test_c3_shows_the_models_with_and_without_watch_sentence_once_written(rt: ModuleType) -> None:
    entry = {"sync_rms_ms_home": 1.6, "home_claps": 30, "home_scored_at": "2026-12-02T20:00:00Z",
             "with_without_watch_result": "with/without-watch prediction error not measured yet"}
    assert "prediction error" not in rt.rows({"c3": entry}, [("C3", "x")])[0].result
    entry["with_without_watch_result"] = "error 12 cm with the watch, 15 cm without"
    assert rt.rows({"c3": entry}, [("C3", "x")])[0].result == (
        "bench: not measured yet; home rehearsal: rms 1.60 ms over 30 claps; error 12 cm with the watch, 15 cm without")


def test_c5_reads_the_hand_check_and_the_catch_rate(rt: ModuleType) -> None:
    r = rt.rows({"c5": c5_entry()}, [("C5", "x")])[0]
    assert r.result == ("met: 0 of 50 hand-checked sentences had a wrong number, over 24 turns; first draft sent back "
                        "in 3 of 24 turns (12%); no fix offered in 2 of 2 turns where nothing was backed")
    assert r.label == "MEASURED" and r.measured == "2026-12-08"


def test_c5_progress_note_is_kept(rt: ModuleType) -> None:
    r = rt.rows({"c5": {"result": "not measured yet: 3 of 20 turns, none failed so far", "turns": 3}}, [("C5", "x")])[0]
    assert (r.result, r.label, r.measured) == ("not measured yet: 3 of 20 turns, none failed so far", "—", "—")


def test_a_writer_not_known_yet_is_read_through_result_label_and_date(rt: ModuleType) -> None:
    entry = {"result": "37 of 40 clips ran end to end", "label": "MEASURED", "written_at": "2026-12-06T21:00:00Z"}
    r = rt.rows({"c6": entry}, [("C6", "It works every time")])[0]
    assert (r.claim, r.result, r.label, r.measured) == ("C6 It works every time", "37 of 40 clips ran end to end",
                                                       "MEASURED", "2026-12-06")
    r = rt.rows({"c6": {"result": "37 of 40", "session": "2026-12-06-data2"}}, [("C6", "x")])[0]
    assert (r.label, r.measured) == ("not stated", "2026-12-06")


def test_mock_is_always_labelled_mock(rt: ModuleType) -> None:
    r = rt.rows({"c6": {"result": "MOCK: 40 of 40", "mock": True}}, [("C6", "x")])[0]
    assert r.label == "MOCK"
    r = rt.rows({"c5": {**c5_entry(), "label": "MOCK"}}, [("C5", "x")])[0]
    assert r.label == "MOCK"


def test_pipes_in_a_result_cannot_break_the_table(rt: ModuleType) -> None:
    built = rt.table({"c6": {"result": "a | b", "label": "MEASURED"}}, [("C6", "x")])
    assert "a \\| b" in built
    assert all(line.count(" | ") == 3 for line in built.splitlines() if line.startswith("| C6"))


def test_every_number_in_the_table_traces_to_results_json(rt: ModuleType, cn: ModuleType,
                                                          files: tuple[Path, Path]) -> None:
    results = json.loads(files[1].read_text(encoding="utf-8"))
    built = rt.table(results, rt.read_claims(files[0]))
    seen = cn.check_text(built, "table", cn.index_results(results), [])
    assert seen, "the table should hold numbers"
    assert [s for s in seen if not s.ok] == []


def test_markers_are_the_number_checkers(rt: ModuleType, cn: ModuleType) -> None:
    assert (rt.START, rt.END) == (cn.TABLE_START, cn.TABLE_END)


def test_write_replaces_only_between_the_markers(rt: ModuleType, files: tuple[Path, Path], tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    claims, results = files
    readme = tmp_path / "README.md"
    readme.write_text(f"# Ghost\n\nIntro.\n\n## Results\n\n{rt.START}\nold table\n{rt.END}\n\nAfter.\n",
                      encoding="utf-8")
    args = ["--results", str(results), "--claims", str(claims)]
    assert rt.main([*args, "--check", str(readme)]) == 1
    assert "out of date" in capsys.readouterr().out
    assert rt.main([*args, "--write", str(readme)]) == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith(f"# Ghost\n\nIntro.\n\n## Results\n\n{rt.START}\n| Claim | Result | Label | Measured on |")
    assert text.endswith(rt.END + "\n\nAfter.\n") and "old table" not in text
    assert rt.main([*args, "--check", str(readme)]) == 0
    assert rt.main([*args, "--write", str(readme)]) == 0
    assert "already up to date" in capsys.readouterr().out


def test_missing_markers_fail_and_say_where_to_add_them(rt: ModuleType, files: tuple[Path, Path], tmp_path: Path,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    claims, results = files
    readme = tmp_path / "README.md"
    readme.write_text("# Ghost\n", encoding="utf-8")
    args = ["--results", str(results), "--claims", str(claims)]
    assert rt.main([*args, "--write", str(readme)]) == 1
    err = capsys.readouterr().err
    assert "no results table markers" in err and rt.START in err and rt.END in err and "## Results" in err
    assert readme.read_text(encoding="utf-8") == "# Ghost\n"  # never adds them itself
    assert rt.main([*args, "--check", str(readme)]) == 1


@pytest.mark.parametrize("text, why", [
    ("<!-- results-table:start -->\n", "exactly once"),
    ("<!-- results-table:start -->\n<!-- results-table:start -->\n<!-- results-table:end -->\n", "exactly once"),
    ("<!-- results-table:end -->\n<!-- results-table:start -->\n", "comes before"),
])
def test_broken_markers_are_refused(rt: ModuleType, text: str, why: str) -> None:
    with pytest.raises(rt.TableError, match=why):
        rt.put_table(text, "| t |", "README.md")


def test_unreadable_results_exit_2(rt: ModuleType, files: tuple[Path, Path], tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text("[1, 2]", encoding="utf-8")
    assert rt.main(["--results", str(tmp_path / "bad.json"), "--claims", str(files[0])]) == 2
    assert rt.main(["--results", str(tmp_path / "missing.json"), "--claims", str(files[0])]) == 2
