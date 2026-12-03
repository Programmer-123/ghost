"""scripts/readme.py: README.md written from its template and results.json, on tiny made-up entries.

Nothing here is a result. The filled entries come from the writers' own functions where there is one
(trial_score.summarise, eyes_score.compare, sync_report.c3_entry, agent_eval.c5, model_report.c4_result), so a
writer that renames a key breaks these tests, not the README. The MOCK entries are the evidence page's committed
fixtures (tests/fixtures/evidence/)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from coach.eyes_score import compare
from coach.numbers import numbers_in
from coach.trial_score import Trial, not_measured, summarise

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
FIXTURES = ROOT / "tests" / "fixtures" / "evidence"
CLAIMS = ROOT / "docs" / "showcase" / "CLAIMS.md"
CLAIM_IDS = ("C1", "C2", "C3", "C4", "C5", "C6")
BESIDE = ("model_card", "eyes_vs_instruments", "physics_check")  # the results the README quotes outside the table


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
def rm() -> ModuleType:
    return load("readme")


@pytest.fixture(scope="module")
def cn() -> ModuleType:
    return load("check_numbers")


@pytest.fixture(scope="module")
def template(rm: ModuleType) -> str:
    """The committed template: the tests run on the README's real words."""
    return rm.read_template()


# ---- made-up entries, in the writers' own shapes ----------------------------------------------------------

def trial_records() -> list[Trial]:
    """16 fault trials (the coach names 9, the miss shrinks on 10) and 4 play-normally trials, all on RULES."""
    trials = []
    for i in range(16):
        trials.append(Trial(f"T{i + 1:02d}", ("late", "early", "open", "closed")[i % 4], "fix", fix="x",
                            named_fault=i < 9, basis="RULES, not learned", predicted_gain_cm=5.0,
                            naive_gain_cm=8.0, measured_gain_cm=4.0 if i < 10 else -1.0, miss_shrank=i < 10))
    return trials + [Trial(f"T{i:02d}", "normal", "decline", basis="RULES, not learned") for i in range(17, 21)]


def c1_entry() -> dict[str, Any]:
    entry = summarise(trial_records(), played_from="hit table")
    entry["session"] = "2026-12-09-trial"
    return entry


def eyes_entry() -> dict[str, Any]:
    """eyes_score.compare on the same trials: the eyes name the instruction on the first 11 fault trials."""
    records = trial_records()
    rows = [{"trial": t.trial, "given": t.condition, "said": t.condition if i < 11 else "normal",
             "right": i < 11, "status": "answered"} for i, t in enumerate(records) if t.fault]
    return compare(records, rows)


def c3_entry() -> dict[str, Any]:
    sync = {"rms_ms": 1.2345, "worst_ms": 2.1, "n_impacts": 10, "events": {"kind": "claps"}, "method": "knocks"}
    return load("sync_report").c3_entry(sync, None)


def c4_entry() -> dict[str, Any]:
    per = {"wall_y_m": {"beats_average": True, "beats_physics": True, "physics_n": 57, "coverage80": 0.81},
           "wall_x_m": {"beats_average": False, "beats_physics": True, "physics_n": 57, "coverage80": 0.77}}
    return {"claim": "C4", "result": load("model_report").c4_result(per), "scored_at": "2026-12-06T20:00:00+00:00"}


def c5_entry() -> dict[str, Any]:
    entry = load("agent_eval").c5([])  # the writer's own shape, then a finished evaluation's numbers
    entry.update(result="met", turns=24, scored_at="2026-12-08T18:00:00+00:00")
    entry["first_draft"].update(turns_caught=3, catch_rate=0.125)
    entry["blind_check"].update(sentences=50, checked=50, wrong=0)
    entry["declines"].update(nothing_backed=2, declined_when_nothing_backed=2)
    return entry


def c6_entry() -> dict[str, Any]:
    """The keys scripts/reliability_count.py's c6_entry writes that the README reads."""
    return {"claim": "C6 It works every time", "label": "MEASURED", "met": True, "clips": 40,
            "result": "37 of 40 consecutive clips complete within 60 s (38 complete at any time)"}


def real(entry: dict[str, Any]) -> dict[str, Any]:
    """A committed MOCK fixture entry with its MOCK marks taken off, to stand in for a measured one."""
    out = json.loads(json.dumps(entry).replace('"MOCK"', '"MEASURED"'))
    out["result"] = re.sub(r"^MOCK:\s*", "", out["result"])
    out.pop("mock", None)
    return out


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def filled() -> dict[str, Any]:
    """Every key the README reads, measured. c2 has no writer yet, so its line is only shaped like one."""
    return {
        "c1": c1_entry(),
        "c2": {"claim": "C2", "label": "MEASURED",
               "result": "sound and video flight times agree within 0.8 frames; the taped cross is placed within "
                         "3.2 cm; speed uncertainty 2.1%"},
        "c3": c3_entry(), "c4": c4_entry(), "c5": c5_entry(), "c6": c6_entry(),
        "eyes_vs_instruments": eyes_entry(),
        "model_card": real(fixture("results-model_card.json")["model_card"]),
        "physics_check": real(fixture("results-physics_check.json")["physics_check"]),
    }


# ---- reading the README the script built --------------------------------------------------------------------

CELL_EDGE = re.compile(r"(?<!\\)\|")
CODE = re.compile(r"`[^`]*`")
KEYS = re.compile(r" \(`([^`]+)`\)$")


def cells(built: str, claim: str) -> list[str]:
    rows = [line for line in built.splitlines() if line.startswith(f"| **{claim} ")]
    assert len(rows) == 1, f"the claims table should have one row for {claim}"
    return [c.strip() for c in CELL_EDGE.split(rows[0])[1:-1]]


def result_cell(built: str, claim: str) -> str:
    row = cells(built, claim)
    assert len(row) == 3, f"the {claim} row should have a claim, a target and a result"
    return row[2]


def beside_line(built: str, key: str, rm: ModuleType, results: dict[str, Any]) -> str:
    """The README line that quotes a result outside the table."""
    text = rm.result_text(results, key)
    lines = [line for line in built.splitlines() if f"Result: {text}." in line]
    assert len(lines) == 1, f"{key} should be quoted once, after 'Result:'"
    return lines[0]


def at(node: Any, path: str) -> Any:
    for part in path.split("."):
        assert isinstance(node, dict) and part in node, f"results.json has no {path}"
        node = node[part]
    return node


def named_keys(tag: str) -> list[str]:
    """'c1.error.agent_mae_paired, .naive_mae_paired' -> both full paths."""
    first, *rest = [k.strip() for k in tag.split(",")]
    parent = first.rsplit(".", 1)[0]
    return [first, *[parent + k for k in rest]]


# ---- not measured -----------------------------------------------------------------------------------------

def test_no_entries_gives_not_measured_yet_in_every_result_cell(rm: ModuleType, template: str) -> None:
    built = rm.build(template, {})
    assert [result_cell(built, c) for c in CLAIM_IDS] == ["not measured yet"] * 6
    assert built.count("Result: not measured yet.") == len(BESIDE)
    assert "{{" not in built and "}}" not in built


def test_entries_that_say_not_measured_yet_give_only_those_words(rm: ModuleType, template: str) -> None:
    """Today's shape (the evidence page's fixture), a writer's progress note, and entries with no result line."""
    built = rm.build(template, fixture("results-not-measured.json"))
    assert [result_cell(built, c) for c in CLAIM_IDS] == ["not measured yet"] * 6
    results = {"c1": not_measured("no trial order yet"),
               "c4": {"result": "not measured yet: leave one block out on 2026-12-05-data1 only"},
               "c5": {"result": "not measured yet: 3 of 20 turns, none failed so far", "turns": 3},
               "c6": {"clips": 12, "complete": 11}, "c2": "not an entry", "c3": {"result": "   "}}
    built = rm.build(template, results)
    assert [result_cell(built, c) for c in CLAIM_IDS] == ["not measured yet"] * 6


def test_with_no_results_every_number_in_the_readme_is_a_fixed_fact(rm: ModuleType, cn: ModuleType,
                                                                    template: str) -> None:
    """Nobody typed a result into the template: with nothing in results.json, the allow-list covers every number."""
    seen = cn.check_text(rm.build(template, {}), "README.md", [], cn.load_allow())
    assert seen, "the targets are numbers"
    assert [f"{s.line}: {s.number}: {s.why}" for s in seen if not s.ok] == []


# ---- measured ---------------------------------------------------------------------------------------------

def test_a_filled_results_file_puts_each_number_in_its_own_cell_with_its_key(rm: ModuleType, template: str) -> None:
    results = filled()
    built = rm.build(template, results)
    assert result_cell(built, "C1") == (
        "met (RULES baseline): named the injected fault in 9 of 16 fault trials (chance 1 in 4, p = 0.007) "
        "(`c1.result`)"
        "<br>miss shrank in 10 of 16 fault trials, bar 12 (`c1.miss_shrank.right, .of, .bar`)"
        "<br>prediction error 2.9 cm against the naive guess's 5.9 cm over 16 trials, claimed "
        "(`c1.error.agent_mae_paired, .naive_mae_paired, .paired_trials, .claimed`)"
        "<br>offered no fix in 4 of 4 play-normally trials (`c1.play_normally.declined, .of`)")
    assert result_cell(built, "C2") == (
        "sound and video flight times agree within 0.8 frames; the taped cross is placed within 3.2 cm; speed "
        "uncertainty 2.1% (`c2.result`)")
    assert result_cell(built, "C3") == (
        "bench: rms 1.23 ms, worst 2.10 ms over 10 matched events (within the 3 ms target); with/without-watch "
        "prediction error not measured yet (`c3.result`)")
    assert result_cell(built, "C4") == (
        "beats predict-the-average on the held-out day for wall height; beats the hackathon physics for wall "
        "height, wall sideways (physics scored on 57 drives); 80% ranges held wall height 81%, wall sideways 77% "
        "(`c4.result`)")
    assert result_cell(built, "C5") == (
        "met (`c5.result`)"
        "<br>24 turns counted (`c5.turns`)"
        "<br>0 wrong numbers found in 50 of 50 sentences checked by hand (`c5.blind_check.wrong, .checked, "
        ".sentences`)"
        "<br>the number checker sent back 13% of first drafts (`c5.first_draft.catch_rate`)"
        "<br>offered no fix in 2 of 2 turns where no change was backed "
        "(`c5.declines.declined_when_nothing_backed, .nothing_backed`)")
    assert result_cell(built, "C6") == (
        "37 of 40 consecutive clips complete within 60 s (38 complete at any time) (`c6.result`)"
        "<br>target met (`c6.met`)")
    for key in BESIDE:
        line = beside_line(built, key, rm, results)
        assert rm.clean(results[key]["result"]).rstrip(".") + f" (`{key}.result`)" in line


def test_every_part_of_a_result_ends_with_keys_that_are_in_results_json(rm: ModuleType, template: str) -> None:
    results = filled()
    built = rm.build(template, results)
    shown = [result_cell(built, c) for c in CLAIM_IDS] + [rm.result_text(results, k) for k in BESIDE]
    for text in shown:
        for part in text.split("<br>"):
            tag = KEYS.search(part)
            assert tag and part[:tag.start()].strip(), f"no key after: {part}"
            for key in named_keys(tag.group(1)):
                assert at(results, key) is not None


def test_every_number_in_a_filled_readme_traces_to_results_json(rm: ModuleType, cn: ModuleType,
                                                                template: str) -> None:
    """The repo's own number check, on the README the script writes once every claim is measured."""
    results = filled()
    seen = cn.check_text(rm.build(template, results), "README.md", cn.index_results(results), cn.load_allow())
    assert len(seen) > 40, "a filled README holds the targets and the results"
    assert [f"{s.line}: {s.number}: {s.why}" for s in seen if not s.ok] == []


def test_a_number_at_the_end_of_a_result_line_keeps_its_meaning(rm: ModuleType, cn: ModuleType) -> None:
    """The template's next words must not become the unit of a result's last number: the key sits between them."""
    results = {"c2": {"result": "the flight times differ by 3"}, "c3": {"result": "rms 2 ms; worst 4."}}
    built = rm.build("Result: {{result c2}} m wide, and {{result c3}} s long.\n", results)
    assert "differ by 3 (`c2.result`) m wide" in built and "worst 4 (`c3.result`) s long" in built
    seen = cn.check_text(built, "README.md", cn.index_results(results), [])
    assert [(s.number, s.ok) for s in seen] == [("3", True), ("2 ms", True), ("4", True)]


def test_a_figure_is_left_out_when_its_value_is_not_in_the_file(rm: ModuleType) -> None:
    c1 = c1_entry()
    del c1["miss_shrank"], c1["play_normally"]
    c1["error"].update(agent_mae_paired=None, naive_mae_paired=None)
    assert rm.result_text({"c1": c1}, "c1") == (
        "met (RULES baseline): named the injected fault in 9 of 16 fault trials (chance 1 in 4, p = 0.007) "
        "(`c1.result`)")
    c5 = c5_entry()
    c5["first_draft"]["catch_rate"] = None  # no turn counted yet
    c5["declines"].update(nothing_backed=0, declined_when_nothing_backed=0)
    assert "first drafts" not in rm.result_text({"c5": c5}, "c5")
    assert "no change was backed" not in rm.result_text({"c5": c5}, "c5")
    c6 = {**c6_entry(), "met": None, "result": "12 of 15 so far complete within 60 s (13 complete at any time); "
                                               "the claim needs 40 consecutive clips"}
    assert rm.result_text({"c6": c6}, "c6").endswith("the claim needs 40 consecutive clips (`c6.result`)")
    assert rm.result_text({"c6": {**c6_entry(), "met": False}}, "c6").endswith("<br>target missed (`c6.met`)")


def test_a_percent_is_written_the_way_the_evidence_page_writes_it(rm: ModuleType) -> None:
    assert [rm.percent(x) for x in (0.0, 0.004, 0.05, 0.0962, 0.125, 0.5, 1.0)] == ["0%", "0.4%", "5%", "9.6%",
                                                                                    "13%", "50%", "100%"]


# ---- MOCK and dry runs ------------------------------------------------------------------------------------

@pytest.mark.parametrize("marked", [
    {"mock": True},
    {"label": "MOCK"},
    {"label": "mock table"},
    {"result": "MOCK: 37 of 40 consecutive clips complete within 60 s (38 complete at any time)"},
])
def test_a_mock_entry_is_never_shown_as_a_result(rm: ModuleType, cn: ModuleType, template: str,
                                                 marked: dict[str, Any]) -> None:
    built = rm.build(template, {"c6": {**c6_entry(), **marked}})
    cell = result_cell(built, "C6")
    assert cell == "not measured yet (`c6` in results.json is MOCK, and MOCK is never shown as a result)"
    assert "37 of 40" not in built and "38 complete" not in built and "target met" not in built
    assert [s for s in cn.check_text(built, "README.md", [], cn.load_allow()) if not s.ok] == []


@pytest.mark.parametrize("name", ["results-filled.json", "results-eyes_vs_instruments.json",
                                  "results-model_card.json", "results-physics_check.json"])
def test_the_committed_mock_fixtures_show_no_number(rm: ModuleType, cn: ModuleType, template: str, name: str) -> None:
    """Whole files marked MOCK, and entries marked MOCK one by one: the README says so and quotes nothing."""
    results = fixture(name)
    built = rm.build(template, results)
    held = 0
    for text in [result_cell(built, c) for c in CLAIM_IDS] + [rm.result_text(results, k) for k in BESIDE]:
        assert text.startswith("not measured yet")
        assert not re.search(r"\d", CODE.sub("", text)), f"a number is shown: {text}"
        held += "is MOCK, and MOCK is never shown as a result" in text
    assert held >= 1, "the fixture has a MOCK entry the README reads"
    # With nothing to trace a number to, only the allow-listed targets are left: no MOCK number got through.
    assert [s for s in cn.check_text(built, "README.md", [], cn.load_allow()) if not s.ok] == []


def test_a_mock_part_of_a_measured_entry_is_left_out(rm: ModuleType) -> None:
    c1 = c1_entry()
    c1["error"]["label"] = "MOCK"
    text = rm.result_text({"c1": c1}, "c1")
    assert "miss shrank in 10 of 16" in text and "prediction error" not in text and "2.9" not in text


def test_a_nested_key_under_a_mock_entry_is_mock_too(rm: ModuleType) -> None:
    results = {"c3": {"label": "MOCK", "virtual_watch": {"result": "median correlation 0.91 over 24 hits"}}}
    assert rm.result_text(results, "c3.virtual_watch").startswith("not measured yet (`c3.virtual_watch` in")
    results["c3"]["label"] = "MEASURED"
    assert rm.result_text(results, "c3.virtual_watch") == (
        "median correlation 0.91 over 24 hits (`c3.virtual_watch.result`)")


@pytest.mark.parametrize("marked", [
    {"dry_run": True},
    {"result": "DRY RUN on made-up or old hits, not a result: met (RULES baseline): named the injected fault in 9 "
               "of 16 fault trials (chance 1 in 4, p = 0.007)"},
])
def test_a_dry_run_is_never_shown_as_a_result(rm: ModuleType, template: str, marked: dict[str, Any]) -> None:
    built = rm.build(template, {"c1": {**c1_entry(), **marked}})
    assert result_cell(built, "C1") == "not measured yet (`c1` in results.json is a dry run, which is not a result)"
    assert "9 of 16" not in built and "2.9" not in built


# ---- the template -----------------------------------------------------------------------------------------

def test_the_template_asks_for_the_six_claims_and_the_results_beside_them(rm: ModuleType, template: str) -> None:
    assert rm.placeholders(template) == ["c1", "c2", "c3", "c4", "c5", "c6", "model_card", "eyes_vs_instruments",
                                         "physics_check"]
    built = rm.build(template, {})
    assert built.startswith(rm.HEADER + "# Ghost\n")
    assert "TEMPLATE NOTES" not in built, "the notes block stays in the template"
    assert "\u2014" not in template and "\u2013" not in template, "no long dashes: use a comma or a new sentence"


def test_the_targets_in_the_template_are_the_ones_in_claims_md(rm: ModuleType, cn: ModuleType, template: str) -> None:
    """Each number in a Target cell is in that claim's section of CLAIMS.md, with the same unit."""
    sections: dict[str, list[tuple[float, str | None]]] = {}
    claim = None
    for line in CLAIMS.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"##\s+(C\d+)\s", line)
        claim = heading.group(1) if heading else claim
        if claim:
            sections.setdefault(claim, []).extend((f.value, f.unit) for f in numbers_in(cn.blank_line(line)))
    built = rm.build(template, {})
    for c in CLAIM_IDS:
        target = [(f.value, f.unit) for f in numbers_in(cn.blank_line(cells(built, c)[1]))]
        assert target, f"{c}'s target should hold its number"
        assert [t for t in target if t not in sections[c]] == [], f"{c}'s target is not the one in CLAIMS.md"


@pytest.mark.parametrize("line", ["{{reslt c1}}", "{{result}}", "{{result c1 c2}}", "{{ result c-1 }}",
                                  "a stray }} here", "{{result c1}} and {{"])
def test_curly_brackets_that_are_not_a_placeholder_stop_the_script(rm: ModuleType, tmp_path: Path, line: str,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    template = tmp_path / "t.md"
    template.write_text(f"<!-- TEMPLATE NOTES\n{{{{result c9}}}} is fine in here\n-->\n# Ghost\n\n{line}\n",
                        encoding="utf-8")
    results = tmp_path / "results.json"
    results.write_text("{}", encoding="utf-8")
    out = tmp_path / "README.md"
    assert rm.main(["--template", str(template), "--results", str(results), "--out", str(out)]) == 2
    assert "line 6 of the template" in capsys.readouterr().err
    assert not out.exists()


def test_a_result_cannot_break_the_table_or_the_markdown(rm: ModuleType) -> None:
    results = {"c2": {"result": "a | b\nand p < 0.05 with `code`, *stars*, _lines_, [link](x), ~5 and R&D\\ok."}}
    text = rm.result_text(results, "c2")
    assert text == ("a \\| b and p &lt; 0.05 with 'code', \\*stars\\*, \\_lines\\_, \\[link\\](x), \\~5 and "
                    "R&amp;D\\\\ok (`c2.result`)")
    built = rm.build("| **C2 x.** | target | {{ result  c2 }} |\n", results)
    assert len(cells(built, "C2")) == 3 and built.count("\n") == 2


# ---- the command line -------------------------------------------------------------------------------------

@pytest.fixture()
def files(tmp_path: Path) -> list[str]:
    (tmp_path / "t.md").write_text("<!-- TEMPLATE NOTES\nnot copied\n-->\n# Ghost\n\n| **C6 x.** | at least 36 "
                                   "of 40 | {{result c6}} |\n", encoding="utf-8")
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    return ["--template", str(tmp_path / "t.md"), "--results", str(tmp_path / "results.json"),
            "--out", str(tmp_path / "README.md")]


def test_check_passes_right_after_a_write_and_fails_after_a_hand_edit(rm: ModuleType, files: list[str],
                                                                      tmp_path: Path,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    readme = tmp_path / "README.md"
    assert rm.main([*files, "--check"]) == 1, "there is no README.md yet"
    assert not readme.exists(), "--check writes nothing"
    assert rm.main(files) == 0
    written = readme.read_text(encoding="utf-8")
    assert written == rm.HEADER + "# Ghost\n\n| **C6 x.** | at least 36 of 40 | not measured yet |\n"
    assert rm.main([*files, "--check"]) == 0
    assert rm.main(files) == 0 and "already up to date" in capsys.readouterr().out

    edited = written.replace("not measured yet", "met: 38 of 40")  # a result typed in by hand
    readme.write_text(edited, encoding="utf-8")
    assert rm.main([*files, "--check"]) == 1
    said = capsys.readouterr().out
    assert "+| **C6 x.** | at least 36 of 40 | not measured yet |" in said and "-| **C6 x.**" in said
    assert "python ../scripts/readme.py" in said
    assert readme.read_text(encoding="utf-8") == edited, "--check leaves the file alone"
    assert rm.main(files) == 0 and readme.read_text(encoding="utf-8") == written
    assert rm.main([*files, "--check"]) == 0


def test_check_fails_when_a_new_result_or_a_template_change_is_not_in_the_readme_yet(rm: ModuleType,
                                                                                     files: list[str],
                                                                                     tmp_path: Path) -> None:
    assert rm.main(files) == 0
    (tmp_path / "results.json").write_text(json.dumps({"c6": c6_entry()}), encoding="utf-8")
    assert rm.main([*files, "--check"]) == 1
    assert rm.main(files) == 0 and rm.main([*files, "--check"]) == 0
    assert "37 of 40 consecutive clips" in (tmp_path / "README.md").read_text(encoding="utf-8")
    with (tmp_path / "t.md").open("a", encoding="utf-8") as f:
        f.write("\nOne more line.\n")
    assert rm.main([*files, "--check"]) == 1
    assert rm.main(files) == 0 and rm.main([*files, "--check"]) == 0


def test_inputs_that_cannot_be_read_exit_2_and_write_nothing(rm: ModuleType, files: list[str], tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "results.json").write_text("[1, 2]", encoding="utf-8")
    assert rm.main(files) == 2 and "is not a JSON object" in capsys.readouterr().err
    (tmp_path / "results.json").write_text("{not json", encoding="utf-8")
    assert rm.main(files) == 2 and rm.main([*files, "--check"]) == 2
    (tmp_path / "results.json").unlink()
    assert rm.main(files) == 2
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "t.md").unlink()
    assert rm.main(files) == 2 and "can't read the template" in capsys.readouterr().err
    assert not (tmp_path / "README.md").exists()


def test_the_committed_readme_is_what_the_script_writes(rm: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    """README.md, its template and results.json in the repo agree. If this fails, a result or the template has
    changed since README.md was written: from services/, run `python ../scripts/readme.py` and commit README.md."""
    assert rm.main(["--check"]) == 0, capsys.readouterr().out


def test_the_committed_readme_passes_the_repos_number_check(cn: ModuleType) -> None:
    """scripts/check_numbers.py over README.md, with the repo's own results.json and allow-list."""
    seen = cn.check_text(cn.README.read_text(encoding="utf-8"), "README.md", cn.load_results(), cn.load_allow())
    assert [f"{s.line}: {s.number}: {s.why}" for s in seen if not s.ok] == []
