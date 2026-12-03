"""scripts/check_numbers.py: every number in the README traced to results.json, on tiny made-up files."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


@pytest.fixture(scope="module")
def cn() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_numbers", SCRIPTS / "check_numbers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


RESULTS: dict[str, Any] = {
    "c1": {"result": "not measured yet", "target": {"named_fault": {"bar": 8, "of": 16, "chance": 0.25,
                                                                    "p_value_at_bar": 0.0271}},
           "error": {"unit": "cm", "agent_mae": 4.2, "trials": 3}, "trials_planned": 20},
    "c3": {"sync_rms_ms_bench": 1.2345, "bench_events": 10, "launch_dir_deg": -13.5,
           "result": "bench: rms 1.23 ms, worst 2.10 ms over 10 matched events"},
    "c5": {"first_draft": {"catch_rate": 0.12}, "vision": {"supported_of_measurable_pct": 45.5}},
    "c2": {"wall_x_m": 1.17, "flag": True, "missing": None},
}


@pytest.fixture()
def values(cn: ModuleType) -> list[Any]:
    return cn.index_results(RESULTS)


def check(cn: ModuleType, text: str, values: list[Any], allow: list[Any] | None = None) -> list[tuple[str, bool]]:
    return [(s.number, s.ok) for s in cn.check_text(text, "README.md", values, allow or [])]


def test_results_are_indexed_with_their_units(cn: ModuleType, values: list[Any]) -> None:
    by_path = {v.path: v for v in values}
    assert by_path["c3.sync_rms_ms_bench"].units == frozenset({"ms"})  # the unit part anywhere in the key
    assert by_path["c2.wall_x_m"].units == frozenset({"m"})
    assert by_path["c5.vision.supported_of_measurable_pct"].units == frozenset({"%"})
    assert by_path["c1.error.agent_mae"].units == frozenset({"cm"})  # the "unit" beside it
    assert by_path["c1.error.trials"].units == frozenset({None, "cm"})  # a whole number there may be a count
    assert by_path["c1.target.named_fault.bar"].units == frozenset({None})
    assert "c2.flag" not in by_path and "c2.missing" not in by_path  # true/false and null are not numbers
    texts = [v for v in values if v.path == "c3.result (in its text)"]
    assert {(v.value, next(iter(v.units))) for v in texts} == {(1.23, "ms"), (2.1, "ms"), (10.0, None)}


@pytest.mark.parametrize("text, ok", [
    ("The wall point was 1.17 m from the side wall.", True),
    ("The wall point was 1.2 m from the side wall.", True),       # rounded to the digits shown
    ("The wall point was 1.18 m from the side wall.", False),     # more digits than the result supports
    ("The wall point was 117 cm from the side wall.", False),     # units are never converted
    ("The rms was 1.23 ms.", True),
    ("The rms was 1.23.", False),                                  # a measurement is quoted with its unit
    ("The agent was off by 4.2 cm on average.", True),             # the unit beside it in the same object
    ("Claude's first draft went back 12% of the time.", True),     # percent against a fraction
    ("Claude's first draft went back 13% of the time.", False),
    ("45.5% of the differences were supported.", True),            # a _pct result
    ("A share of 0.455 was supported.", True),                     # a bare fraction against a _pct result
    ("Chance gets there 2.7% of the time.", True),
    ("It named the fault in 8 of 16 trials.", True),               # counts
    ("The agent was off by 4 on average.", False),                 # 4.2 cm is not a count
    ("We ran 21 trials.", False),
    ("It aimed 13.5 degrees to the left.", True),                  # no sign written: either sign
    ("It aimed -13.5 degrees.", True),
    ("It aimed +13.5 degrees.", False),                            # a written sign must agree
    ("Picking at random is right 1 in 4 times.", True),            # a ratio against a fraction
    ("Picking at random is right 1 in 3 times.", False),
    ("Only 66% of swings.", False),
])
def test_matching_rules(cn: ModuleType, values: list[Any], text: str, ok: bool) -> None:
    seen = check(cn, text, values)
    assert seen and all(o == ok for _, o in seen), seen


def test_failures_say_why(cn: ModuleType, values: list[Any]) -> None:
    text = "Line one.\nThe wall point was 117 cm and 1.17 cm, 66% of the time.\n"
    seen = cn.check_text(text, "README.md", values, [])
    why = {s.number: (s.line, s.why) for s in seen}
    assert why["117 cm"] == (2, "no number in results.json rounds to 117 in cm")
    assert why["1.17 cm"][1] == ("no number in results.json rounds to 1.17 in cm (results.json has it only as m, at "
                                 "c2.wall_x_m)")
    assert why["66%"][1] == "no % result rounds to 66 and no fraction rounds to 66%"


@pytest.mark.parametrize("text", [
    "Run `python -m pytest -q` (it prints `999 passed`).",
    "See [the report](docs/report-2026-12-05-v2.md) and https://example.com/a/123 and http://localhost:3000/ghost.",
    "Submission: Thu 10 Dec 2026, 20:00 London time; trained on Sat 5 Dec, tested on Dec 6, plan of December 2026.",
    "Written on 2026-12-02 in 2026.",
    "Install Node.js 22 or newer, Python 3.11 or 3.12, Next.js 16.4.6 and React 19.",
    "## 2. Install the Python service",
    "1. Copy the file.",
    "See #38, PR 41, Prompt 13, Prompts 10, 11 and 12, step 3, rule 1 and port 8000.",
    "Ids are not numbers: C1, T01, IMG_2115, REF-1, 7178110a0b06, Qwen3.5-2B, 5quiwyrm and the 3D view.",
    "<!-- a note with 77 in it -->",
    "A tag <img width=\"640\" alt=\"x\"> is not prose.",
])
def test_things_that_are_not_quantities_are_skipped(cn: ModuleType, values: list[Any], text: str) -> None:
    assert check(cn, text, values) == []


def test_a_unit_after_a_reference_word_keeps_the_number(cn: ModuleType, values: list[Any]) -> None:
    assert check(cn, "The front-wall out line 4.57 m up, and see line 4.", values) == [("4.57 m", False)]
    assert check(cn, "Day 2 had 30 hits; steps 3 to 5 m apart.", values) == [("30", False), ("3", False),
                                                                             ("5 m", False)]


def test_code_blocks_comments_and_the_generated_table_are_skipped(cn: ModuleType, values: list[Any]) -> None:
    text = ("Intro.\n\n```sh\nnpm ci 555\n```\n\n~~~\n777\n~~~\n<!--\nmany\nlines 888\n-->\n"
            "<!-- results-table:start -->\n| C1 | 999 m |\n<!-- results-table:end -->\n"
            "[ref]: https://example.com/444\nThen 66% after it all.\n")
    seen = cn.check_text(text, "README.md", values, [])
    assert [(s.line, s.number, s.ok) for s in seen] == [(18, "66%", False)]


def test_extra_units_are_read(cn: ModuleType, values: list[Any]) -> None:
    assert check(cn, "Sound at 48 kHz, a 250 MB limit and +1 h later.", values) == [
        ("48 kHz", False), ("250 MB", False), ("+1 h", False)]


ALLOW_TEXT = """# a comment
240 | fps | | the iPhone's slow-motion capture rate, a recording setting
4 | count | Series | the watch model, Apple Watch Series 4
physics.ball:COURT_WIDTH_M | m | | the court width from the physics constants
"""


@pytest.fixture()
def ball(tmp_path: Path) -> dict[str, Path]:
    path = tmp_path / "ball.py"
    path.write_text("import math\nCOURT_WIDTH_M = 6.40      # side wall to side wall\nNOT_A_NUMBER = 'x'\n",
                    encoding="utf-8")
    return {"physics.ball": path}


def test_the_allow_list_passes_fixed_facts(cn: ModuleType, values: list[Any], tmp_path: Path,
                                           ball: dict[str, Path]) -> None:
    (tmp_path / "allow.txt").write_text(ALLOW_TEXT, encoding="utf-8")
    allow = cn.load_allow(tmp_path / "allow.txt", ball)
    assert [(a.value, a.unit, a.near, a.line) for a in allow] == [(240.0, "fps", None, 2), (4.0, None, "series", 3),
                                                                  (6.4, "m", None, 4)]
    seen = cn.check_text("One iPhone at 240 fps and an Apple Watch Series 4. The court is 6.4 m wide.\n"
                         "We filmed 4 blocks at 120 fps.\n", "README.md", values, allow)
    assert [(s.number, s.ok) for s in seen] == [("240 fps", True), ("4", True), ("6.4 m", True), ("4", False),
                                                 ("120 fps", False)]
    assert seen[0].why.startswith("allow-list line 2: the iPhone's")


@pytest.mark.parametrize("line, why", [
    ("240 | fps | |", "needs a reason"),
    ("240 | fps | | short", "needs a reason"),
    ("240 | fps | the iPhone's rate, a setting", "expected 'number | unit | near word | reason'"),
    ("240 | fps | two words | a recording setting here", "one word"),
    ("physics.ball:NOPE | m | | a court constant here", "no number constant NOPE"),
    ("physics.court:X | m | | a court constant here", "unknown constant"),
])
def test_a_bad_allow_list_stops_the_check(cn: ModuleType, tmp_path: Path, ball: dict[str, Path], line: str,
                                          why: str) -> None:
    (tmp_path / "allow.txt").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(cn.CheckError, match=why):
        cn.load_allow(tmp_path / "allow.txt", ball)


def test_the_committed_allow_list_loads_and_reads_the_real_court(cn: ModuleType) -> None:
    allow = cn.load_allow()
    assert {(a.value, a.unit) for a in allow} >= {(240.0, "fps"), (48.0, "khz"), (9.75, "m"), (6.4, "m")}
    assert all(len(a.reason.split()) >= 3 for a in allow)


def test_main_reports_file_line_and_number(cn: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps(RESULTS), encoding="utf-8")
    allow = tmp_path / "allow.txt"
    allow.write_text("240 | fps | | the capture rate, a recording setting\n", encoding="utf-8")
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text("# Ghost\n\nAt 240 fps the rms was 1.23 ms over 10 matched events.\n", encoding="utf-8")
    bad.write_text("# Ghost\n\nThe front wall was 1.45 m up.\n", encoding="utf-8")
    args = ["--results", str(results), "--allow", str(allow)]
    assert cn.main([*args, str(good)]) == 0
    out = capsys.readouterr().out
    assert "3 numbers in 1 file: 3 traced to results.json or the allow-list, 0 not." in out
    assert cn.main([*args, str(good), str(bad)]) == 1
    out = capsys.readouterr().out
    assert f"{bad}:3: \"1.45 m\": no number in results.json rounds to 1.45 in m" in out
    assert cn.main([*args, "--explain", str(good)]) == 0
    assert "ok, matches c3.sync_rms_ms_bench" in capsys.readouterr().out
    assert cn.main([*args, str(tmp_path / "missing.md")]) == 2


def test_default_files_add_the_submission_folder_when_present(cn: ModuleType, tmp_path: Path) -> None:
    readme, sub = tmp_path / "README.md", tmp_path / "submission"
    assert cn.default_files(readme, sub) == [readme]
    (sub / "deeper").mkdir(parents=True)
    for name in ("form.md", "deeper/video-script.txt", "notes.json"):
        (sub / name).write_text("x", encoding="utf-8")
    assert cn.default_files(readme, sub) == [readme, sub / "deeper" / "video-script.txt", sub / "form.md"]


def test_todays_readme_fails_on_its_hackathon_numbers(cn: ModuleType) -> None:
    """The README is still the hackathon's: 1.17 m, 1.45 m and 66% aren't in results.json. Sunday's rewrite fixes it."""
    readme = cn.README.read_text(encoding="utf-8")
    bad = [s.number for s in cn.check_text(readme, "README.md", cn.load_results(), cn.load_allow()) if not s.ok]
    if "1.17 m tracked" not in readme:
        pytest.skip("the README has been rewritten")
    assert {"1.17 m", "1.45 m", "66%"} <= set(bad)
