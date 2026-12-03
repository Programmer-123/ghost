"""The model card as data (coach/model_card.py): the "model_card" entry in results.json that the evidence page
reads. A fake Claude session (coach/tests/fake_model_card.py): no API, no key, no sandbox, no real data."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from coach import analysis as an
from coach import model_card as mc
from coach.hits import HitTable, load_mock
from coach.model_card import ModelCardError, ModelCardSession, model_card_block, split_sections
from coach.numbers import AllowedNumbers
from coach.tests import fake_model_card as fk
from coach.tools import ToolInputError

REAL_SESSION = "2026-12-05-data1"
OTHER_ENTRIES = {"c1": {"claim": "C1", "result": "not measured yet", "trials_planned": 20, "trials_played": 0},
                 "c5": {"result": "not measured yet", "turns": 0, "vision": {"looks": 0}}}


@pytest.fixture(autouse=True)
def _no_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Nothing is run, and nothing here can reach the real results.json, the real card or the MOCK folder."""
    monkeypatch.setattr(mc, "RESULTS", tmp_path / "default" / "results.json")
    monkeypatch.setattr(mc, "CARD_PATH", tmp_path / "default" / "model-card.md")
    monkeypatch.setattr(mc, "MOCK_CARD_PATH", tmp_path / "mock" / "model-card.md")
    monkeypatch.setattr("coach.tools.MOCK_DIR", tmp_path / "mock")
    with fk.no_sandbox():
        yield


def real_table() -> HitTable:
    """The MOCK rows dressed as a real session's table: only the label matters here, no script is run on them."""
    rows = [{**r, "session": REAL_SESSION, "hit_id": f"{REAL_SESSION}-{i:03d}"}
            for i, r in enumerate(load_mock().rows)]
    return dataclasses.replace(load_mock(), session=REAL_SESSION, rows=rows, source="a test", mock=False)


def results_file(tmp_path: Path) -> Path:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(OTHER_ENTRIES, indent=1) + "\n", encoding="utf-8")
    return path


def session(tmp_path: Path, table: HitTable | None = None, **kwargs: Any) -> ModelCardSession:
    kwargs.setdefault("out_path", tmp_path / "card.md")
    return ModelCardSession(fk.context(tmp_path, table), clock=fk.clock, **kwargs)


def claude(s: ModelCardSession, card: str = fk.CARD) -> None:
    """Drive the session the way the API loop does: through the two tools the runner is given."""

    class Runner:
        def __init__(self, kw: dict[str, Any]) -> None:
            self.tools = {t.name: t for t in kw["tools"]}

        def until_done(self) -> Any:
            for purpose, code, _ in fk.RUNS:
                self.tools["run_analysis"].call({"code": code, "purpose": purpose})
            self.tools["write_model_card"].call({"markdown": card})
            return type("Final", (), {"stop_reason": "end_turn"})()

    class Beta:
        class messages:  # noqa: N801
            @staticmethod
            def tool_runner(**kw: Any) -> Runner:
                return Runner(kw)

    s.client = type("Client", (), {"beta": Beta})()
    s.run()


# ---- where the JSON goes ---------------------------------------------------------------------------------

def test_real_card_writes_model_card_into_results_and_keeps_every_other_entry(tmp_path: Path) -> None:
    results = results_file(tmp_path)
    s = session(tmp_path, real_table(), results_path=results)
    claude(s)
    data = json.loads(results.read_text(encoding="utf-8"))
    assert {k: data[k] for k in OTHER_ENTRIES} == OTHER_ENTRIES and list(data) == ["c1", "c5", "model_card"]
    assert "mock" not in data and not (tmp_path / "card.json").exists()  # no side file: the entry is in results.json
    card = data["model_card"]
    assert card["label"] == "MEASURED" and not card["result"].startswith("MOCK")
    assert card["result"] == ("model card written from 6 runs: 4 of 4 questions have a section, 36 numbers quoted, "
                              "each one returned by a run")
    assert card["written_at"] == "2026-12-07T10:42:00+00:00" and card["player"] == "player1"
    assert card["session"] == REAL_SESSION and card["sessions"] == [REAL_SESSION]
    assert card["held_out_sessions"] == [fk.HELD_OUT]
    assert card["model"] == mc.MODEL and card["effort"] == mc.EFFORT
    assert card["script"] == "services/coach/model_card.py"
    assert card["card"] == str(tmp_path / "card.md") and s.written_json == results
    assert (card["questions_asked"], card["questions_answered"], card["runs_made"]) == (4, 4, 6)
    # the card on disk says the same moment and shows the same hashes
    text = (tmp_path / "card.md").read_text(encoding="utf-8")
    assert "Written 2026-12-07T10:42:00+00:00 by Claude" in text and "MOCK data" not in text.split("# Model card")[0]
    for a in card["answers"]:
        assert a["text"] in text


def test_the_four_answers_carry_claudes_words_their_numbers_and_each_numbers_hash(tmp_path: Path) -> None:
    s = session(tmp_path, real_table(), results_path=results_file(tmp_path))
    claude(s)
    card = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["model_card"]
    sha = {purpose: an.code_hash(code)[:12] for purpose, code, _ in fk.RUNS}
    a_run, c_run = sha[fk.RUNS[1][0]], sha[fk.RUNS[3][0]]
    assert [a["question"] for a in card["answers"]] == ["a", "b", "c", "d"]
    assert [a["asked"] for a in card["answers"]] == list(mc.QUESTIONS.values())
    a, b, c, d = card["answers"]
    assert a["heading"] == "(a) Which outcomes beat predict-the-average"
    assert a["text"].startswith("Only ball speed does.")
    assert f"| 2.6 m/s `[run {a_run}]` | 0.004 `[run {a_run}]` |" in a["text"]
    assert "### How it was tested" in a["text"]  # a deeper heading stays inside its answer
    assert {"written": "2.6 m/s", "runs": [a_run]} in a["numbers"]
    assert {"written": "0.004", "runs": [a_run]} in a["numbers"]
    assert c["numbers"][0] == {"written": "-0.12", "runs": [c_run]}
    # three runs returned 23, so the card shows all three hashes after it
    assert {"written": "23", "runs": sorted([sha[fk.RUNS[0][0]], a_run, c_run])} in c["numbers"]
    assert a["runs"] == [a_run] and d["runs"] == [sha[fk.RUNS[4][0]], sha[fk.RUNS[5][0]]]
    assert b["heading"].startswith("(b)") and d["heading"].startswith("(d)")
    # every number in the card is in exactly one section, and every one has a run behind it
    parts = [*card["answers"], card["cannot_predict"], *card["other_sections"]]
    assert sum(len(p["numbers"]) for p in parts) == card["number_check"]["numbers"] == 36
    assert all(n["runs"] and all(len(r) == 12 for r in n["runs"]) for p in parts for n in p["numbers"])
    # what it cannot predict, as Claude wrote it
    cannot = card["cannot_predict"]
    assert cannot["heading"] == "What it cannot predict" and cannot["found_by"] == "heading"
    assert cannot["text"].startswith("- **Wall side.**") and "Another day." in cannot["text"]
    assert [n["written"] for n in cannot["numbers"]] == ["0.62", "0.58"]
    assert [o["heading"] for o in card["other_sections"]] == ["Model card: one player's forehand drives (MOCK)"]


def test_the_runs_carry_purpose_script_hash_and_the_numbers_each_returned(tmp_path: Path) -> None:
    s = session(tmp_path, real_table(), results_path=results_file(tmp_path))
    claude(s)
    card = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["model_card"]
    assert [r["purpose"] for r in card["runs"]] == [p for p, _, _ in fk.RUNS]
    assert [r["question"] for r in card["runs"]] == [None, "a", "b", "c", "d", "d"]
    for r, (_, code, _) in zip(card["runs"], fk.RUNS):
        assert r["sha256"] == an.code_hash(code) and r["sha12"] == r["sha256"][:12]
        assert r["script"] == f"runs/analysis/{r['saved'].split('/')[-1]}/code.py" and r["saved"].endswith(r["sha12"])
        assert r["label"] == "MEASURED" and r["sessions"] == [REAL_SESSION] and r["rows"] == 24
        assert r["held_out_included"] is False and r["held_out_sessions"] == [fk.HELD_OUT]
        assert r["numbers_returned"] == len(r["numbers"]) and r["numbers_left_out"] == 0
    c = card["runs"][3]
    assert {"key": "result.r", "value": -0.118, "unit": None, "quoted": True} in c["numbers"]
    assert {"key": "result.n_hits", "value": 23, "unit": None, "quoted": True} in c["numbers"]
    a = card["runs"][1]
    assert {"key": "result.wall_y_m.model_rmse_m", "value": 0.212, "unit": "m", "quoted": True} in a["numbers"]
    assert {"key": "result.speed_launch_mps.average_rmse_mps", "value": 2.61, "unit": "m/s",
            "quoted": True} in a["numbers"]
    blocks = card["runs"][5]["numbers"]  # the card never quotes the normal block's scatter
    assert {"key": "result.normal.wall_x_sd_m", "value": 0.19, "unit": "m", "quoted": False} in blocks
    assert not any(k in n for r in card["runs"] for n in r["numbers"] for k in ("seconds", "ran_at"))


def test_mock_never_writes_results_json_and_puts_the_same_json_beside_the_card(tmp_path: Path) -> None:
    results = results_file(tmp_path)
    before = results.read_bytes()
    s = session(tmp_path, results_path=results)  # the MOCK table, even with a results file named
    assert s.results_path is None
    claude(s)
    assert results.read_bytes() == before and not mc.RESULTS.exists()
    side = json.loads((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert list(side) == ["mock", "model_card"] and side["mock"] is True and s.written_json == tmp_path / "card.json"
    card = side["model_card"]
    assert card["label"] == "MOCK" and card["result"].startswith("MOCK: model card written from 6 runs")
    assert all(r["label"] == "MOCK" and r["script"].startswith("data/processed/mock/analysis/") for r in card["runs"])
    # the same JSON as a real card's entry: only the label, the sessions and where things are saved differ
    real = session(tmp_path / "real", real_table(), results_path=tmp_path / "real.json")
    claude(real)
    entry = json.loads((tmp_path / "real.json").read_text(encoding="utf-8"))["model_card"]
    assert shape(entry) == shape(card)
    assert [a["text"] for a in entry["answers"]] == [a["text"] for a in card["answers"]]
    assert entry["number_check"] == card["number_check"]


def shape(x: Any) -> Any:
    """The keys at every level, without the values."""
    if isinstance(x, dict):
        return {k: shape(v) for k, v in x.items()}
    if isinstance(x, list):
        return [shape(x[0])] if x and isinstance(x[0], dict) else "list"
    return "value"


def test_the_default_places_and_a_card_written_elsewhere(tmp_path: Path) -> None:
    # no --out: the real card and results.json, each in its own place
    s = ModelCardSession(fk.context(tmp_path, real_table()), clock=fk.clock)
    assert s.out_path == mc.CARD_PATH and s.results_path == mc.RESULTS
    fk.play(s)
    data = json.loads(mc.RESULTS.read_text(encoding="utf-8"))
    assert list(data) == ["model_card"] and data["model_card"]["label"] == "MEASURED"
    assert mc.CARD_PATH.is_file() and not mc.CARD_PATH.with_suffix(".json").exists()
    # --out somewhere else, real hits: the JSON goes beside that card, results.json is not touched
    before = mc.RESULTS.read_bytes()
    elsewhere = session(tmp_path, real_table(), out_path=tmp_path / "try" / "card.md")
    assert elsewhere.results_path is None
    fk.play(elsewhere)
    assert mc.RESULTS.read_bytes() == before
    side = json.loads((tmp_path / "try" / "card.json").read_text(encoding="utf-8"))
    assert list(side) == ["model_card"] and side["model_card"]["label"] == "MEASURED"
    # --mock with no --out: beside the MOCK card
    mock = ModelCardSession(fk.context(tmp_path), clock=fk.clock)
    fk.play(mock)
    assert mock.out_path == mc.MOCK_CARD_PATH and mock.written_json == mc.MOCK_CARD_PATH.with_suffix(".json")
    assert mc.RESULTS.read_bytes() == before and mock.written_json.is_file()


def test_command_line_mock_never_touches_a_results_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(ModelCardSession, "run", lambda self: (fk.play(self), self.written)[1])
    results = results_file(tmp_path)
    before = results.read_bytes()
    assert mc.main(["--mock", "--results", str(results)]) == 0
    assert results.read_bytes() == before and not mc.RESULTS.exists()
    side = json.loads(mc.MOCK_CARD_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["mock"] is True and side["model_card"]["label"] == "MOCK"
    out = capsys.readouterr().out
    assert "MOCK hits" in out and "results.json not touched" in out


# ---- a refused card writes nothing -----------------------------------------------------------------------

def test_a_card_write_model_card_refuses_writes_nothing(tmp_path: Path) -> None:
    results = results_file(tmp_path)
    before = results.read_bytes()
    s = session(tmp_path, real_table(), results_path=results)

    def nothing_written() -> bool:
        return (results.read_bytes() == before and not (tmp_path / "card.md").exists()
                and not (tmp_path / "card.json").exists() and s.written is None and s.written_json is None)

    with pytest.raises(ToolInputError, match=r"\(a\), \(b\), \(c\), \(d\)"):  # no run yet
        s.write_model_card(fk.CARD)
    assert nothing_written()
    for purpose, code, _ in fk.RUNS:
        s.run_analysis(code, purpose)
    with pytest.raises(ToolInputError, match="0.99"):  # a number no run returned
        s.write_model_card(fk.CARD.replace("r = -0.12", "r = -0.99"))
    assert nothing_written()
    with pytest.raises(ToolInputError, match="cannot predict"):
        s.write_model_card(fk.CARD.replace("## What it cannot predict", "## Limits"))
    assert nothing_written()
    with pytest.raises(ToolInputError, match="empty"):
        s.write_model_card("  ")
    with pytest.raises(ToolInputError, match="limit"):
        s.write_model_card(fk.CARD + "x" * mc.MAX_CARD_CHARS)
    assert nothing_written()
    # the card that passes says how many drafts the number checker sent back first, never which numbers
    s.write_model_card(fk.CARD)
    check = json.loads(results.read_text(encoding="utf-8"))["model_card"]["number_check"]
    assert check["verdict"] == "passed" and check["numbers"] == check["with_run_hash"] == 36
    assert check["without_run_hash"] == [] and check["drafts_sent_back"] == 1 and check["numbers_sent_back"] == 1
    assert check["checker"] == "services/coach/numbers.py" and "refuses" in check["rule"]
    assert "0.99" not in results.read_text(encoding="utf-8")


def test_a_results_file_that_cant_be_read_stops_the_session_and_leaves_no_card(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    results.write_text("[1, 2]", encoding="utf-8")
    s = session(tmp_path, real_table(), results_path=results)
    s.client = object()  # never reached: the check comes before any API call
    with pytest.raises(ModelCardError, match="not a JSON object"):
        s.run()
    for purpose, code, _ in fk.RUNS:
        s.run_analysis(code, purpose)
    results.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelCardError, match="can't be read"):
        s.write_model_card(fk.CARD)
    assert not (tmp_path / "card.md").exists() and results.read_text(encoding="utf-8") == "{not json"
    results.unlink()  # no results file yet: one is made, holding only this entry
    s.write_model_card(fk.CARD)
    assert list(json.loads(results.read_text(encoding="utf-8"))) == ["model_card"]


# ---- reading the card's sections -------------------------------------------------------------------------

def test_sections_are_matched_to_questions_by_their_headings() -> None:
    text = ("Intro before any heading.\n\n# Title\n\n## A. First\none\n\n### Detail\nstill a\n\n"
            "## Question (b): second\ntwo\n\n## 3. (c) third\nthree\n\n```\n# not a heading\n```\n\n"
            "## **(d)** fourth\nfour\n\n## What it can't predict\nlimits\n\n## Method\nhow\n")
    parts = split_sections(text)
    assert [(p["heading"], p["question"], p["cannot"]) for p in parts] == [
        (None, None, False), ("Title", None, False), ("A. First", "a", False), ("Question (b): second", "b", False),
        ("3. (c) third", "c", False), ("**(d)** fourth", "d", False), ("What it can't predict", None, True),
        ("Method", None, False)]
    a = parts[2]
    assert text[a["body"]:a["end"]].strip() == "one\n\n### Detail\nstill a"
    assert "# not a heading" in text[parts[4]["body"]:parts[4]["end"]]
    assert "".join(text[p["start"]:p["end"]] for p in parts) == text  # nothing of the card is dropped
    assert [p["question"] for p in split_sections("## Results (a)\nx\n## A note\ny\n## (a) and (b) together\nz\n")] == \
        ["a", None, None]


def block_for(card: str, runs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The entry for a card and some made-up runs, with no session: (purpose, result) each."""
    allowed, records = AllowedNumbers(), []
    for purpose, result in runs:
        code = "# result: " + json.dumps(result)
        rec = fk.fake_run_analysis(code, purpose, load_mock())
        records.append(rec)
        allowed.add_result(an.quotable(rec), source=f"run {rec['hash'][:12]}")
    assert allowed.unsourced(card) == []
    return model_card_block(card, allowed.run_sources(card), records, table=load_mock(), card="card.md",
                            written_at=fk.clock())


def test_a_card_whose_headings_name_no_question_is_kept_whole_and_says_so() -> None:
    card = "# Card\n\n## Speed\nThe error was 0.18 m.\n\n## Limits\nIt cannot predict wall side (p = 0.62).\n"
    block = block_for(card, [(f"({k}) q", {"rmse_m": 0.183, "p_value": 0.62}) for k in "abcd"])
    assert [a["text"] for a in block["answers"]] == [None] * 4
    assert [a["heading"] for a in block["answers"]] == [None] * 4
    assert all(a["numbers"] == [] and len(a["runs"]) == 1 for a in block["answers"])  # each still has its run
    assert block["result"] == ("MOCK: model card written from 4 runs: 0 of 4 questions have a section, 2 numbers "
                               "quoted, each one returned by a run")
    # no heading says "cannot predict", so the section that says it is the one shown, and marked as found by its text
    assert block["cannot_predict"]["heading"] == "Limits" and block["cannot_predict"]["found_by"] == "text"
    assert [o["heading"] for o in block["other_sections"]] == ["Speed"]  # the bare title has nothing to show
    assert block["other_sections"][0]["numbers"][0]["written"] == "0.18 m"


def test_two_sections_for_one_question_and_no_limits_section() -> None:
    card = "## (a) first\nOver 23 hits.\n\n## (a) again\nAnd it cannot predict the rest: 0.62.\n"
    block = block_for(card, [("(a) q", {"n_hits": 23, "p_value": 0.62})])
    a = block["answers"][0]
    assert a["heading"] == "(a) first" and "### (a) again" in a["text"] and len(a["numbers"]) == 2
    assert block["cannot_predict"] is None  # the words are inside an answer: no section of its own to show


def test_a_run_with_many_numbers_keeps_the_quoted_ones_and_says_how_many_were_left_out() -> None:
    many = {f"v{i:03d}_m": i + 0.5 for i in range(mc.MAX_RUN_NUMBERS + 30)}
    last = f"{mc.MAX_RUN_NUMBERS + 29}.5 m"
    block = block_for(f"## (a) one\nThe last was {last}.\n", [("(a) q", many)])
    run = block["runs"][0]
    assert run["numbers_returned"] == mc.MAX_RUN_NUMBERS + 31  # the script's numbers and the row count
    assert len(run["numbers"]) == mc.MAX_RUN_NUMBERS and run["numbers_left_out"] == 31
    assert [n["key"] for n in run["numbers"] if n["quoted"]] == [f"result.v{mc.MAX_RUN_NUMBERS + 29:03d}_m"]
    assert run["numbers"][0]["key"] == "rows"


# ---- the evidence page's fixture -------------------------------------------------------------------------

def test_the_evidence_pages_fixture_is_what_the_script_writes() -> None:
    """tests/fixtures/evidence/results-model_card.json, which app/ghost/evidence/model-card.test.ts reads and the
    page's screenshots show. Rewrite it with `python -m coach.tests.fake_model_card` (from services/)."""
    assert json.loads(fk.FIXTURE.read_text(encoding="utf-8")) == fk.build()
