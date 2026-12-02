"""scripts/vision_eval.py with a stub client and stub contact sheets: no real API calls, nothing under data/.

The trial logs, hit tables and orders here are made up for the tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from coach import trial_log
from coach.hits import HitTable, load_mock
from coach.tools import PREDICTIONS_FILE
from coach.trial_score import TrialScoreError, binomial_tail, read_order, wilson

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "vision_eval.py"
TRIAL_SESSION = "2026-12-09-trial"
TRIAL_IDS = [f"T{i:02d}" for i in range(1, 21)]
ORDER = {t: c for t, c in zip(TRIAL_IDS, ["late", "early", "open", "closed", "normal"] * 4)}
DECLINES = ("T05", "T10", "T15", "T20")
WRONG = {"late": "early", "early": "late", "open": "closed", "closed": "open", "normal": "late"}


@pytest.fixture(scope="module")
def ve() -> ModuleType:
    spec = importlib.util.spec_from_file_location("vision_eval", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


# ---- made-up trials ---------------------------------------------------------------------------------

def hits(trial: str, first: int = 1, last: int = 5) -> list[str]:
    return [f"{trial}-{k:02d}" for k in range(first, last + 1)]


def trial_table(*, drives: int = 10, extra: list[dict[str, Any]] | None = None, mock: bool = False,
                session: str = TRIAL_SESSION) -> HitTable:
    """A warm-up drive, then each trial's block: its baseline drives and its retest drives."""
    rows = [{"hit_id": "warmup-01", "block": "warmup", "event": "drive"}]
    for trial in TRIAL_IDS:
        rows += [{"hit_id": h, "block": trial, "event": "drive"} for h in hits(trial, 1, drives)]
    rows += extra or []
    base = load_mock()
    return HitTable(session=session, rows=rows, source="test", mock=mock, geometry=base.geometry,
                    geometry_label="MEASURED", player=base.player)


def write_log(path: Path, trials: list[str] = TRIAL_IDS, *, declines: tuple[str, ...] = DECLINES,
              unretested: tuple[str, ...] = (), session: str = TRIAL_SESSION, mock: bool = False,
              prediction: dict[str, dict[str, Any]] | None = None,
              retest: dict[str, dict[str, Any]] | None = None) -> None:
    """Each trial's decision (a decline for T05, T10, T15 and T20) and each prediction's retest line."""
    for trial in trials:
        if trial in declines:
            trial_log.append(path, {"kind": "decline", "id": f"decline-{trial}", "session": session, "mock": mock,
                                    "trial": trial, "hit_ids": hits(trial)})
            continue
        trial_log.append(path, {"kind": "prediction", "id": f"pred-{trial}", "session": session, "mock": mock,
                                "trial": trial, "hit_ids": hits(trial), "fix": "contact_forward",
                                "last_hit_at_log": f"{trial}-05", **(prediction or {}).get(trial, {})})
        if trial not in unretested:
            trial_log.append(path, {"kind": "retest", "id": f"retest-{trial}", "prediction_id": f"pred-{trial}",
                                    "session": session, "mock": mock, "retest_hit_ids": hits(trial, 6, 10),
                                    "after_hit": f"{trial}-05", **(retest or {}).get(trial, {})})


# ---- stubs --------------------------------------------------------------------------------------------

def message(answer: str | None = None, *, stop: str = "end_turn", text: str | None = None) -> SimpleNamespace:
    body = text if text is not None else json.dumps({"instruction": answer, "why": "the arm is further back"})
    return SimpleNamespace(stop_reason=stop, model="claude-opus-5-5",
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=body)])


class Stream:
    def __init__(self, msg: SimpleNamespace) -> None:
        self.msg = msg

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def get_final_message(self) -> SimpleNamespace:
        return self.msg


class StubClient:
    """Answers each request with the next reply; an exception in the list is raised instead."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def stream(self, **kwargs: Any) -> Stream:
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return Stream(reply)


class StubSheets:
    """Made-up pictures; the hits in missing have none (Court sets error to the script's SheetError)."""

    def __init__(self, missing: tuple[str, ...] = (), mock: bool = False) -> None:
        self.asked: list[str] = []
        self.missing = set(missing)
        self.mock = mock
        self.error: type[Exception] = ValueError
        self.reference = {"session": "2026-12-05-ref", "player": "ref1", "label": "MOCK" if mock else "MEASURED"}

    def sheet(self, hit_id: str) -> tuple[bytes, dict[str, Any]]:
        self.asked.append(hit_id)
        if hit_id in self.missing:
            raise self.error(f"hit {hit_id} has no skeleton file yet")
        return b"\xff\xd8\xff" + hit_id.encode(), {"sheet_id": f"s-{hit_id}", "reference_hit_id": "ref-07",
                                                  "panels": "skeleton"}


def said(answers: dict[str, str], trials: list[str] = TRIAL_IDS) -> list[SimpleNamespace]:
    return [message(answers[t]) for t in trials]


class Court:
    """A trial log, an order and a results file in tmp_path, with the script's API client, hit table and contact
    sheets replaced by stubs. Every read of the order checks that all 20 answers were logged first."""

    def __init__(self, ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
                 table: HitTable | None = None, sheets: StubSheets | None = None, **log: Any) -> None:
        self.ve, self.monkeypatch = ve, monkeypatch
        self.log = tmp_path / "trials" / PREDICTIONS_FILE
        self.order, self.answers = self.log.parent / "order.json", self.log.parent / "vision_eval.jsonl"
        self.results = tmp_path / "results.json"
        write_log(self.log, **log)
        self.order.write_text(json.dumps(ORDER), encoding="utf-8")
        self.results.write_text(json.dumps({"c1": {"result": "x"}}), encoding="utf-8")
        self.table = table or trial_table()
        self.sheets = sheets or StubSheets()
        self.sheets.error = ve.SheetError
        self.order_reads: list[int] = []
        self.client: StubClient | None = None

        def load_table(session: str, sessions_dir: Path | None = None) -> HitTable:
            assert session == TRIAL_SESSION
            return self.table

        def checked_read_order(path: Path) -> dict[str, str]:
            lines = trial_log.read_log(self.answers)
            self.order_reads.append(len(lines))
            assert trial_log.verify_chain(self.answers) == 20, "the order was read before every answer was logged"
            return read_order(path)

        monkeypatch.setattr(ve, "load_table", load_table)
        monkeypatch.setattr(ve, "ContactSheets", lambda table, **kw: self.sheets)
        monkeypatch.setattr(ve, "read_order", checked_read_order)

    def replies(self, replies: list[Any]) -> StubClient:
        self.client = StubClient(replies)
        self.monkeypatch.setattr(self.ve, "make_client", lambda: self.client)
        return self.client

    def no_client(self) -> None:
        def refuse() -> Any:
            raise AssertionError("nothing should be asked")
        self.monkeypatch.setattr(self.ve, "make_client", refuse)

    def main(self, *extra: str) -> int:
        return self.ve.main(["--log", str(self.log), "--results", str(self.results), *extra])

    def entry(self) -> dict[str, Any]:
        return json.loads(self.results.read_text(encoding="utf-8"))["vision_eval"]

    def lines(self) -> list[dict[str, Any]]:
        return trial_log.read_log(self.answers)


# ---- 1. it refuses until every trial is finished ----------------------------------------------------

def test_it_refuses_until_the_log_says_every_trial_is_finished(ve: ModuleType, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch, trials=TRIAL_IDS[:19])
    court.no_client()
    court.order.write_text("not even JSON", encoding="utf-8")  # never opened while trials are unfinished
    before = court.results.read_text(encoding="utf-8")
    assert court.main() == 2
    err = capsys.readouterr().err
    assert "1 of 20 trials" in err and "T20 (no prediction or decline)" in err and "Nothing was asked" in err
    assert not court.answers.exists() and court.results.read_text(encoding="utf-8") == before
    assert court.order_reads == [] and court.sheets.asked == []

    trial_log.append(court.log, {"kind": "prediction", "id": "pred-T20", "session": TRIAL_SESSION, "mock": False,
                                 "trial": "T20", "hit_ids": hits("T20"), "last_hit_at_log": "T20-05"})
    assert court.main() == 2  # decided, but its retest isn't in the log yet
    assert "T20 (prediction pred-T20 has no retest line)" in capsys.readouterr().err
    assert not court.answers.exists() and court.order_reads == []


def test_the_finished_check_reads_the_log_alone(ve: ModuleType) -> None:
    log: list[dict[str, Any]] = []
    with pytest.raises(ve.NotFinished, match="no trial has a prediction or a decline"):
        ve.finished(log)
    lines = [{"kind": "decline", "id": f"d-{t}", "trial": t, "session": TRIAL_SESSION, "mock": False}
             for t in TRIAL_IDS]
    assert ve.finished(lines).session == TRIAL_SESSION
    mock_last = [*lines[:-1], {**lines[-1], "mock": True}]
    with pytest.raises(ve.NotFinished, match=r"T20 \(no prediction or decline\)"):
        ve.finished(mock_last)  # a MOCK line never finishes a real trial
    assert ve.finished(mock_last, allow_mock=True).session == TRIAL_SESSION
    other = [*lines, {"kind": "decline", "id": "d-x", "trial": "T01", "session": "2026-12-10-trial", "mock": False}]
    with pytest.raises(ve.NotFinished, match="more than one session"):
        ve.finished(other)
    assert ve.finished(other, session=TRIAL_SESSION).decisions["T01"]["id"] == "d-T01"
    with pytest.raises(ve.NotFinished, match="19 of 20 trials in session 2026-12-10-trial"):
        ve.finished(other, session="2026-12-10-trial")
    first = ve.finished([*lines, {**lines[0], "id": "d-second"}])
    assert first.decisions["T01"]["id"] == "d-T01"  # a trial's first decision is the one that counts


# ---- 2. which hits Claude sees -----------------------------------------------------------------------

def test_the_baseline_hits_are_the_drives_before_the_decision(ve: ModuleType) -> None:
    table = trial_table(extra=[{"hit_id": "T01-shadow", "block": "T01", "event": "shadow"}])
    table.rows.insert(1, table.rows.pop())  # a shadow swing before T01's first drive is skipped
    pred = {"kind": "prediction", "id": "p", "hit_ids": hits("T01"), "last_hit_at_log": "T01-07"}
    shown, how = ve.baseline_hits(table, "T01", pred, {"retest_hit_ids": hits("T01", 8, 10)})
    assert shown == hits("T01") and "last hit in the table" in how  # 7 before the prediction: the first 5
    shown, _ = ve.baseline_hits(table, "T01", {**pred, "last_hit_at_log": "T01-03"}, None)
    assert shown == hits("T01", 1, 3)  # never a hit from after the prediction
    shown, how = ve.baseline_hits(table, "T01", {**pred, "last_hit_at_log": None, "hit_ids": hits("T01", 1, 4)},
                                  {"retest_hit_ids": ["T01-02"]})
    assert shown == ["T01-01", "T01-03", "T01-04"] and "own hits" in how  # an older line; retest hits left out
    shown, how = ve.baseline_hits(table, "T01", {**pred, "last_hit_at_log": "gone", "hit_ids": ["gone"]}, None)
    assert shown == [] and "can't tell" in how
    shown, how = ve.baseline_hits(table, "T05", {"kind": "decline", "id": "d", "hit_ids": []}, None)
    assert shown == hits("T05") and "decline" in how
    shown, how = ve.baseline_hits(table, "T21", pred, None)
    assert shown == [] and "no drives" in how


def test_claude_sees_only_the_baseline_pictures_and_the_question(ve: ModuleType, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    court = Court(ve, tmp_path, monkeypatch, prediction={"T02": {"last_hit_at_log": "T02-07"}},
                  retest={"T02": {"retest_hit_ids": hits("T02", 8, 10), "after_hit": "T02-07"}})
    client = court.replies(said(ORDER))
    assert court.main() == 0
    expected = [h for t in TRIAL_IDS for h in hits(t)]
    assert court.sheets.asked == expected  # 5 per trial, never a retest ball, never the warm-up
    assert len(client.calls) == 20  # one request per trial
    for call, trial in zip(client.calls, TRIAL_IDS):
        assert call["model"] == "claude-opus-5-5" and call["max_tokens"] == ve.MAX_TOKENS
        assert call["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": ve.ANSWER_SCHEMA}}
        assert ve.ANSWER_SCHEMA["properties"]["instruction"]["enum"] == ["late", "early", "open", "closed", "normal"]
        [msg] = call["messages"]
        assert msg["role"] == "user"
        images = [b for b in msg["content"] if b["type"] == "image"]
        texts = [b["text"] for b in msg["content"] if b["type"] == "text"]
        assert len(images) == 5 and all(b["source"]["media_type"] == "image/jpeg" for b in images)
        assert texts == [f"Hit {i} of 5:" for i in range(1, 6)] + [ve.prompt(5)]  # no ids, numbers or coach output
        assert trial not in json.dumps(texts)
    assert [line["hit_ids"] for line in court.lines()] == [hits(t) for t in TRIAL_IDS]


# ---- 3. answers are logged first, and the first answer stands -----------------------------------------

def test_every_answer_is_logged_before_the_order_is_read(ve: ModuleType, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch)
    answers = {t: ORDER[t] if i < 9 else WRONG[ORDER[t]] for i, t in enumerate(TRIAL_IDS)}  # right on T01-T09
    court.replies(said(answers))
    assert court.main() == 0
    assert court.order_reads == [20]  # read once, after all 20 answer lines
    lines = court.lines()
    assert [line["trial"] for line in lines] == TRIAL_IDS and all(line["kind"] == "vision_answer" for line in lines)
    assert all(line["status"] == "answered" and line["answer"] == answers[line["trial"]] for line in lines)
    assert all(len(line["sheets"]) == 5 and len(line["sheets"][0]["sha256"]) == 64 for line in lines)
    assert lines[0]["reference"] == {"session": "2026-12-05-ref", "player": "ref1", "label": "MEASURED",
                                     "hit_id": "ref-07"}
    assert lines[0]["decision"] == {"kind": "prediction", "id": "pred-T01"} and lines[4]["decision"]["kind"] == "decline"

    written = json.loads(court.results.read_text(encoding="utf-8"))
    assert list(written) == ["c1", "vision_eval"] and written["c1"] == {"result": "x"}
    e = written["vision_eval"]
    lo, hi = wilson(9, 20)
    assert (e["right"], e["of"], e["chance"], e["label"]) == (9, 20, 0.2, "MEASURED")
    assert e["wilson_95"] == [round(lo, 3), round(hi, 3)] and e["p_value"] == round(binomial_tail(9, 20, 0.2), 4)
    assert e["bar"] == 8 and e["met"] is True  # chance reaches 8 of 20 less than 5% of the time
    assert e["answered"] == 20 and set(e["no_answer"].values()) == {0} and e["hits_shown"] == 100
    assert e["by_instruction"] == {"late": {"right": 2, "of": 4}, "early": {"right": 2, "of": 4},
                                   "open": {"right": 2, "of": 4}, "closed": {"right": 2, "of": 4},
                                   "normal": {"right": 1, "of": 4}}  # T01-T09 right: two of each fault, T05 normal
    assert all(sum(row.values()) == 4 for row in e["confusion"].values())
    assert e["confusion"]["normal"] == {"late": 3, "early": 0, "open": 0, "closed": 0, "normal": 1, "no answer": 0}
    assert e["answers_last_hash"] == lines[-1]["hash"] and e["session"] == TRIAL_SESSION
    assert e["result"].startswith("Claude named the instruction in 9 of 20 blind trials") and "4 by chance" in e["result"]
    assert [t["right"] for t in e["trials"]] == [True] * 9 + [False] * 11
    out = capsys.readouterr().out
    assert "T01: answered (late), 5 contact sheets" in out and "wrote vision_eval" in out


def test_the_first_answer_stands_and_a_rerun_carries_on(ve: ModuleType, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch)
    down = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    court.replies([*said(ORDER, TRIAL_IDS[:7]), down])
    assert court.main() == 1
    assert "Stopped by the API (APIConnectionError: Connection error.)" in capsys.readouterr().err
    first = court.lines()
    assert [line["trial"] for line in first] == TRIAL_IDS[:7] and court.order_reads == []

    client = court.replies(said({t: "late" for t in TRIAL_IDS}, TRIAL_IDS[7:]))
    assert court.main() == 0
    assert len(client.calls) == 13 and court.lines()[:7] == first  # only the trials still to ask
    assert court.entry()["right"] == 7 + 2  # T01-T07 right, then "late" on T08-T20 is right on T11 and T16

    court.no_client()
    court.sheets.asked.clear()
    court.results.write_text("{}", encoding="utf-8")
    assert court.main() == 0  # every trial answered: scored again from the log, nothing asked or made
    assert court.sheets.asked == [] and len(court.lines()) == 20 and court.entry()["right"] == 9
    assert "nothing to ask" in capsys.readouterr().out


def test_refusals_cut_offs_unreadable_replies_and_missing_sheets_count_as_wrong(
        ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    court = Court(ve, tmp_path, monkeypatch, sheets=StubSheets(missing=tuple(hits("T05"))))
    asked = [t for t in TRIAL_IDS if t != "T05"]
    client = court.replies([message(stop="refusal"), message("early", stop="max_tokens"), message(text="not JSON"),
                            message("sideways"), *said(ORDER, asked[4:])])
    assert court.main() == 0
    assert len(client.calls) == 19  # T05 had no picture, so Claude wasn't asked about it
    status = {line["trial"]: line for line in court.lines()}
    assert [status[t]["status"] for t in TRIAL_IDS[:5]] == ["refused", "cut off", "unreadable", "unreadable",
                                                            "no sheets"]
    assert all(status[t]["answer"] is None for t in TRIAL_IDS[:5])
    assert status["T05"]["hit_ids"] == [] and len(status["T05"]["no_sheet"]) == 5
    assert "no skeleton file" in status["T05"]["no_sheet"][0]["why"]
    e = court.entry()
    assert (e["right"], e["of"], e["answered"]) == (15, 20, 15)  # no trial dropped
    assert e["no_answer"] == {"refused": 1, "cut off": 1, "unreadable": 2, "no sheets": 1}
    assert e["confusion"]["late"]["no answer"] == 1 and e["confusion"]["normal"]["no answer"] == 1
    assert e["hits_without_sheet"] == 5 and e["hits_shown"] == 95
    assert e["references"] == [{"session": "2026-12-05-ref", "player": "ref1", "label": "MEASURED",
                                "hit_id": "ref-07"}]


def test_a_coach_that_always_says_the_same_scores_chance(ve: ModuleType, tmp_path: Path) -> None:
    answers = {t: {"status": "answered", "answer": "late", "hit_ids": hits(t), "sheets": [], "no_sheet": [],
                   "reference": {}, "mock": False} for t in TRIAL_IDS}
    path = tmp_path / "vision_eval.jsonl"
    e = ve.score(answers, ORDER, session=TRIAL_SESSION, answers_path=path)
    assert (e["right"], e["of"], e["met"]) == (4, 20, False) and e["p_value"] == round(binomial_tail(4, 20, 0.2), 4)
    with pytest.raises(TrialScoreError, match="aren't the design's"):
        ve.score(answers, {f"T{i:02d}": c for i, c in zip(range(2, 22), ORDER.values())}, session=TRIAL_SESSION,
                 answers_path=path)


# ---- 4. what it writes, and what it won't touch -----------------------------------------------------

def test_mock_never_writes_results_json(ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch, sheets=StubSheets(mock=True))
    court.replies(said(ORDER))
    before = court.results.read_text(encoding="utf-8")
    assert court.main() == 0  # a MOCK reference stood in: labelled MOCK, and results.json is left alone
    assert court.results.read_text(encoding="utf-8") == before and all(line["mock"] for line in court.lines())
    out = capsys.readouterr().out
    assert "results.json not touched" in out and "\nMOCK: Claude named the instruction" in out

    mock_dir = tmp_path / "mock"
    monkeypatch.setattr(ve, "MOCK_DIR", mock_dir)
    write_log(mock_dir / "trials" / PREDICTIONS_FILE, session="mock-2026-12-05", mock=True)
    (mock_dir / "trials" / "order.json").write_text(json.dumps(ORDER), encoding="utf-8")
    monkeypatch.setattr(ve, "load_mock", lambda: trial_table(mock=True, session="mock-2026-12-05"))
    court.replies(said(ORDER))
    assert ve.main(["--mock", "--results", str(court.results)]) == 0
    assert court.results.read_text(encoding="utf-8") == before
    assert len(trial_log.read_log(mock_dir / "trials" / "vision_eval.jsonl")) == 20  # the MOCK log, beside its trials


def test_a_changed_answer_line_stops_the_run(ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch)
    court.replies(said({t: WRONG[ORDER[t]] for t in TRIAL_IDS}))
    assert court.main() == 0 and court.entry()["right"] == 0
    text = court.answers.read_text(encoding="utf-8")
    court.answers.write_text(text.replace('"answer": "early"', '"answer": "late"', 1), encoding="utf-8")
    court.no_client()
    assert court.main() == 1
    assert "changed after it was written" in capsys.readouterr().err and court.order_reads == [20]


def test_no_key_asks_nothing(ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str]) -> None:
    court = Court(ve, tmp_path, monkeypatch)
    monkeypatch.setattr(ve, "load_env", lambda: None)  # never reads the real .env.local
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert court.main() == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
    assert not court.answers.exists() and court.sheets.asked == [] and court.order_reads == []


def test_the_contact_sheets_come_from_the_coachs_reference_tools(ve: ModuleType, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GHOST_REFERENCE", "GHOST_REFERENCE_SESSION", "GHOST_REFERENCE_PLAYER"):
        monkeypatch.delenv(name, raising=False)
    table = load_mock()
    sheets = ve.ContactSheets(table, sheets_dir=tmp_path / "sheets")
    assert sheets.mock and sheets.reference["label"] == "MOCK"
    data, info = sheets.sheet(str(table.rows[0]["hit_id"]))
    assert data[:3] == b"\xff\xd8\xff" and info["panels"] == "skeleton" and info["reference_hit_id"]
    assert (tmp_path / "sheets" / f"{info['sheet_id']}.png").is_file()  # kept with the session's other sheets
    monkeypatch.setattr(sheets.tools, "your_skeleton", lambda row: None)
    with pytest.raises(ve.SheetError, match="no skeleton file"):
        sheets.sheet(str(table.rows[1]["hit_id"]))
    with pytest.raises(ve.VisionEvalError, match="no reference"):
        ve.ContactSheets(trial_table(), sessions_dir=tmp_path / "sessions")  # a real table, no template on file
