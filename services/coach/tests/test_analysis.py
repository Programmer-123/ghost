"""Add-on 2: Claude runs its own statistics (coach/analysis.py, coach/model_card.py). No API, no real data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pandas")

from coach import analysis as an  # noqa: E402
from coach.hits import HitTable, load_mock  # noqa: E402
from coach.model_card import ModelCardError, ModelCardSession, annotate  # noqa: E402
from coach.numbers import AllowedNumbers  # noqa: E402
from coach.session_agent import ANALYSIS_PROMPT, SessionAgent, build_tools, system_prompt  # noqa: E402
from coach.tools import ANALYSIS_TOOL_NAMES, TOOL_NAMES, CoachTools, ToolContext, ToolInputError  # noqa: E402


def clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def ctx(tmp_path: Path, analysis: bool = True, table: HitTable | None = None) -> ToolContext:
    return ToolContext(table=table or load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                       clock=clock, vision=False, analysis=analysis)


# ---- the sandbox ---------------------------------------------------------------------------------------

def test_hash_is_stable_and_exact() -> None:
    code = "result = {'n_hits': int(len(hits))}"
    assert an.code_hash(code) == an.code_hash(code) == an.code_hash(str(code))
    assert len(an.code_hash(code)) == 64
    assert an.code_hash(code + " ") != an.code_hash(code)


def test_execute_returns_result_and_stdout() -> None:
    rows = [{"a": 1.0, "b": 2}, {"a": 3.0, "b": 4}]
    out = an.execute("import scipy.stats\nprint('hello')\nresult = {'mean_a': hits.a.mean(), "
                     "'arr': np.arange(3), 'series': hits.b, 'nan': float('nan')}", rows)
    assert out["error"] is None
    assert out["result"]["mean_a"] == 2.0 and out["result"]["arr"] == [0, 1, 2]
    assert out["result"]["series"] == {"0": 2, "1": 4} and out["result"]["nan"] is None
    assert out["stdout"].strip() == "hello"


@pytest.mark.parametrize("code, says", [
    ("x = 1", "must set `result`"),
    ("result = [1, 2]", "must be a dict"),
    ("result = {'f': object()}", "holds a object"),
    ("raise ValueError('boom')", "boom"),
])
def test_execute_reports_bad_code(code: str, says: str) -> None:
    out = an.execute(code, [{"a": 1}])
    assert says in out["error"]


def test_timeout_stops_the_code() -> None:
    with pytest.raises(an.AnalysisError, match="limit"):
        an.execute("while True:\n    pass", [{"a": 1}], timeout_s=3)


@pytest.mark.parametrize("code", [
    "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=1)",
    "import socket\nsocket.getaddrinfo('example.com', 443)",
    "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=2)",
])
def test_network_is_blocked(code: str) -> None:
    out = an.execute(code + "\nresult = {}", [{"a": 1}])
    assert out["error"] and "blocked in the analysis sandbox" in out["error"]


def test_no_new_processes_and_no_writes_outside(tmp_path: Path) -> None:
    out = an.execute("import subprocess\nsubprocess.run(['echo', 'hi'])\nresult = {}", [{"a": 1}])
    assert "blocked in the analysis sandbox" in out["error"]
    target = tmp_path / "escape.txt"
    out = an.execute(f"open({str(target)!r}, 'w').write('x')\nresult = {{}}", [{"a": 1}])
    assert "blocked in the analysis sandbox" in out["error"] and not target.exists()
    out = an.execute("import os\nos.remove('hits.json')\nresult = {'ok': 1}", [{"a": 1}])  # its own scratch: fine
    assert out["error"] is None
    out = an.execute("open('scratch.txt', 'w').write('x')\nresult = {'ok': 1}", [{"a": 1}])
    assert out["error"] is None


def test_code_limits() -> None:
    with pytest.raises(an.AnalysisError, match="empty"):
        an.execute("   ", [])
    with pytest.raises(an.AnalysisError, match="limit"):
        an.execute("#" * (an.MAX_CODE_CHARS + 1), [])


def test_run_analysis_saves_code_hash_and_result(tmp_path: Path) -> None:
    code = "result = {'n_hits': int(len(hits)), 'mean_speed_mps': float(hits.speed_launch_mps.mean())}"
    rec = an.run_analysis(code, " (a) how many  ", load_mock(), runs_dir=tmp_path / "runs")
    assert rec["hash"] == an.code_hash(code) and rec["label"] == "MOCK" and rec["purpose"] == "(a) how many"
    assert rec["result"]["n_hits"] == len(load_mock().rows) == rec["rows"]
    folder = next((tmp_path / "runs").iterdir())
    assert folder.name.endswith(rec["hash"][:12])
    assert (folder / "code.py").read_text() == code
    saved = json.loads((folder / "run.json").read_text())
    assert saved["hash"] == rec["hash"] and saved["result"] == rec["result"]
    with pytest.raises(an.AnalysisError, match="purpose"):
        an.run_analysis(code, "  ", load_mock(), runs_dir=tmp_path / "runs")
    with pytest.raises(an.AnalysisError, match="failed"):
        an.run_analysis("result = 1/0", "x", load_mock(), runs_dir=tmp_path / "runs")


# ---- the held-out day -------------------------------------------------------------------------------------

def _sessions(tmp_path: Path, names: list[str]) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = tmp_path / "sessions"
    for name in names:
        rows = [{**r, "session": name, "hit_id": f"{name}-{i:03d}"} for i, r in enumerate(load_mock().rows)]
        (d / name).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), d / name / "hits.parquet")
    return d


def test_held_out_day_stays_out_until_its_test_has_run(tmp_path: Path) -> None:
    from coach.hits import load_table
    d = _sessions(tmp_path, ["2026-12-05-sat", "2026-12-06-sun", "2026-12-09-trial"])
    table = load_table("2026-12-05-sat", sessions_dir=d)
    held = tmp_path / "heldout.json"
    data = an.gather(table, sessions_dir=d, heldout_path=held)  # no file: the plan's test day is held out
    assert data.sessions == ["2026-12-05-sat"] and data.held_out == ["2026-12-06-sun"]
    assert all(r["session"] == "2026-12-05-sat" for r in data.rows)  # and the blind trial session never enters
    with pytest.raises(an.AnalysisError, match="held-out"):
        an.gather(table, include_held_out=True, sessions_dir=d, heldout_path=held)
    an.write_heldout(["2026-12-06-sun"], None, held)
    assert an.read_heldout(held).test_run is False
    an.write_heldout(None, True, held)
    data = an.gather(table, include_held_out=True, sessions_dir=d, heldout_path=held)
    assert data.sessions == ["2026-12-05-sat", "2026-12-06-sun"] and data.held_out_included
    held.write_text("{not json")
    with pytest.raises(an.AnalysisError, match="not readable"):
        an.read_heldout(held)


# ---- the number checker and the hash ---------------------------------------------------------------------

def test_checker_accepts_a_run_number_and_shows_its_hash() -> None:
    allowed = AllowedNumbers()
    allowed.add_result({"hash": "3fa2c1d09b7e", "result": {"r": 0.4123, "rmse_m": 0.183, "n_hits": 42}},
                       source="run 3fa2c1d09b7e")
    assert allowed.unsourced("The correlation was 0.41 over 42 hits, with an error of 0.18 m.") == []
    assert allowed.unsourced("The correlation was 0.77.") == ["0.77"]
    assert allowed.unsourced("an error of 0.18 deg") != []  # the unit must match
    srcs = allowed.run_sources("r was 0.41 and the error 0.18 m")
    assert [s for _, s in srcs] == [["run 3fa2c1d09b7e"], ["run 3fa2c1d09b7e"]]
    assert annotate("r was 0.41.", allowed) == "r was 0.41 `[run 3fa2c1d09b7e]`."
    allowed.add_result({"miss_cm": 12.0})  # another tool's number: accepted, no run hash
    assert allowed.run_sources("12 cm")[0][1] == []


# ---- the coach agent's tool ---------------------------------------------------------------------------------

def test_tool_is_off_unless_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_AGENT_ANALYSIS", raising=False)
    off = CoachTools(ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p",
                                 vision=False))
    assert off.ctx.analysis is False
    assert [t.name for t in build_tools(off)] == list(TOOL_NAMES)
    assert ANALYSIS_PROMPT not in system_prompt(off.ctx)
    with pytest.raises(ToolInputError, match="off"):
        off.run_analysis("result = {}", "x")
    monkeypatch.setenv("GHOST_AGENT_ANALYSIS", "1")
    assert ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p").analysis is True
    on = CoachTools(ctx(tmp_path))
    assert [t.name for t in build_tools(on)] == [*TOOL_NAMES, *ANALYSIS_TOOL_NAMES]
    assert system_prompt(on.ctx).endswith(ANALYSIS_PROMPT)


def test_tool_result_numbers_carry_the_hash_to_the_screen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(an, "MOCK_RUNS_DIR", tmp_path / "runs")
    c = ctx(tmp_path)
    impl = CoachTools(c)
    monkeypatch.setattr("coach.tools.MOCK_DIR", tmp_path / "mock")
    tool = next(t for t in build_tools(impl) if t.name == "run_analysis")
    code = "result = {'n_hits': int(len(hits)), 'r': 0.4123}"
    res = json.loads(tool.call({"code": code, "purpose": "a check"}))
    assert res["hash"] == an.code_hash(code)[:12] and res["result"]["r"] == 0.4123
    assert c.analysis_runs[-1]["hash"] == an.code_hash(code)
    agent = SessionAgent(ctx=c, client=object(), record=False)
    ev = agent._text_event("The correlation was 0.41. ", 1)
    assert ev["runs"] == [res["hash"]]
    assert "runs" not in agent._text_event("No numbers here. ", 1)


# ---- the model card ---------------------------------------------------------------------------------------------

CODE = {k: f"result = {{'n_hits': int(len(hits)), 'q_{k}_value': {v}}}"
        for k, v in {"a": 0.4123, "b": 0.0715, "c": -0.2, "d": 0.33}.items()}
CARD = """# Model card (MOCK)

## (a) Which outcomes beat the average
The value was 0.41 over 24 hits.

## (b) Camera, watch, both
The value was 0.07.

## (c) Roll rate and the height miss
The correlation was -0.2.

## (d) Blocks to repeat
The value was 0.33.

## What it cannot predict
Wall side, on this data.
"""


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModelCardSession:
    monkeypatch.setattr("coach.tools.MOCK_DIR", tmp_path / "mock")
    return ModelCardSession(ctx(tmp_path), out_path=tmp_path / "card.md", clock=clock)


def test_card_needs_a_run_for_every_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _session(tmp_path, monkeypatch)
    with pytest.raises(ToolInputError, match=r"\(a\), \(b\), \(c\), \(d\)"):
        s.write_model_card(CARD)
    for k in "abc":
        s.run_analysis(CODE[k], f"({k}) question {k}")
    with pytest.raises(ToolInputError, match=r"\(d\)"):
        s.write_model_card(CARD)


def test_card_refuses_unsourced_numbers_and_annotates_the_rest(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    s = _session(tmp_path, monkeypatch)
    for k in "abcd":
        s.run_analysis(CODE[k], f"({k}) question {k}")
    with pytest.raises(ToolInputError, match="0.99"):
        s.write_model_card(CARD.replace("0.33", "0.99"))
    with pytest.raises(ToolInputError, match="cannot predict"):
        s.write_model_card(CARD.replace("## What it cannot predict", "## Limits"))
    out = s.write_model_card(CARD)
    assert out["runs"] == 4 and out["mock"] is True
    text = (tmp_path / "card.md").read_text()
    h = an.code_hash(CODE["a"])[:12]
    assert f"0.41 `[run {h}]`" in text
    assert "MOCK data" in text and "## Runs behind every number" in text
    assert text.count("| MOCK |") == 4


@pytest.mark.parametrize("took", [0.41, 0.99])
def test_a_runs_own_time_never_vouches_for_or_sources_a_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                took: float) -> None:
    """Each run here takes exactly a number the card quotes (0.41) or must refuse (0.99). A busy Mac made runs take
    0.41 s, and the card then cited two runs for a 0.41 only one script computed."""
    real = an.execute
    monkeypatch.setattr(an, "execute", lambda *a, **k: {**real(*a, **k), "seconds": took})
    s = _session(tmp_path, monkeypatch)
    for k in "abcd":
        assert s.run_analysis(CODE[k], f"({k}) question {k}")["seconds"] == took
    with pytest.raises(ToolInputError, match="0.99"):
        s.write_model_card(CARD.replace("0.33", "0.99"))
    s.write_model_card(CARD)
    assert f"0.41 `[run {an.code_hash(CODE['a'])[:12]}]`" in (tmp_path / "card.md").read_text()


def test_card_is_never_written_from_a_blind_or_analysis_off_session(tmp_path: Path) -> None:
    with pytest.raises(ModelCardError, match="analysis=True"):
        ModelCardSession(ctx(tmp_path, analysis=False))


def test_card_session_drives_the_tool_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _session(tmp_path, monkeypatch)
    seen: dict[str, Any] = {}

    class Runner:
        def __init__(self, kw: dict[str, Any]) -> None:
            self.tools = {t.name: t for t in kw["tools"]}

        def until_done(self) -> Any:  # stands in for Claude: four runs, then the card
            for k in "abcd":
                self.tools["run_analysis"].call({"code": CODE[k], "purpose": f"({k}) question {k}"})
            self.tools["write_model_card"].call({"markdown": CARD})
            return type("Final", (), {"stop_reason": "end_turn"})()

    class Beta:
        class messages:  # noqa: N801
            @staticmethod
            def tool_runner(**kw: Any) -> Runner:
                seen.update(kw)
                return Runner(kw)

    s.client = type("Client", (), {"beta": Beta})()
    path = s.run()
    assert path == tmp_path / "card.md" and path.is_file()
    assert seen["model"] == "claude-opus-5-5" and "tool_choice" not in seen
    assert {t.name for t in seen["tools"]} == {"run_analysis", "write_model_card"}
