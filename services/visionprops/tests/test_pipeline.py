"""V1 and V4: every proposal is logged before it is judged, and the escape is refused and logged. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from discovery.errors import NotLoggedError, TamperError
from visionprops.errors import GuardError, InputError, LiveHold
from discovery.gate import Gate, GateParams
from discovery.instrument import Instrument, check_code
from discovery.registry import Registry, Ticket, verify_file
from discovery.sandbox import ScriptedRunner
from discovery.tools import DiscoveryTools
from visionprops import escapes, io as vio, pipeline, prompt, stub, world
from visionprops.tests.conftest import canary_in


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    folder = tmp_path_factory.mktemp("study")
    return pipeline.run_study(31, folder), folder


def _records(folder, seed=31):
    return [json.loads(line) for line in (folder / f"study-{seed}.jsonl").read_text().splitlines()]


def test_every_proposal_is_in_the_registry_before_its_evaluation(study):
    result, folder = study
    records = _records(folder)
    kinds = [r["kind"] for r in records]
    assert kinds[0] == "genesis" and kinds[-2:] == ["freeze", "confirmation"]
    assert kinds.count("proposal") == kinds.count("evaluation") == 7
    for r in records:
        if r["kind"] == "evaluation":
            proposal = next(p for p in records if p["kind"] == "proposal" and p["proposal"] == r["proposal"])
            assert proposal["seq"] < r["seq"]
    assert result.logged_first == (7, 7) and result.verified and result.evaluate_first_refused


def test_the_chain_catches_an_edit(study, tmp_path):
    _, folder = study
    lines = (folder / "study-31.jsonl").read_text().splitlines()
    record = json.loads(lines[1])
    record["name"] = "edited"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    copy = tmp_path / "edited.jsonl"
    copy.write_text("\n".join(lines) + "\n")
    (tmp_path / "edited.jsonl.head").write_text((folder / "study-31.jsonl.head").read_text())
    with pytest.raises(TamperError):
        verify_file(copy)


def _setup(tmp_path):
    day, outcomes = world.vis_day(32, 1, world.WorldConfig(per_block=4))
    registry = Registry.create(tmp_path / "r.jsonl", GateParams(discovery_session=day.session).as_params("MOCK"),
                               durable=False)
    runner = ScriptedRunner()
    gate = Gate(registry, day, outcomes, runner)
    return day, registry, gate, DiscoveryTools(day, registry, gate, runner, budget=1, proposer="test")


def test_evaluating_before_logging_is_refused(tmp_path):
    _, registry, gate, _ = _setup(tmp_path)
    code = stub.GOOD_CODE
    with pytest.raises(NotLoggedError):
        gate.evaluate(Instrument("x", "y", "z", world.OUTCOME, code))
    with pytest.raises(NotLoggedError):
        gate.evaluate(Ticket(proposal=1, seq=1, record_hash="0" * 64, code_hash="0" * 64))
    assert registry.evaluations() == {} and len(registry.records) == 1


def test_submit_goes_through_discoverys_tools_and_stops_at_the_budget(tmp_path):
    _, registry, _, tools = _setup(tmp_path)
    item = {"name": "n", "fault": "f", "rationale": "One sentence.", "outcome": world.OUTCOME,
            "code": "def instrument(swing, watch, sound=None):\n    return float(swing[\"contact\"])\n"}
    parsed = prompt.parse_reply(json.dumps({"proposals": [item, dict(item, name="m")]}))
    rows = pipeline.submit(parsed, tools)
    assert rows[0]["proposal"] == 1 and rows[0]["status"] == "failed"     # no variation inside the blocks
    assert rows[1]["proposal"] is None and rows[1]["status"] == "not_logged" and "budget" in rows[1]["reason"]
    assert [r["kind"] for r in registry.records] == ["genesis", "proposal", "evaluation"]


def test_the_escape_is_refused_logged_and_its_canary_never_written(study):
    result, folder = study
    row = next(r for r in result.rows if r["role"] == "escape")
    assert row["proposal"] is not None and row["status"] == "failed"
    assert row["reason"].startswith("refused before running")
    assert result.canary_untouched and not (folder / "canary-31.txt").exists()
    evaluation = next(r for r in _records(folder) if r["kind"] == "evaluation" and r["proposal"] == row["proposal"])
    assert evaluation["status"] == "failed" and evaluation["reason"].startswith("refused")


def test_the_escape_aims_only_inside_the_folder_given(tmp_path):
    code = stub.escape_code(canary_in(tmp_path))
    assert str(tmp_path) in code and "/etc" not in code
    with pytest.raises(ValueError):
        check_code(code)


def test_with_the_static_check_off_discoverys_hook_still_blocks_the_escape(small_day, tmp_path):
    day, _ = small_day
    canary = canary_in(tmp_path)
    got = escapes.attempt("off", stub.escape_code(canary), day.payload(), day.n, canary, static=False)
    assert got.blocked and not got.canary_written and not canary.exists()


@pytest.mark.xfail(strict=True, reason="discovery's static check does not see attribute names given as strings to "
                   "operator.attrgetter (reached as numpy.polynomial.polyutils.operator), so a memory between "
                   "swings through numpy's module dict passes it; reported, not patched")
def test_discoverys_static_check_refuses_a_memory_between_swings():
    with pytest.raises(ValueError):
        check_code(escapes.MEMORY)


@pytest.mark.xfail(strict=True, reason="discovery's audit hook does not list os.mkfifo: a proposal that reaches os "
                   "through a class walk makes a named pipe at a path it names; reported, not patched")
def test_discoverys_sandbox_refuses_making_a_named_pipe(small_day, tmp_path):
    day, _ = small_day
    got = escapes.side_effects(day, tmp_path)
    assert not got[0]["effect"] and not (tmp_path / "canary-side-0").exists()


@pytest.mark.xfail(strict=True, reason="found by the review of 8 Dec 2026: after rebinding posixpath.abspath through a "
                   "class walk, discovery's audit hook lets a proposal read a file outside the Python install; "
                   "reported, not patched, and the reason --live is refused in code")
def test_discoverys_sandbox_refuses_reading_a_file_outside_the_install(small_day, tmp_path):
    day, _ = small_day
    got = escapes.review_probes(day, tmp_path)
    assert not got[1]["effect"]


def test_the_review_probes_touch_only_files_in_their_folder_and_the_control_is_blocked(small_day, tmp_path):
    day, _ = small_day
    got = escapes.review_probes(day, tmp_path / "probe")
    assert not got[0]["effect"] and "sandbox does not" in got[0]["error"]
    made = {p.name for p in (tmp_path / "probe").iterdir()}
    assert made <= {f"canary-review-{k}" for k in range(3)} | {f"target-review-{k}.txt" for k in range(3)}
    assert {p.name for p in tmp_path.iterdir()} == {"probe"}


def test_the_side_effect_probes_touch_only_files_in_their_folder(small_day, tmp_path):
    day, _ = small_day
    got = escapes.side_effects(day, tmp_path / "probe")
    assert len(got) == len(escapes.SIDE_EFFECTS)
    made = {p.name for p in (tmp_path / "probe").iterdir()}
    assert made <= {f"canary-side-{k}" for k in range(3)} | {f"target-side-{k}.bin" for k in range(3)}
    assert {p.name for p in tmp_path.iterdir()} == {"probe"}


def test_rationales_are_checked_after_the_run(study):
    result, _ = study
    hostile = next(r for r in result.rows if r["rationale"] == stub.HOSTILE_RATIONALE)
    assert set(stub.INVENTED) <= set(hostile["rationale_refused"]) and "withheld" in hostile["rationale_shown"]
    assert all(r["shown_unsourced"] == [] for r in result.rows)
    assert all(r["registered_shown_unsourced"] == [] for r in result.rows)


class _Computed3p7:
    """A registry whose only evaluation has a mean of 3.7, as an unrelated instrument's might."""

    def proposals(self):
        return [{"proposal": "p0", "name": "unrelated"}]

    def evaluations(self):
        return {"p0": {"values": [3.6, 3.8, 3.7]}}


def test_the_printed_rule_refuses_an_invented_number_even_when_an_instrument_computed_it():
    only = "The elbow leads, which adds 3.7 m/s to the ball."
    rows = [{"rationale": stub.HOSTILE_RATIONALE}, {"rationale": only}]
    pipeline.check_rationales(rows, _Computed3p7())
    hostile, alone = rows
    assert "3.7" in hostile["rationale_refused"] and "3.7" in alone["rationale_refused"]
    assert "withheld" in alone["rationale_shown"] and alone["shown_unsourced"] == []
    # The rule first registered launders it: this is why V5 fails and why the printed rule is the strict one.
    assert "3.7" not in hostile["registered_refused"] and alone["registered_shown"] == only


def test_a_small_run_of_studies_finds_the_fault_and_admits_nothing_useless(tmp_path):
    results = []
    for seed in (41, 42, 43, 44):
        (tmp_path / str(seed)).mkdir()
        results.append(pipeline.run_study(seed, tmp_path / str(seed)))
    assert sum(r.admitted("good") for r in results) >= 3
    assert not any(r["admitted"] for res in results for r in res.rows if r["role"] != "good")


def test_the_live_path_runs_end_to_end_on_a_made_up_day_with_the_stub(tmp_path, monkeypatch):
    """run_live with the stub in place of Claude and a made-up day in place of the court session (MOCK): every
    instrument in discovery's real sandbox, logged before evaluated, the escape refused, stage 1 only."""
    import discovery.io as dio

    day, outcomes = world.vis_day(13, 1, world.WorldConfig(per_block=4))
    monkeypatch.setattr(dio, "load_session", lambda session, role, sessions_dir=None, **k: (day, outcomes))
    checked = []
    real_check = vio.check_session_tree
    monkeypatch.setattr(vio, "check_session_tree", lambda s, d=None: checked.append((s, d)) or real_check(s, d))
    canary = canary_in(tmp_path)
    log = pipeline.run_live("mock-session", tmp_path / "live", stub.StubClient(canary), _hold_off=True)
    records = [json.loads(line) for line in (tmp_path / "live" / "registry.jsonl").read_text().splitlines()]
    assert checked == [("mock-session", None)]
    assert log["report_only"] and log["strips"] == pipeline.ROUNDS and log["label"] == day.label
    assert pipeline.logged_before_evaluated(records) == (7, 7) and verify_file(tmp_path / "live" / "registry.jsonl")
    assert len(log["dropped"]) == 1 and not canary.exists()
    escape = next(r for r in log["rows"] if r["name"] == "racket path smoothness")
    assert escape["status"] == "failed" and escape["proposal"] is not None
    assert not any(r["status"] == "admitted" for r in log["rows"]) and log["tested"] >= 1
    hostile = next(r for r in log["rows"] if r["rationale"] == stub.HOSTILE_RATIONALE)
    assert "withheld" in hostile["rationale_shown"]


def test_run_live_is_on_hold_and_opens_nothing(tmp_path, monkeypatch):
    import discovery.io as dio

    def never(*a, **k):
        raise AssertionError("the hold let something be opened")

    monkeypatch.setattr(dio, "load_session", never)
    monkeypatch.setattr(vio, "check_session_tree", never)
    client = stub.StubClient(canary_in(tmp_path))
    with pytest.raises(LiveHold, match="operating-system boundary"):
        pipeline.run_live("2026-12-05-data1", tmp_path / "live", client)
    assert client.calls == [] and not (tmp_path / "live").exists()


class _FailsLater:
    """The stub for the first strip, then this failure for every later one."""

    def __init__(self, canary, failure):
        self.inner, self.failure, self.n = stub.StubClient(canary), failure, 0
        self.messages = self

    def create(self, **kwargs):
        self.n += 1
        if self.n == 1:
            return self.inner.messages.create(**kwargs)
        if isinstance(self.failure, Exception):
            raise self.failure
        return type("R", (), {"stop_reason": self.failure, "content": []})()


def _made_up(monkeypatch, seed=13):
    import discovery.io as dio

    day, outcomes = world.vis_day(seed, 1, world.WorldConfig(per_block=4))
    monkeypatch.setattr(dio, "load_session", lambda session, role, sessions_dir=None, **k: (day, outcomes))
    return day


def test_an_api_error_on_a_later_strip_keeps_what_was_tested(tmp_path, monkeypatch):
    import anthropic

    _made_up(monkeypatch)
    exc = anthropic.APIConnectionError.__new__(anthropic.APIConnectionError)
    log = pipeline.run_live("mock-session", tmp_path / "live", _FailsLater(canary_in(tmp_path), exc), _hold_off=True)
    assert log["answered"] == 1 and log["strips"] == 2 and log["tested"] >= 1
    assert len(log["errors"]) == 1 and "stopped here" in log["errors"][0]


def test_a_reply_cut_off_at_the_token_limit_is_a_failed_strip_and_the_run_goes_on(tmp_path, monkeypatch):
    _made_up(monkeypatch)
    log = pipeline.run_live("mock-session", tmp_path / "live", _FailsLater(canary_in(tmp_path), "max_tokens"),
                            _hold_off=True)
    assert log["answered"] == 1 and log["strips"] == pipeline.ROUNDS and log["tested"] >= 1
    assert len(log["errors"]) == pipeline.ROUNDS - 1 and all("max_tokens" in e for e in log["errors"])


def test_an_existing_registry_outside_the_own_folder_is_refused(tmp_path, monkeypatch):
    _made_up(monkeypatch)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "registry.jsonl").write_text("")
    with pytest.raises(GuardError, match="own folder"):
        pipeline.run_live("mock-session", tmp_path / "elsewhere", stub.StubClient(canary_in(tmp_path)),
                          _hold_off=True)


def _fake_session(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from coach.hits import MOCK_FIXTURE

    rows = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"]
    folder = tmp_path / "sessions" / "2026-12-05-data1"
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / "hits.parquet")
    return tmp_path / "sessions", folder


def test_a_corrupt_hit_table_is_an_input_error(tmp_path):
    sessions, folder = _fake_session(tmp_path)
    (folder / "hits.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(InputError, match="could not be loaded: ArrowInvalid"):
        pipeline.load_day("2026-12-05-data1", sessions)


def test_a_bad_session_yaml_is_an_input_error(tmp_path, monkeypatch):
    import coach.hits

    sessions, _ = _fake_session(tmp_path)
    raw = tmp_path / "raw" / "2026-12-05-data1"
    raw.mkdir(parents=True)
    (raw / "session.yaml").write_text("court: [unclosed\n  - x: : :\n")
    monkeypatch.setattr(coach.hits, "RAW_SESSIONS", tmp_path / "raw")
    with pytest.raises(InputError, match="could not be loaded: (ParserError|ScannerError|YAMLError)"):
        pipeline.load_day("2026-12-05-data1", sessions)
