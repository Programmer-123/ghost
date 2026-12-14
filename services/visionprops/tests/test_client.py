"""V6 and the client: the stub answers through the same call, and nothing reaches the network. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import coach.env
import coach.vision_check
from physics.tests.swing_factory import make_swing
from visionprops import client, frames, pipeline, stub, validate
from visionprops.errors import LiveError, ReplyError
from visionprops.tests.conftest import NetworkCall, canary_in

PACKAGE = Path(__file__).resolve().parents[1]


def test_ask_sends_the_strip_and_the_prompt_to_the_stub(small_day, tmp_path):
    strip = frames.render_strip(small_day[0].materialised()[0][0], "MOCK")
    fake = stub.StubClient(canary_in(tmp_path))
    text = client.ask(fake, strip)
    assert len(json.loads(text)["proposals"]) == 3
    assert fake.calls == [{"images": len(strip.frames), "model": coach.vision_check.MODEL}]


def test_a_whole_study_makes_no_network_call_and_builds_no_live_client(tmp_path, monkeypatch):
    def refuse():
        raise AssertionError("the live client was built without --live")

    monkeypatch.setattr(client, "make_live_client", refuse)
    result = pipeline.run_study(21, tmp_path)
    assert len(result.rows) == 7 and result.images_seen == [8, 8, 8]


def test_the_guard_really_blocks_sockets():
    import socket

    with pytest.raises(NetworkCall):
        socket.create_connection(("192.0.2.1", 9), timeout=1)


def test_the_live_client_checks_the_key_the_repo_way(monkeypatch):
    calls = []

    def no_key(name):
        calls.append(name)
        raise RuntimeError(f"{name} is not set. Add it to .env.local at the repo root.")

    monkeypatch.setattr(coach.env, "require_env", no_key)
    with pytest.raises(LiveError):
        client.make_live_client()
    assert calls == ["ANTHROPIC_API_KEY"]


def test_real_without_live_never_builds_a_client(tmp_path, monkeypatch, capsys):
    def refuse():
        raise AssertionError("the live client was built without --live")

    monkeypatch.setattr(client, "make_live_client", refuse)
    swings = tmp_path / "2026-12-05-data1" / "swings"
    swings.mkdir(parents=True)
    for k in range(2):                                   # drawable swings, so the strips are really drawn
        (swings / f"h{k:03d}.json").write_text(json.dumps(make_swing(y_up=True)))
    assert validate.main(["--real", "--sessions-dir", str(tmp_path)]) == 3
    out = capsys.readouterr().out.replace("\n" + " " * 13, " ")
    assert "2 of 2 swings rendered" in out and "R1   REPORT" in out and "R2   NOT RUN" in out


def test_the_package_never_reads_a_key_or_an_env_file():
    for p in PACKAGE.rglob("*.py"):
        if p.parent.name == "tests":
            continue
        text = p.read_text(encoding="utf-8")
        assert "dotenv" not in text and "os.environ" not in text and "getenv" not in text, p.name
        assert "api_key" not in text, p.name


class _Answers:
    """A fake client whose one reply has this stop_reason and no text, or that raises this error."""

    def __init__(self, stop=None, error=None):
        self.stop, self.error = stop, error
        self.messages = self

    def create(self, **kwargs):
        if self.error is not None:
            raise self.error
        return type("R", (), {"stop_reason": self.stop, "content": []})()


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "end_turn"])
def test_a_refusal_a_cut_off_or_an_empty_reply_is_a_failed_strip_not_proposals(small_day, stop):
    strip = frames.render_strip(small_day[0].materialised()[0][0], "MOCK")
    with pytest.raises(ReplyError) as got:
        client.ask(_Answers(stop=stop), strip)
    assert not isinstance(got.value, LiveError)
    if stop == "max_tokens":
        assert "max_tokens" in str(got.value)


def _api_errors():
    """The SDK's own error classes, made without a request or a response (nothing is sent)."""
    import anthropic

    out = []
    for cls, status in ((anthropic.APIConnectionError, None), (anthropic.AuthenticationError, 401),
                        (anthropic.RateLimitError, 429), (anthropic.InternalServerError, 500)):
        exc = cls.__new__(cls)
        exc.status_code = status
        out.append(exc)
    return out


@pytest.mark.parametrize("k", range(4))
def test_api_errors_become_live_errors_never_a_traceback(small_day, k):
    strip = frames.render_strip(small_day[0].materialised()[0][0], "MOCK")
    with pytest.raises(LiveError):
        client.ask(_Answers(error=_api_errors()[k]), strip)
