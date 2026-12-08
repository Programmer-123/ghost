"""V6 and the client: the stub answers through the same call, and nothing reaches the network. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import coach.env
import coach.vision_check
from visionprops import client, frames, pipeline, stub, validate
from visionprops.errors import LiveError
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
    assert validate.main(["--real", "--sessions-dir", str(tmp_path)]) == 3
    assert "0 of 0 swings rendered" in capsys.readouterr().out


def test_the_package_never_reads_a_key_or_an_env_file():
    for p in PACKAGE.rglob("*.py"):
        if p.parent.name == "tests":
            continue
        text = p.read_text(encoding="utf-8")
        assert "dotenv" not in text and "os.environ" not in text and "getenv" not in text, p.name
        assert "api_key" not in text, p.name


def test_a_refusal_is_an_error_not_proposals(small_day):
    strip = frames.render_strip(small_day[0].materialised()[0][0], "MOCK")

    class Refuses:
        class messages:
            @staticmethod
            def create(**kwargs):
                return type("R", (), {"stop_reason": "refusal", "content": []})()

    with pytest.raises(LiveError):
        client.ask(Refuses(), strip)
