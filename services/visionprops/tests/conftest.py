"""Shared pieces of the visionprops tests, and the guard that blocks every network call. Owner: aryan.

The guard is on for every test: opening a socket connection raises, and so does making an Anthropic client. A
test that reached the network, or built the live client without being asked to, fails.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest

from visionprops import world


class NetworkCall(AssertionError):
    """A test tried to reach the network."""


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise NetworkCall("a visionprops test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", _refuse)


@pytest.fixture(scope="session")
def small_day() -> tuple[Any, Any]:
    """A made-up day of 40 hits (4 per block), arrays built. MOCK. Development seed."""
    day, outcomes = world.vis_day(11, 1, world.WorldConfig(per_block=4))
    day.materialised()
    return day, outcomes


def run_in_process(code: str, day: Any) -> list[float]:
    """Run TRUSTED canned code (written in stub.py, never by Claude) in this process on every hit of a day. Only
    for checking the canned codes against their array formulas quickly."""
    scope: dict[str, Any] = {"__name__": "instrument"}
    exec(compile(code, "<canned>", "exec"), scope)
    fn = scope["instrument"]
    out = []
    for s, w, a in zip(*day.materialised()):
        try:
            out.append(float(fn(s, w, a)))
        except Exception:  # noqa: BLE001 - a missing sensor is NaN
            out.append(float("nan"))
    return out


def canary_in(folder: Path) -> Path:
    return Path(folder) / "canary.txt"
