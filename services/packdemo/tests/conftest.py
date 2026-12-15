"""Shared MOCK fixtures: the two mock sessions at the command line's default seed. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from packdemo import cli, mock


@pytest.fixture()
def tennis() -> dict[str, Any]:
    return mock.tennis(cli.DEFAULT_SEED)


@pytest.fixture()
def badminton() -> dict[str, Any]:
    return mock.badminton(cli.DEFAULT_SEED)


def write(tmp_path: Path, data: dict[str, Any], name: str = "session.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p
