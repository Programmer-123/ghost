"""Shared MOCK fixtures: the two mock sessions and a small target practice file in that report's shape.
Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cricketpack import mock

TARGET_PRACTICE = {"kind": "bowl_target_practice", "session": "mock-tp", "mock": True, "label": "MOCK",
                   "report_only": True, "blocks": [
                       {"key": "b1", "block": "good-length", "tally": {"in": 11, "miss": 10, "unsure": 2,
                                                                      "no_pitch": 1, "judged": 23,
                                                                      "ways": {"full": 3, "short": 3}},
                        "target": {"length_from_m": 6.0, "length_to_m": 8.0, "line_from_m": 0.1,
                                   "line_to_m": 0.4, "batter": "right"}},
                       {"key": "b2", "block": "short", "tally": {"in": 6, "miss": 4, "unsure": 0, "no_pitch": 0,
                                                                "judged": 10, "ways": {}},
                        "target": {"length_from_m": 9.0, "length_to_m": 11.0, "line_from_m": 0.1,
                                   "line_to_m": 0.4, "batter": "right"}}]}


@pytest.fixture()
def tp_file(tmp_path: Path) -> Path:
    p = tmp_path / "target_practice.json"
    p.write_text(json.dumps(TARGET_PRACTICE), encoding="utf-8")
    return p


@pytest.fixture()
def bowl() -> dict[str, Any]:
    return mock.bowling(2)


@pytest.fixture()
def bat() -> dict[str, Any]:
    return mock.batting(2)


def write(tmp_path: Path, data: dict[str, Any], name: str = "session.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p
