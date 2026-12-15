"""Shared MOCK fixtures: the four made-up kit tests, written to files and scored once per run. Owner: aryan.

squash runs shotq label for real, in its own process (mock.write_squash), so the zone and depth come from shotq's
own labels. Every number is MOCK.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from equiplab import mock
from equiplab.__main__ import score_files

CASES = [("squash", "faster"), ("squash", "same"), ("tennis", "faster"), ("tennis", "same")]


@pytest.fixture(scope="session")
def written(tmp_path_factory) -> dict[tuple[str, str], dict[str, Any]]:
    """Each case's MOCK plan and two sessions, scored: plan, sessions (paths), score, html."""
    out = {}
    for sport, case in CASES:
        folder = tmp_path_factory.mktemp(f"{sport}-{case}")
        got = mock.write(sport, case, folder, sessions=2)
        sc = score_files(got["plan_json"], [str(p) for p in got["sessions"]], None, folder / "score")
        out[(sport, case)] = {"plan": got["plan_json"], "plan_path": got["plan"],
                              "sessions": [str(p) for p in got["sessions"]], "score": sc, "folder": folder,
                              "html": (folder / "score" / "equiplab_report.html").read_text(encoding="utf-8"),
                              "json": json.loads((folder / "score" / "equiplab_score.json").read_text())}
    return out


def load_plan(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
