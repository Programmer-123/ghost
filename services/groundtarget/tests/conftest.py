"""Shared MOCK fixture for groundtarget's tests: the three-block MOCK session, built and reported once.
Owner: aryan."""

from __future__ import annotations

import pytest

from groundtarget import cli, io, mock


@pytest.fixture(scope="session")
def mock_run(tmp_path_factory):
    """The MOCK session written to disk and reported with the command line's own build: its files and outputs."""
    tmp = tmp_path_factory.mktemp("gt")
    paths = mock.write(tmp / "m")
    out = cli.build(paths["session"], out=tmp / "out")
    return {"tmp": tmp, "paths": paths, "out": out, "rep": io.read_json(out["json"]),
            "html": out["html"].read_text(encoding="utf-8")}
