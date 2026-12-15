"""Shared MOCK fixtures for bowltarget's tests: the three-block MOCK session, built and reported once. Owner: aryan."""

from __future__ import annotations

import pytest

from bowltarget import cli
from bowltarget import io
from bowltarget import mock


@pytest.fixture(scope="session")
def mock_run(tmp_path_factory):
    """The MOCK session written to disk and reported with the command line's own build: its files and outputs."""
    tmp = tmp_path_factory.mktemp("bt")
    paths = mock.write(tmp / "m")
    out = cli.build(paths["session"], paths["labels"], measures=paths["measures"], out=tmp / "out")
    return {"tmp": tmp, "paths": paths, "out": out, "table": io.read_json(out["deliveries"]),
            "rep": io.read_json(out["json"]), "html": out["html"].read_text(encoding="utf-8"),
            "truth": io.read_json(paths["truth"])["deliveries"]}
