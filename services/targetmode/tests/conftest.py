"""Shared MOCK fixtures for targetmode's tests: the two-block MOCK session and shotq's labels per block. Owner: aryan.

shotq runs for real, in its own process (python -m shotq), on a copy of session.yaml with the block's target and a
hit table holding only that block, the way report/practice.py runs it. Every number is MOCK.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import yaml

from targetmode import mock

SERVICES = Path(__file__).resolve().parents[2]


def shotq(command: str, tmp: Path, raw: Path, proc: Path, block: str, target: dict, out: Path) -> dict:
    """python -m shotq <command> on one block against target; its JSON output."""
    sess, hits = tmp / f"s-{block}-{command}", tmp / f"h-{block}-{command}"
    sess.mkdir()
    hits.mkdir()
    info = {k: v for k, v in yaml.safe_load((raw / "session.yaml").read_text()).items() if k != "targets"}
    info["target"] = {"from_forehand_wall_m": target["from_forehand_wall_m"], "height_m": target["height_m"]}
    (sess / "session.yaml").write_text(yaml.safe_dump(info), encoding="utf-8")
    t = pq.read_table(proc / "hits.parquet")
    pq.write_table(t.filter(pc.equal(t["block"], block)), hits / "hits.parquet")
    (hits / "summary.json").write_text((proc / "summary.json").read_text())
    done = subprocess.run([sys.executable, "-m", "shotq", command, "--session", str(sess), "--hits",
                           str(hits / "hits.parquet"), "--out", str(out), "--rule", "wall"], cwd=SERVICES,
                          capture_output=True, text=True, timeout=600, check=False)
    name = {"label": "labels.json", "contrast": "contrast.json"}[command]
    assert (out / name).is_file(), done.stderr
    return json.loads((out / name).read_text())


@pytest.fixture(scope="session")
def mock_session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tm")
    proc, raw = mock.write(tmp / "data")
    return {"tmp": tmp, "proc": proc, "raw": raw}


@pytest.fixture(scope="session")
def block_labels(mock_session):
    """shotq labels.json per block, each against the block's own target."""
    m = mock_session
    return {b: shotq("label", m["tmp"], m["raw"], m["proc"], b, mock.TARGETS[b], m["tmp"] / f"out-{b}")
            for b in mock.TARGETS}
