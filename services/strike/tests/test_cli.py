"""The commands: K6 (the demo prints the table), and validate --real with and without a session, and on a session
whose table both sides refuse (NOT RUN, its own exit code). Every table here is MOCK. Owner: aryan."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from coach.hit_table import FEATURE_COLUMNS
from coach.hits import HitTable
from strike import demo, validate
from strike import io as strike_io
from strike.checks import Check, k6
from strike.packs import golf_iron, squash, tennis_serve
from strike.packs.squash_world import SquashWorld


def test_k6_the_demo_prints_the_table(table: HitTable, monkeypatch, capsys) -> None:
    world = SquashWorld(to_event=squash.to_event, target=squash.miss_target, features=FEATURE_COLUMNS,
                        kept={0: squash.events_from_table(table)})  # seed 0's session is the shared fixture
    quick = {"squash": replace(squash.PACK, world=world), "golf_iron": golf_iron.PACK,
             "tennis_serve": tennis_serve.PACK}
    monkeypatch.setattr(demo, "packs", lambda: quick)
    assert demo.main(["--shuffles", "10"]) == 0
    out = capsys.readouterr().out
    assert k6(out, 0).status == "PASS"
    assert "lines of code" in out.lower() and "MEASURED" in out.splitlines()[0]
    assert "The kernel stands on" in out and "Importing the kernel loads" in out


def test_the_demo_counts_the_code_the_kernel_stands_on() -> None:
    reused = demo.reused_code()
    assert {"model/evaluate.py", "model/learners.py", "model/fix.py", "model/data.py"} <= set(reused)
    assert all(n > 0 for n in reused.values()) and not any(k.startswith("strike") for k in reused)
    loads = demo.kernel_imports()
    assert {"model.evaluate", "model.fix", "coach.hits"} <= set(loads)
    assert not any(m.split(".")[0] == "strike" for m in loads)


def test_code_lines_skip_docstrings_comments_and_blanks() -> None:
    source = ('"""Doc.\n\nMore."""\n\n# a comment\nx = 1  # inline\n\n\n'
              'def f():\n    """Doc."""\n    return (x +\n            1)\n')
    assert demo.code_lines(source) == 4


def test_validate_real_without_a_session(tmp_path: Path, capsys) -> None:
    report = tmp_path / "real.json"
    assert validate.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(report)]) == 0
    assert "no court session with a hit table exists yet" in capsys.readouterr().out
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["report_only"] is True and [c["status"] for c in data["checks"]] == ["REPORT"]
    assert data["label"] == "NOT RUN" and data["not_run"] == []  # nothing was read, so nothing is MEASURED


def test_validate_real_on_a_session(fixture_table: HitTable, tmp_path: Path, monkeypatch) -> None:
    """A session folder holding the MOCK fixture's rows as hits.parquet: the real path reads it like a court
    session, and the kernel and model.evaluate agree on it."""
    (tmp_path / "s1").mkdir()
    pq.write_table(pa.Table.from_pylist(fixture_table.rows), tmp_path / "s1" / "hits.parquet")
    monkeypatch.setattr(validate, "SHUFFLES", 5)
    lines: list[Check] = []
    checks = validate.real_checks(lines.append, None, tmp_path)
    assert [c.id for c in checks] == ["R1", "R2"] and all(c.status == "PASS" for c in checks), checks[0].line()
    assert strike_io.find_session(None, tmp_path) == "s1"
    assert validate.report_label(True, checks) == checks[0].data["label"] != "NOT RUN"


def test_validate_real_is_not_run_when_both_sides_refuse(fixture_table: HitTable, tmp_path: Path, capsys) -> None:
    """A session with one clean drive (MOCK rows): model.evaluate and the kernel both refuse it, so nothing is
    compared. That must not exit 0: R1 is NOT RUN, the exit code is 3 and the report is labelled NOT RUN."""
    rows = [dict(r, clean=(i == 0)) for i, r in enumerate(fixture_table.rows)]
    (tmp_path / "s1").mkdir()
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "s1" / "hits.parquet")
    report = tmp_path / "real.json"
    code = validate.main(["--real", "--session", "s1", "--sessions-dir", str(tmp_path), "--json", str(report)])
    out = capsys.readouterr().out
    assert code == validate.NOT_RUN_EXIT == 3 and "NOT RUN" in out and "--session" in out
    data = json.loads(report.read_text(encoding="utf-8"))
    assert {c["id"]: c["status"] for c in data["checks"]} == {"R1": "NOT RUN", "R2": "PASS"}
    assert data["label"] == "NOT RUN" and data["not_run"] == ["R1"] and data["failed"] == []


def test_validate_runs_as_a_command(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, "-m", "strike.validate", "--real", "--sessions-dir", str(tmp_path)],
                          cwd=strike_io.SERVICES_DIR, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0 and "R0" in done.stdout and "REPORT" in done.stdout
