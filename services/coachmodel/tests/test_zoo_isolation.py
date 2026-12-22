"""The zoo's modules see observables only, its results carry the labels, and validate reads them. Owner: aryan."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from coachmodel import io
from coachmodel import params as P
from coachmodel import validate as V
from coachmodel import zoo
from coachmodel import zoo_checks as ZC

PKG = Path(__file__).resolve().parents[1]


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out |= {f"{node.module}.{a.name}" for a in node.names} | {node.module or ""}
    return out


def test_synergy_update_and_raw_encoder_never_import_the_simulator():
    for name in ("synergy.py", "update.py", "zoo_net.py", "zoo_checks.py"):
        imp = _imports(PKG / name)
        assert not any(i in ("coachmodel.sim", "sim") or i.endswith(".sim") for i in imp), (name, imp)
    assert _imports(PKG / "synergy.py") <= {"__future__", "__future__.annotations", "numpy"}


def test_zoo_results_are_labelled_and_validate_reads_them(tmp_path):
    res = {"label": P.MOCK, "report_only": True, "mode": "quick",
           "bars": [{"id": "ZB1", "what": "SYN validated", "where": "wall_drive_val", "value": "V 0.1", "bar": "x",
                     "status": "FAIL"}],
           "kill_rules": [{"id": "ZK1", "what": "w", "status": "FIRED", "value": "v"}]}
    path = io.write_json(tmp_path / "zoo_results.json", res)
    rows = ZC.zoo_results_rows(str(path))
    assert [r["status"] for r in rows] == ["FAIL", "REPORT"] and rows[1]["kill"] == "FIRED"
    bad = io.write_json(tmp_path / "bad.json", {"bars": []})
    assert ZC.zoo_results_rows(str(bad))[0]["status"] == "FAIL"
    assert json.loads(path.read_text())["report_only"] is True
    assert V.main(["--synthetic", "--zoo-only", "--zoo-results", str(path)]) == 1  # the FAIL row fails validate


def test_every_cut_has_a_reason():
    assert set(zoo.LEAD_CUTS) | set(zoo.OWN_CUTS) <= set(zoo.CUT_WHY)
