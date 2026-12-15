"""Shared fixtures: the MOCK practice match written to files, and small hand-made tables. Owner: aryan."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from tactics import mock


@pytest.fixture(scope="session")
def mock_files(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("mock")
    table, sheet = mock.generate()
    (d / "rt.json").write_text(json.dumps(table), encoding="utf-8")
    (d / "points.yaml").write_text(mock.sheet_yaml(sheet), encoding="utf-8")
    return {"dir": d, "rt": d / "rt.json", "points": d / "points.yaml"}


def row(rally: int, k: int, hitter: str, end: str, x: float | None, y: float | None, label: str = "MEASURED",
        in_out: str = "in", side: float | None = None, method: str = "cusp", session: str = "s1") -> dict[str, Any]:
    r = {c: None for c in mock.RT_COLUMNS}
    r.update(shot_id=f"{session}:r{rally}:s{k}", rally_id=rally, shot_in_rally=k, is_serve=k == 0, hitter=hitter,
             hit_end=end, landing_x_m=x, landing_y_m=y, in_out=in_out, bounce_method=method, label=label,
             landing_side_m=side, why_predicted="" if label != "PREDICTED" else "one side seen")
    return r


def write_rt(tmp_path: Path, rows: list[dict[str, Any]], name: str = "rt.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps({"report_only": True, "label": "REAL: rows carry MEASURED or PREDICTED", "rows": rows}),
                 encoding="utf-8")
    return p


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path
