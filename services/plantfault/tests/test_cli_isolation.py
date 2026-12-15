"""The command line end to end in tmp_path, the write guards, and the package's isolation rules. Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from plantfault import io
from plantfault.__main__ import main
from plantfault.params import PlantError

PKG = Path(io.__file__).resolve().parent
SERVICES = PKG.parent


def test_deck_baseline_score_round_trip(tmp_path: Path, capsys) -> None:
    d = tmp_path / "d"
    assert main(["deck", "--n", "30", "--seed", "5", "--out", str(d)]) == 0
    coach = json.loads((d / "deck.json").read_text())
    assert "seed" not in coach and (d / "key.json").is_file() and (d / "sheet.html").is_file()
    for name, run in (("rules", "1"), ("noisy_0.5", "1"), ("noisy_0.5", "2"), ("random", "1")):
        assert main(["baseline", "--deck", str(d / "deck.json"), "--coach", name, "--run", run,
                     "--out", str(tmp_path / f"{name}-{run}.json")]) == 0
    files = [str(p) for p in sorted(tmp_path.glob("*.json"))]
    assert main(["check", "--deck", str(d / "deck.json"), "--answers", *files]) == 0
    assert main(["score", "--deck", str(d / "deck.json"), "--answers", *files, "--json",
                 str(tmp_path / "out" / "s.json")]) == 0
    out = capsys.readouterr().out
    assert "VERDICT" in out and "MOCK" in out
    report = json.loads((tmp_path / "out" / "s.json").read_text())
    assert report["report_only"] is True and report["verdict"]["gap_method"] == "observed"
    key = json.loads((d / "key.json").read_text())
    key["trials"][0]["gains"]["no_change"] = 5.0
    (d / "key.json").write_text(json.dumps(key))
    assert main(["score", "--deck", str(d / "deck.json"), "--answers", *files]) == 2


def test_reports_never_go_into_raw_data_or_the_trials() -> None:
    for where in (io.RAW_DIR / "x.json", io.PROCESSED_DIR / "trials" / "x.json"):
        with pytest.raises(PlantError):
            io.out_path(where)


def test_nothing_outside_this_package_imports_it() -> None:
    importer = re.compile(r"^\s*(from\s+plantfault\b|import\s+[^#\n]*\bplantfault\b)|import_module\(\s*['\"]plantfault",
                          re.M)
    users = [p.relative_to(SERVICES) for p in SERVICES.rglob("*.py")
             if PKG not in p.parents and ".venv" not in p.parts
             and importer.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []


def test_the_package_imports_no_report_only_package_and_keeps_the_text_rules() -> None:
    forbidden = re.compile(r"^\s*(?:from|import)\s+(feasible|strike|reference|coach\.reference_tools|"
                           r"coach\.watch_both)\b", re.M)
    doc = SERVICES.parent / "docs" / "frontier" / "PLANTFAULT.md"
    for p in list(PKG.rglob("*.py")) + ([doc] if doc.exists() else []):
        text = p.read_text(encoding="utf-8")
        assert not forbidden.search(text) or p == doc, p
        assert chr(0x2014) not in text and chr(0x2013) not in text, p
        assert all(len(line) <= 120 for line in text.splitlines()), p
        word = "tri" + "als"
        assert f"processed/{word}" not in text or p.name == "io.py" or "tests" in p.parts, p
        if p.suffix == ".py" and p.name != "__init__.py" and "tests" not in p.parts:
            assert text.startswith('"""') and "Owner: aryan." in text.split("\n\n")[0], p
