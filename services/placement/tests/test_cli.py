"""The command and its output guards: what it writes, where it refuses to write. Owner: aryan."""

from __future__ import annotations

import json
import os
import re

import pytest

from placement import io
from placement.__main__ import main

CHECK = ["check", "--lens", "1x", "--from-forehand-wall", "0.76", "--from-front-wall", "7.51", "--height", "1.4",
         "--yaw", "-2", "--pitch", "0.4"]


def test_check_prints_and_exits_1_for_the_11_dec_placement(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert main(CHECK + ["--json", str(out)]) == 1
    text = capsys.readouterr().out
    assert "DOES NOT PASS" in text and "left side has 0" in text and "PREDICTED" in text
    rec = json.loads(out.read_text())
    assert rec["tool"] == "placement" and rec["report_only"] is True and rec["passes_all"] is False


def test_check_passes_a_good_placement_and_refuses_bad_input(capsys):
    assert main(["check", "--lens", "0.5x", "--from-forehand-wall", "3.2", "--behind-glass", "3.0", "--height",
                 "2.2", "--pitch", "-14"]) == 0
    assert "PASSES" in capsys.readouterr().out
    assert main(["check", "--lens", "1x", "--from-forehand-wall", "9", "--from-front-wall", "9", "--height", "1"]) == 2
    assert main(["check", "--lens", "1x", "--from-forehand-wall", "1", "--from-front-wall", "9", "--height", "1",
                 "--frame", "1080x1920"]) == 2
    assert main(["plan", "--lenses", "1x,9x", "--quick", "--out", "/nonexistent-never-written"]) == 2
    assert "placement:" in capsys.readouterr().err


@pytest.fixture(scope="module")
def page_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("page")
    assert main(["plan", "--quick", "--out", str(d)]) == 0
    return d


def test_plan_writes_one_self_contained_page_and_its_json(page_dir):
    names = sorted(p.name for p in page_dir.iterdir())
    assert names == ["index.html", "placement.json"]
    html = (page_dir / "index.html").read_text()
    rec = json.loads((page_dir / "placement.json").read_text())
    assert rec["tool"] == "placement" and rec["report_only"] is True and rec["label"] == "PREDICTED"
    assert html.startswith("<!DOCTYPE html>") and io.HTML_MARK in html and "<svg" in html
    assert "<script" not in html.lower() and "http://" not in html and "https://" not in html
    assert "#5be7f0" not in html.lower() and "cyan" not in html.lower().replace("no cyan", "")
    assert "#FF8A3D" in html and "ASSUMED" in html and "PREDICTED" in html and "11 Dec" in html
    for rep in rec["plan"]["top"]:  # the page shows the JSON's numbers
        assert rep["instructions"].split(";")[0].replace("(", "") in html.replace("(", "")
        assert f"{rep['ball']['px_at_target']} px wide" in html
    for a in rec["assumptions"]:
        assert a["label"] == "ASSUMED" and a["id"] in html
    assert "film 2 s of slo-mo at 0.5x" in html.lower() or "film 2 s of slo-mo" in html.lower()
    assert chr(0x2014) not in html and chr(0x2013) not in html


def test_rerun_overwrites_its_own_files_only(page_dir, tmp_path):
    assert main(["plan", "--quick", "--out", str(page_dir)]) == 0  # its own files: replaced
    foreign = tmp_path / "f"
    foreign.mkdir()
    (foreign / "index.html").write_text("<html>someone else's page</html>")
    assert main(["plan", "--quick", "--out", str(foreign)]) == 2
    assert (foreign / "index.html").read_text() == "<html>someone else's page</html>"
    (tmp_path / "other.json").write_text(json.dumps({"report_only": True}))
    assert main(CHECK + ["--json", str(tmp_path / "other.json")]) == 2


def test_output_guards(tmp_path):
    with pytest.raises(io.OutputError, match="trials"):
        io.write_text(tmp_path / "trials" / "x.json", "{}")
    with pytest.raises(io.OutputError, match="never writes under"):
        io.write_text(io.REPO / "data" / "raw" / "placement" / "index.html", "x")
    with pytest.raises(io.OutputError, match="never writes under"):
        io.write_text(io.REPO / "docs" / "showcase" / "placement.json", "x")
    with pytest.raises(io.OutputError, match="results.json"):
        io.write_text(tmp_path / "results.json", "{}")
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    os.symlink(real, link)
    with pytest.raises(io.OutputError, match="symlink"):
        io.write_text(link / "index.html", "x")
    target = tmp_path / "t.html"
    os.symlink(real / "elsewhere.html", target)
    with pytest.raises(io.OutputError, match="symlink"):
        io.write_text(target, "x")
    with pytest.raises(io.OutputError, match="report_only"):
        io.write_json(tmp_path / "a.json", {"tool": "placement"})
    assert not (io.REPO / "data" / "raw" / "placement").exists()
    assert list(real.iterdir()) == []
    assert not any(re.match(r"\..*\.", p.name) for p in tmp_path.iterdir())  # no temporary file left
