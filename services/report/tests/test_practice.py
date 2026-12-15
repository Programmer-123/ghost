"""Target practice on the report: per-block targets from session.yaml, end to end through report session. Owner: aryan.

MOCK throughout: targetmode/mock.py's two-block session (block deep aims at the deep-drive preset with shotq's box,
block low at a low target with a smaller box of its own), measured by nothing: every row is made up and flagged
MOCK. shotq runs for real, per block, in its own process.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from report import check, inputs, page
from report.__main__ import main
from report.build import build
from report.ledger import LABELS
from targetmode import mock

P2 = '<div class="sheet p2"'


def _visible(html_text: str) -> str:
    text = re.sub(r"\s+", " ", check.visible_text(html_text))
    return re.sub(r"\( ", "(", re.sub(r" ([.,:;)])", r"\1", text))


def _run(proc: Path, raw: Path, out: Path, *extra: str) -> tuple[int, str]:
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        code = main(["session", str(proc), "--player", "P00", "--raw", str(raw), "--out", str(out), *extra])
    return code, buf.getvalue() + err.getvalue()


@pytest.fixture(scope="module")
def targets_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tp")
    proc, raw = mock.write(tmp / "data")
    out = tmp / "reports" / "tp"
    code, text = _run(proc, raw, out)
    html_text = (out / "report.html").read_text(encoding="utf-8") if code == 0 else ""
    data = json.loads((out / "report.json").read_text(encoding="utf-8")) if code == 0 else {}
    return {"code": code, "stdout": text, "html": html_text, "data": data, "out": out, "proc": proc, "raw": raw}


def test_the_one_command_runs_shotq_per_block(targets_run):
    r = targets_run
    assert r["code"] == 0, r["stdout"]
    s = r["stdout"]
    assert "targets: session.yaml has targets: for deep, low" in s
    assert "shotq label, block deep: against its own target" in s and "shotq label, block low" in s
    for name in ("01-deep", "02-low"):
        assert (r["out"] / "shotq" / "blocks" / name / "labels.json").is_file()


def test_page_one_says_each_blocks_count_misses_and_insight(targets_run):
    p1 = _visible(targets_run["html"][:targets_run["html"].index(P2)])
    assert p1.index("Target practice") < p1.index("The key improvement")
    assert ("Block deep · target 0.40 m from the side wall, 2.28 m high [ ASSUMED (MOCK) ] 10 of 20 in the zone "
            "[ MOCK ] Misses went 7 too low and 2 wide, out towards the middle. 1 too close to call.") in p1
    assert ("Your in-zone drives had more shoulder turn: 29.8° against 21.8° on your misses [ MOCK ]. The test says "
            "this is more than chance in this block: a lead to try, not a proven cause. [ Ghost's coaching text ]") \
        in p1
    assert ("Block low · target 0.50 m from the side wall, 1.10 m high [ ASSUMED (MOCK) ] 4 of 13 in the zone "
            "[ MOCK ] Misses went 6 too high and 2 wide, out towards the middle. 1 too close to call. 1 with no "
            "front-wall point.") in p1
    assert ("Not enough drives to tell what your in-zone drives did differently: the test needs at least 8 in the "
            "zone and 8 misses; this block had 4 and 8.") in p1
    assert ("Most reliable: deep, 10 of 20, against 4 of 13 for low. The gap is small enough to be chance with this "
            "many drives. The boxes differ in size, so this compares the targets as much as you.") in p1
    # the session-wide count judges each drive against its own block's target
    assert "14 of your 33 drives hit your target zone on the front wall [ MOCK ]" in p1
    assert "Your typical drive landed" not in p1
    assert len(p1) < 2600


def test_every_number_is_in_the_ledger_with_a_label(targets_run):
    text, data = targets_run["html"], targets_run["data"]
    n = data["numbers"]
    assert check.unsourced(text, n) == []
    assert all(v["label"] in LABELS for v in n.values())
    for k in ("tp.1.x", "tp.1.y", "tp.2.hw", "tp.2.hh"):
        assert n[k]["label"] == "ASSUMED (MOCK)", k
    for k in ("tp.1.in", "tp.1.of", "tp.2.unsure", "tp.2.no_wall", "tp.1.way.low"):
        assert n[k]["label"] == "COUNT" and n[k]["of_label"] == "MOCK", k
    assert n["tp.1.sep.shoulder_turn_deg.in"]["label"] == "MOCK" and n["tp.min"]["value"] == 8
    assert (n["tp.1.in"]["value"], n["tp.1.of"]["value"], n["tp.2.in"]["value"], n["tp.2.of"]["value"]) == \
        (10, 20, 4, 13)


def test_the_map_draws_the_box_in_cyan_and_drives_in_orange(targets_run):
    text = targets_run["html"]
    maps = re.findall(r'<svg class="tpwall".*?</svg>', text, re.S)
    assert len(maps) == 2
    for svg in maps:
        assert page.GHOST in svg and page.YOU in svg
    assert maps[0].count("<circle") == 20 and maps[1].count("<circle") == 13
    assert maps[0].count('fill="none" stroke="#FF8A3D"') == 1  # the drive too close to call is hollow


def test_page_two_has_the_detail_and_untested_gaps(targets_run):
    p2 = _visible(targets_run["html"][targets_run["html"].index(P2):])
    assert "Target practice: the detail" in p2
    assert "shotq’s standard box; shotq’s verdicts as they are" in p2
    assert "a box of its own" in p2 and "Untested gap:" in p2 and "could be chance" in p2
    assert "Distance from session.yaml's one target: (not each block's)" in p2


def test_report_json_holds_the_targets_as_written(targets_run):
    blocks = targets_run["data"]["practice"]["blocks"]
    assert [b["block"] for b in blocks] == ["deep", "low"]
    assert blocks[1]["target"] == {"from_forehand_wall_m": 0.5, "height_m": 1.1, "half_width_m": 0.3,
                                   "half_height_m": 0.35, "source": "targets"}


def test_a_second_run_reuses_the_block_labels(targets_run):
    r = targets_run
    code, text = _run(r["proc"], r["raw"], r["out"].parent / "again")
    assert code == 0, text
    assert (r["out"].parent / "again" / "report.html").read_text(encoding="utf-8").count("Target practice") >= 1


def _variant(tmp: Path, yaml_edit=None, rows_edit=None) -> tuple[Path, Path]:
    proc, raw = mock.write(tmp)
    if yaml_edit:
        info = yaml.safe_load((raw / "session.yaml").read_text())
        yaml_edit(info)
        (raw / "session.yaml").write_text(yaml.safe_dump(info))
    if rows_edit:
        rows = pq.read_table(proc / "hits.parquet").to_pylist()
        pq.write_table(pa.Table.from_pylist([rows_edit(r) for r in rows]), proc / "hits.parquet")
    return proc, raw


def test_a_block_with_no_target_and_one_with_no_wall_points_say_why(tmp_path):
    def no_target(info):
        info.pop("target")
        info["targets"].pop("low")

    proc, raw = _variant(tmp_path / "a", no_target)
    code, text = _run(proc, raw, tmp_path / "ra")
    assert code == 0, text
    p1 = _visible((tmp_path / "ra" / "report.html").read_text(encoding="utf-8").split(P2)[0])
    assert ("Block low Not judged: it has no targets: entry and session.yaml has no target:, so there is nothing "
            "to judge it by.") in p1
    assert "No most reliable target yet: fewer than two blocks have enough drives" in p1

    def lose_wall(r):
        if r["block"] == "low":
            r = dict(r, wall_x_m=None, wall_y_m=None, wall_unc_m=None, miss_m=None, launch_elev_deg=None,
                     launch_dir_deg=None, src_wall_point="failed", clean=False, flags="MOCK; " + mock.NO_WALL_FLAG)
        return r

    proc, raw = _variant(tmp_path / "b", rows_edit=lose_wall)
    code, text = _run(proc, raw, tmp_path / "rb")
    assert code == 0, text
    p1 = _visible((tmp_path / "rb" / "report.html").read_text(encoding="utf-8").split(P2)[0])
    assert "Not judged: no drive in this block has a front-wall point (" in p1


def test_a_session_target_is_used_for_a_block_without_its_own(tmp_path):
    proc, raw = _variant(tmp_path / "c", lambda info: info["targets"].pop("low"))
    code, text = _run(proc, raw, tmp_path / "rc")
    assert code == 0, text
    p1 = _visible((tmp_path / "rc" / "report.html").read_text(encoding="utf-8").split(P2)[0])
    assert "Block low · target the session’s target, 0.80 m from the side wall, 1.78 m high" in p1
    assert "shotq label, block low: against the session's target" in text


def test_bad_targets_stop_with_what_to_do(tmp_path):
    proc, raw = _variant(tmp_path / "d", lambda info: info["targets"]["deep"].update(height_m=9))
    code, text = _run(proc, raw, tmp_path / "rd")
    assert code == 2 and "python -m targetmode check" in text and not (tmp_path / "rd").exists()


def test_no_shotq_leaves_the_blocks_unjudged_and_says_so(tmp_path):
    proc, raw = mock.write(tmp_path / "e")
    code, text = _run(proc, raw, tmp_path / "re", "--no-shotq")
    assert code == 0, text
    p1 = _visible((tmp_path / "re" / "report.html").read_text(encoding="utf-8").split(P2)[0])
    assert "Not judged: shotq was not run (--no-shotq given)." in p1


def test_without_targets_the_report_has_no_target_practice():
    rep = build(inputs.load("mock"), "P01")
    assert "practice" not in rep and not any(k.startswith("tp.") for k in rep["numbers"])
    assert "Target practice" not in page.render(rep)
