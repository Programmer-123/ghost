"""Target practice with shot types, end to end through report session. Owner: aryan.

MOCK throughout: targetmode/shotmock.py's five-block session (straight drive, cross-court drive, drop, boast, lob)
with the centre back-wall camera spot, made-up rows and a made-up bounces.json, all flagged MOCK. shotq and
placement run for real, each in its own process. test_practice.py keeps the session without shot types exactly
as it was.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest
import yaml

from report import check, page
from report.__main__ import main
from report.ledger import LABELS
from targetmode import shotmock

P2 = '<div class="sheet p2"'


def _visible(html_text: str) -> str:
    text = re.sub(r"\s+", " ", check.visible_text(html_text))
    return re.sub(r"\( ", "(", re.sub(r" ([.,:;)])", r"\1", text))


def _run(proc: Path, raw: Path, out: Path, *extra: str) -> tuple[int, str]:
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        code = main(["session", str(proc), "--player", "P00", "--raw", str(raw), "--out", str(out), *extra])
    return code, buf.getvalue() + err.getvalue()


def _pages(out: Path) -> tuple[str, str, str]:
    text = (out / "report.html").read_text(encoding="utf-8")
    return text, _visible(text[:text.index(P2)]), _visible(text[text.index(P2):])


@pytest.fixture(scope="module")
def shots_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sp")
    proc, raw = shotmock.write(tmp / "data")
    out = tmp / "reports" / "sp"
    code, text = _run(proc, raw, out)
    assert code == 0, text
    html_text, p1, p2 = _pages(out)
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    return {"stdout": text, "html": html_text, "p1": p1, "p2": p2, "data": data, "out": out, "proc": proc,
            "raw": raw, "tmp": tmp}


def test_the_one_command_runs_shotq_per_block_with_bounces_and_checks_the_camera(shots_run):
    s = shots_run["stdout"]
    assert "targets: session.yaml has targets: for straight, cross, drop, boast, lob" in s
    assert "shotq label, block drop: drop: floor zone" in s
    assert "shotq label, block straight: straight drive: front-wall box and floor zone" in s
    assert ("camera coverage: the centre back-wall spot (PREDICTED, placement's model): not scored: block lob wall, "
            "block lob floor") in s
    lab = json.loads((shots_run["out"] / "shotq" / "blocks" / "03-drop" / "labels.json").read_text())
    assert lab["inputs"]["bounces"].endswith("bounces.json")


def test_page_one_says_each_shot_its_count_misses_and_insight(shots_run):
    p1 = shots_run["p1"]
    assert "Squash · Shots: straight drive, cross-court drive, drop, boast and lob" in p1
    assert "analysed, of 66 shots filmed" in p1  # not "drives": the hit table holds drops and boasts too
    assert p1.index("Target practice") < p1.index("The key improvement")
    assert ("Camera: the centre back-wall spot (camera_spot: in session.yaml). Which parts it sees is placement’s "
            "prediction, not measured.") in p1
    assert ("Block straight · straight drive · target front-wall box 0.80 m from the side wall, 1.78 m high; floor "
            "zone 0.50 m from the side wall, 7.20 m from the front wall [ ASSUMED (MOCK) ] 9 of 19 in the zone (both "
            "parts in) [ MOCK ] Misses went 4 too low on the front wall, 4 short of the floor zone (nearer the front "
            "wall), 1 nearer your forehand side wall than the box and 1 past the floor zone (deeper) (a shot that "
            "missed two ways counts in both). 1 too close to call. 3 with a part not measured, never counted.") in p1
    assert ("Your in-zone straight drives had more shoulder turn: 30.8° against 21.5° on your misses [ MOCK ]. The "
            "test says this is more than chance in this block: a lead to try, not a proven cause. [ Ghost's "
            "coaching text ]") in p1
    assert ("Block cross · cross-court drive · target front-wall box 3.60 m from the side wall, 1.90 m high; floor "
            "zone 5.60 m from the side wall, 7.20 m from the front wall [ ASSUMED (MOCK) ] 6 of 14 in the zone (both "
            "parts in) [ MOCK ] Misses went 2 too low on the front wall, 2 short of the floor zone (nearer the front "
            "wall), 2 nearer your forehand side wall than the floor zone and 1 too high on the front wall. 1 too "
            "close to call.") in p1
    assert ("Too few to tell what your in-zone cross-court drives did differently: the test needs 8 in the zone and "
            "8 misses, and had 6 and 7.") in p1
    assert ("Block drop · drop · target floor zone 0.50 m from the side wall, 1.00 m from the front wall "
            "[ ASSUMED (MOCK) ] 5 of 11 in the zone [ MOCK ] Misses went 4 past the floor zone (deeper) and 1 nearer "
            "your backhand side wall than the floor zone. 1 too close to call. 1 with a part not measured, never "
            "counted.") in p1
    assert ("Block boast · boast · target front-wall box 5.40 m from the side wall, 0.90 m high; floor zone 5.60 m "
            "from the side wall, 1.80 m from the front wall [ ASSUMED (MOCK) ] 4 of 9 in the zone (both parts in) "
            "[ MOCK ] Misses went 2 too high on the front wall, 2 past the floor zone (deeper) and 1 nearer your "
            "forehand side wall than the floor zone. 1 with a part not measured, never counted. The side-wall hit is "
            "not measured: Ghost maps the front wall and the floor only.") in p1
    assert ("Block lob · lob · target front-wall box 1.00 m from the side wall, 3.60 m high; floor zone 0.60 m from "
            "the side wall, 9.00 m from the front wall [ ASSUMED (MOCK) ] Not scored: from the centre back-wall spot "
            "the camera sees 0 of 9 points of the front-wall box and 2 of 9 of the floor zone [ PREDICTED (MOCK) ]; a "
            "front-wall point or first bounce out of view is never found, so the count would lean (why, "
            "overleaf).") in p1
    assert ("Most reliable: straight drive (block straight), 9 of 19, against 5 of 11 for drop (block drop). The gap "
            "is small enough to be chance with this many shots (Fisher’s exact test). Each shot has its own target, "
            "so this compares the shots and their targets together, not your skill at each alone. [ Ghost's "
            "coaching text ]") in p1
    assert ("24 of your 53 shots hit their block’s target [ MOCK ] 26 missed a part of their target and 3 were too "
            "close to call, over the blocks judged as a whole (Target practice above).") in p1
    assert "Length: with shot types, each block’s floor zone is judged in Target practice instead" in p1
    assert "drives hit your target zone on the front wall" not in p1 and "where the ball bounced" not in p1


def test_page_two_has_each_part_the_coverage_and_the_rules(shots_run):
    p2 = shots_run["p2"]
    assert ("straight, straight drive (22 shots): front-wall box 0.40 m either side, 0.50 m above and below; floor "
            "zone 0.50 m either side, 1.00 m nearer and deeper. Each part alone: front-wall box 15 of 21 and floor "
            "zone 14 of 20 in it. Of the 3 with a part not measured, 1 missed on the part that was: not counted "
            "either way. Front-wall box: 9 of 9 of its points in view [ PREDICTED (MOCK) ], scored.") in p2
    assert ("Floor zone: 2 of 9 of its points in view [ PREDICTED (MOCK) ], not scored (most of the floor zone is "
            "out of view at the centre back-wall spot, so a first bounce there would never be found and the count "
            "would lean).") in p2
    assert ("Rules for this shot: the squash spec's forehand drive faults (fh_drive): open racket face, late racket "
            "up, dropped wrist, contact behind the front foot") in p2
    assert p2.count("Rules for this shot: no shot-specific rules yet (the squash spec covers the forehand drive "
                    "only).") == 3
    assert "A shot with a part not measured (no front-wall point, or no bounce found) is never counted" in p2
    assert "With shot types it looks only at the straight-drive blocks" in p2
    assert "its floor zone by the first bounce, both when both are set" in p2


def test_every_number_is_in_the_ledger_with_a_label(shots_run):
    text, n = shots_run["html"], shots_run["data"]["numbers"]
    assert check.unsourced(text, n) == []
    assert all(v["label"] in LABELS for v in n.values())
    for k in ("tp.1.x", "tp.1.fz", "tp.3.fx", "tp.4.hh", "tp.5.fl"):
        assert n[k]["label"] == "ASSUMED (MOCK)", k
    for k in ("tp.1.in", "tp.1.of", "tp.1.nm", "tp.1.way.floor.short", "tp.3.part.floor.in", "outcome.zone_n"):
        assert n[k]["label"] == "COUNT" and n[k]["of_label"] == "MOCK", k
    for k in ("tp.5.cov.wall.in", "tp.5.cov.floor.in", "tp.1.cov.floor.n"):
        assert n[k]["label"] == "COUNT" and n[k]["of_label"] == "PREDICTED (MOCK)", k
    assert "tp.5.in" not in n and "tp.5.part.wall.in" not in n  # never scored, so never counted
    got = {k: n[f"tp.{i}.{k2}"]["value"] for i, k in enumerate(("s", "c", "d", "b"), start=1)
           for k2 in ("in",) if f"tp.{i}.in" in n}
    assert got == {"s": 9, "c": 6, "d": 5, "b": 4}


def test_the_maps_draw_wall_and_floor_in_cyan_and_shots_in_orange(shots_run):
    text = shots_run["html"]
    walls = re.findall(r'<svg class="tpwall2".*?</svg>', text, re.S)
    floors = re.findall(r'<svg class="tpfloor".*?</svg>', text, re.S)
    assert len(walls) == 4 and len(floors) == 5  # the drop has no front-wall box
    assert [w.count("<circle") for w in walls] == [21, 14, 9, 0]
    assert [f.count("<circle") for f in floors] == [20, 14, 11, 10, 0]
    for svg in walls[:3] + floors[:4]:
        assert page.GHOST in svg and page.YOU in svg
    assert floors[0].count('fill="none" stroke="#FF8A3D"') == 1  # the bounce too close to call is hollow
    assert "stroke-dasharray" in walls[3] and "stroke-dasharray" in floors[4] and page.GHOST not in floors[4]


def test_report_json_holds_the_shot_targets_and_the_coverage(shots_run):
    tp = shots_run["data"]["practice"]
    assert [b["block"] for b in tp["blocks"]] == list(shotmock.BLOCKS)
    assert tp["blocks"][2]["target"] == {"shot": "drop", "floor": {"from_forehand_wall_m": 0.5,
                                                                   "from_front_wall_m": 1.0, "half_width_m": 0.5,
                                                                   "half_length_m": 0.7}, "source": "targets"}
    assert tp["coverage"]["label"] == "PREDICTED" and tp["coverage"]["spot"]["id"] == "centre-back-wall"
    assert set(tp["blocks"][4]["not_scored"]) == {"wall", "floor"}
    assert tp["best"]["top_name"] == "straight drive (block straight)" and not tp["best"]["beats_chance"]


def test_a_second_run_reuses_the_block_labels(shots_run):
    r = shots_run
    first = (r["out"] / "shotq" / "blocks" / "01-straight" / "labels.json").stat().st_mtime
    code, text = _run(r["proc"], r["raw"], r["out"])
    assert code == 0, text
    assert (r["out"] / "shotq" / "blocks" / "01-straight" / "labels.json").stat().st_mtime == first


def _edited(tmp: Path, edit) -> tuple[Path, Path]:
    proc, raw = shotmock.write(tmp)
    info = yaml.safe_load((raw / "session.yaml").read_text())
    edit(info)
    (raw / "session.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    return proc, raw


def test_without_a_camera_spot_every_part_is_scored_and_the_page_says_so(tmp_path):
    proc, raw = _edited(tmp_path / "a", lambda info: info.pop("camera_spot"))
    code, text = _run(proc, raw, tmp_path / "ra")
    assert code == 0, text
    assert "camera coverage: session.yaml has no camera_spot:" in text
    _, p1, _ = _pages(tmp_path / "ra")
    assert ("Ghost did not check which target parts the camera sees: session.yaml has no camera_spot:, so every "
            "part is scored.") in p1
    assert "Block lob · lob" in p1 and "Not scored" not in p1


def test_from_the_old_corner_spot_the_straight_drives_box_is_not_scored(tmp_path):
    proc, raw = _edited(tmp_path / "b", lambda info: info.update(camera_spot="backhand-corner"))
    code, text = _run(proc, raw, tmp_path / "rb")
    assert code == 0, text
    _, p1, _ = _pages(tmp_path / "rb")
    assert ("Not scored as a whole: from the old backhand-corner spot the camera sees 6 of 9 points of the "
            "front-wall box [ PREDICTED (MOCK) ]; a front-wall point out of view is never found, so the count would "
            "lean (why, overleaf). Floor zone alone: 14 of 20 in it. That part on its own, not the block’s whole "
            "target.") in p1


def test_without_bounces_a_floor_zone_is_not_scored_and_says_why(tmp_path):
    proc, raw = shotmock.write(tmp_path / "c")
    (proc / "bounces.json").unlink()
    code, text = _run(proc, raw, tmp_path / "rc")
    assert code == 0, text
    _, p1, _ = _pages(tmp_path / "rc")
    assert ("Block drop · drop · target floor zone 0.50 m from the side wall, 1.00 m from the front wall "
            "[ ASSUMED (MOCK) ] Not scored: the floor zone: no bounce tracking was run for this session (python -m "
            "bounce writes bounces.json).") in p1
    assert "Front-wall box alone: 15 of 21 in it." in p1
