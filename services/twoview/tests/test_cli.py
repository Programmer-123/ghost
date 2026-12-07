"""The three commands end to end: place, validate --synthetic and validate --real on a MOCK session. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from twoview import place, validate
from twoview.errors import InputError
from twoview.io import read_detections, read_session, read_tie, write_json


def test_place_prints_the_rule_the_table_and_one_recommendation(tmp_path, capsys):
    out_json = tmp_path / "place.json"
    code = place.main(["--zone", "corner, backhand", "--heights", "1.0", "--at", "4.4,0.3,1.2", "--json",
                       str(out_json)])
    out = capsys.readouterr().out
    assert code == 0
    for text in ("REPORT ONLY", "PREDICTED", "ASSUMED", "HOW POSITIONS ARE RANKED", "ranked by MARGIN",
                 "RECOMMENDATION (row 1 of the table)", "needs a tripod or a high stool", "the nearest part is",
                 "1/240 s (stock Camera, ASSUMED)", "1/1000 s (GhostCapture, the plan)", "MEASURED",
                 "Mis-hits (reported, not in the margin)", "POSITIONS YOU ASKED ABOUT (--at)"):
        assert text in out, text
    assert "Nothing is MEASURED" in out and chr(0x2014) not in out  # no long dashes in what aryan reads
    d = json.loads(out_json.read_text())
    assert d["report_only"] is True and d["recommended"]["zone"] == "front corner, backhand side"
    assert d["recommended"]["margin"] == pytest.approx(min(d["recommended"]["ratios"].values()))
    stock = d["shutter_and_frame_rate"]["240 fps, 1/240 s (stock Camera, ASSUMED)"]
    plan = d["shutter_and_frame_rate"]["240 fps, 1/1000 s (GhostCapture, the plan)"]
    assert stock["blur_px"]["racket_tip"] > 4 * plan["blur_px"]["racket_tip"]
    asked = d["asked"][0]  # 2.0 m from the backhand side wall: pulled drives pass nearer than at the corner
    assert asked["from_backhand_wall_m"] == pytest.approx(2.0) and asked["height_m"] == pytest.approx(1.2)
    corner_pull, asked_pull = d["recommended"]["mishit_clear_m"]["pull"], asked["mishit_clear_m"]["pull"]
    assert set(asked_pull) == {"10", "15", "20", "25", "30"} and corner_pull["20"] > asked_pull["20"] > 0.5


def test_place_refuses_bad_input_in_plain_words(capsys):
    assert place.main(["--spot", "1.0,5.0"]) == 2
    assert "three numbers" in capsys.readouterr().err
    assert place.main(["--zone", "ceiling"]) == 2
    assert "no zone holds" in capsys.readouterr().err
    assert place.shutter_value("1/240") == pytest.approx(1 / 240)


def test_validate_synthetic_prints_one_line_per_check_and_writes_json(tmp_path, capsys):
    out_json = tmp_path / "checks.json"
    code = validate.main(["--synthetic", "--only", "T9,T11", "--scale", "0.2", "--json", str(out_json)])
    out = capsys.readouterr().out
    assert code == 0 and "PARTIAL RUN" in out and "T9  | PASS" in out and "T11 | PASS" in out
    d = json.loads(out_json.read_text())
    assert d["report_only"] is True and d["failed"] == [] and {c["id"] for c in d["checks"]} >= {"T9", "T11", "T12"}
    assert all(c["label"] in ("MOCK", "NOT BUILT") for c in d["checks"])
    assert validate.main(["--synthetic", "--only", "T99"]) == 2
    assert set(validate.SCALED) <= set(validate.CHECKS)


def test_validate_real_runs_on_a_mock_session(tmp_path, capsys):
    made = validate.write_mock_session(tmp_path / "mock", n_swings=10, seed=1)
    det = read_detections(made["second"])
    assert det.label == "MOCK" and det.fps == 240.0 and len(det.swings) == 10 and len(det.clicks) >= 6
    assert det.lens_position is not None and np.isnan(det.swings[0]["tracks"]["ball"]).any()
    assert read_session(made["session"]).hand == "R"
    args = ["--real", str(made["phone"]), str(made["second"]), "--session-yaml", str(made["session"])]
    code = validate.main(args + ["--tie-json", str(made["tie"]), "--json", str(tmp_path / "real.json")])
    out = capsys.readouterr().out
    assert code == 0 and "R2 " in out and "PRE-REGISTERED" in out and "REPORT ONLY" in out
    rows = {c["id"]: c for c in json.loads((tmp_path / "real.json").read_text())["checks"]}
    assert rows["R2"]["status"] == "PASS" and rows["R2"]["numbers"]["spread_ms"] <= 1.0
    assert rows["R3"]["status"] == "PASS" and rows["R1.b"]["label"] == "MOCK"
    code = validate.main(args + ["--offset-s", "37.2512", "--drift-ppm", "12"])  # the tie as plain numbers
    assert code == 0 and "--offset-s and --drift-ppm" in capsys.readouterr().out
    assert validate.main(args) == 2 and "first tie" in capsys.readouterr().err


def test_readers_say_what_is_wrong(tmp_path):
    with pytest.raises(InputError, match="could not read"):
        read_detections(tmp_path / "nothing")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "detections.json").write_text('{"camera": {"width": 1920}}')
    with pytest.raises(InputError, match="width, height and fps"):
        read_detections(tmp_path / "bad")
    tie = tmp_path / "tie.json"
    tie.write_text(json.dumps({"pairs": [{"offset_s": 4.5, "drift_ppm": -8.0, "offset_mid_unc_ms": 1.5,
                                          "sound_travel_taken_out": False}]}))
    (a, b), sd, note = read_tie(tie)
    assert a == 4.5 and b == pytest.approx(1 - 8e-6) and sd > 0.005 and "sound travel left in" in note
    assert read_tie(None, 1.0, 20.0, 2.5) == ((1.0, pytest.approx(1 + 2e-5)), 0.0025, "--offset-s and --drift-ppm")
    two = [{"main": "GC_1_B02.wav", "second": "GC_1_PAD02.wav", "offset_s": 2.0, "sound_travel_taken_out": True},
           {"main": "GC_2_B03.wav", "second": "GC_2_PAD03.wav", "offset_s": 3.0, "sound_travel_taken_out": True}]
    tie.write_text(json.dumps({"pairs": two}))
    assert read_tie(tie)[0][0] == 3.0 and read_tie(tie, block="B02")[0][0] == 2.0  # the last pair, or the one named
    assert "GC_1_B02.wav with GC_1_PAD02.wav" in read_tie(tie, block="PAD02")[2]
    with pytest.raises(InputError, match="must name exactly one"):
        read_tie(tie, block="GC_")
    tie.write_text("{}")
    with pytest.raises(InputError, match="secondcam.hometest"):
        read_tie(tie)
    p = write_json(tmp_path / "deep" / "x.json", {"value": np.float64(1.5), "arr": np.arange(3)})
    assert json.loads(p.read_text()) == {"report_only": True, "value": 1.5, "arr": [0, 1, 2]}
