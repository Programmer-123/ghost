"""Tests for --bounce-calibration: the contract check, the scaling maths, label caps, the CLI. Owner: aryan."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from shotq import calibration as cb
from shotq import mock
from shotq import outcomes as oc
from shotq import rule as ru
from shotq import validate as va
from shotq.__main__ import main
from shotq.tests.test_io_cli import _real, _session

SESSIONS = {mock.SESSION, "sess"}


def good(**over) -> dict:
    """A calibration.json in the fixed contract bounce-calibration-v1 (numbers made up)."""
    data = {"schema": "bounce-calibration-v1", "session": mock.SESSION, "made_by": "bounce.courttest",
            "report_only": True, "created_utc": "2026-12-14T10:00:00Z", "label": "MEASURED", "n_visible": 24,
            "n_found": 20, "n_scored": 18, "image_scale": {"along": 1.5, "across": 2.0},
            "map_scale": {"along": 3.0, "across": 1.0}, "coverage_before": {"A": 0.61, "B": 0.5},
            "coverage_after": {"A": 0.94, "B": 1.0}, "bars": {"A_coverage": 0.90, "A_found": 0.70, "B_coverage": 0.90},
            "verdict": {"A": "FAIL", "B": "FAIL"}, "note": "scales from at most 18 hits of one session"}
    data.update(over)
    return data


def cal(**over) -> cb.Calibration:
    return cb.check(good(**over), SESSIONS)


# ---- the contract -------------------------------------------------------------------------------------------------

def test_a_good_file_keeps_the_contract():
    c = cal()
    assert c.session == mock.SESSION and c.label == "MEASURED" and c.n_scored == 18
    assert c.image_scale == (2.0, 1.5) and c.map_scale == (1.0, 3.0)  # (across, along)
    assert c.fields["verdict"] == {"A": "FAIL", "B": "FAIL"}
    assert cal(map_scale=None).map_scale is None
    assert cal(image_scale={"along": 1, "across": 1.0}).image_scale == (1.0, 1.0)  # 1.0 is allowed (no change)


@pytest.mark.parametrize("over, words", [
    ({"schema": "bounce-calibration-v2"}, "schema"),
    ({"session": "another-session"}, "for session 'another-session'"),
    ({"made_by": "someone"}, "made_by"),
    ({"report_only": False}, "report_only"),
    ({"label": "GUESSED"}, "label"),
    ({"image_scale": {"along": 0.8, "across": 1.2}}, "below 1.0"),
    ({"map_scale": {"along": 1.2, "across": 0.99}}, "below 1.0"),
    ({"image_scale": {"along": float("nan"), "across": 1.2}}, "not a finite number"),
    ({"map_scale": {"along": 1.2, "across": float("inf")}}, "not a finite number"),
    ({"image_scale": {"along": True, "across": 1.2}}, "not a finite number"),
    ({"image_scale": {"along": "2", "across": 1.2}}, "not a finite number"),
    ({"image_scale": {"along": 1.2}}, "image_scale.across"),
    ({"image_scale": None}, "image_scale"),
    ({"n_scored": 0, "n_found": 0}, "n_scored is 0"),
    ({"n_scored": 30}, "do not add up"),
    ({"n_scored": 2.5}, "not a count"),
    ({"verdict": {"A": "NOT RUN", "B": "NOT RUN"}}, "Metric A did not run"),
    ({"verdict": {"A": "OK", "B": "PASS"}}, "verdict.A"),
])
def test_a_file_that_breaks_the_contract_is_refused_in_plain_words(over, words):
    with pytest.raises(cb.CalibrationError, match="bounce calibration refused") as e:
        cal(**over)
    assert words in str(e.value)


def test_a_missing_key_or_not_an_object_is_refused():
    data = good()
    del data["note"]
    with pytest.raises(cb.CalibrationError, match="has no note"):
        cb.check(data, SESSIONS)
    with pytest.raises(cb.CalibrationError, match="not a JSON object"):
        cb.check([good()], SESSIONS)


# ---- the scaling maths --------------------------------------------------------------------------------------------

PARTS = {"fit": [1.0, 2.0], "time": [0.0, 1.0], "registration": [0.5, 0.5], "map": [2.0, 10.0],
         "time_band": [0.0, 0.3], "time_floor": [0.0, 1.0]}  # cm, [across, along]; the last two are not parts
STATED = (round(2.5 * math.sqrt(1 + 0 + 0.25 + 4) / 100, 3), round(2.5 * math.sqrt(4 + 1 + 0.25 + 100) / 100, 3))


def test_scales_apply_per_part_and_per_axis_then_2_5_sd_in_quadrature():
    w = cb.widen(*STATED, PARTS, cal())  # image across 2, along 1.5; map across 1, along 3
    assert w.how == cb.FROM_PARTS and (w.stated_x_m, w.stated_y_m) == STATED
    assert w.unc_x_m == pytest.approx(2.5 * math.sqrt((2 * 1.0) ** 2 + 0 + (2 * 0.5) ** 2 + (1 * 2.0) ** 2) / 100)
    assert w.unc_y_m == pytest.approx(2.5 * math.sqrt((1.5 * 2) ** 2 + (1.5 * 1) ** 2 + (1.5 * 0.5) ** 2
                                                      + (3 * 10) ** 2) / 100)
    assert w.unc_x_m == pytest.approx(0.075)


def test_a_null_map_scale_leaves_the_map_part_as_stated():
    w = cb.widen(*STATED, PARTS, cal(map_scale=None))
    assert w.unc_y_m == pytest.approx(2.5 * math.sqrt(3.0 ** 2 + 1.5 ** 2 + 0.75 ** 2 + 10.0 ** 2) / 100)
    assert cb.describe(cal(map_scale=None), [w])["map_note"].startswith("map_scale is null")


def test_an_old_file_without_the_registration_part_still_adds_up():
    parts = {"fit": [1.0, 2.0], "time": [0.0, 1.0], "map": [2.0, 10.0]}
    w = cb.widen(2.5 * math.sqrt(5) / 100, 2.5 * math.sqrt(105) / 100, parts, cal())
    assert w.how == cb.FROM_PARTS
    assert w.unc_x_m == pytest.approx(2.5 * math.sqrt(4 + 0 + 4) / 100)


@pytest.mark.parametrize("parts, why", [
    (None, "no parts_cm"), ({}, "no parts_cm"), ({"time_band": [0, 1], "time_floor": [0, 1]}, "no parts_cm"),
    ({"fit": [1.0, float("nan")], "map": [2.0, 10.0]}, "parts_cm fit"),
    ({"fit": [-1.0, 2.0], "map": [2.0, 10.0]}, "parts_cm fit"), ({"fit": [1.0]}, "parts_cm fit"),
    ({"map": [2.0, 10.0]}, "no fit, time or registration"),
])
def test_without_usable_parts_the_stated_unc_is_scaled_by_the_largest_scale_and_says_so(parts, why):
    w = cb.widen(*STATED, parts, cal())
    assert w.how == cb.LARGEST and why in w.why and "largest scale" in w.why
    assert (w.unc_x_m, w.unc_y_m) == pytest.approx((STATED[0] * 2.0, STATED[1] * 3.0))  # max(image, map) per axis
    w = cb.widen(*STATED, parts, cal(map_scale=None))
    assert (w.unc_x_m, w.unc_y_m) == pytest.approx((STATED[0] * 2.0, STATED[1] * 1.5))
    assert "warning" in cb.describe(cal(), [w])


def test_parts_that_do_not_give_back_the_stated_unc_are_not_trusted():
    w = cb.widen(STATED[0] * 2, STATED[1], PARTS, cal())
    assert w.how == cb.LARGEST and "not the stated" in w.why
    assert w.unc_x_m == pytest.approx(STATED[0] * 4.0)


def test_an_unusable_stated_unc_is_left_alone_so_the_rule_still_leaves_it_unlabelled():
    for ux, uy in ((None, 0.1), (0.0, 0.1), (0.05, float("nan")), (-0.1, 0.1)):
        w = cb.widen(ux, uy, PARTS, cal())
        assert w.how == cb.NOT_APPLIED
        assert w.unc_x_m == ru.finite(ux) and w.unc_y_m == ru.finite(uy)


def test_a_calibration_never_shrinks_an_uncertainty():
    rng = np.random.default_rng(0)
    for i in range(400):
        p = {k: [round(float(v), 2) for v in rng.uniform(0.0, 12.0, 2)] for k in cb.PARTS}
        sd = [math.sqrt(sum(v[a] ** 2 for v in p.values())) for a in (0, 1)]
        stated = [round(2.5 * s / 100 + rng.uniform(-0.002, 0.002), 3) for s in sd]
        img = {"across": float(rng.uniform(1, 3)), "along": float(rng.uniform(1, 3))}
        mp = None if i % 3 == 0 else {"across": float(rng.uniform(1, 3)), "along": float(rng.uniform(1, 3))}
        for parts in (p, None):
            w = cb.widen(stated[0], stated[1], parts, cal(image_scale=img, map_scale=mp))
            if min(stated) > 0:
                assert w.unc_x_m >= stated[0] and w.unc_y_m >= stated[1], (i, w)
    w = cb.widen(*STATED, PARTS, cal(image_scale={"along": 1.0, "across": 1.0}, map_scale=None))
    assert w.unc_x_m >= STATED[0] and w.unc_y_m >= STATED[1]
    assert w.unc_x_m - STATED[0] < 0.001 and w.unc_y_m - STATED[1] < 0.001  # at scale 1: bounce's rounding only


# ---- labels -------------------------------------------------------------------------------------------------------

def test_a_predicted_or_mock_calibration_caps_every_bounce_label_that_uses_it():
    m = _real(mock.make(2, 20, 2))
    eye = {"wall_px": {"A": {"tin_left": [100, 800], "tin_right": [1800, 800], "service_left": [110, 500],
                             "service_right": [1790, 500]}}}
    for label, expect in (("MEASURED", "MEASURED"), ("PREDICTED", "PREDICTED"), ("MOCK", "MOCK")):
        outs, infos, note = oc.build(m["session"], m["rows"], m["bounces"], eye, False, wall_hand_clicked=True,
                                     calibration=cal(label=label))
        found = [o for o in outs if o.bounce_x_m is not None]
        assert found and {o.bounce_label for o in found} == {expect}
        assert {o.wall_label for o in outs if o.wall_x_m is not None} == {"MEASURED"}  # the wall is not touched
        full = {ru.label_shot(o, m["target"], "full").data_label for o in found}
        wall = {ru.label_shot(o, m["target"], "wall").data_label for o in found}
        assert full == {expect} and wall == {"MEASURED"}
        assert note["bounce_calibration"]["label"] == label


def test_build_widens_each_found_bounce_from_its_parts_and_records_how():
    m = mock.make(5, 40, 2)
    plain, _, _ = oc.build(m["session"], m["rows"], m["bounces"], {}, True)
    outs, infos, note = oc.build(m["session"], m["rows"], m["bounces"], {}, True, calibration=cal(label="MOCK"))
    for o0, o, inf in zip(plain, outs, infos):
        if o0.bounce_x_m is None:
            assert inf.bounce_calibration is None and o.bounce_unc_x_m is None
            continue
        assert inf.bounce_calibration["how"] == cb.FROM_PARTS
        assert o.bounce_unc_x_m > o0.bounce_unc_x_m and o.bounce_unc_y_m > o0.bounce_unc_y_m
        assert inf.bounce_calibration["stated_unc_m"] == [o0.bounce_unc_x_m, o0.bounce_unc_y_m]
        assert (o.bounce_x_m, o.bounce_y_m) == (o0.bounce_x_m, o0.bounce_y_m)  # never moves a bounce
    n = note["bounce_calibration"]["bounces"]
    assert n["from_parts_cm"] == sum(o.bounce_x_m is not None for o in outs) and n["by_largest_scale"] == 0
    with pytest.raises(oc.OutcomeError, match="needs a bounces.json"):
        oc.build(m["session"], m["rows"], None, {}, True, calibration=cal())


def test_mock_parts_give_back_the_mock_stated_unc():
    for ux, uy in ((0.03, 0.05), (0.1, 0.25), (0.0613, 0.1771)):
        p = mock.parts_cm(ux, uy)
        assert set(p) == set(cb.PARTS)
        w = cb.widen(ux, uy, p, cal(image_scale={"along": 1.0, "across": 1.0}, map_scale=None))
        assert w.how == cb.FROM_PARTS


# ---- the command line ---------------------------------------------------------------------------------------------

def _cal_file(tmp: Path, data: dict | None = None, name: str = "calibration.json") -> Path:
    p = tmp / name
    p.write_text(json.dumps(good() if data is None else data), encoding="utf-8")
    return p


def test_label_with_a_calibration_records_it_and_widens_the_bounces(tmp_path, capsys):
    folder, hits, bj = _session(tmp_path, mock.make(1, 30, 2))
    cf = _cal_file(tmp_path, good(label="MOCK"))
    out = tmp_path / "out"
    args = ["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj)]
    assert main(args + ["--bounce-calibration", str(cf), "--out", str(out)]) == 0
    rep = json.loads((out / "labels.json").read_text())
    assert rep["inputs"]["bounce_calibration"] == str(cf)
    used = rep["labels_how"]["bounce_calibration"]
    assert used["source"] == str(cf) and used["image_scale"] == {"across": 2.0, "along": 1.5}
    assert used["contract_fields"]["schema"] == "bounce-calibration-v1" and used["used_by_the_rule"] is True
    found = [s for s in rep["shots"] if s["outcome"]["bounce_x_m"] is not None]
    assert found and all(s["bounce_unc_calibration"]["how"] == cb.FROM_PARTS for s in found)
    assert all(s["outcome"]["bounce_unc_y_m"] >= s["bounce_unc_calibration"]["stated_unc_m"][1] for s in found)
    assert "Bounce calibration" in (out / "labels.md").read_text()
    assert "bounce unc widened by" in capsys.readouterr().out
    out2 = tmp_path / "out2"
    assert main(args + ["--out", str(out2)]) == 0
    rep2 = json.loads((out2 / "labels.json").read_text())
    assert rep2["labels_how"]["bounce_calibration"] is None and rep2["inputs"]["bounce_calibration"] is None
    assert "No bounce calibration" in (out2 / "labels.md").read_text()
    assert rep["counts"]["uncertain"] >= rep2["counts"]["uncertain"]  # wider uncertainties call fewer shots


@pytest.mark.parametrize("data, words", [
    (good(session="2026-12-11-data1-back"), "for session"), (good(schema="v0"), "schema"),
    (good(image_scale={"along": 0.9, "across": 1.0}), "below 1.0"),
    (good(map_scale={"along": float("nan"), "across": 1.0}), "not a finite number"),
])
def test_label_refuses_a_bad_calibration_with_exit_2_and_writes_nothing(tmp_path, capsys, data, words):
    folder, hits, bj = _session(tmp_path, mock.make(1, 12, 2))
    cf = _cal_file(tmp_path, data)  # json writes a NaN as NaN, and reads it back as a float nan
    out = tmp_path / "out"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                 "--bounce-calibration", str(cf), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "bounce calibration refused" in err and words in err
    assert not (out / "labels.json").exists()


def test_a_calibration_needs_bounces_and_a_readable_file(tmp_path, capsys):
    folder, hits, bj = _session(tmp_path, mock.make(1, 12, 2))
    cf = _cal_file(tmp_path)
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounce-calibration", str(cf),
                 "--out", str(tmp_path / "o1")]) == 2
    assert "needs --bounces" in capsys.readouterr().err
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                 "--bounce-calibration", str(tmp_path / "broken.json"), "--out", str(tmp_path / "o2")]) == 2
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                 "--bounce-calibration", str(tmp_path / "missing.json"), "--out", str(tmp_path / "o3")]) == 2


def test_the_wall_rule_records_a_calibration_that_no_label_uses(tmp_path):
    folder, hits, bj = _session(tmp_path, mock.make(1, 12, 2))
    out = tmp_path / "out"
    assert main(["label", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj), "--rule", "wall",
                 "--bounce-calibration", str(_cal_file(tmp_path)), "--out", str(out)]) == 0
    used = json.loads((out / "labels.json").read_text())["labels_how"]["bounce_calibration"]
    assert used["used_by_the_rule"] is False and "no label uses it" in used["unused_note"]


def test_validate_real_reports_the_calibration(tmp_path, capsys):
    folder, hits, bj = _session(tmp_path, mock.make(1, 30, 2))
    cf = _cal_file(tmp_path)
    rows = {r["id"]: r for r in va.real(folder, hits, bj, False, bounce_calibration=cf)}
    assert rows["Q4"]["value"][0] == str(cf) and rows["Q4"]["value"][2] == {"across": 2.0, "along": 1.5}
    assert va.main(["--real", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                    "--bounce-calibration", str(cf)]) == 0
    assert va.main(["--real", "--session", str(folder), "--hits", str(hits), "--bounces", str(bj),
                    "--bounce-calibration", str(_cal_file(tmp_path, good(session="x"), "c2.json"))]) == 2
    assert {r["id"]: r for r in va.real(folder, hits, bj, False)}["Q4"]["value"] is None
