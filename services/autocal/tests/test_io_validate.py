"""Paths autocal refuses, --real's NOT RUN and UNDECIDED paths, and the check arithmetic. Owner: aryan."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autocal import court as ct
from autocal import io as aio
from autocal import validate as va
from autocal.camera import Camera, look_at
from autocal.errors import InputError, UnsafePathError

REPO = aio.REPO


@pytest.mark.parametrize("bad", ["data/raw/sessions/x", "DATA/Raw/x", "data/processed/trials/t1",
                                 "Data/Processed/Trials/x/y.json", "docs/showcase/z", "data/processed/sessions/s"])
def test_out_paths_autocal_never_writes(bad):
    with pytest.raises(UnsafePathError):
        aio.check_out(REPO / bad)


def test_out_path_through_a_symlink_is_resolved(tmp_path):
    link = tmp_path / "sneaky"
    link.symlink_to(REPO / "data" / "raw", target_is_directory=True)  # the link lives in tmp_path; nothing is written
    with pytest.raises(UnsafePathError):
        aio.check_out(link / "out")
    assert aio.check_out(tmp_path / "fine") == (tmp_path / "fine").resolve()
    assert aio.check_out(REPO / "data" / "processed" / "frontier" / "autocal" / "x.json").name == "x.json"


def test_trials_are_never_opened(tmp_path):
    with pytest.raises(UnsafePathError):
        aio.check_read(REPO / "data" / "processed" / "trials")
    with pytest.raises(UnsafePathError):
        va.real_checks(str(REPO / "Data" / "processed" / "TRIALS" / "anything"))


def test_reports_must_be_labelled(tmp_path):
    with pytest.raises(InputError):
        aio.write_json(tmp_path / "r.json", {"x": 1})
    p = aio.write_json(tmp_path / "r.json", {"report_only": True, "label": "MOCK", "v": float("nan")})
    assert p.read_text().count("null") == 1


def _lines(capsys) -> str:
    return capsys.readouterr().out


def test_real_with_no_folder_is_not_run(capsys):
    code = va.main(["--real"])
    out = _lines(capsys)
    assert code == 3 and "NOT RUN: 0 of 0 spots compared" in out and "exit 3" in out


def test_real_with_an_empty_folder_is_not_run(tmp_path, capsys):
    code = va.main(["--real", str(tmp_path)])
    out = _lines(capsys)
    assert code == 3 and "NOT RUN" in out and "session.yaml" in out


STUB_A = np.array([3.2, 1.3, 9.5])  # spot A's tape position in court xyz
STUB_B = np.array([6.0, 1.3, 9.6])  # spot B's


def _stub_cam(C: np.ndarray) -> Camera:
    return Camera(f=1400.0, cx=959.5, cy=539.5, R=look_at(C, [3.2, 1.0, 0.0]), C=C)


def _session(tmp_path: Path, spot_b: bool = True, clips: bool = True) -> Path:
    d = tmp_path / "2026-12-08-court"
    (d / "phone").mkdir(parents=True)
    raw = {"session": "t", "hand": "right", "tape_unc_m": 0.05,
           "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
           "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
           "pilot": {"recordings": {1: "IMG_1.MOV", 2: "IMG_2.MOV"}}}
    if spot_b:
        raw["pilot"]["spot_b"] = {"from_front_wall_m": 9.6, "from_forehand_wall_m": 0.4, "height_m": 1.3}
    (d / "session.yaml").write_text(yaml.safe_dump(raw))
    px = _stub_cam(STUB_A).project(ct.wall_points()) + 1.0  # hand clicks 1.4 px from where the stub puts them
    eye = {"wall_px": {"A": {n: px[i].tolist() for i, n in enumerate(ct.FOUR_WALL_POINTS)}}}
    (d / "pilot_eye.yaml").write_text(yaml.safe_dump(eye))
    if clips:
        import cv2

        for name in ("IMG_1.mp4", "IMG_2.mp4"):
            w = cv2.VideoWriter(str(d / "phone" / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
            for i in range(4):
                w.write(np.full((180, 320, 3), 120 + i, np.uint8))
            w.release()
    return d


def _stub(found: bool, offset_m: float = 0.02):
    """A solver stand-in that puts the lens offset_m across from each spot's tape position, A then B."""
    calls = []

    def solve(frames, fov):
        assert frames and frames[0].ndim == 2  # grey frames from measure/wall_point.py
        C = (STUB_A if not calls else STUB_B) + np.array([offset_m, 0.0, 0.0])
        calls.append(1)
        cam = _stub_cam(C)
        px = cam.project(ct.wall_points())
        wall = {n: {"px": px[i].tolist(), "sd_px": [0.5, 0.5], "in_frame": True}
                for i, n in enumerate(ct.FOUR_WALL_POINTS)}
        return SimpleNamespace(found=found, why="found" if found else "not found: stub", cam=cam,
                               position_sd_m=np.array([0.02, 0.02, 0.03]), wall_px=wall)
    return solve


def test_real_with_no_clips_is_not_run_and_counts_spots(tmp_path):
    checks, code = va.real_checks(str(_session(tmp_path, clips=False)))
    assert code == 3
    assert checks[0].status == va.NOT_RUN and "0 of 2 spots" in checks[0].value
    assert not any(ch.isdigit() for ch in checks[0].value.replace("0 of 2", ""))  # no error figure in a NOT RUN row


def test_real_with_one_spot_is_undecided(tmp_path):
    checks, code = va.real_checks(str(_session(tmp_path, spot_b=False)), solver=_stub(True))
    assert code == 3 and checks[0].status == va.UNDECIDED and "1 of 1" in checks[0].value


def test_real_compares_in_cm_and_px_and_can_fail(tmp_path):
    d = _session(tmp_path)
    checks, code = va.real_checks(str(d), solver=_stub(True, 0.02))
    assert checks[0].status == va.PASS and checks[1].status == va.PASS and code == 0
    assert any("cm" in line for line in checks[0].lines) and "PREDICTED" in checks[0].lines[0]
    assert any("px from the MEASURED hand click" in line for line in checks[1].lines)
    bad, code_bad = va.real_checks(str(d), solver=_stub(True, 1.5))
    assert bad[0].status == va.FAIL and code_bad == 1
    none, code_none = va.real_checks(str(d), solver=_stub(False))
    assert code_none == 3 and none[0].status == va.NOT_RUN


def _run(found: bool, err: float, sd: float = 0.02, wall: float = 1.0) -> dict:
    e = [err, -err, 0.5 * err]
    return {"found": found, "err": e, "sd": [sd, sd, sd], "err_m": abs(err), "wall_err_px": [wall] * 4,
            "wall_z": [0.5] * 8, "kind": "normal", "lines_in_view": 9, "mirror": False, "seconds": 1.0}


def test_not_found_counts_as_infinite_and_wrong_answers_fail():
    runs = [_run(True, 0.01), _run(False, 0.0), _run(False, 0.0)]
    runs[1]["wall_err_px"] = [float("inf")] * 4
    runs[2]["wall_err_px"] = [float("inf")] * 4
    assert va.check_a1(runs).status == va.FAIL  # two of three refused: the median is infinite
    assert va.check_a3(runs).status == va.FAIL
    assert va.check_a1([_run(True, 0.05)] * 3).status == va.PASS
    hard = [dict(_run(True, 0.6), kind=k) for k in va.synth.HARD_KINDS[:1]] + [_run(False, 0.0)]
    assert va.check_a5(hard).status == va.FAIL and va.check_a5([_run(False, 0.0)]).status == va.PASS
    rng = np.random.default_rng(0)
    honest = [dict(_run(True, 0.0), err=(0.02 * rng.standard_normal(3)).tolist()) for _ in range(40)]
    assert va.check_a4(honest).status == va.PASS
    proud = [dict(_run(True, 0.0), err=(0.06 * rng.standard_normal(3)).tolist()) for _ in range(40)]
    assert va.check_a4(proud).status == va.FAIL
    assert va.exit_code([va.Check("x", "", "", "", va.NOT_RUN)], real=True) == 3
    assert va.exit_code([va.Check("x", "", "", "", va.FAIL)], real=True) == 1


def test_place_cli_writes_only_to_out_and_labels_mock(tmp_path, capsys):
    import cv2

    from autocal import place as pl
    from autocal import render as rd

    C = np.array([3.0, 1.3, 9.5])
    cam = Camera(f=700.0, cx=479.5, cy=269.5, R=look_at(C, [3.0, 1.0, 3.0]), C=C, width=960, height=540)
    frame = tmp_path / "frame.png"
    cv2.imwrite(str(frame), rd.render(cam, rd.Look(), seed=1))
    out = tmp_path / "out"
    code = pl.main(["--image", str(frame), "--fov", "68.9", "--mock", "--out", str(out)])
    assert code in (0, 3)
    assert sorted(p.name for p in out.iterdir()) == ["suggested.json", "suggested.yaml"]
    rep = __import__("json").loads((out / "suggested.json").read_text())
    assert rep["report_only"] is True and rep["label"] == "MOCK"
    assert pl.main(["--image", str(frame), "--out", str(REPO / "data" / "raw" / "x")]) == 2
    capsys.readouterr()
