"""Bounce's own commands give the same outputs as before the box count was added (on bounce's MOCK). Owner: aryan.

The box count (box.py and its modules) only adds modules, and one guarded branch in track.py for a lens that faces
back (track.faces_back), which no camera before it did. These are the outputs of main e30cc06, recorded before any
box count code was written: the command line on test_cli's rendered MOCK session, and validate's 240 fps clip 7.
They must stay exactly the same."""

from __future__ import annotations

import json

import pytest

from bounce.__main__ import main
from bounce.tests.test_cli import _session

pytest.importorskip("cv2")

BASE_BOUNCE = {
    "hit_id": "synth-001",
    "found": True,
    "why": "",
    "t_bounce_s": 0.72686,
    "frame": 44,
    "px": [
        818.7,
        439.4
    ],
    "bounce_x_m": 0.714,
    "bounce_y_m": 6.509,
    "unc_x_m": 0.033,
    "unc_y_m": 0.101,
    "parts_cm": {
        "fit": [
            0.12,
            0.42
        ],
        "time": [
            0.4,
            3.53
        ],
        "registration": [
            0.11,
            0.31
        ],
        "map": [
            1.25,
            1.91
        ],
        "time_band": [
            0.0,
            0.0
        ],
        "time_floor": [
            0.4,
            3.53
        ]
    },
    "kink_f": 3097.5,
    "rms_px": 0.5,
    "n_before": 6,
    "n_after": 6,
    "speed_in_mps": 10.29,
    "speed_out_mps": 7.22,
    "moves_per_frame_m": 0.117,
    "floor_sound": "none heard",
    "t_wall_made_s": 0.06686,
    "court_xz": [
        5.686,
        6.509
    ],
    "time_basis": "frame floor",
    "off_wall": [],
    "not_ball": [],
    "label": "MOCK"
}

BASE_COUNTS = {'hits': 1, 'found': 1, 'why_not': {}}

BASE_FLOOR_MAP = {
    'rms_px': 1.29,
    'focal_px': 754.8,
    'lens_court_xyz_m': [5.476, 1.315, 9.7],
    'n_floor_points': 7,
    'label': 'clicked floor map',
}

BASE_REPORT = (
    'bounce (MOCK, report_only: true) session 2026-12-20-bouncesynth\n'
    "floor map: 7 clicked floor points from the session's pilot_eye.yaml (rms 1.29 px, focal 754.8 px)\n"
    'floor in view from the bottom row to the front wall: z <= 7.63 m; bounce zone points in view 15/25\n'
    "one pixel in the bounce zone: along {'median': 1.76, 'max': 3.14} cm, across {'median': 0.83, "
    "'max': 3.21} cm; map sd along {'median': 2.03, 'max': 3.24} cm, across {'median': 1.47, 'max': "
    '3.51} cm\n'
    'found 1 of 1; not found: {}\n'
    '\n'
    '  synth-001: x 0.71 +/- 0.03 m from the forehand wall, y 6.51 +/- 0.10 m from the front wall, frame '
    '44, F 3097.5, floor sound: none heard\n'
)

BASE_CLIP_7_240 = {
    "hit_id": "mock-7",
    "found": True,
    "why": "",
    "t_bounce_s": 5.53913,
    "frame": 132,
    "px": [
        288.7,
        297.5
    ],
    "bounce_x_m": 4.234,
    "bounce_y_m": 5.575,
    "unc_x_m": 0.031,
    "unc_y_m": 0.047,
    "parts_cm": {
        "fit": [
            0.23,
            0.29
        ],
        "time": [
            0.18,
            1.27
        ],
        "registration": [
            0.44,
            0.52
        ],
        "map": [
            1.12,
            1.27
        ],
        "time_band": [
            0.03,
            0.22
        ],
        "time_floor": [
            0.18,
            1.27
        ]
    },
    "kink_f": 19843.7,
    "rms_px": 0.5,
    "n_before": 25,
    "n_after": 23,
    "speed_in_mps": 11.87,
    "speed_out_mps": 8.62,
    "moves_per_frame_m": 0.035,
    "floor_sound": "used as a soft prior (+1.4 frames from the video's kink)",
    "t_wall_made_s": 5.00413,
    "court_xz": [
        2.166,
        5.575
    ],
    "time_basis": "frame floor",
    "off_wall": [],
    "not_ball": []
}


def test_bounce_cli_outputs_unchanged(tmp_path):
    _, folder, hits = _session(tmp_path)
    out = tmp_path / "out"
    assert main(["--session", str(folder), "--hits", str(hits), "--out", str(out), "--no-sound"]) == 0
    rep = json.loads((out / "bounces.json").read_text())
    assert rep["label"] == "MOCK" and rep["counts"] == BASE_COUNTS
    assert rep["bounces"] == [BASE_BOUNCE]
    assert {k: rep["floor_map"][k] for k in BASE_FLOOR_MAP} == BASE_FLOOR_MAP
    assert (out / "report.txt").read_text() == BASE_REPORT


def test_bounce_validate_clip_unchanged():
    from bounce.validate import clip_result

    _, b = clip_result(7, 240.0)
    assert json.loads(json.dumps(b.row())) == BASE_CLIP_7_240
