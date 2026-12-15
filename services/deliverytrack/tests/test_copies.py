"""What deliverytrack copies, read as text: rallytrack's modules (never imported, rallytrack's own test forbids it)
and bowltarget's pitch (never imported either). A change there that is not made here fails this test. Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from deliverytrack import link as lk
from deliverytrack import pitch as pt

SERVICES = Path(__file__).resolve().parents[2]
RALLY = SERVICES / "rallytrack"
OURS = SERVICES / "deliverytrack"

# Copied unchanged, apart from docstrings and the package's own name in messages.
COPIED = {
    "io": ("_resolved", "_inside", "check_read", "check_write", "default_out", "jsonable", "write_json", "read_yaml",
           "_uv", "session_folder", "find_file", "takes", "frame_clock", "iter_frames", "read_frame", "read_onsets",
           "read_watch", "read_sync"),
    "link": ("Piece", "Chain", "_quad", "_Index", "_grow", "split_kinks", "_seed_ok", "pieces", "meet", "chains"),
    "events": ("speed_of_sound", "Switches", "Clock", "clock_prior", "coarse_offset", "fit_clock", "_arrival_sd",
               "match_onsets", "WatchInfo", "watch_contacts"),
    "fit": ("_q_rows", "_huber_rows", "_drag_h", "Start", "_bounce_ls", "start_bounce", "start_flight",
            "lift_from_acc"),
    "detect": ("Rates", "rates", "background", "row_noise", "Found", "detect", "court_ball_px", "px_per_m",
               "blob_width", "blob_sd"),
    "camera": ("rodrigues", "focal_from_hfov", "Camera", "homography", "_jacobian", "plane_point_jacobian",
               "metres_per_px"),
    "flight": ("accel", "Batch", "integrate", "lift_off", "contact_bias"),
    "uncert": ("sigma_c", "total", "inflate", "inside_ellipse"),
    "core": ("InputError", "session_seed", "family_base"),
}


def _defs(path: Path) -> dict[str, str]:
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:] or [ast.Pass()]
        node = type(node)(**{**{f: getattr(node, f) for f in node._fields}, "body": body})
        out[node.name] = ast.dump(node).replace("rallytrack", "deliverytrack").replace("RallyError", "DeliveryError")
    return out


@pytest.mark.parametrize("mod", sorted(COPIED))
def test_the_copies_match_rallytrack_s_text(mod):
    theirs, ours = _defs(RALLY / f"{mod}.py"), _defs(OURS / f"{mod}.py")
    for name in COPIED[mod]:
        assert name in theirs and ours[name] == theirs[name], f"{mod}.{name} differs from rallytrack's"
    head = (OURS / f"{mod}.py").read_text(encoding="utf-8").split('"""')[1]
    assert "rallytrack" in head, f"{mod}.py does not name the file it copies"


def _assigned(path: Path) -> dict[str, ast.expr]:
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            out[node.target.id] = node.value
    return out


def test_the_link_gates_differ_from_rallytrack_s_only_in_the_shortest_piece():
    node = _assigned(RALLY / "link.py")["GATES"]
    theirs = eval(compile(ast.Expression(node), "rallytrack/link.py", "eval"), {"__builtins__": {}})  # numbers only
    assert set(theirs) == set(lk.GATES)
    assert {k for k in theirs if theirs[k] != lk.GATES[k]} == {"min_samples_s"}
    assert lk.GATES["min_samples_s"] == pytest.approx(4 / 60)


def test_the_pitch_agrees_with_bowltarget_s_text():
    """Read, not imported: bowltarget's pitch.py must still say what pitch.py here says."""
    theirs = _assigned(SERVICES / "bowltarget" / "pitch.py")
    ours = _assigned(OURS / "pitch.py")
    for name in ("PITCH_LENGTH_M", "PITCH_HALF_WIDTH_M", "POPPING_M", "RETURN_HALF_M", "CREASE_MARK_HALF_M",
                 "WICKET_HALF_M", "STUMP_X_M", "BALL_RADIUS_M", "RELEASE_Y_M", "ARMS", "SIDES", "BATTERS",
                 "RELEASE_X_M", "MARKS_M"):
        assert ast.literal_eval(theirs[name]) == getattr(pt, name), name
    for name in ("BOWLER_POPPING_Y_M", "POINTS"):
        assert ast.dump(theirs[name]) == ast.dump(ours[name]), name
    text = (SERVICES / "bowltarget" / "pitch.py").read_text(encoding="utf-8")
    assert 'POINTS[f"mark_{_d:.0f}m_left"] = (-RETURN_HALF_M, _d)' in text
    lengths = ast.literal_eval(_assigned(SERVICES / "bowltarget" / "targets.py")["LENGTHS"])
    assert tuple(lengths["good"]) == (pt.GOOD_FROM_M, pt.GOOD_TO_M) == (6.0, 8.0)
    assert pt.POINTS["bowl_pop_left"] == (-1.32, pytest.approx(18.90)) and len(pt.MARK_POINTS) == 8
