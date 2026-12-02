"""Made-up forehand drives for the reference layer's tests and its MOCK demo. MOCK DATA: never a recording.

synthetic_swing() builds one forehand as a Swing (lib/ghost/types.ts) in the pipeline's frame: hip-centred,
y up, the player facing +z (towards the front wall), so physics.skeleton.court_axes turns it onto the court
like a real pipeline swing. Every bone keeps its length in every frame. The parameters set what the
reference layer measures (the elbow and the shoulder turn at the top of the backswing, the forearm's roll
through contact, the tempo and the body's size), so a test knows the answer it should get back.

The swing runs on one progress clock p: 0 at the start of the backswing, 1 at its top, 2 at contact and 3 at
the finish. p rises smoothly to the top, then speeds up all the way to contact (its rate peaks there, so the
hand is fastest close to contact) and slows to a stop at the finish over the same time as the forward swing. The hitting wrist's direction from the
hitting shoulder, the elbow angle, the torso's turn and the forearm's roll each follow a smooth curve through
their four values at p = 0, 1, 2 and 3. The elbow is placed by two-bone inverse kinematics, so the upper arm
and the forearm keep their lengths. The hand turns about the forearm by the roll angle, + = pronation,
measured from the elbow's hinge.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from reference.mirror import mirror_swing

FPS = 240.0
MOCK = "MOCK"

# Lengths in metres at size 1.
HIP_HALF_M = 0.15
SPINE_M = 0.50
SHOULDER_HALF_M = 0.19
UPPER_ARM_M = 0.30
FOREARM_M = 0.27
THIGH_M = 0.45
SHANK_M = 0.45
HEEL_M = 0.07
FOOT_M = 0.18
LEAN_M = 0.06

# The hitting wrist's direction from the hitting shoulder at p = 0, 1, 2, 3, in the torso's frame
# (right, up, back): low in front, up and behind at the top, low and in front at contact, across the body.
WRIST_DIRS = ((0.30, -0.60, -0.60), (0.35, 0.45, 0.80), (0.45, -0.75, -0.45), (-0.60, 0.30, -0.60))
ELBOW_POLE = (0.50, -0.70, 0.50)  # the way the elbow points: out, down and back


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rot(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
    """v turned by ang radians about the unit vector axis (right-hand rule)."""
    c, s = np.cos(ang), np.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * float(axis @ v) * (1 - c)


def _spline(keys: Any, p: float) -> np.ndarray:
    """A Catmull-Rom curve through keys[0..3] at p = 0..3, held flat outside."""
    k = np.asarray(keys, dtype=float)
    p = float(np.clip(p, 0.0, 3.0))
    i = min(int(p), 2)
    u = p - i
    p0, p1, p2, p3 = k[max(i - 1, 0)], k[i], k[i + 1], k[min(i + 2, 3)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def progress(t_rel: float, backswing_s: float, forward_s: float) -> float:
    """The progress clock p at t_rel seconds from contact (0 start, 1 top, 2 contact, 3 finish)."""
    t_top = -forward_s
    t_start = t_top - backswing_s
    if t_rel <= t_start:
        return 0.0
    if t_rel < t_top:
        u = (t_rel - t_start) / backswing_s
        return 3 * u ** 2 - 2 * u ** 3
    if t_rel < 0:
        u = (t_rel - t_top) / forward_s
        return 1.0 + u ** 3
    if t_rel < forward_s:
        u = t_rel / forward_s
        return 2.0 + 3 * u - 3 * u ** 2 + u ** 3
    return 3.0


def _elbow(S: np.ndarray, W: np.ndarray, upper: float, fore: float, pole: np.ndarray) -> np.ndarray:
    """Two-bone inverse kinematics: the elbow between shoulder S and wrist W, bent towards pole."""
    d_vec = W - S
    d = float(np.linalg.norm(d_vec))
    along = d_vec / d
    cos_a = np.clip((upper ** 2 + d ** 2 - fore ** 2) / (2 * upper * d), -1.0, 1.0)
    side = pole - float(pole @ along) * along
    side = side / np.linalg.norm(side)
    return S + upper * (cos_a * along + np.sqrt(1 - cos_a ** 2) * side)


def synthetic_swing(*, hand: str = "R", t_contact_s: float = 12.0, fps: float = FPS, before_s: float = 0.85,
                    after_s: float = 0.45, backswing_s: float = 0.45, forward_s: float = 0.30,
                    elbow_deg: tuple[float, float, float, float] = (120.0, 95.0, 150.0, 120.0),
                    turn_deg: tuple[float, float, float, float] = (15.0, 70.0, 10.0, -45.0),
                    roll_deg: tuple[float, float, float, float] = (0.0, -30.0, 20.0, 70.0),
                    size: float = 1.0, noise_m: float = 0.0, seed: int = 0, swing_id: str = "synthetic",
                    racket: bool = True) -> dict:
    """One made-up forehand drive, labelled MOCK. See the module docstring.

    elbow_deg, turn_deg and roll_deg are the inside elbow angle, the torso's turn from square to the front
    wall (+ = coiled, the hitting shoulder back) and the forearm's roll (+ = pronation) at the start of the
    backswing, its top, contact and the finish. Contact is at t_contact_s exactly, on a frame.
    """
    if hand not in ("R", "L"):
        raise ValueError("hand must be 'R' or 'L'")
    n_before, n_after = int(round(before_s * fps)), int(round(after_s * fps))
    t_rel = (np.arange(-n_before, n_after + 1)) / fps
    s = float(size)
    up = np.array([0.0, 1.0, 0.0])
    pole_t = _unit(ELBOW_POLE)
    rng = np.random.default_rng(seed)

    n = len(t_rel)
    J = np.zeros((n, 33, 3))
    tip, throat = np.zeros((n, 3)), np.zeros((n, 3))
    for i, tr in enumerate(t_rel):
        p = progress(float(tr), backswing_s, forward_s)
        tau = np.radians(float(_spline(turn_deg, p)))
        r = np.array([np.cos(tau), 0.0, np.sin(tau)])  # the shoulder line, left to right
        b = np.cross(r, up)  # backwards, away from the front wall

        def world(a: tuple[float, float, float] | np.ndarray) -> np.ndarray:
            return a[0] * r + a[1] * up + a[2] * b  # noqa: B023 - evaluated now, inside this frame

        mid_sh = np.array([0.0, SPINE_M * s, 0.0]) - LEAN_M * s * b
        J[i, 11], J[i, 12] = mid_sh - SHOULDER_HALF_M * s * r, mid_sh + SHOULDER_HALF_M * s * r
        nose = mid_sh + 0.22 * s * up - 0.09 * s * b
        J[i, 0] = nose
        for k, (dx, dy) in zip(range(1, 11), ((-1, 1), (-2, 1), (-3, 1), (1, 1), (2, 1), (3, 1),
                                               (-5, 0), (5, 0), (-1, -2), (1, -2))):
            J[i, k] = nose + 0.015 * s * (dx * r + dy * up) + 0.02 * s * b

        # The hitting arm.
        S = J[i, 12]
        e = np.radians(float(_spline(elbow_deg, p)))
        up_m, fo_m = UPPER_ARM_M * s, FOREARM_M * s
        reach = np.sqrt(up_m ** 2 + fo_m ** 2 - 2 * up_m * fo_m * np.cos(e))
        direction = _unit(world(_unit(_spline(WRIST_DIRS, p))))
        W = S + reach * direction
        E = _elbow(S, W, up_m, fo_m, world(pole_t))
        J[i, 14], J[i, 16] = E, W
        f = _unit(W - E)
        hinge = _unit(np.cross(E - S, f))
        radial = _rot(hinge, f, -np.radians(float(_spline(roll_deg, p))))  # + roll = pronation: about -f
        J[i, 20] = W + s * (0.085 * f + 0.025 * radial)  # index
        J[i, 18] = W + s * (0.075 * f - 0.035 * radial)  # pinky
        J[i, 22] = W + s * (0.045 * f + 0.045 * radial)  # thumb
        rk = _unit(np.cos(np.radians(40)) * f + np.sin(np.radians(40)) * radial)
        throat[i], tip[i] = W + 0.12 * s * rk, W + 0.66 * s * rk

        # The other arm, held still in the torso's frame.
        J[i, 13] = J[i, 11] + up_m * _unit(world((-0.25, -0.85, -0.45)))
        J[i, 15] = J[i, 13] + fo_m * _unit(world((0.15, -0.35, -0.90)))
        for k, a in ((19, (0.10, -0.40, -0.90)), (17, (0.25, -0.45, -0.80)), (21, (-0.15, -0.35, -0.90))):
            J[i, k] = J[i, 15] + 0.08 * s * _unit(world(a))

    # Hips and legs stand still; the left foot is the front foot (towards the front wall, -z on the court).
    J[:, 23], J[:, 24] = [-HIP_HALF_M * s, 0, 0], [HIP_HALF_M * s, 0, 0]
    J[:, 25] = J[:, 23] + THIGH_M * s * _unit([-0.05, -1.0, -0.30])
    J[:, 27] = J[:, 25] + SHANK_M * s * _unit([0.0, -1.0, 0.05])
    J[:, 26] = J[:, 24] + THIGH_M * s * _unit([0.08, -1.0, 0.25])
    J[:, 28] = J[:, 26] + SHANK_M * s * _unit([0.02, -1.0, 0.10])
    for ankle, heel, toe in ((27, 29, 31), (28, 30, 32)):
        J[:, heel] = J[:, ankle] + HEEL_M * s * _unit([0.0, -0.45, 1.0])
        J[:, toe] = J[:, ankle] + FOOT_M * s * _unit([0.0, -0.35, -1.0])

    if noise_m > 0:
        J = J + rng.normal(0.0, noise_m, J.shape)
    # Court axes (facing -z) to the pipeline's frame (facing +z): a half turn about y.
    flip = np.array([-1.0, 1.0, -1.0])
    J, tip, throat = J * flip, tip * flip, throat * flip

    frames = []
    for i in range(n):
        frame: dict[str, Any] = {"t": round(float(t_contact_s + t_rel[i]), 9), "joints": J[i].tolist()}
        if racket:
            frame["racketTip"], frame["racketThroat"] = tip[i].tolist(), throat[i].tolist()
        frames.append(frame)
    swing = {"id": swing_id, "fps": float(fps), "contactFrame": n_before, "frames": frames,
             "metadata": {"hand": "R", "label": MOCK, "synthetic": True,
                          "params": {"backswing_s": backswing_s, "forward_s": forward_s, "elbow_deg": list(elbow_deg),
                                     "turn_deg": list(turn_deg), "roll_deg": list(roll_deg), "size": size}}}
    if hand == "L":
        swing = mirror_swing(swing, "R")
        del swing["metadata"]["mirrored"]  # a made-up left-hander, not a mirrored copy of a real swing
        swing["id"] = swing_id
    return swing


# ---- the MOCK reference set ---------------------------------------------------------------------------

MOCK_SESSION = "mock-2026-12-05"  # the MOCK hit table's session (coach/tests/fixtures/mock_hits.json)
MOCK_REFERENCE_PLAYER = "ref1"
# (mean, spread) of each made-up number: a steadier, faster player than the MOCK table's player1.
_MOCK_SPREAD: dict[str, tuple[float, float]] = {
    "speed_launch_mps": (46.5, 1.4), "wall_x_m": (0.95, 0.14), "wall_y_m": (1.32, 0.07),
    "launch_elev_deg": (8.5, 1.2), "launch_dir_deg": (-1.5, 1.5), "elbow_deg": (152.0, 4.0),
    "shoulder_turn_deg": (31.0, 4.0), "stance_deg": (27.0, 5.0), "hand_vs_front_foot_m": (0.27, 0.04),
    "hand_speed_mps": (11.6, 0.6), "contact_height_m": (0.55, 0.05), "contact_x_m": (1.05, 0.1),
    "contact_z_m": (5.0, 0.15), "forearm_roll_deg": (149.0, 7.0), "roll_rate_dps": (1720.0, 90.0),
    "heading_change_deg": (110.0, 7.0), "peak_rot_dps": (2290.0, 110.0),
}


def mock_reference_rows(n: int = 20, seed: int = 5) -> list[dict[str, Any]]:
    """The MOCK reference set's hit-table rows (reference/tests/fixtures/mock_reference.json): two blocks,
    REF-1 and REF-2, hit by ref1 in the MOCK session, two of them not clean. Every number is MOCK."""
    from coach.hit_table import HIT_TABLE_COLUMNS

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        block = "REF-1" if i < n // 2 else "REF-2"
        t_contact = round(600.0 + 7.5 * i + float(rng.uniform(0, 1.5)), 4)
        row: dict[str, Any] = {c: None for c in HIT_TABLE_COLUMNS}
        row.update({
            "hit_id": f"{MOCK_SESSION}-ref-{i + 1:02d}", "session": MOCK_SESSION, "player_id": MOCK_REFERENCE_PLAYER,
            "block": block, "hit_no": 101 + i, "event": "drive", "clip": f"MOCK_R{i // (n // 2) + 1:03d}.MOV",
            "contact_frame": int(round((t_contact - 600.0) * 240.0)), "fps_real": 240.0, "cam_spot": "A",
            "feed": "tap", "scale_source": "height", "minutes_since_warmup": round(20.0 + 0.13 * i, 2),
            "t_contact_s": t_contact, "speed_launch_unc_mps": 1.3, "wall_unc_m": 0.035, "sync_unc_ms": 2.0,
            "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "auto", "side_wall_first": False,
        })
        for col, (mean, sd) in _MOCK_SPREAD.items():
            row[col] = round(float(rng.normal(mean, sd)), 3)
        speed = row["speed_launch_mps"]
        row["flight_time_s"] = round(5.0 / speed * 1.08, 4)
        row["t_wall_s"] = round(t_contact + row["flight_time_s"], 4)
        row["speed_wall_mps"] = round(speed * 0.92, 2)
        row["miss_m"] = round(float(np.hypot(row["wall_x_m"] - 0.8, row["wall_y_m"] - 1.78)), 3)
        row["clean"] = i not in (4, 13)
        if not row["clean"]:
            row["src_wall_point"] = "failed"
            row["wall_x_m"] = row["wall_y_m"] = row["miss_m"] = None
        rows.append(row)
    return rows


def mock_reference_fixture() -> dict[str, Any]:
    return {"session": {"session": MOCK_SESSION, "label": MOCK, "reference_player": MOCK_REFERENCE_PLAYER,
                        "hands": {"REF-1": "right", "REF-2": "right"},
                        "note": "made up by reference.synth.mock_reference_rows; every number is MOCK"},
            "rows": mock_reference_rows()}


__all__ = ["FPS", "MOCK", "MOCK_REFERENCE_PLAYER", "MOCK_SESSION", "mock_reference_fixture", "mock_reference_rows",
           "progress", "synthetic_swing"]
