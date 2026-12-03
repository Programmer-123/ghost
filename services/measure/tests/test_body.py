"""measure/body.py: which frames get pose, and the body numbers at contact, on synthetic skeletons. No pose model runs."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from measure import body
from measure.body import Pose, PoseError, add_body, body_numbers, pose_clip, pose_plan
from measure.build import empty_row, finish_rows
from measure.frames import FrameClock
from physics.skeleton import (L_ANKLE, L_EL, L_FOOT, L_HEEL, L_HIP, L_KNEE, L_SH, L_WR, NOSE, R_ANKLE, R_EL, R_FOOT,
                              R_HEEL, R_HIP, R_KNEE, R_SH, R_WR)

FPS = 240.0
BETA, STANCE, V = 150.0, 30.0, 20.0  # elbow at contact, feet against the hit, wrist speed
TURN = 80.0  # shoulders from -70 deg at the top of the backswing to +10 at contact


def _yaw(tau: np.ndarray, top_s: float) -> np.ndarray:
    """Shoulder heading (deg) against time from contact: top of the backswing top_s before contact."""
    th = np.where(tau >= 0, 10.0 + 100.0 * tau, -30.0 - 40.0 * np.cos(np.pi * (tau + top_s) / top_s))
    return np.where(tau < -top_s, -70.0 + 20.0 * ((-top_s - tau) / 0.55) ** 2, th)


def _turn(p: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([p[0] * math.cos(a) + p[2] * math.sin(a), p[1], -p[0] * math.sin(a) + p[2] * math.cos(a)])


def skeleton(t: np.ndarray, tc: float, *, top_s: float = 0.6, beta: float = BETA, stance: float = STANCE,
             v: float = V) -> tuple[np.ndarray, dict[str, float]]:
    """(n, 33, 3) MediaPipe-like world landmarks (metres, hip-centred, y down, +z to the front wall) of a
    right-hander, and the numbers they were built with."""
    tau = np.asarray(t, float) - tc
    n = tau.size
    W = np.zeros((n, 33, 3))
    a = math.radians(stance)
    l_ank = np.array([-0.3 * math.sin(a), 0.85, 0.3 * math.cos(a)])  # the front foot
    r_ank = np.array([0.3 * math.sin(a), 0.85, -0.3 * math.cos(a)])
    W[:, L_HIP], W[:, R_HIP] = (-0.1, 0.0, 0.0), (0.1, 0.0, 0.0)
    W[:, L_ANKLE], W[:, R_ANKLE] = l_ank, r_ank
    W[:, L_KNEE] = (W[0, L_HIP] + l_ank) / 2 + (0.0, 0.0, 0.05)
    W[:, R_KNEE] = (W[0, R_HIP] + r_ank) / 2 + (0.0, 0.0, 0.05)
    for ank, heel, toe in ((L_ANKLE, L_HEEL, L_FOOT), (R_ANKLE, R_HEEL, R_FOOT)):
        W[:, heel] = W[:, ank] + (0.0, 0.05, -0.05)
        W[:, toe] = W[:, ank] + (0.0, 0.07, 0.12)  # the lowest point: the floor is at y = 0.92
    yaw = _yaw(tau, top_s)
    for f in range(n):
        W[f, L_SH] = _turn(np.array([-0.18, -0.5, 0.0]), yaw[f])
        W[f, R_SH] = _turn(np.array([0.18, -0.5, 0.0]), yaw[f])
        W[f, NOSE] = _turn(np.array([0.0, -0.7, 0.08]), yaw[f])
        W[f, 1:11] = W[f, NOSE] + 0.02
    s_c = _turn(np.array([0.18, -0.5, 0.0]), float(_yaw(np.array([0.0]), top_s)[0]))
    u1 = np.array([0.3, 0.6, 0.5]) / np.linalg.norm([0.3, 0.6, 0.5])
    perp = np.cross(u1, [0.0, 1.0, 0.0])
    perp /= np.linalg.norm(perp)
    b = math.radians(beta)
    e_c = s_c + 0.30 * u1
    w_c = e_c + 0.27 * (math.cos(b) * -u1 + math.sin(b) * perp)
    vel = np.array([0.0, 0.0, v])
    acc = np.array([3.0, 0.0, 0.0])
    W[:, R_WR] = w_c + tau[:, None] * vel + 0.5 * tau[:, None] ** 2 * acc
    W[:, R_EL] = e_c + 0.5 * tau[:, None] * vel
    for k, off in ((18, 0.03), (20, 0.05), (22, 0.04)):
        W[:, k] = W[:, R_WR] + (0.0, 0.0, off)
    W[:, L_EL] = W[:, L_SH] + (0.0, 0.3, 0.0)
    W[:, L_WR] = W[:, L_EL] + (0.0, 0.25, 0.05)
    for k in (17, 19, 21):
        W[:, k] = W[:, L_WR] + (0.0, 0.03, 0.0)
    truth = {"elbow_deg": beta, "shoulder_turn_deg": TURN, "stance_deg": stance,
             "hand_vs_front_foot_m": float(w_c[2] - l_ank[2]), "hand_speed_mps": v,
             "contact_height_m": float(0.92 - w_c[1])}
    return W, truth


def pose_at(t: np.ndarray, plan: np.ndarray, tc: float, **kw) -> tuple[Pose, dict[str, float]]:
    W, truth = skeleton(t[plan], tc, **kw)
    return Pose(plan, t[plan], W, np.full((len(plan), 33), 0.95)), truth


def _clock(n: int = 2000) -> np.ndarray:
    return np.arange(n) / FPS


# ---- which frames ------------------------------------------------------------------------------------

def test_pose_plan_is_full_rate_round_contact_and_every_4th_frame_before():
    t = _clock()
    plan = pose_plan(t, t[1000])
    dense = plan[plan >= 964]
    assert dense.tolist() == list(range(964, 1025))  # 150 ms before to 100 ms after at 240 fps: 36 + 1 + 24 frames
    sparse = plan[plan < 964]
    assert sparse[0] == 724 and sparse[-1] == 960 and set(np.diff(sparse)) == {4}  # back to 1.15 s before contact
    assert plan.size == 121 and plan.size < 0.07 * t.size

    t30 = np.arange(400) / 30.0
    p30 = pose_plan(t30, t30[100])
    assert p30[p30 >= 96].tolist() == list(range(96, 104)) and p30[p30 < 96].tolist() == list(range(68, 96, 4))


def test_pose_plan_near_the_start_and_outside_the_clip():
    t = _clock()
    assert pose_plan(t, t[10]).tolist() == list(range(0, 35))  # nothing before the first frame
    assert pose_plan(t, t[-1] + 2.0).size == 0
    assert pose_plan(t, float("nan")).size == 0
    assert pose_plan(np.array([]), 1.0).size == 0


# ---- the numbers -------------------------------------------------------------------------------------

def test_body_numbers_recover_the_synthetic_swing():
    t = _clock()
    tc = float(t[1000])
    pose, truth = pose_at(t, pose_plan(t, tc), tc)
    nums, why = body_numbers(pose, tc, "R")
    assert why == []
    assert nums["scale_source"] == "assumed"  # the synthetic torso is exactly 0.5 m, so the scale is 1
    assert nums["elbow_deg"] == pytest.approx(truth["elbow_deg"], abs=0.01)
    assert nums["shoulder_turn_deg"] == pytest.approx(TURN, abs=0.5)
    assert nums["stance_deg"] == pytest.approx(STANCE, abs=0.01)
    assert nums["hand_vs_front_foot_m"] == pytest.approx(truth["hand_vs_front_foot_m"], abs=1e-4)
    assert nums["hand_speed_mps"] == pytest.approx(V, abs=0.01)
    assert nums["contact_height_m"] == pytest.approx(truth["contact_height_m"], abs=1e-4)


def test_contact_between_frames_and_out_of_order_frames():
    t = _clock()
    tc = float(t[1000]) + 0.4 / FPS  # contact 1.7 ms after a frame
    plan = pose_plan(t, tc)
    pose, truth = pose_at(t, plan, tc)
    shuffled = pose.take(np.random.default_rng(1).permutation(len(plan)))
    nums, why = body_numbers(shuffled, tc, "R")
    assert why == []
    assert nums["hand_speed_mps"] == pytest.approx(V, abs=0.05)
    assert nums["stance_deg"] == pytest.approx(STANCE, abs=0.5)
    assert nums["elbow_deg"] == pytest.approx(truth["elbow_deg"], abs=3.0)  # read at the nearest frame, 1.7 ms off


def test_player_height_scales_lengths_and_speed_but_not_angles():
    t = _clock()
    tc = float(t[1000])
    pose, _ = pose_at(t, pose_plan(t, tc), tc)
    base, _ = body_numbers(pose, tc, "R")
    own = body.chain_length_m(body._points(pose)) / body.CHAIN_PER_HEIGHT
    tall, why = body_numbers(pose, tc, "R", height_m=2.0 * own)
    assert why == [] and tall["scale_source"] == "height"
    for c in ("elbow_deg", "shoulder_turn_deg", "stance_deg"):
        assert tall[c] == pytest.approx(base[c], abs=0.01)
    for c in ("hand_vs_front_foot_m", "hand_speed_mps", "contact_height_m"):
        assert tall[c] == pytest.approx(2.0 * base[c], rel=1e-3)


def test_a_hidden_elbow_empties_only_the_elbow():
    t = _clock()
    tc = float(t[1000])
    pose, _ = pose_at(t, pose_plan(t, tc), tc)
    ci = int(np.argmin(np.abs(pose.t - tc)))
    pose.vis[ci, R_EL] = 0.2  # seen, but too faintly to trust
    nums, why = body_numbers(pose, tc, "R")
    assert nums["elbow_deg"] is None and why == ["elbow not seen at contact"]
    assert nums["hand_speed_mps"] is not None and nums["stance_deg"] is not None


def test_a_backswing_top_before_the_posed_second_is_not_a_turn():
    t = _clock()
    tc = float(t[1000])
    pose, _ = pose_at(t, pose_plan(t, tc), tc, top_s=1.3)
    nums, why = body_numbers(pose, tc, "R")
    assert nums["shoulder_turn_deg"] is None and why == ["backswing top not in the posed second"]
    assert nums["elbow_deg"] is not None


def test_no_pose_frame_at_contact_and_no_body():
    t = _clock()
    tc = float(t[1000])
    plan = pose_plan(t, tc)
    pose, _ = pose_at(t, plan, tc)
    far = pose.take(np.abs(pose.t - tc) > 0.02)
    nums, why = body_numbers(far, tc, "R")
    assert why == ["no pose frames at contact"] and all(nums[c] is None for c in body.BODY_COLUMNS)
    assert nums["scale_source"] is None
    lost = Pose(pose.index, pose.t, np.full_like(pose.world, np.nan), np.zeros_like(pose.vis))
    nums, why = body_numbers(lost, tc, "R")
    assert why == ["body not seen at contact"] and nums["scale_source"] is None
    with pytest.raises(ValueError):
        body_numbers(pose, tc, "right")


# ---- running the pose on a clip (a fake tracker; the frames are real) ---------------------------------

class _Fake:
    made: list["_Fake"] = []

    def __init__(self, model: str):
        self.ms: list[int] = []
        self.closed = False
        _Fake.made.append(self)

    def detect(self, rgb, ms):
        self.ms.append(ms)
        w = np.zeros((33, 3))
        w[0, 0] = _read_number(rgb)  # the frame's own number, drawn into it
        return w, np.ones(33), np.zeros((33, 3))

    def close(self):
        self.closed = True


# Each frame shows its own number in binary: 12 squares of 16 x 16 px, white for a 1, black for a 0.
# MJPG is lossy, so a number written as a grey level (frame i at level 2i) came back one low: recent
# OpenCV wheels (4.14 and 5.1 on Linux; 4.10 is exact) decode an MJPG AVI's flat grey about 1.3 levels
# darker. Whole squares, each a whole JPEG block and chroma pair, come back black or white.
SQUARE, ROWS, COLS = 16, 3, 4


def _number_frame(i: int) -> np.ndarray:
    img = np.zeros((ROWS * SQUARE, COLS * SQUARE, 3), np.uint8)
    for bit in range(ROWS * COLS):
        if i >> bit & 1:
            r, c = divmod(bit, COLS)
            img[r * SQUARE:(r + 1) * SQUARE, c * SQUARE:(c + 1) * SQUARE] = 255
    return img


def _read_number(rgb: np.ndarray) -> int:
    level = rgb.mean(axis=2).reshape(ROWS, SQUARE, COLS, SQUARE).mean(axis=(1, 3)).ravel()
    assert np.all(np.abs(level - 127.5) > 64), f"a square neither black nor white: {level.round(1).tolist()}"
    return sum(1 << bit for bit, v in enumerate(level) if v > 127.5)


def _numbered_clip(path, n: int = 120) -> None:
    cv2 = pytest.importorskip("cv2")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (COLS * SQUARE, ROWS * SQUARE))
    if not out.isOpened():
        pytest.skip("no MJPG writer")
    for i in range(n):
        out.write(_number_frame(i))
    out.release()


def test_numbered_frames_survive_mjpg():
    """The pattern reads back exactly after a JPEG round trip, whatever the frame number."""
    cv2 = pytest.importorskip("cv2")
    for i in (0, 1, 2, 10, 49, 50, 51, 119, 4095):
        ok, jpg = cv2.imencode(".jpg", _number_frame(i), [cv2.IMWRITE_JPEG_QUALITY, 50])
        assert ok and _read_number(cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)) == i


def test_pose_clip_reads_exactly_the_planned_frames_with_one_tracker_per_hit(tmp_path):
    clip = tmp_path / "numbered.avi"
    _numbered_clip(clip)
    _Fake.made = []
    t = np.arange(120) / FPS
    poses = pose_clip(clip, [np.array([10, 11, 12, 50]), np.array([12, 13, 90])], t, detector_fn=_Fake)
    assert [p.index.tolist() for p in poses] == [[10, 11, 12, 50], [12, 13, 90]]
    for p in poses:
        assert np.round(p.world[:, 0, 0]).astype(int).tolist() == p.index.tolist()  # never a frame off
        assert p.t.tolist() == t[p.index].tolist()
    assert len(_Fake.made) == 2 and all(f.closed for f in _Fake.made)
    assert all(np.all(np.diff(f.ms) > 0) for f in _Fake.made)
    with pytest.raises(PoseError, match="video frames"):
        pose_clip(clip, [np.array([1])], np.arange(200) / FPS, detector_fn=_Fake)
    with pytest.raises(PoseError, match="no pose model"):
        pose_clip(clip, [np.array([1])], t, model_path=str(tmp_path / "missing.task"))


def test_quiet_native_logs_hides_lines_written_straight_to_stderr_and_puts_it_back():
    # In a child process, so the test sees the real stderr file descriptor that MediaPipe's C++ code writes to.
    import subprocess
    import sys
    from pathlib import Path

    code = ("import os\nfrom measure.body import quiet_native_logs\nwith quiet_native_logs():\n"
            "    os.write(2, b'native noise\\n')\nos.write(2, b'after\\n')\n"
            "try:\n    with quiet_native_logs():\n        raise RuntimeError('real error')\n"
            "except RuntimeError as e:\n    os.write(2, str(e).encode())\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(body.__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "native noise" not in out.stderr
    assert out.stderr.splitlines() == ["after", "real error"]


# ---- measure.build's step ------------------------------------------------------------------------------

def _rows(tcs):
    rows = []
    for tc in tcs:
        r = empty_row()
        r.update(clip="c.mov", event="drive", t_contact_s=tc, block="A1", src_contact="auto", src_wall_time="auto")
        r.update(_reasons=[], _start_utc_s=None)
        rows.append(r)
    return rows


def test_add_body_fills_the_rows_and_the_flags_say_what_is_left():
    t = _clock(3000)
    tcs = [float(t[800]), float(t[2000])]
    frames = FrameClock(t=t, fps=FPS, source="test")
    seen = []

    def fake(clip, plans, times):
        seen.extend(plans)
        return [pose_at(times, p, tc)[0] for p, tc in zip(plans, tcs)]

    rows = _rows(tcs)
    report = add_body(rows, body.Path("c.mov"), frames, "right", 1.78, pose_fn=fake)
    assert [p.size for p in seen] == [121, 121]
    assert report["measured"] == 2 and report["posed_frames"] == 242 and report["scale_source"] == ["height"]
    out = finish_rows(SimpleNamespace(name="s"), rows, None)
    for r in out:
        assert r["elbow_deg"] == pytest.approx(BETA, abs=0.01) and r["scale_source"] == "height"
        flags = r["flags"].split("; ")
        assert "body not measured yet" not in flags and "contact spot not measured yet" in flags
        assert "wall point not measured yet" in flags
        assert "_body" not in r


def test_add_body_poses_and_reads_the_moment_of_contact_not_the_heard_time():
    t = _clock(3000)
    tc = float(t[1500])  # the moment of contact
    delay = 4 / FPS  # the racket sound's travel to the phone (measure/timing.py): heard 16.7 ms later
    frames = FrameClock(t=t, fps=FPS, source="test")
    seen = []

    def fake(clip, plans, times):
        seen.extend(plans)
        return [pose_at(times, p, tc)[0] for p in plans]

    rows = _rows([tc + delay])  # t_contact_s is the heard time
    add_body(rows, body.Path("c.mov"), frames, "right", None, pose_fn=fake, sound_delay_s=delay)
    assert np.array_equal(seen[0], pose_plan(t, tc))
    _, truth = pose_at(t, pose_plan(t, tc), tc)
    assert rows[0]["hand_vs_front_foot_m"] == pytest.approx(truth["hand_vs_front_foot_m"], abs=1e-4)
    assert rows[0]["contact_height_m"] == pytest.approx(truth["contact_height_m"], abs=1e-4)
    assert rows[0]["shoulder_turn_deg"] == pytest.approx(TURN, abs=0.5)
    late = _rows([tc + delay])
    add_body(late, body.Path("c.mov"), frames, "right", None, pose_fn=fake)  # read when the sound was heard
    assert late[0]["hand_vs_front_foot_m"] - truth["hand_vs_front_foot_m"] == pytest.approx(V * delay, abs=1e-3)


def test_add_body_says_why_when_pose_cannot_run():
    t = _clock()
    frames = FrameClock(t=t, fps=FPS, source="test")

    def broken(clip, plans, times):
        raise PoseError("no pose model at /nowhere.task (set GHOST_POSE_MODEL)")

    rows = _rows([float(t[1000]), float(t[-1]) + 5.0])
    report = add_body(rows, body.Path("c.mov"), frames, "left", None, pose_fn=broken)
    assert report["problem"].startswith("no pose model")
    out = finish_rows(SimpleNamespace(name="s"), rows, None)
    first, outside = (r["flags"].split("; ") for r in out)
    assert "pose not run: no pose model at /nowhere.task (set GHOST_POSE_MODEL)" in first
    assert "no pose frames at contact" in outside
    assert "body not measured yet" not in first + outside
    assert all(r[c] is None for r in out for c in body.BODY_COLUMNS)


def test_the_build_flags_cover_the_contract_body_columns():
    from coach.hit_table import BODY
    from measure.build import NOT_YET

    covered = set(NOT_YET["body not measured yet"]) | set(NOT_YET["contact spot not measured yet"])
    assert covered == set(BODY) | {"scale_source"}
    assert set(body.BODY_COLUMNS) | {"contact_x_m", "contact_z_m"} == set(BODY)


def test_check_swings_compares_plan_frames_with_every_frame(tmp_path, capsys):
    import json

    t = np.arange(97) / 120.0
    W, _ = skeleton(t, float(t[48]), top_s=0.3)
    path = tmp_path / "swing.json"
    path.write_text(json.dumps({"fps": 120.0, "contactFrame": 48, "metadata": {"hand": "R"},
                                "frames": [{"t": float(x), "joints": w.tolist()} for x, w in zip(t, W)]}))
    assert body.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 stored swings at [120.0] fps: 38 frames posed per hit (median) of 97" in out  # 31 + 7: the file starts 0.4 s before
    assert "elbow_deg: 1 compared, plan frames minus every frame: max 0.00" in out
    assert "shoulder_turn_deg: 1 compared" in out and "empty because: nothing" in out


def test_pose_plan_adds_every_4th_frame_of_the_follow_through_for_the_skeleton_file():
    t = _clock()
    plain = pose_plan(t, t[1000])
    plan = pose_plan(t, t[1000], follow_s=0.4)
    ahead = plan[plan > 1024]
    assert ahead.tolist() == list(range(1028, 1097, 4))  # on to 400 ms after contact, counted from the last full-rate frame
    assert np.array_equal(plan[plan <= 1024], plain)
    assert np.array_equal(pose_plan(t, t[1000], follow_s=0.0), plain)
    end = pose_plan(t, t[1990], follow_s=0.4)  # near the end of the clip: what there is
    assert end.max() <= 1999


def test_add_body_with_the_follow_through_reads_the_same_numbers_and_keeps_the_pose():
    t = _clock(3000)
    tc = float(t[1500])  # the moment of contact
    delay = 3.5 / FPS
    frames = FrameClock(t=t, fps=FPS, source="test")
    seen = []

    def fake(clip, plans, times):
        seen.extend(plans)
        return [pose_at(times, p, tc)[0] for p in plans]

    plain, follow = _rows([tc + delay]), _rows([tc + delay])
    r1 = add_body(plain, body.Path("c.mov"), frames, "right", 1.80, pose_fn=fake, sound_delay_s=delay)
    r2 = add_body(follow, body.Path("c.mov"), frames, "right", 1.80, pose_fn=fake, sound_delay_s=delay, follow_s=0.4)
    assert np.array_equal(seen[1], pose_plan(t, tc, 0.4)) and seen[1].size == seen[0].size + 18
    assert r2["posed_frames"] == r1["posed_frames"] + 18 and r2["pose_height_m"] == r1["pose_height_m"]
    for c in body.BODY_COLUMNS + ("scale_source",):
        assert follow[0][c] == plain[0][c]  # the follow-through never reaches the body numbers
    assert "_skeleton" not in plain[0]
    sk = follow[0]["_skeleton"]
    assert np.array_equal(sk["pose"].index, seen[1]) and sk["t_hit_s"] == pytest.approx(tc)
    assert sk["sound_travel_s"] == pytest.approx(delay) and sk["hand"] == "R" and sk["fps"] == FPS
    k, source, _ = body.body_scale(body._points(pose_at(t, pose_plan(t, tc), tc)[0]), 1.80)
    assert sk["scale"] == pytest.approx(k) and sk["scale_source"] == source == "height"
