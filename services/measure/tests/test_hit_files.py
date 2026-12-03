"""The per-hit files the measuring step writes (measure/hit_files.py), read back by the coach's own readers.

Synthetic frames and skeletons only: no clips, no real data, no API.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from coach import own_swing
from coach.hits import MOCK_FIXTURE, HitTable, load_mock
from measure import hit_files as hf
from physics.skeleton import to_array, up_vector

cv2 = pytest.importorskip("cv2")

SESSION = "2026-12-05-test"
FPS = 240.0
OFFSET_S = 0.0123  # the first frame comes 12.3 ms after the first sound sample


def real_table(session: str = SESSION) -> HitTable:
    mock = load_mock()
    rows = [{**r, "session": session} for r in mock.rows]
    return HitTable(session=session, rows=rows, source="hits.parquet", mock=False, geometry=mock.geometry,
                    geometry_label="MEASURED", player=mock.player)


def skeleton_px(dx: float = 0.0) -> np.ndarray:
    """33 image landmarks with a z column, as pipeline.pose.extract_raw gives them."""
    pts = np.array([[300.0 + 7 * j + dx, 200.0 + 11 * j, 0.1] for j in range(33)])
    return pts


def frame_times(n: int, drop_after: int | None = 40) -> np.ndarray:
    """Phone frame times at 240 fps, with one dropped frame, put on the audio clock."""
    t = np.arange(n + (1 if drop_after is not None else 0)) / FPS
    if drop_after is not None:
        t = np.delete(t, drop_after + 1)
    return t + OFFSET_S


def world_joints(t: np.ndarray, t_contact: float) -> np.ndarray:
    """MediaPipe world landmarks, y down (the head has the lowest y): a body standing still with the hips
    0.2 m apart and the right wrist swinging through contact."""
    n = len(t)
    base = np.array([[0.01 * (j % 5) - 0.02, 0.03 * j - 0.5, 0.005 * j] for j in range(33)], dtype=float)
    base[hf.L_HIP] = [-0.1, 0.0, 0.0]
    base[hf.R_HIP] = [0.1, 0.0, 0.0]
    P = np.repeat(base[None], n, axis=0)
    P += np.array([0.3, -0.1, 0.2])  # not hip-centred yet: the writer centres it
    P[:, 16, 0] += 2.0 * (t - t_contact)  # the right wrist moves 2 m/s along x
    return P


# ---- overlays ---------------------------------------------------------------------------------------

def test_an_overlay_reads_back_through_vision_check(tmp_path: Path) -> None:
    from coach import vision_check as vc

    table = real_table()
    hid = table.rows[0]["hit_id"]
    skel = skeleton_px()
    skel[5] = np.nan  # a lost joint
    rec = hf.overlay_record(hid, "IMG_0001.MOV", 3120, skel, racket_px=[[410.04, 300.0], [480.0, 260.0]],
                            ball_contact_px=[600.0, 300.0], wall_frame=3150, ball_wall_px=[200.0, 400.0],
                            wall_point_px=[205.0, 410.0], frame_size=(720, 960))
    img = np.full((960, 720, 3), 90, np.uint8)
    path = hf.write_overlay(SESSION, rec, contact_image=img, wall_image=img, sessions_dir=tmp_path)
    assert path == vc.overlay_dir(SESSION, tmp_path) / f"{hid}.json"
    assert (path.parent / f"{hid}-contact.jpg").is_file() and (path.parent / f"{hid}-wall.jpg").is_file()
    assert "image" not in rec["contact"]  # the caller's record is left alone

    ov = vc.load_overlay(table, hid, tmp_path, raw_dir=tmp_path / "raw")
    assert ov.contact_frame == 3120 and ov.wall_frame == 3150
    assert ov.skeleton_px[5] is None and ov.skeleton_px[0] == [300.0, 200.0] and len(ov.skeleton_px) == 33
    assert ov.racket_px == [[410.0, 300.0], [480.0, 260.0]]
    assert ov.ball_contact_px == [600.0, 300.0] and ov.wall_point_px == [205.0, 410.0]
    assert ov.contact_image.shape == (960, 720, 3)
    assert vc.render(ov).shape[1] <= vc.MAX_WIDTH_PX
    data = json.loads(path.read_text())
    assert data["auto"] is True and data["size"] == [720, 960] and data["clip"] == "IMG_0001.MOV"


def test_missing_points_are_null_never_zero_or_nan() -> None:
    skel = skeleton_px()
    skel[3] = [0.0, 0.0, 0.0]  # some trackers write a lost joint as zeros
    skel[4, 1] = np.inf
    rec = hf.overlay_record("h1", "c.mov", 10, skel, racket_px=[[1.0, 2.0], [np.nan, 4.0]],
                            ball_contact_px=None, wall_frame=12, ball_wall_px=[np.nan, 3.0], wall_point_px=[0, 0])
    c, w = rec["contact"], rec["wall"]
    assert c["skeleton_px"][3] is None and c["skeleton_px"][4] is None and c["skeleton_px"][2] == [314.0, 222.0]
    assert c["racket_px"] is None  # one end lost: the coach draws both ends or neither
    assert c["ball_px"] is None and w["ball_px"] is None and w["wall_point_px"] is None
    json.dumps(rec, allow_nan=False)  # no NaN anywhere


@pytest.mark.parametrize("hit_id", ["", " h1", "../h1", "a/b", ".hidden", "a\\b"])
def test_an_unsafe_hit_id_is_refused(hit_id: str) -> None:
    with pytest.raises(hf.HitFileError, match="file name"):
        hf.overlay_record(hit_id, "c.mov", 10, skeleton_px())


@pytest.mark.parametrize("frame", [-1, 2.0, True, None, "10"])
def test_a_contact_frame_must_be_a_frame_number(frame: object) -> None:
    with pytest.raises(hf.HitFileError, match="frame number"):
        hf.overlay_record("h1", "c.mov", frame, skeleton_px())  # type: ignore[arg-type]


def test_a_skeleton_must_have_33_joints() -> None:
    with pytest.raises(hf.HitFileError, match="33 joints"):
        hf.overlay_record("h1", "c.mov", 10, skeleton_px()[:32])


def test_an_image_must_match_the_clip_frame_size(tmp_path: Path) -> None:
    rec = hf.overlay_record("h1", "c.mov", 10, skeleton_px(), wall_frame=12, frame_size=(1920, 1080))
    small = np.zeros((540, 960, 3), np.uint8)  # a resized frame: the pixel coordinates would be off
    with pytest.raises(hf.HitFileError, match="would not land"):
        hf.write_overlay(SESSION, rec, contact_image=small, sessions_dir=tmp_path)
    with pytest.raises(hf.HitFileError, match="colour frame"):
        hf.write_overlay(SESSION, rec, contact_image=np.zeros((1080, 1920), np.uint8), sessions_dir=tmp_path)
    assert not (tmp_path / SESSION / "overlays" / "h1.json").exists()


def test_with_no_wall_frame_the_overlay_says_so(tmp_path: Path) -> None:
    from coach import vision_check as vc

    table = real_table()
    hid = table.rows[1]["hit_id"]
    rec = hf.overlay_record(hid, "IMG_0001.MOV", 3120, skeleton_px())
    path = hf.write_overlay(SESSION, rec, contact_image=np.full((960, 720, 3), 90, np.uint8), sessions_dir=tmp_path)
    data = json.loads(path.read_text())
    assert data["wall"]["frame"] is None and "wall impact" in data["wall"]["note"]
    with pytest.raises(vc.VisionCheckError, match="neither an image nor a clip frame"):
        vc.load_overlay(table, hid, tmp_path, raw_dir=tmp_path / "raw")


# ---- swings -----------------------------------------------------------------------------------------

def test_a_swing_reads_back_through_own_swing(tmp_path: Path) -> None:
    t = frame_times(400)
    tc = float(t[200]) + 0.0011  # the sound's contact falls between frames
    P = world_joints(t, tc)
    P[150:160, 13] = np.nan  # the left elbow lost for a few frames
    rec = hf.swing_record("h7", t, P, t_contact_s=tc, hand="R", metadata={"session": SESSION, "clip": "c.mov"})
    path = hf.write_swing(SESSION, rec, tmp_path)
    assert path == own_swing.swing_path(SESSION, "h7", tmp_path)

    swing = own_swing.load_swing({"session": SESSION, "hit_id": "h7"}, tmp_path)
    assert swing is not None and swing["id"] == "h7"
    times = np.array([f["t"] for f in swing["frames"]])
    assert times[0] >= tc - hf.BEFORE_S - 1e-6 and times[-1] <= tc + hf.AFTER_S + 1e-6
    assert swing["contactFrame"] == int(np.argmin(np.abs(times - tc)))
    assert swing["fps"] == pytest.approx(FPS, rel=1e-3)  # measured from the times, the dropped frame left out
    assert swing["metadata"]["contact_from"] == "sound" and swing["metadata"]["clip"] == "c.mov"

    Q, how = own_swing.align(swing, tc)
    assert how == "sound"
    mid = int(np.argmin(np.abs(own_swing.tau())))  # tau = 0, the contact
    hips = (Q[mid, hf.L_HIP] + Q[mid, hf.R_HIP]) / 2
    assert np.allclose(hips, 0.0, atol=1e-6)  # hip-centred
    # y up like the pipeline's swings: MediaPipe's x and y change sign (a half-turn about z)
    assert Q[mid, 16, 0] == pytest.approx(-(world_joints(np.array([tc]), tc)[0, 16, 0] - 0.3), abs=1e-4)
    assert up_vector(Q).tolist() == [0.0, 1.0, 0.0]

    A = to_array(swing)
    lost = [i for i, f in enumerate(swing["frames"]) if abs(f["t"] - t[155]) < 1e-9]
    assert lost and np.isnan(A[lost[0], 13]).all()  # written as [0, 0, 0], read back as missing


def test_lost_joints_are_zeros_and_lost_racket_points_are_left_out() -> None:
    t = frame_times(100, drop_after=None)
    P = world_joints(t, float(t[50]))
    P[50, 7, 2] = np.nan  # one coordinate lost: the whole joint is lost
    P[51, hf.L_HIP] = np.nan  # no hips: the frame has no joints
    tip = np.tile([0.5, -0.5, 0.2], (len(t), 1))
    tip[50] = np.nan
    rec = hf.swing_record("h1", t, P, t_contact_s=float(t[50]), racket_tip=tip)
    text = json.dumps(rec, allow_nan=False)
    frames = json.loads(text)["frames"]
    i50 = next(i for i, f in enumerate(frames) if f["t"] == round(float(t[50]), 6))
    assert frames[i50]["joints"][7] == [0.0, 0.0, 0.0]
    assert all(j == [0.0, 0.0, 0.0] for j in frames[i50 + 1]["joints"])
    assert "racketTip" not in frames[i50] and "racketTip" not in frames[i50 + 1]
    # hip-centred, then turned y up like the joints
    assert frames[i50 - 1]["racketTip"] == pytest.approx([-(0.5 - 0.3), -(-0.5 + 0.1), 0.2 - 0.2], abs=1e-5)


def test_a_swing_file_is_y_up_with_clip_frames_and_pixels() -> None:
    """The Prompt 14 contract: y up like the pipeline's swings, "clipFrame" on every frame and "px" when the
    pixel landmarks are given (reference/contact_sheet.py draws its video panels from those two)."""
    t = frame_times(120, drop_after=None)
    P = world_joints(t, float(t[60]))
    px = np.repeat(skeleton_px()[None], len(t), axis=0)
    px[60, 3] = np.nan  # a lost pixel landmark
    px[60, 4, :2] = 0.0  # written as zeros by some trackers
    rec = hf.swing_record("h1", t, P, t_contact_s=float(t[60]), frame_offset=500, px=px)
    json.dumps(rec, allow_nan=False)
    assert rec["metadata"]["coordinateSystem"] == "hip-centred-y-up-metres"
    A = to_array(rec)
    assert up_vector(A).tolist() == [0.0, 1.0, 0.0]  # MediaPipe's y-down body comes out head up
    k = rec["contactFrame"]
    head, feet = A[k, 0, 1], A[k, [27, 28], 1].mean()
    assert head > 0 > feet  # the nose above the hips, the ankles below
    first = rec["metadata"]["first_frame"]
    assert [f["clipFrame"] for f in rec["frames"]] == list(range(first, first + len(rec["frames"])))
    assert rec["frames"][k]["clipFrame"] == 500 + 60
    contact_px = rec["frames"][k]["px"]
    assert len(contact_px) == 33 and contact_px[3] is None and contact_px[4] is None
    assert contact_px[0] == [300.0, 200.0]  # x, y only: the z column is dropped

    kept = hf.swing_record("h1", t, P * [-1.0, -1.0, 1.0], t_contact_s=float(t[60]), axes="y-up")
    same = hf.swing_record("h1", t, P, t_contact_s=float(t[60]))
    assert kept["frames"][k]["joints"] == same["frames"][k]["joints"]  # already y up: left as it is
    assert "px" not in same["frames"][k]  # no pixels given, none written

    with pytest.raises(hf.HitFileError, match="axes"):
        hf.swing_record("h1", t, P, t_contact_s=float(t[60]), axes="z-up")
    with pytest.raises(hf.HitFileError, match="px must have shape"):
        hf.swing_record("h1", t, P, t_contact_s=float(t[60]), px=px[:, :32])


def test_without_a_sound_contact_the_frame_is_used_and_said() -> None:
    t = frame_times(300, drop_after=None)
    P = world_joints(t, float(t[120]))
    rec = hf.swing_record("h1", t, P, t_contact_s=t[-1] + 5.0, contact_index=120, frame_offset=1000)
    times = np.array([f["t"] for f in rec["frames"]])
    assert times[rec["contactFrame"]] == pytest.approx(t[120], abs=1e-6)
    assert rec["metadata"]["contact_from"] == "frame" and rec["metadata"]["t_contact_s"] is None
    assert rec["metadata"]["first_frame"] == 1000 + int(np.argmin(np.abs(t - times[0])))
    with pytest.raises(hf.HitFileError, match="outside the frames"):
        hf.swing_record("h1", t, P, t_contact_s=t[-1] + 5.0)
    with pytest.raises(hf.HitFileError, match="t_contact_s .* or contact_index"):
        hf.swing_record("h1", t, P)


def test_a_contact_near_the_clip_start_keeps_what_there_is() -> None:
    t = frame_times(100, drop_after=None)
    rec = hf.swing_record("h1", t, world_joints(t, float(t[10])), t_contact_s=float(t[10]))
    assert rec["contactFrame"] == 10 and rec["metadata"]["first_frame"] == 0


def test_a_swing_refuses_bad_input() -> None:
    t = frame_times(50, drop_after=None)
    P = world_joints(t, float(t[25]))
    with pytest.raises(hf.HitFileError, match="shape"):
        hf.swing_record("h1", t, P[:, :32], t_contact_s=float(t[25]))
    with pytest.raises(hf.HitFileError, match="increasing"):
        hf.swing_record("h1", t[::-1], P, t_contact_s=float(t[25]))
    with pytest.raises(hf.HitFileError, match="hand"):
        hf.swing_record("h1", t, P, t_contact_s=float(t[25]), hand="right")
    with pytest.raises(hf.HitFileError, match="fps"):
        hf.swing_record("h1", t, P, t_contact_s=float(t[25]), fps=0)
    with pytest.raises(hf.HitFileError, match="racket_tip"):
        hf.swing_record("h1", t, P, t_contact_s=float(t[25]), racket_tip=np.zeros((10, 3)))


# ---- frame times ------------------------------------------------------------------------------------

def test_frame_times_come_from_the_phone_never_from_frame_number_over_fps() -> None:
    us = [0, 4167, 8333, 16667, 20833]  # the frame at 12.5 ms was dropped
    t = hf.frame_times_on_audio_clock({"frames": {"frame_times_us": us}}, OFFSET_S)
    assert t == pytest.approx(np.array(us) / 1e6 + OFFSET_S)
    assert t[3] - t[2] == pytest.approx(2 / FPS, abs=1e-5)  # frame number / fps would say 1 / fps
    with pytest.raises(hf.HitFileError, match="no frame times"):
        hf.frame_times_on_audio_clock({"frames": {}}, 0.0)
    with pytest.raises(hf.HitFileError, match="not increasing"):
        hf.frame_times_on_audio_clock({"frames": {"frame_times_us": [0, 10, 10]}}, 0.0)
    with pytest.raises(hf.HitFileError, match="finite"):
        hf.frame_times_on_audio_clock({"frames": {"frame_times_us": us}}, math.nan)


# ---- reading a session back -------------------------------------------------------------------------

def write_files(sessions_dir: Path, rows: list[dict]) -> None:
    img = np.full((960, 720, 3), 90, np.uint8)
    for k, row in enumerate(rows):
        hid = row["hit_id"]
        rec = hf.overlay_record(hid, "IMG_0001.MOV", 1000 + k, skeleton_px(k), wall_frame=1030 + k,
                                ball_wall_px=[200.0, 400.0], wall_point_px=[205.0, 410.0])
        hf.write_overlay(SESSION, rec, contact_image=img, wall_image=img, sessions_dir=sessions_dir)
        tc = float(row["t_contact_s"])
        t = np.arange(tc - 1.0, tc + 1.0, 1 / FPS)
        hf.write_swing(SESSION, hf.swing_record(hid, t, world_joints(t, tc), t_contact_s=tc), sessions_dir)


def test_check_session_with_no_hit_table(tmp_path: Path) -> None:
    rows = [{"hit_id": "h1", "t_contact_s": 12.0}, {"hit_id": "h2", "t_contact_s": 20.0}]
    write_files(tmp_path, rows)
    report = hf.check_session(SESSION, tmp_path, tmp_path / "raw")
    assert "no hits.parquet" in report["hit_table"]
    assert report["overlays"] == {"files": 2, "read_back": 2, "problems": {}}
    assert report["swings"]["read_back"] == 2 and report["swings"]["median_joints_found_at_contact"] == 33
    assert hf.main(["check", SESSION, "--sessions-dir", str(tmp_path), "--raw-dir", str(tmp_path / "raw")]) == 0

    (tmp_path / SESSION / "swings" / "h2.json").write_text("{not json")
    over = tmp_path / SESSION / "overlays" / "h1.json"
    data = json.loads(over.read_text())
    data["hit_id"], data["auto"] = "h9", False
    data["contact"].pop("image")
    over.write_text(json.dumps(data))
    report = hf.check_session(SESSION, tmp_path, tmp_path / "raw")
    found = report["overlays"]["problems"]["h1"]
    assert any("doesn't match" in p for p in found) and any('"auto"' in p for p in found)
    assert any("IMG_0001.MOV isn't in" in p for p in found)
    assert "not readable JSON" in report["swings"]["problems"]["h2"][0]
    assert hf.main(["check", SESSION, "--sessions-dir", str(tmp_path), "--raw-dir", str(tmp_path / "raw")]) == 1
    assert hf.main(["check", "2026-01-01-none", "--sessions-dir", str(tmp_path)]) == 2


def test_check_session_against_the_hit_table(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [{**r, "session": SESSION} for r in json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"]]
    (tmp_path / SESSION).mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / SESSION / "hits.parquet")
    timed = [r for r in rows if isinstance(r.get("t_contact_s"), (int, float))][:3]
    write_files(tmp_path, timed)

    report = hf.check_session(SESSION, tmp_path, tmp_path / "raw")
    assert report["hit_table"] == "read"
    assert report["overlays"]["read_back"] == 3 and not report["overlays"]["problems"]
    assert report["swings"]["read_back"] == 3 and not report["swings"]["problems"]
    assert len(report["hits_without"]["overlay"]) == len(rows) - 3

    # a swing whose contact frame is far from the hit table's contact time
    hid = timed[0]["hit_id"]
    path = tmp_path / SESSION / "swings" / f"{hid}.json"
    swing = json.loads(path.read_text())
    swing["contactFrame"] = max(0, swing["contactFrame"] - 24)  # 100 ms early
    path.write_text(json.dumps(swing))
    stray = hf.swing_record("not-a-hit", np.arange(0, 1, 1 / FPS), world_joints(np.arange(0, 1, 1 / FPS), 0.5),
                            t_contact_s=0.5)
    hf.write_swing(SESSION, stray, tmp_path)
    report = hf.check_session(SESSION, tmp_path, tmp_path / "raw")
    assert "ms from the moment of contact" in report["swings"]["problems"][hid][0]
    assert report["swings"]["problems"]["not-a-hit"] == ["no hit with this id in hits.parquet"]
    assert "hits with no overlay file" in hf.summary(report)


# ---- measure.build's skeleton files: posed frames, the moment of contact, the whole set --------------

def _posed(t: np.ndarray, contact: int) -> np.ndarray:
    """measure.body's plan with the follow-through: every 4th frame, full rate from 36 before to 24 after."""
    plan = np.union1d(np.arange(contact - 36 - 4 * 27, contact + 25 + 4 * 18, 4), np.arange(contact - 36, contact + 25))
    return plan[(plan >= 0) & (plan < len(t))]


def test_a_posed_swing_keeps_its_clip_frames_and_contact_is_the_moment_not_the_heard_time() -> None:
    t = np.arange(2000) / FPS + OFFSET_S
    contact = 1000
    travel = 3.5 / FPS  # the racket sound reaches the phone 14.6 ms after contact (measure/timing.py)
    plan = _posed(t, contact)
    vis = np.full((plan.size, 33), 0.9)
    vis[:, 16] = 0.3  # a wrist the pose model hardly saw
    rec = hf.swing_record("h1", t[plan], world_joints(t[plan], t[contact]), t_contact_s=t[contact] + travel,
                          sound_travel_s=travel, fps=FPS, clip_frames=plan, visibility=vis)
    frames = rec["frames"]
    assert frames[rec["contactFrame"]]["clipFrame"] == contact  # the frame at the moment of contact
    meta = rec["metadata"]
    assert meta["t_contact_s"] == pytest.approx(t[contact] + travel, abs=1e-6)  # still when it was heard
    assert meta["sound_travel_s"] == pytest.approx(travel, abs=1e-6)
    assert meta["t_hit_s"] == pytest.approx(t[contact], abs=1e-6) and meta["contact_from"] == "sound"
    clip = [f["clipFrame"] for f in frames]
    assert set(clip) <= set(plan.tolist()) and meta["first_frame"] == clip[0]
    assert frames[0]["t"] >= t[contact] - hf.BEFORE_S - 1e-6 and frames[-1]["t"] <= t[contact] + hf.AFTER_S + 1e-6
    lo, hi = meta["full_rate_frames"]
    assert (clip[lo], clip[hi]) == (contact - 36, contact + 24)  # the run of consecutive frames round contact
    assert clip[hi + 1] - clip[hi] == 4 and clip[lo] - clip[lo - 1] == 4
    assert frames[0]["visibility"][16] == 0.3 and frames[0]["visibility"][0] == 0.9
    assert rec["fps"] == FPS  # the capture rate, never measured from uneven frame times
    # The heard time read as contact would be 3.5 frames late: the old file.
    old = hf.swing_record("h1", t[plan], world_joints(t[plan], t[contact]), t_contact_s=t[contact] + travel,
                          fps=FPS, clip_frames=plan)
    assert old["frames"][old["contactFrame"]]["clipFrame"] in (contact + 3, contact + 4)


def test_clip_frames_visibility_and_travel_are_checked() -> None:
    t = np.arange(10) / FPS
    joints = world_joints(t, t[5])
    with pytest.raises(hf.HitFileError, match="clip_frames"):
        hf.swing_record("h", t, joints, t_contact_s=t[5], clip_frames=[1, 2, 3])
    with pytest.raises(hf.HitFileError, match="increasing"):
        hf.swing_record("h", t, joints, t_contact_s=t[5], clip_frames=[0, 1, 2, 3, 5, 4, 6, 7, 8, 9])
    with pytest.raises(hf.HitFileError, match="clip_frames"):
        hf.swing_record("h", t, joints, t_contact_s=t[5], clip_frames=[0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    with pytest.raises(hf.HitFileError, match="visibility"):
        hf.swing_record("h", t, joints, t_contact_s=t[5], visibility=np.ones((10, 32)))
    with pytest.raises(hf.HitFileError, match="sound_travel_s"):
        hf.swing_record("h", t, joints, t_contact_s=t[5], sound_travel_s=-0.01)


def test_write_swings_writes_the_set_and_removes_only_its_own_stale_files(tmp_path: Path) -> None:
    t = np.arange(400) / FPS
    rec = {hid: hf.swing_record(hid, t, world_joints(t, t[200]), t_contact_s=t[200])
           for hid in (f"{SESSION}-001", f"{SESSION}-002")}
    folder = tmp_path / SESSION / "swings"
    folder.mkdir(parents=True)
    keep = [folder / f"{SESSION}-IMG_0001-007.json", folder / "other-session-003.json", folder / "notes.json"]
    for k in keep:
        k.write_text("{}")
    (folder / f"{SESSION}-003.json").write_text("{}")  # a hit an earlier build numbered 3: stale now
    written = hf.write_swings(SESSION, rec, folder)
    assert sorted(p.name for p in written) == [f"{SESSION}-001.json", f"{SESSION}-002.json"]
    assert not (folder / f"{SESSION}-003.json").exists() and all(k.exists() for k in keep)
    back = json.loads((folder / f"{SESSION}-002.json").read_text())
    assert back["id"] == f"{SESSION}-002" and own_swing.align(back, float(t[200]))[1] == "sound"
    with pytest.raises(hf.HitFileError, match="has id"):
        hf.write_swings(SESSION, {"x": rec[f"{SESSION}-001"]}, folder)


def test_the_hackathon_physics_reads_a_posed_file_as_it_reads_every_frame() -> None:
    """model/learners.AssumedPhysics runs physics.compare on these files. Frames every 4th apart away from contact
    give the same PREDICTED ball as every frame: it reads only the full-rate stretch round contact."""
    from physics.compare import compare

    demo = own_swing.demo_swing(np.random.default_rng(4), "h", t_contact_s=0.5)
    t = np.array([f["t"] for f in demo["frames"]])
    J = np.array([f["joints"] for f in demo["frames"]], dtype=float)  # y up already, no racket points
    c = demo["contactFrame"]
    plan = _posed(t, c)
    full = hf.swing_record("h", t, J, t_contact_s=t[c], fps=FPS, axes="y-up")
    posed = hf.swing_record("h", t[plan], J[plan], t_contact_s=t[c], fps=FPS, axes="y-up", clip_frames=plan)
    assert len(posed["frames"]) < 0.5 * len(full["frames"])
    balls = [compare(sw, "straighten_elbow", 0.0, hand="R", side="forehand", intent=None, spot=None)["you"]["ball"]
             for sw in (full, posed)]
    assert balls[0]["speedKmh"] == balls[1]["speedKmh"] and balls[0]["frontWallHeightM"] == balls[1]["frontWallHeightM"]
    walls = [next(e["point"] for e in b["events"] if e["type"] == "front_wall") for b in balls]
    assert walls[0] == walls[1]
