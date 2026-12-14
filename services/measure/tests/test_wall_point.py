"""measure.wall_point: the ball on the front wall, found in the video at the wall sound.

Everything here is synthetic and MOCK: a squash court drawn from behind through a pinhole camera at spot A or B
(white front wall with its red tin, service and out lines, side walls, floor, a few static ball marks), and a
dark 40 mm ball flying in from the hitting spot, striking a known point on the front wall and coming back, with
motion blur (each frame is the average of 8 moments over its exposure). Frames are written losslessly (FFV1).
The pilot_eye.yaml wall clicks are the camera's projections of the tin and service line ends.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from acoustic.geometry import geometry_from_dict
from measure import fixes, wall_point
from measure.build import build_session, format_summary
from measure.fixes import travel_s, wall_map
from measure.frames import FrameClock
from measure.wall_point import (WallPointError, evaluate, format_eval, measure_clip, mode_for,
                                plan_jobs, wall_view)

cv2 = pytest.importorskip("cv2")

W, H, FOCAL = 960, 560, 1300.0  # the ball is about 5.5 px across at the front wall, as on a 1080p clip
FPS = 240.0
GRAVITY = np.array([0.0, -9.81, 0.0])
SPOT_A = ((3.2, 1.3, 9.5), (3.2, 1.7, 0.0))  # back wall centre, looking at the front wall
SPOT_B = ((6.0, 1.3, 9.6), (3.2, 1.7, 0.0))  # back corner on the forehand side
CONTACT = (5.4, 0.6, 5.0)  # court xyz: 1 m off the right (forehand) wall, 5 m from the front wall
TARGET = (5.6, 1.78, 0.0)  # session.yaml's target: 0.8 m from the forehand wall on the service line
NAME = "2026-12-03-wallsynth"
SESSION = {"hand": "right", "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3, "spot": "A"},
           "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
           "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78}, "feed": "none",
           "cross": {"from_forehand_wall_m": 1.5, "height_m": 1.0}}
# The found point must be this close to the true one (and inside its own wall_unc_m): clean and noisy clips.
TOL_M, TOL_NOISY_M = 0.02, 0.04


# ---- the synthetic court ---------------------------------------------------------------------------------

@dataclass
class Camera:
    pos: np.ndarray
    R: np.ndarray  # rows: the camera's right, down and forward axes in court coordinates

    @classmethod
    def at(cls, pos, look_at) -> "Camera":
        pos = np.asarray(pos, float)
        fwd = np.asarray(look_at, float) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        return cls(pos, np.stack([right, np.cross(fwd, right), fwd]))

    def project(self, X) -> tuple[np.ndarray, np.ndarray]:
        c = (np.atleast_2d(np.asarray(X, float)) - self.pos) @ self.R.T
        return np.column_stack([FOCAL * c[:, 0] / c[:, 2] + W / 2, FOCAL * c[:, 1] / c[:, 2] + H / 2]), c[:, 2]

    def wall_px(self) -> dict[str, list[float]]:
        pts = {"tin_left": (0.0, 0.48), "tin_right": (6.4, 0.48), "service_left": (0.0, 1.78), "service_right": (6.4, 1.78)}
        return {k: [round(float(v), 2) for v in self.project([[x, y, 0.0]])[0][0]] for k, (x, y) in pts.items()}


def court(cam: Camera, rng: np.random.Generator) -> np.ndarray:
    """The empty court as grey levels: front wall, its lines, side walls, floor, ceiling, and static ball marks."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - W / 2) / FOCAL, (v - H / 2) / FOCAL, np.ones_like(u)], axis=-1) @ cam.R
    p = cam.pos
    best = np.full(u.shape, np.inf)
    kind = np.zeros(u.shape, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, t in enumerate(((0.0 - p[2]) / d[..., 2], (0.0 - p[0]) / d[..., 0], (6.4 - p[0]) / d[..., 0],
                               (0.0 - p[1]) / d[..., 1], (6.0 - p[1]) / d[..., 1])):
            ok = (t > 0) & (t < best)
            best[ok], kind[ok] = t[ok], k
    hit = p + d * best[..., None]
    img = np.select([kind == 0, kind <= 2, kind == 3], [208.0, 185.0, 140.0], 70.0)
    y = hit[..., 1]
    front = kind == 0
    img[front & (y < 0.43)] = 150.0  # the tin
    for lo, hi in ((0.43, 0.48), (1.755, 1.805), (4.52, 4.57)):  # red lines, grey through the phone's conversion
        img[front & (y >= lo) & (y <= hi)] = 85.0
    for _ in range(6):  # old ball marks: still, so the background keeps them
        x0, y0 = rng.uniform(0.5, 5.9), rng.uniform(0.6, 3.0)
        c, _ = cam.project([[x0, y0, 0.0]])
        cv2.circle(img, (int(c[0, 0]), int(c[0, 1])), 2, 120.0, -1)
    return img


def flight(contact, wall, flight_s: float, t_impact: float):
    """Court xyz at times t: gravity from contact to the wall point in flight_s, then a rebound that keeps 75% of
    the speed along the wall and 30% of the speed into it (physics/ball.py's estimates)."""
    contact, wall = np.asarray(contact, float), np.asarray(wall, float)
    v0 = (wall - contact - 0.5 * GRAVITY * flight_s ** 2) / flight_s
    vi = v0 + GRAVITY * flight_s
    vo = np.array([0.75 * vi[0], 0.75 * vi[1], -0.3 * vi[2]])

    def at(t):
        t = np.atleast_1d(np.asarray(t, float))[:, None]
        tau, s = t - (t_impact - flight_s), t - t_impact
        return np.where(s < 0, contact + v0 * tau + 0.5 * GRAVITY * tau ** 2, wall + vo * s + 0.5 * GRAVITY * s ** 2)
    return at


@dataclass
class Clip:
    path: Path
    frames: FrameClock
    t_impacts: list[float]
    walls: list[np.ndarray]  # court xyz where each ball struck
    cam: Camera

    @property
    def t_impact(self) -> float:
        return self.t_impacts[0]

    @property
    def wall(self) -> np.ndarray:
        return self.walls[0]


def write_clip(path: Path, *, spot=SPOT_A, wall=TARGET, flight_s: float = 0.128, n: int = 72, impact_frame: float = 36.4,
               noise: float = 1.5, flicker: float = 0.0, distractor: bool = False, ball: bool = True,
               exposure: float = 1.0, seed: int = 0, name_as: str | None = None,
               drives: list[tuple[tuple, float, float]] | None = None, fps: float = FPS,
               player: bool = False) -> Clip:
    """A lossless clip of one drive (or several: drives = [(wall point, flight s, impact frame), ...], each ball
    seen from 125 ms (30 frames at 240 fps) before its impact to 83 ms after). impact_frame: when the ball strikes
    the wall, in frames from the first. fps: the clip's frame rate (a stock phone camera's 60 or 120); the blur is
    the ball integrated over the exposure (exposure: its share of the frame). player: a player-sized dark body,
    swaying, a few balls clear of the leftmost impact (the balls fly in from the right)."""
    rng = np.random.default_rng(seed)
    cam = Camera.at(*spot)
    bg = court(cam, rng)
    t = np.arange(n) / fps + 0.010  # each frame's time on the audio clock (the video starts 10 ms after the sound)
    drives = drives or [(wall, flight_s, impact_frame)]
    paths = [(float(t[0] + fi / fps), flight(CONTACT, w, fs, float(t[0] + fi / fps))) for w, fs, fi in drives]
    n_sub = 8 * max(1, round(FPS / fps))  # moments per exposure: 8 at 240 fps, more for a longer streak
    tmp = path.with_suffix(".avi")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), fps, (W, H), isColor=False)
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    rows = np.arange(H)[:, None]
    for i, ti in enumerate(t):
        img = bg.copy()
        live = [at for t_imp, at in paths if -30 <= (ti - t_imp) * FPS <= 20] if ball else []
        for at in live:
            sub = ti + (np.arange(n_sub) + 0.5) / n_sub * exposure / fps  # the exposure starts at the frame's time
            px, z = cam.project(at(sub))
            cov = np.zeros((H, W))
            for (cx, cy), zz in zip(px, z):
                if zz <= 0.5:
                    continue
                r = FOCAL * 0.020 / zz
                x0, x1 = int(max(0, cx - r - 2)), int(min(W, cx + r + 3))
                y0, y1 = int(max(0, cy - r - 2)), int(min(H, cy + r + 3))
                if x0 >= x1 or y0 >= y1:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
                cov[y0:y1, x0:x1] += np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0) / len(sub)
            img = img * (1 - cov) + 25.0 * cov
        if player:  # its right edge 4 balls left of the leftmost impact, 90 px lower, swaying 10 px at 1.5 Hz
            imp, zs = cam.project([d[0] for d in drives])
            (ix, iy), z = imp[int(np.argmin(imp[:, 0]))], zs[int(np.argmin(imp[:, 0]))]
            px_ball = FOCAL * 0.040 / z
            cx = ix - 4 * px_ball - 40 + 10 * math.sin(2 * math.pi * 1.5 * ti)
            cv2.ellipse(img, (int(cx), int(iy + 90)), (40, 110), 0, 0, 360, 45.0, -1)
            cv2.circle(img, (int(cx) + 4, int(iy - 40)), 22, 40.0, -1)
        if distractor:  # a racket head swinging through the top right of the wall, big and dark
            cx, cy = 860 - 9 * i * FPS / fps, 60 + 2 * i * FPS / fps
            cv2.ellipse(img, (int(cx), int(cy)), (34, 22), 30, 0, 360, 40.0, -1)
        if flicker:  # mains flicker at 100 Hz plus the rolling shutter's bands
            img = img * (1 + flicker * math.sin(2 * math.pi * 100 * ti)) * (1 + 0.6 * flicker * np.sin(rows / 37.0 + 9 * ti))
        img = img + rng.normal(0.0, noise, img.shape)
        out.write(np.clip(np.round(img), 0, 255).astype(np.uint8))
    out.release()
    final = path if name_as is None else path.with_name(name_as)
    os.replace(tmp, final)  # an AVI under a .mov name reads the same (the container is found from its content)
    return Clip(final, FrameClock(t=t, fps=fps, source="test"), [p[0] for p in paths],
                [np.asarray(d[0], float) for d in drives], cam)


def _geo(spot=SPOT_A):
    raw = json.loads(json.dumps(SESSION))
    if spot is SPOT_B:
        raw["phone"].update(from_front_wall_m=9.6, from_forehand_wall_m=0.4, spot="B")
    return geometry_from_dict(raw)


def _heard(clip: Clip, geo, k: int = 0) -> float:
    """The wall sound's time at the phone: the impact plus the sound's travel from the true wall point."""
    return clip.t_impacts[k] + travel_s(geo, clip.walls[k])[1]


def _find(clip: Clip, geo, t_walls=None):
    wm, why = wall_map({"wall_px": {"A": clip.cam.wall_px()}}, "A")
    assert wm is not None, why
    view = wall_view(wm, geo, {})
    jobs = plan_jobs(t_walls if t_walls is not None else [_heard(clip, geo)], clip.frames, geo)
    found, rep = measure_clip(clip.path, clip.frames, jobs, view, geo, keep_tiles=True)
    return found, rep, view


def _err(f, clip: Clip, geo, k: int = 0) -> float:
    return math.hypot(f.wall_x_m - geo.forehand_x(clip.walls[k][0]), f.wall_y_m - clip.walls[k][1])


# ---- turning it on -----------------------------------------------------------------------------------------

def test_off_unless_session_yaml_or_the_flag_says_auto():
    assert mode_for({})[0] == "off" and mode_for({"wall_points": False})[0] == "off"
    assert mode_for({"wall_points": "auto"}) == ("auto", "session.yaml wall_points")
    assert mode_for({"wall_points": "auto"}, "off") == ("off", "--wall-points")
    assert mode_for({}, "AUTO") == ("auto", "--wall-points")
    for bad in ({"wall_points": "yes"}, {"wall_points": 1}):
        with pytest.raises(WallPointError, match="wall_points must be auto or off"):
            mode_for(bad)
    with pytest.raises(WallPointError):
        mode_for({}, "on")


def test_the_wall_sound_was_made_its_travel_before_it_was_heard(tmp_path):
    geo = _geo()
    frames = FrameClock(t=np.arange(400) / FPS, fps=FPS, source="test")
    _, d3c = travel_s(geo, None)
    job = plan_jobs([1.0, None, 99.0], frames, geo)
    assert job[1] is None and job[2] is None  # no wall sound; outside the video
    assert job[0].t_made_s == pytest.approx(1.0 - d3c) and 0.027 < d3c < 0.030  # about 7 frames from spot A
    assert job[0].made_frame == frames.index_of(1.0 - d3c) and job[0].window == (job[0].made_frame - wall_point.WINDOW_FRAMES,
                                                                       job[0].made_frame + wall_point.WINDOW_FRAMES)


# ---- the detector on synthetic clips ----------------------------------------------------------------------------

def test_spot_a_finds_the_point_within_2_cm_and_its_uncertainty_covers_it(tmp_path):
    geo = _geo()
    clip = write_clip(tmp_path / "a.avi")
    (f,), rep, _ = _find(clip, geo)
    assert f.ok, f.why
    err = _err(f, clip, geo)
    assert err <= TOL_M and err <= f.wall_unc_m
    assert f.clear  # from behind the centre, the ball's image turns sharply at the wall
    assert 0.01 <= f.wall_unc_m <= 0.08
    assert f.miss_m == pytest.approx(math.hypot(f.wall_x_m - 0.8, f.wall_y_m - 1.78), abs=2e-4)
    assert abs(f.impact_frame - clip.frames.index_of(clip.t_impact)) <= 1
    assert abs(f.gap_frames) <= 1.0  # the video's turn agrees with the sound's moment within a frame
    assert rep["ball_px"] == pytest.approx(5.5, abs=0.6) and "through the wall mapping" in rep["ball_px_basis"]
    assert sorted(f.tiles) == list(range(f.impact_frame - 2, f.impact_frame + 3))


def test_spot_b_s_weak_turn_still_finds_the_point(tmp_path):
    geo = _geo(SPOT_B)
    clip = write_clip(tmp_path / "b.avi", spot=SPOT_B, seed=1)
    (f,), _, _ = _find(clip, geo)
    assert f.ok, f.why
    err = _err(f, clip, geo)
    assert err <= TOL_M and err <= f.wall_unc_m


def test_a_ball_that_misses_the_target_gets_its_own_point_and_miss(tmp_path):
    geo = _geo()
    wall = (3.9, 2.6, 0.0)  # 2.5 m from the forehand wall, 2.6 m up: 1.98 m from the target
    clip = write_clip(tmp_path / "miss.avi", wall=wall, flight_s=0.14, impact_frame=40.7, seed=2)
    (f,), _, _ = _find(clip, geo)
    assert f.ok, f.why
    assert _err(f, clip, geo) <= min(TOL_M, f.wall_unc_m)
    assert f.wall_x_m == pytest.approx(2.5, abs=TOL_M) and f.wall_y_m == pytest.approx(2.6, abs=TOL_M)
    assert f.miss_m == pytest.approx(math.hypot(5.6 - 3.9, 1.78 - 2.6), abs=TOL_M)


def test_noise_flicker_and_a_racket_still_find_it_or_say_why(tmp_path):
    geo = _geo()
    clip = write_clip(tmp_path / "noisy.avi", noise=6.0, flicker=0.05, distractor=True, seed=3)
    (f,), rep, _ = _find(clip, geo)
    assert f.ok, f.why
    err = _err(f, clip, geo)
    assert err <= TOL_NOISY_M and err <= f.wall_unc_m
    assert rep["noise_grey"][0] > 1.0


def test_no_ball_in_the_frames_fails_and_says_why(tmp_path):
    geo = _geo()
    clip = write_clip(tmp_path / "empty.avi", ball=False, noise=3.0, seed=4)
    (f,), _, _ = _find(clip, geo, t_walls=[clip.t_impact + 0.0286])
    assert not f.ok and f.why == "no ball track at the wall" and f.wall_x_m is None


def test_a_wall_sound_far_from_the_ball_s_turn_fails(tmp_path):
    geo = _geo()
    clip = write_clip(tmp_path / "late.avi", seed=5)
    (f,), _, _ = _find(clip, geo, t_walls=[_heard(clip, geo) + 6 / FPS])  # the sound says 6 frames later
    assert not f.ok and f.why.startswith("turn more than 3 frames from the wall sound")


def test_a_clip_s_offset_comes_from_its_clear_turns(tmp_path):
    """Three drives in one clip whose sound runs 4 frames behind the picture (as a phone's sound-to-picture offset
    would): alone each would fail, but the clip's clear turns agree on the offset, so all three are found."""
    geo = _geo()
    walls = [(5.6, 1.78, 0.0), (5.0, 2.2, 0.0), (5.9, 1.3, 0.0)]
    clip = write_clip(tmp_path / "three.avi", n=180, noise=1.0, seed=10,
                      drives=[(w, 0.128, 36.3 + 50 * k) for k, w in enumerate(walls)])
    heard = [_heard(clip, geo, k) + 4 / FPS for k in range(3)]
    found, rep, _ = _find(clip, geo, t_walls=heard)
    assert rep["offset_frames"] == pytest.approx(-4.0, abs=0.6) and rep["clear_turns"] == 3
    for k, f in enumerate(found):
        assert f.ok, f.why
        assert _err(f, clip, geo, k) <= min(TOL_M, f.wall_unc_m)
    (alone,), _, _ = _find(clip, geo, t_walls=heard[:1])  # one hit alone has no offset to lean on
    assert not alone.ok and alone.why.startswith("turn more than 3 frames") and alone.gap_frames == pytest.approx(-4, abs=1)


# ---- measure.build ----------------------------------------------------------------------------------------------

def _yaml(extra: str = "") -> str:
    s = SESSION
    return ("hand: right\n"
            f"phone: {{from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3, spot: A}}\n"
            "hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}\n"
            "target: {from_forehand_wall_m: 0.8, height_m: 1.78}\n"
            f"cross: {{from_forehand_wall_m: {s['cross']['from_forehand_wall_m']}, height_m: {s['cross']['height_m']}}}\n"
            "feed: none\n" + extra)


def _build_session(tmp_path: Path, extra: str = "", eye: bool = True) -> tuple[Path, Clip]:
    folder = tmp_path / "data" / "raw" / "sessions" / NAME
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(_yaml(extra))
    clip = write_clip(folder / "phone" / "gc.avi", name_as="GC_20261203-101500_A1.mov", seed=7)
    us = np.round((clip.frames.t - clip.frames.t[0]) * 1e6).astype(int)
    sidecar = {"schema": "ghostcapture-sidecar/1", "block": "A1",
               "clock": {"first_video_frame_utc_ms": 1_796_300_000_010.0, "first_audio_sample_utc_ms": 1_796_300_000_000.0},
               "recording": {"duration_s": 0.31}, "frames": {"count": int(us.size), "frame_times_us": us.tolist()},
               "video": {"fps": FPS}}
    (folder / "phone" / "GC_20261203-101500_A1.json").write_text(json.dumps(sidecar))
    if eye:
        wp = {**clip.cam.wall_px(), "cross": _cross_px(clip)}
        (folder / "pilot_eye.yaml").write_text("wall_px:\n  A:\n" + "".join(f"    {k}: {v}\n" for k, v in wp.items()))
    return folder, clip


def _cross_px(clip: Clip) -> list[float]:
    c, _ = clip.cam.project([[6.4 - 1.5, 1.0, 0.0]])
    return [round(float(c[0, 0]), 2), round(float(c[0, 1]), 2)]


def _stubs(clip: Clip, geo, t_contact: float):
    heard = _heard(clip, geo)

    def analyse(path, geometry=None, feed=None, watch_turn_dps=None):
        return {"hits": [{"t_racket_s": t_contact, "t_racket_unc_ms": 0.2, "t_wall_s": round(heard, 5),
                          "t_wall_unc_ms": 0.3, "flags": []}], "counts": {"racket": 1}, "duration_s": 0.31}

    def media(path):
        return {"video_start_s": 0.010, "audio_start_s": 0.0}

    return analyse, media


def test_the_build_leaves_it_off_by_default_and_fills_the_columns_when_on(tmp_path, capsys):
    folder, clip = _build_session(tmp_path)
    geo = _geo()
    t_contact = clip.t_impact - 0.128 + travel_s(geo)[0]
    analyse, media = _stubs(clip, geo, t_contact)

    rows, summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False)
    (r,) = rows
    assert r["src_wall_point"] == "failed" and r["wall_x_m"] is None and summary["wall_points"]["mode"] == "off"
    assert "wall_points" not in summary["recordings"][0]
    speed_before = r["speed_launch_mps"]

    rows, summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False, wall_points="auto")
    (r,) = rows
    assert r["src_wall_point"] == "auto", r["flags"]
    assert math.hypot(r["wall_x_m"] - 0.8, r["wall_y_m"] - 1.78) <= min(TOL_M, r["wall_unc_m"])
    assert r["miss_m"] == pytest.approx(math.hypot(r["wall_x_m"] - 0.8, r["wall_y_m"] - 1.78), abs=2e-4)
    assert r["t_wall_s"] == pytest.approx(_heard(clip, geo), abs=1e-5)  # the heard time, unchanged
    flags = r["flags"].split("; ")
    assert "launch angles use the taped hitting spot" in flags and "wall point not measured yet" not in flags
    assert -10.0 < r["launch_elev_deg"] < 40.0 and -45.0 < r["launch_dir_deg"] < 45.0  # solved with the found point
    assert not any(f.startswith("no launch angles") for f in flags)
    assert "speed assumes the ball hit the target" not in flags and r["speed_launch_mps"] != speed_before
    rep = summary["recordings"][0]["wall_points"]
    assert rep["found"] == 1 and rep["failed"] == 0 and summary["wall_points"] == {"mode": "auto", "basis": "--wall-points"}
    assert "wall points auto 1/1" in format_summary(summary, rows)

    (folder / "session.yaml").write_text(_yaml("wall_points: auto\n"))
    rows, summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False)
    assert rows[0]["src_wall_point"] == "auto" and summary["wall_points"]["basis"] == "session.yaml wall_points"
    rows, _ = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False, wall_points="off")
    assert rows[0]["src_wall_point"] == "failed"


def test_a_hand_click_always_wins_and_no_mapping_never_runs(tmp_path):
    folder, clip = _build_session(tmp_path, "wall_points: auto\n")
    geo = _geo()
    t_contact = clip.t_impact - 0.128 + travel_s(geo)[0]
    analyse, media = _stubs(clip, geo, t_contact)
    path = tmp_path / "data" / "processed" / "sessions" / NAME / fixes.FIXES_FILE
    px, _ = clip.cam.project([[6.4 - 1.2, 1.5, 0.0]])  # a click somewhere else: 1.2 m from the forehand wall, 1.5 m up
    fixes.append_record(path, {"v": 1, "id": "f1", "at": "2026-12-03T20:00:00Z", "action": "fix", "session": NAME,
                               "hit_id": f"{NAME}-001", "clip": clip.path.name, "sound_t_contact_s": round(t_contact, 6),
                               "contact": None, "wall": {"frame": 40, "ball_px": [float(px[0, 0]), float(px[0, 1])],
                                                         "time": "sound"}, "changed": [], "old": {}})
    (r,), summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False)
    assert r["src_wall_point"] == "hand" and r["wall_x_m"] == pytest.approx(1.2, abs=0.01)
    rep = summary["recordings"][0]["wall_points"]
    assert rep["hand"] == 1 and rep["found"] == 0 and "wall point not found" not in (r["flags"] or "")

    path.unlink()
    (folder / "pilot_eye.yaml").unlink()
    (r,), summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False)
    assert r["src_wall_point"] == "failed" and r["wall_x_m"] is None
    why = "no wall clicks for spot A in pilot_eye.yaml (wall_px)"
    assert f"wall point auto not run: {why}" in r["flags"].split("; ")
    assert summary["recordings"][0]["wall_points"]["not_run"] == why


def test_a_failed_detection_is_failed_with_its_reason(tmp_path):
    folder, clip = _build_session(tmp_path, "wall_points: auto\n")
    geo = _geo()
    analyse, media = _stubs(clip, geo, 0.05)

    def far(path, **kw):  # a wall sound 9 frames after the ball's real turn
        out = analyse(path, **kw)
        out["hits"][0]["t_wall_s"] = round(out["hits"][0]["t_wall_s"] + 9 / FPS, 5)
        return out

    (r,), summary = build_session(folder, analyse_fn=far, media_fn=media, pose=False)
    assert r["src_wall_point"] == "failed" and r["wall_x_m"] is None and r["wall_unc_m"] is None
    assert any(f.startswith("wall point not found: ") for f in r["flags"].split("; "))
    assert summary["recordings"][0]["wall_points"]["failed"] == 1


# ---- the eval -------------------------------------------------------------------------------------------------

def test_the_eval_compares_with_hand_clicks_and_the_cross_and_writes_only_its_sheets(tmp_path, monkeypatch):
    from measure.build import write_summary, write_table

    folder, clip = _build_session(tmp_path)
    geo = _geo()
    t_contact = clip.t_impact - 0.128 + travel_s(geo)[0]
    analyse, media = _stubs(clip, geo, t_contact)
    rows, summary = build_session(folder, analyse_fn=analyse, media_fn=media, pose=False)
    processed = tmp_path / "data" / "processed" / "sessions" / NAME
    write_table(rows, processed / "hits.parquet")
    write_summary(summary, processed / "summary.json")
    px, _ = clip.cam.project([clip.wall])  # a hand click on the true point
    fixes.append_record(processed / fixes.FIXES_FILE, {
        "v": 1, "id": "f1", "at": "x", "action": "fix", "session": NAME, "hit_id": rows[0]["hit_id"],
        "clip": clip.path.name, "sound_t_contact_s": rows[0]["t_contact_s"], "contact": None,
        "wall": {"frame": 45, "ball_px": [float(px[0, 0]), float(px[0, 1])], "time": "sound"}, "changed": [], "old": {}})
    (folder / "pilot_eye.yaml").write_text((folder / "pilot_eye.yaml").read_text()
                                           + f"wall_frames:\n  {rows[0]['hit_id']}: {clip.frames.index_of(clip.t_impact)}\n")
    before = {p.name: p.read_bytes() for p in processed.iterdir() if p.is_file()}

    def clock(take):
        return clip.frames

    res = evaluate(str(folder), frame_clock_fn=clock)
    t = res["totals"]
    assert t["hits"] == 1 and t["found"] == 1 and t["compared"] == 1 and t["wrong"] == 0 and t["outside_unc"] == 0
    assert t["error_cm_median"] <= 100 * TOL_M and t["eye_within_1_frame"] == 1
    assert res["cross"]["A"]["error_cm"] < 1.0  # the projected clicks are exact, so the cross maps to itself
    c = res["clips"][0]
    assert c["travel_ms"] == pytest.approx(1000 * travel_s(geo)[1], abs=0.01) and c["offset_basis"].startswith("none")
    sheets = [Path(p) for p in c["sheets"]]
    assert sheets and all(p.is_file() and p.stat().st_size > 1000 for p in sheets)
    assert cv2.imread(str(sheets[0])) is not None and (processed / "wall_point_eval" / "eval.json").is_file()
    text = format_eval(res)
    assert "1 found, 0 failed" in text and "Against 1 hand clicks" in text and "Nothing in hits.parquet" in text
    after = {p.name: p.read_bytes() for p in processed.iterdir() if p.is_file()}
    assert after == before  # the table, summary and fixes are untouched

    assert wall_point.main(["--eval", str(tmp_path / "nowhere" / NAME)]) == 2
