"""measure.wall_clocks: the front-wall points and the three-clock strip the Ghost page reads.

Every recording here is synthetic and tiny (a 2 s click track, a made-up sidecar and a made-up watch
recording), written to pytest's tmp_path. Nothing is read from data/.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from acoustic.geometry import geometry_from_dict
from coach.hits import HitTable, HitTableError, load_mock
from measure import wall_clocks
from measure.frames import frame_clock
from measure.wall_clocks import ClocksUnavailable, frames_lane, sound_lane, three_clocks, wall_points, watch_lane
from sync.clocks import ClockFit
from wrist.load import Recording

SESSION = "2026-12-03-synth"
GEO = {
    "session": SESSION, "hand": "right",
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
    "target": {"from_forehand_wall_m": 0.9, "height_m": 1.5},
}
SESSION_YAML = """\
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3, spot: A}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
target: {from_forehand_wall_m: 0.9, height_m: 1.5}
feed: none
"""
RATE = 48000
CLICK_S = 1.0  # the racket sound in the synthetic clip
OFFSET_S = 100.0  # watch clock = phone clock + 100 s


def _table(rows: list[dict], mock: bool = False) -> HitTable:
    base = {"block": "A1", "clip": "GC_A1.wav", "src_wall_point": None, "clean": False, "flags": ""}
    return HitTable(session=SESSION, rows=[{**base, **r} for r in rows], source="test", mock=mock,
                    geometry=geometry_from_dict(GEO), geometry_label="MEASURED")


# ---- the front wall -------------------------------------------------------------------------------------

def test_the_mock_table_gives_mock_wall_points_the_court_and_the_target():
    table = load_mock()
    out = wall_points(table)
    assert out["mock"] is True and out["label"] == "MOCK" and out["hand"] == "right"
    assert out["court"] == {"width_m": 6.40, "tin_m": 0.48, "service_line_m": 1.78, "out_line_m": 4.57,
                            "x_from": "forehand side wall", "source": out["court"]["source"]}
    assert out["target"] == {"wall_x_m": 0.8, "wall_y_m": 1.78, "label": "MOCK"}
    assert [h["hit_id"] for h in out["hits"]] == table.ids()
    with_point = [h for h in out["hits"] if h["wall_x_m"] is not None]
    assert out["measured"] == len(with_point) > 0 and out["not_measured"] == len(table.rows) - len(with_point)
    assert all(h["label"] == "MOCK" and h["wall_unc_m"] is not None for h in with_point)
    first = table.rows[0]
    assert out["hits"][0]["wall_x_m"] == first["wall_x_m"] and out["hits"][0]["miss_m"] == first["miss_m"]


def test_hits_with_no_wall_point_say_why_and_hand_clicked_points_say_so():
    table = _table([
        {"hit_id": "h1", "hit_no": 1, "src_wall_point": "failed",
         "flags": "no wall sound; wall point not measured yet; watch not measured yet"},
        {"hit_id": "h2", "hit_no": 2, "src_wall_point": "failed", "flags": "wall point not measured yet"},
        {"hit_id": "h3", "hit_no": 3, "src_wall_point": "hand", "wall_x_m": 1.1, "wall_y_m": 1.6,
         "wall_unc_m": 0.05, "miss_m": 0.22, "clean": True},
        {"hit_id": "h4", "hit_no": 4, "src_wall_point": "failed", "wall_x_m": float("nan")},
    ])
    out = wall_points(table)
    assert out["label"] == "MEASURED" and out["mock"] is False
    assert out["target"] == {"wall_x_m": 0.9, "wall_y_m": 1.5, "label": "MEASURED"}
    assert out["measured"] == 1 and out["hand_clicked"] == 1 and out["not_measured"] == 3
    assert out["why_not"] == [["wall point not measured yet", 2], ["wall point failed", 1]]
    h1, h2, h3, h4 = out["hits"]
    assert h1["label"] is None and h1["why_not"] == "wall point not measured yet" and h1["wall_x_m"] is None
    assert h3 == {"hit_id": "h3", "block": "A1", "hit_no": 3, "clean": True, "wall_x_m": 1.1, "wall_y_m": 1.6,
                  "wall_unc_m": 0.05, "miss_m": 0.22, "src_wall_point": "hand", "label": "MEASURED", "why_not": None}
    assert h4["wall_x_m"] is None and h4["why_not"] == "wall point failed"  # NaN is not a point


# ---- the lanes ------------------------------------------------------------------------------------------

def _click_track(duration_s: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-3, int(duration_s * RATE))  # a quiet room
    i = int(CLICK_S * RATE)
    x[i:i + 48] += 0.8 * np.exp(-np.arange(48) / 10.0)  # a sharp knock, 1 ms long
    x[int(1.13 * RATE):int(1.13 * RATE) + 48] += 0.3  # the wall, 130 ms later
    return x


def test_sound_level_bins_find_the_racket_sound():
    lane = sound_lane(_click_track(), RATE, CLICK_S - 0.3, CLICK_S + 0.3)
    assert lane["unit"] == "dBFS" and lane["bin_ms"] == 0.5 and lane["rate_hz"] == RATE
    assert len(lane["t_s"]) == len(lane["level_db"]) == 1200
    assert lane["peak_t_s"] == pytest.approx(CLICK_S, abs=0.0006)
    assert lane["peak_db"] > -10 and np.median(lane["level_db"]) == pytest.approx(-60, abs=3)
    # Silence floors at SILENCE_DB instead of minus infinity; a window off the end is None.
    assert sound_lane(np.zeros(RATE), RATE, 0.2, 0.4)["level_db"][0] == wall_clocks.SILENCE_DB
    assert sound_lane(np.zeros(RATE), RATE, 5.0, 5.6) is None


def test_frame_ticks_keep_dropped_frames_as_gaps_and_find_the_contact_frame():
    fps = 240.0
    t = np.arange(480) / fps
    t = np.delete(t, [250, 251])  # two dropped frames
    lane = frames_lane(t, fps, "GhostCapture sidecar time stamps", 0.8, 1.4, contact_frame=240)
    assert lane["first_index"] == int(np.ceil(0.8 * fps)) and lane["fps"] == 240.0
    assert lane["contact_frame"] == 240 and lane["contact_frame_t_s"] == pytest.approx(1.0)
    assert lane["gaps_s"] == [[pytest.approx(249 / fps, abs=1e-6), pytest.approx(252 / fps, abs=1e-6)]]
    assert all(0.8 <= x <= 1.4 for x in lane["t_s"])
    assert frames_lane(t, fps, "x", 5.0, 6.0, None) is None


def _fit() -> ClockFit:
    phone = np.array([0.5, 1.0, 1.5, 1.9])
    return ClockFit(offset_s=OFFSET_S, drift_ppm=0.0, drift_fitted=False, x_mean=float(phone.mean()),
                    sxx=float(((phone - phone.mean()) ** 2).sum()), sigma_s=0.001, n=4, drift_prior_unc_ppm=50.0,
                    phone_s=phone, watch_s=phone + OFFSET_S)


def _recording(gap: tuple[float, float] | None = (OFFSET_S + 1.06, OFFSET_S + 1.11), mock: bool = False) -> Recording:
    t = OFFSET_S + np.arange(0.0, 2.0, 0.01)  # 100 Hz on the watch's clock
    gyro = np.zeros((t.size, 3))
    gyro[:, 2] = np.radians(1500.0) * np.exp(-0.5 * ((t - OFFSET_S - CLICK_S) / 0.04) ** 2)
    return Recording(t=t, acc=np.zeros((t.size, 3)), gyro=gyro, quat=None, rate_hz=100.0, orientation="none",
                     mock=mock, source="synthetic", device="watch", gaps=() if gap is None else (gap,))


def test_watch_samples_go_on_the_phone_clock_and_gaps_stay_gaps():
    lane = watch_lane(_recording(), _fit(), CLICK_S - 0.3, CLICK_S + 0.3)
    t = np.array(lane["t_s"])
    assert lane["device"] == "watch" and lane["rate_hz"] == 100.0 and lane["label"] == "MEASURED"
    assert t.min() >= CLICK_S - 0.3 and t.max() <= CLICK_S + 0.3
    # No sample strictly inside the gap: those grid points were made up by interpolation.
    assert not np.any((t > 1.06 + 1e-9) & (t < 1.11 - 1e-9))
    assert lane["gaps_s"] == [[pytest.approx(1.06), pytest.approx(1.11)]]
    assert lane["peak_t_s"] == pytest.approx(CLICK_S, abs=0.006) and lane["peak_rate_dps"] == pytest.approx(1500, rel=0.01)
    assert len(lane["t_s"]) == len(lane["rate_dps"]) == 61 - 4  # 0.70..1.30 s, minus 1.07..1.10
    assert watch_lane(_recording(), _fit(), 10.0, 10.6) is None


# ---- one hit end to end ------------------------------------------------------------------------------------

def _write_wav(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _sidecar(duration_s: float = 2.0, fps: float = 240.0) -> dict:
    us = np.round(np.arange(int(duration_s * fps)) * 1e6 / fps).astype(int)
    return {"schema": "ghostcapture-sidecar/1", "block": "A1",
            "clock": {"first_video_frame_utc_ms": 1.7963e12, "first_audio_sample_utc_ms": 1.7963e12},
            "recording": {"duration_s": duration_s}, "frames": {"count": int(us.size), "frame_times_us": us.tolist()},
            "video": {"fps": fps}}


def _session(tmp_path: Path, watch: bool = True, sync: bool = True) -> tuple[Path, Path]:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    folder = raw / SESSION
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(SESSION_YAML)
    _write_wav(folder / "phone" / "GC_A1.wav", _click_track())
    (folder / "phone" / "GC_A1.json").write_text(json.dumps(_sidecar()))
    if watch:
        (folder / "phone" / "GC_A1_watch").mkdir()  # the readers are stubbed: an empty folder is enough
    if sync:
        (processed / SESSION / "sync").mkdir(parents=True)
        pairs = [{"phone_s": p, "watch_s": p + OFFSET_S} for p in (0.5, 1.0, 1.5, 1.9)]
        (processed / SESSION / "sync" / "GC_A1.json").write_text(json.dumps({
            "label": "MEASURED", "method": "racket knocks matched to sounds", "offset_s": OFFSET_S,
            "drift_ppm": 0.0, "drift_fitted": False, "n_impacts": 4, "rms_ms": 0.0, "pairs": pairs,
            "sound_delay_ms": 13.12, "sound_delay_basis": "session geometry: contact to phone 4.50 m at 343.0 m/s"}))
    return raw, processed


def _frames_from_sidecar(take):
    return frame_clock(Path("clip.mov"), take.sidecar, {})  # the .wav stands in for a .mov with this sidecar


def _hit(**extra) -> dict:
    return {"hit_id": "h1", "hit_no": 1, "t_contact_s": CLICK_S, "t_wall_s": 1.13, "contact_frame": 240,
            "sync_unc_ms": 1.2, **extra}


def test_three_clocks_for_one_hit_from_the_session_files(tmp_path):
    raw, processed = _session(tmp_path)
    out = three_clocks(_table([_hit()]), "h1", raw_dir=raw, processed_dir=processed,
                       frames_fn=_frames_from_sidecar, recording_fn=lambda path: _recording())
    assert out["label"] == "MEASURED" and out["missing"] == {}
    assert out["hit_id"] == "h1" and out["clip"] == "GC_A1.wav" and out["block"] == "A1"
    assert out["t_contact_s"] == CLICK_S and out["t_wall_s"] == 1.13 and out["window_s"] == [-0.3, 0.3]
    assert out["sound"]["peak_t_s"] == pytest.approx(CLICK_S, abs=0.0006)  # the real .wav, read by acoustic.audio
    assert out["frames"]["contact_frame_t_s"] == pytest.approx(1.0) and len(out["frames"]["t_s"]) == 145
    assert out["watch"]["gaps_s"] == [[pytest.approx(1.06), pytest.approx(1.11)]]
    clock = out["clock"]
    assert clock["sound_delay_ms"] == 13.12 and clock["n_events"] == 4 and clock["sync_unc_ms_table"] == 1.2
    assert 0 < clock["offset_unc_ms"] < 5 and clock["method"].startswith("racket knocks")
    json.dumps(out, allow_nan=False)  # what the route sends must be plain JSON


def test_a_lane_that_cannot_be_built_says_why(tmp_path):
    raw, processed = _session(tmp_path, watch=True, sync=False)
    out = three_clocks(_table([_hit()]), "h1", raw_dir=raw, processed_dir=processed)
    assert out["sound"] is not None
    assert out["frames"] is None and out["missing"]["frames"] == "no video (sound only)"  # a .wav has no frames
    assert out["watch"] is None and out["missing"]["watch"].startswith("watch clock not fitted for this clip")
    # Without the sync file the sound's travel time still comes from session.yaml's geometry.
    d2 = np.linalg.norm(np.array([5.4, 0.6, 5.0]) - np.array([3.2, 1.3, 9.5]))  # contact to phone, court xyz
    assert out["clock"]["sound_delay_ms"] == pytest.approx(1000 * d2 / 343.0, abs=0.01)
    assert out["clock"]["offset_unc_ms"] is None

    raw, processed = _session(tmp_path / "b", watch=False)
    out = three_clocks(_table([_hit()]), "h1", raw_dir=raw, processed_dir=processed, frames_fn=_frames_from_sidecar)
    assert out["watch"] is None and out["missing"]["watch"] == "no watch file"

    raw, processed = _session(tmp_path / "c")
    out = three_clocks(_table([_hit()]), "h1", raw_dir=raw, processed_dir=processed, frames_fn=_frames_from_sidecar,
                       recording_fn=lambda path: _recording(mock=True))
    assert out["label"] == "MOCK" and out["watch"]["label"] == "MOCK"  # a synthetic watch makes the strip MOCK


def test_no_strip_without_a_recording(tmp_path):
    with pytest.raises(ClocksUnavailable, match="MOCK"):
        three_clocks(load_mock(), load_mock().ids()[0])
    raw, processed = _session(tmp_path)
    with pytest.raises(HitTableError):
        three_clocks(_table([_hit()]), "nope", raw_dir=raw, processed_dir=processed)
    with pytest.raises(ClocksUnavailable, match="not on this computer"):
        three_clocks(_table([_hit()]), "h1", raw_dir=tmp_path / "elsewhere", processed_dir=processed)
    with pytest.raises(ClocksUnavailable, match="is not in"):
        three_clocks(_table([_hit(clip="other.mov")]), "h1", raw_dir=raw, processed_dir=processed)


# ---- the routes ------------------------------------------------------------------------------------------

def test_the_routes_on_the_service(monkeypatch):
    from pipeline.server import app

    monkeypatch.setattr(wall_clocks, "load_table", lambda: load_mock())  # never a real session's table
    client = TestClient(app)
    res = client.get("/measure/wall")
    assert res.status_code == 200 and res.json()["label"] == "MOCK" and len(res.json()["hits"]) == len(load_mock().rows)
    res = client.get(f"/measure/clocks/{load_mock().ids()[0]}")
    assert res.status_code == 404 and "MOCK" in res.json()["detail"]
    assert client.get("/measure/clocks/x", params={"window_ms": 5}).status_code == 422

    def broken():
        raise HitTableError("no rows")

    monkeypatch.setattr(wall_clocks, "load_table", broken)
    assert client.get("/measure/wall").status_code == 503
