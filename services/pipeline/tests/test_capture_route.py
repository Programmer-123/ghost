"""PUT /capture and the reliability log, on a tiny synthetic session.

Every recording here is MOCK: synthetic sound (acoustic.synth), a grey test video made by ffmpeg, made-up
sidecars and a made-up pose. Every path is a temp folder: nothing reaches data/ or the real log. The grey video
has no ball, so a test that needs each hit's wall point stands in for it (with_wall_points), the way a hand
click on /ghost/fix would fill it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from acoustic.geometry import load_geometry
from acoustic.synth import drive_session
from measure.body import Pose, PoseError
from measure.tests.test_body import skeleton
from measure.timing import travel_s
from pipeline import capture_route, reliability
from pipeline.capture_route import judge, since_stop_s

TOKEN = "test-token"
STEM = "GC_20261205T101500Z_B01"
SESSION = "2026-12-05-data-synth"  # named by measure/session_name.py's rule, or it is never picked
SESSION_YAML = """\
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3, spot: A}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
feed: none
player_height_m: 1.78
"""
START_MS = 1_796_464_000_000.0  # 5 Dec 2026, ms since 1970
N_HITS = 3


@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    """Every test logs to a temp file, never to data/processed/reliability.jsonl."""
    monkeypatch.setenv("GHOST_RELIABILITY_LOG", str(tmp_path / "reliability.jsonl"))


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """A synthetic clip (grey video at 240 fps, synthetic drives as its sound) and the true contact times."""
    folder = tmp_path_factory.mktemp("recording")
    audio, truth = drive_session(n_hits=N_HITS, rate=48000, seed=6)
    wav = folder / "sound.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((np.clip(audio.samples, -1, 1) * 32767).astype(np.int16).tobytes())
    clip = folder / f"{STEM}.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=gray:s=32x32:r=240:d={audio.duration_s:.3f}",
                    "-i", str(wav), "-c:v", "mpeg4", "-q:v", "31", "-c:a", "pcm_s16le", "-shortest", str(clip)],
                   check=True, timeout=120)
    return clip, audio.duration_s, truth["racket"]


def sidecar(duration_s: float, app: str = "GhostCapture") -> dict:
    n = int(duration_s * 240)
    return {
        "schema": "ghostcapture-sidecar/1", "app": app, "block": "B01",
        "clock": {"first_video_frame_utc_ms": START_MS, "first_audio_sample_utc_ms": START_MS},
        "recording": {"duration_s": duration_s},
        "frames": {"count": n, "frame_times_us": np.round(np.arange(n) * 1e6 / 240).astype(int).tolist()},
        "video": {"fps": 240.0},
    }


@pytest.fixture
def env(tmp_path, monkeypatch, recording):
    """A session folder, the token, a temp log and temp outputs, and a made-up pose at each true contact."""
    raw, out, log = tmp_path / "raw", tmp_path / "processed", tmp_path / "reliability.jsonl"
    folder = raw / SESSION
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(SESSION_YAML)
    for key, value in (("GHOST_CAPTURE_SESSIONS", raw), ("GHOST_CAPTURE_OUT", out), ("GHOST_RELIABILITY_LOG", log),
                       ("GHOST_CAPTURE_TOKEN", TOKEN)):
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("GHOST_CAPTURE_SESSION", raising=False)
    clip, duration, contacts = recording
    calls = []
    t2, _ = travel_s(load_geometry(folder / "session.yaml"))  # contact comes t2 before its sound reaches the phone

    def fake_pose(path, plans, times):
        calls.append(path.name)
        return [Pose(p, times[p], skeleton(times[p], tc - t2)[0], np.full((p.size, 33), 0.95))
                for p, tc in zip(plans, contacts)]

    monkeypatch.setattr(capture_route, "POSE_FN", fake_pose)
    app = FastAPI()
    app.include_router(capture_route.router)
    return {"client": TestClient(app), "folder": folder, "out": out, "log": log, "clip": clip,
            "duration": duration, "contacts": contacts, "pose_calls": calls, "t2": t2}


def put(env, name: str, data: bytes, token: str | None = TOKEN, **params):
    headers = {} if token is None else {"X-Ghost-Token": token}
    return env["client"].put(f"/capture/{name}", content=data, headers=headers, params=params)


def log_lines(env) -> list[dict]:
    if not env["log"].is_file():
        return []
    return [json.loads(line) for line in env["log"].read_text().splitlines()]


def send_both(env, app: str = "GhostCapture", **params):
    r = put(env, f"{STEM}.json", json.dumps(sidecar(env["duration"], app)).encode())
    assert r.status_code == 201, r.text
    return put(env, f"{STEM}.mov", env["clip"].read_bytes(), **params)


def with_wall_points(monkeypatch):
    """Give every hit a wall point after measuring, as a hand click would (src_wall_point "hand")."""
    real = capture_route._measure

    def measured(folder, clip, times, swings=None):
        rows, summary = real(folder, clip, times, swings)
        for row in rows:
            row.update(wall_x_m=4.2, wall_y_m=1.1, wall_unc_m=0.03, miss_m=0.2, src_wall_point="hand")
        return rows, summary

    monkeypatch.setattr(capture_route, "_measure", measured)


def test_a_clip_and_its_sidecar_give_the_clips_hit_rows_and_one_log_line(env, monkeypatch):
    with_wall_points(monkeypatch)
    r = put(env, f"{STEM}.json", json.dumps(sidecar(env["duration"])).encode())
    assert r.status_code == 201 and r.json()["session"] == SESSION
    assert "problems" in r.json() and log_lines(env) == []  # a sidecar alone is not a clip: no line yet
    r = put(env, f"{STEM}.mov", env["clip"].read_bytes())
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["complete"] is True and body["stage_failed"] is None and body["label"] == "MEASURED"
    assert body["hits"] == N_HITS == len(body["rows"]) and body["body_measured"] == N_HITS
    assert body["hand"] == "right" and body["stroke"] == "forehand" and "scope" in body["stroke_source"]
    assert body["fps_real"] == pytest.approx(240.0) and body["frames_source"].startswith("GhostCapture sidecar")
    for row, truth in zip(body["rows"], env["contacts"]):
        assert row["t_contact_s"] == pytest.approx(truth, abs=0.003)
        assert row["contact_frame"] == pytest.approx(round((truth - env["t2"]) * 240), abs=2)  # the moment of contact
        assert row["elbow_deg"] is not None and row["clip"] == f"{STEM}.mov"
    assert set(body["stages"]) >= {"upload", "media", "sound", "pose", "other"}
    assert body["seconds"] >= sum(body["stages"].values()) - 0.01
    assert isinstance(body["since_stop_s"], float)  # against the made-up clock (test_seconds_since_... checks the sum)
    assert env["pose_calls"] == [f"{STEM}.mov"]
    assert (env["folder"] / "phone" / f"{STEM}.mov").read_bytes() == env["clip"].read_bytes()
    saved = json.loads((env["out"] / SESSION / "live" / f"{STEM}.json").read_text())
    assert saved["rows"] == body["rows"] and body["saved"].endswith(f"live/{STEM}.json")
    # No count of hits played: complete as far as the route can tell, and it says C6 waits for one.
    assert body["played"] is None and body["played_source"] is None and body["played_checked"] is False
    assert body["rows_match_played"] is None and body["block"] == "B01"
    assert any(w.startswith("hits played not given: C6 counts this clip only once session.yaml has played:")
               for w in body["warnings"])
    cover = body["coverage"]
    assert cover["rows"] == cover["rows_complete"] == N_HITS and cover["watch_required"] is False
    assert cover["missing"] == {"contact": 0, "wall": 0, "body": 0} and cover["missing_hits"] == {}
    assert [h["missing"] for h in cover["per_hit"]] == [[]] * N_HITS
    [line] = log_lines(env)
    assert line["schema"] == "ghost-reliability/2" and line["block"] == "B01"
    assert line["complete"] is True and line["numbers_complete"] is True and line["real"] is True
    assert line["not_real"] == [] and line["played"] is None and line["played_checked"] is False
    assert line["coverage"]["rows_complete"] == N_HITS and "per_hit" not in line["coverage"]  # the log stays small
    assert line["session"] == SESSION and line["clip"] == f"{STEM}.mov" and line["hits"] == N_HITS
    assert line["stages"]["pose"] is not None and line["sidecar_app"] == "GhostCapture"
    assert not list((env["folder"] / "phone").glob(".*part*"))  # no temporary file left behind


def test_a_clips_rows_go_into_the_sessions_hit_table_at_once(env):
    from coach.hits import load_table, read_parquet

    body = send_both(env).json()
    table = body["table"]
    assert table["written"] is True and table["warnings"] == [] and table["label"] == "MEASURED"
    assert table["path"].endswith(f"{SESSION}/hits.parquet") and table["rows_replaced"] == 0
    assert table["hit_ids"] == [f"{SESSION}-{STEM}-{k:03d}" for k in range(1, N_HITS + 1)]
    assert [r["hit_id"] for r in body["rows"]] == table["hit_ids"]  # the reply's rows carry the table's ids
    assert "table" in body["stages"]
    rows = read_parquet(env["out"] / SESSION / "hits.parquet")
    assert [r["hit_id"] for r in rows] == table["hit_ids"] and [r["hit_no"] for r in rows] == [1, 2, 3]
    assert {r["row_source"] for r in rows} == {"live"} and rows[0]["ready_utc"].endswith("+00:00")
    saved = json.loads((env["out"] / SESSION / "live" / f"{STEM}.json").read_text())
    assert saved["table"] == table
    # A second clip carries on the numbering; the coach's loader reads the table as it stands.
    stem2 = "GC_20261205T103000Z_B02"
    assert put(env, f"{stem2}.json", json.dumps(sidecar(env["duration"]) | {"block": "B02"}).encode()).status_code == 201
    second = put(env, f"{stem2}.mov", env["clip"].read_bytes()).json()["table"]
    assert second["written"] and second["rows_in_table"] == 2 * N_HITS
    t = load_table(SESSION, sessions_dir=env["out"])
    assert [r["hit_no"] for r in t.rows] == list(range(1, 2 * N_HITS + 1))
    assert [r["block"] for r in t.rows] == ["B01"] * N_HITS + ["B02"] * N_HITS
    assert json.loads((env["out"] / SESSION / "summary.json").read_text())["hits"] == 2 * N_HITS
    lines = log_lines(env)
    assert len(lines) == 2 and not any(w.startswith("hit ") for l in lines for w in l["warnings"])  # no "hit <id> ..." table warning


def test_a_clip_with_no_rows_leaves_the_table_alone(env):
    r = put(env, f"{STEM}.mov", env["clip"].read_bytes())  # no sidecar: kept, not measured
    assert r.status_code == 422 and r.json()["table"] is None
    assert not (env["out"] / SESSION / "hits.parquet").exists()


def test_the_stroke_comes_from_the_session_never_from_the_clip(env):
    (env["folder"] / "session.yaml").write_text(SESSION_YAML + "stroke: backhand\n")
    body = send_both(env).json()
    assert body["stroke"] == "backhand" and body["stroke_source"] == "session.yaml stroke"


def test_a_clip_without_its_sidecar_is_kept_but_not_measured(env):
    r = put(env, f"{STEM}.mov", env["clip"].read_bytes())
    assert r.status_code == 422 and r.json()["stage_failed"] == "sidecar"
    assert "sends the .json before the clip" in r.json()["detail"]
    assert (env["folder"] / "phone" / f"{STEM}.mov").is_file() and env["pose_calls"] == []
    [line] = log_lines(env)
    assert line["stage_failed"] == "sidecar" and line["complete"] is False
    assert line["real"] is True  # GhostCapture named it, so its failure counts against C6


def test_a_sidecar_from_another_app_is_measured_but_never_counted_as_real(env, monkeypatch):
    with_wall_points(monkeypatch)
    r = send_both(env, app="hand-written for a test")
    assert r.status_code == 201
    [line] = log_lines(env)
    assert line["complete"] is True and line["real"] is False
    assert "not GhostCapture" in line["not_real"][0]


def test_a_failed_pose_is_the_stage_that_failed_and_the_rows_still_come_back(env, monkeypatch):
    def broken(*_):
        raise PoseError("no pose model at /nowhere (set GHOST_POSE_MODEL)")

    monkeypatch.setattr(capture_route, "POSE_FN", broken)
    r = send_both(env)
    assert r.status_code == 422
    body = r.json()
    assert body["stage_failed"] == "pose" and body["reason"].startswith("pose not run: no pose model")
    assert body["hits"] == N_HITS and body["detail"].startswith("pose: ")
    [line] = log_lines(env)
    assert line["stage_failed"] == "pose" and line["hits"] == N_HITS and line["real"] is True


# ---- a complete clip: every hit's numbers, and hits played -----------------------------------------------

def test_with_the_wall_point_off_no_clip_is_complete_and_the_reply_says_so(env):
    r = send_both(env)  # session.yaml has no wall_points: the video wall point is off
    assert r.status_code == 422
    body = r.json()
    assert body["complete"] is False and body["stage_failed"] == "wall" and body["hits"] == N_HITS
    assert body["reason"].startswith("wall point off for this session: switch on wall_points: auto in session.yaml "
                                     "after the pilot check")
    assert body["reason"].endswith(f"{N_HITS} of {N_HITS} hits have no wall point")
    assert body["coverage"]["wall_points"] == "off" and body["coverage"]["missing_hits"] == {"wall": [1, 2, 3]}
    assert [h["missing"] for h in body["coverage"]["per_hit"]] == [["wall"]] * N_HITS
    assert "wall_x_m" in body["coverage"]["per_hit"][0]["columns"]
    [line] = log_lines(env)
    assert line["stage_failed"] == "wall" and line["numbers_complete"] is False and line["real"] is True
    assert line["reason"].split(":", 1)[0] == "wall point off for this session"  # the countable words
    assert line["coverage"]["missing"] == {"contact": 0, "wall": N_HITS, "body": 0}


def test_with_the_wall_point_on_a_hit_without_one_fails_at_wall(env):
    (env["folder"] / "session.yaml").write_text(SESSION_YAML + "wall_points: auto\n")
    body = send_both(env).json()  # a grey video: no ball on the wall to find
    assert body["stage_failed"] == "wall" and body["coverage"]["wall_points"] == "auto"
    assert body["reason"].startswith("wall numbers missing: 3 of 3 hits (hits 1, 2, 3)")


def test_hits_played_from_the_upload_is_checked_against_the_rows(env, monkeypatch):
    with_wall_points(monkeypatch)
    r = send_both(env, played=N_HITS)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["complete"] is True and body["played"] == N_HITS and body["played_source"] == "upload"
    assert body["played_checked"] is True and body["rows_match_played"] is True
    assert not any(w.startswith("hits played not given") for w in body["warnings"])
    [line] = log_lines(env)
    assert (line["played"], line["played_source"], line["rows_match_played"]) == (N_HITS, "upload", True)
    assert line["complete"] is True and line["played_checked"] is True


def test_a_row_count_that_does_not_match_hits_played_fails_at_hits(env, monkeypatch):
    with_wall_points(monkeypatch)
    r = send_both(env, played=N_HITS + 1)
    assert r.status_code == 422
    body = r.json()
    assert body["stage_failed"] == "hits" and body["rows_match_played"] is False
    assert body["reason"] == f"hit count does not match hits played: {N_HITS} rows, {N_HITS + 1} played"
    [line] = log_lines(env)
    assert line["complete"] is False and line["numbers_complete"] is True  # only the count failed
    assert line["rows_match_played"] is False and line["played"] == N_HITS + 1


def test_hits_played_from_session_yaml_is_matched_like_feeds(env, monkeypatch):
    with_wall_points(monkeypatch)
    (env["folder"] / "session.yaml").write_text(SESSION_YAML + "played:\n  b01: 3\n  B02: 9\n")  # the block, any case
    body = send_both(env).json()
    assert body["complete"] is True and body["played"] == N_HITS and body["played_source"] == "session.yaml"
    assert body["rows_match_played"] is True
    [line] = log_lines(env)
    assert line["played_source"] == "session.yaml" and line["block"] == "B01"


def test_the_uploads_count_wins_over_session_yaml_and_a_clip_name_matches(env, monkeypatch):
    with_wall_points(monkeypatch)
    (env["folder"] / "session.yaml").write_text(SESSION_YAML + f"played:\n  {STEM}.mov: 2\n")
    body = send_both(env).json()
    assert body["stage_failed"] == "hits" and body["played"] == 2 and body["played_source"] == "session.yaml"
    phone = env["folder"] / "phone"
    for f in phone.iterdir():
        f.unlink()
    body = send_both(env, played=N_HITS).json()
    assert body["complete"] is True and body["played_source"] == "upload"


def test_a_bad_played_value_in_session_yaml_is_a_warning_not_a_count(env, monkeypatch):
    with_wall_points(monkeypatch)
    (env["folder"] / "session.yaml").write_text(SESSION_YAML + "played:\n  B01: lots\n")
    body = send_both(env).json()
    assert body["played"] is None and body["complete"] is True and body["played_checked"] is False
    assert any("played for B01 must be a whole number of hits from 1 to 500" in w for w in body["warnings"])


def test_a_bad_played_value_on_the_upload_is_refused_before_the_clip_is_taken(env):
    for bad in ("0", "501", "three", "2.5", "-3", ""):
        r = put(env, f"{STEM}.mov", env["clip"].read_bytes(), played=bad)
        assert r.status_code == 422, bad
        assert r.json()["stage_failed"] == "upload"
        assert r.json()["detail"].startswith("played must be a whole number of hits from 1 to 500")
    assert not (env["folder"] / "phone" / f"{STEM}.mov").exists() and env["pose_calls"] == []
    lines = log_lines(env)
    assert len(lines) == 6 and all(l["stage_failed"] == "upload" for l in lines)
    data = json.dumps(sidecar(env["duration"])).encode()
    assert put(env, f"{STEM}.json", data, played="three").status_code == 201  # only the clip's PUT reads it


def test_a_body_number_missing_at_one_hit_fails_at_pose(env, monkeypatch):
    """Hit 2's elbow is hidden (low visibility): pose found the body, but not every number the coach needs.
    Hit 3's backswing top came before the posed second: an empty shoulder turn body.py flags on purpose,
    which is not missing."""
    from physics.skeleton import R_EL

    with_wall_points(monkeypatch)

    def pose(path, plans, times):
        out = []
        for k, (p, tc) in enumerate(zip(plans, env["contacts"])):
            world = skeleton(times[p], tc - env["t2"], top_s=1.6 if k == 2 else 0.6)[0]
            vis = np.full((p.size, 33), 0.95)
            if k == 1:
                vis[:, R_EL] = 0.1
            out.append(Pose(p, times[p], world, vis))
        return out

    monkeypatch.setattr(capture_route, "POSE_FN", pose)
    r = send_both(env, played=N_HITS)
    body = r.json()
    assert r.status_code == 422 and body["stage_failed"] == "pose", body["reason"]
    assert body["reason"].startswith("body numbers missing: 1 of 3 hits (hit 2)")
    assert "elbow not seen at contact" in body["reason"]
    rows = body["rows"]
    assert rows[1]["elbow_deg"] is None and rows[2]["shoulder_turn_deg"] is None
    assert "backswing top not in the posed second" in rows[2]["flags"]
    assert body["coverage"]["missing_hits"] == {"body": [2]}
    per_hit = body["coverage"]["per_hit"]
    assert per_hit[1]["columns"] == ["elbow_deg"] and per_hit[2]["missing"] == []


def test_the_token_is_required_and_a_refusal_is_logged_but_not_real(env, monkeypatch):
    assert put(env, f"{STEM}.mov", b"x", token=None).status_code == 401
    assert put(env, f"{STEM}.mov", b"x", token="wrong").status_code == 401
    monkeypatch.delenv("GHOST_CAPTURE_TOKEN")
    assert put(env, f"{STEM}.mov", b"x").status_code == 503
    lines = log_lines(env)
    assert len(lines) == 3 and all(l["stage_failed"] == "upload" and l["real"] is False for l in lines)
    assert not list((env["folder"] / "phone").iterdir())


def test_names_sizes_and_an_existing_clip_are_refused_at_upload(env, monkeypatch):
    assert put(env, "bad name.mov", b"x").status_code == 422
    assert put(env, f"{STEM}.txt", b"x").status_code == 422
    assert put(env, f"{STEM}.mov", b"").status_code == 422  # empty
    monkeypatch.setattr(capture_route, "MAX_SIDECAR_BYTES", 10)
    assert put(env, f"{STEM}.json", b"{" + b" " * 20 + b"}").status_code == 413
    (env["folder"] / "phone" / f"{STEM}.mov").write_bytes(b"already here")
    r = put(env, f"{STEM}.mov", b"new")
    assert r.status_code == 409 and "not measured again" in r.json()["detail"]
    assert (env["folder"] / "phone" / f"{STEM}.mov").read_bytes() == b"already here"
    assert [l["stage_failed"] for l in log_lines(env)] == ["upload"] * 5
    assert not list((env["folder"] / "phone").glob(".*part*"))


def test_a_sidecar_sent_again_is_fine_but_a_different_or_broken_one_is_refused(env):
    data = json.dumps(sidecar(env["duration"])).encode()
    assert put(env, f"{STEM}.json", data).status_code == 201
    r = put(env, f"{STEM}.json", data)  # the phone retrying the same pair
    assert r.status_code == 200 and r.json()["already_here"] is True
    assert put(env, f"{STEM}.json", data + b" ").status_code == 409
    assert put(env, "GC_other.json", b"not json").status_code == 422
    assert put(env, "GC_wrong.json", json.dumps({"schema": "x"}).encode()).status_code == 422
    assert sorted(p.name for p in (env["folder"] / "phone").iterdir()) == [f"{STEM}.json"]  # never left to trip measure
    assert [l["stage_failed"] for l in log_lines(env)] == ["upload", "sidecar", "sidecar"]


def test_the_newest_session_unless_one_is_named(env, tmp_path):
    raw = env["folder"].parent
    older = raw / "2026-12-04-pilot-home"
    (older / "phone").mkdir(parents=True)
    (older / "session.yaml").write_text(SESSION_YAML)
    (raw / "2026-12-06-data2").mkdir()  # no session.yaml: never picked
    data = json.dumps(sidecar(env["duration"])).encode()
    assert put(env, f"{STEM}.json", data).json()["session"] == SESSION
    assert put(env, f"{STEM}.json", data, session=older.name).json()["session"] == "2026-12-04-pilot-home"
    assert (older / "phone" / f"{STEM}.json").is_file()
    assert put(env, f"{STEM}.json", data, session="2026-12-09-trial").status_code == 404
    assert put(env, f"{STEM}.json", data, session="../x").status_code == 422
    shutil.rmtree(raw)
    r = put(env, f"{STEM}.json", data)
    assert r.status_code == 409 and r.json()["stage_failed"] == "session"


def test_a_session_named_against_the_rule_is_refused_and_never_picked(env, monkeypatch):
    """measure/session_name.py: a named session must be <date>-<role>; the newest is picked among those only."""
    raw = env["folder"].parent
    for name in ("2026-12-07-home", "mock-synthetic"):  # both sort after SESSION, and both have a session.yaml
        (raw / name / "phone").mkdir(parents=True)
        (raw / name / "session.yaml").write_text(SESSION_YAML)
    data = json.dumps(sidecar(env["duration"])).encode()
    assert put(env, f"{STEM}.json", data).json()["session"] == SESSION
    r = put(env, f"{STEM}.json", data, session="2026-12-07-home")
    assert r.status_code == 422 and r.json()["stage_failed"] == "session"
    assert "Name it 2026-12-07-data1: the date, then pilot, data or trial" in r.json()["detail"]
    monkeypatch.setenv("GHOST_CAPTURE_SESSION", "2026-12-07-Data1")  # the laptop's setting is checked the same way
    r = put(env, f"{STEM}.json", data)
    assert r.status_code == 422 and "in small letters" in r.json()["detail"]
    assert not list((raw / "2026-12-07-home" / "phone").iterdir())
    lines = log_lines(env)
    assert [l["stage_failed"] for l in lines] == ["session", "session"]
    assert lines[0]["session"] is None and lines[0]["reason"].startswith("the session name '2026-12-07-home'")
    shutil.rmtree(raw / SESSION)
    monkeypatch.delenv("GHOST_CAPTURE_SESSION")
    r = put(env, f"{STEM}.json", data)  # only badly named folders left
    assert r.status_code == 409 and "named like 2026-12-05-data1" in r.json()["detail"]


def test_the_server_has_the_route():
    from pipeline.server import app

    client = TestClient(app)
    assert client.put("/capture/x.mov", content=b"x").status_code in (401, 503)


# ---- the pieces ----------------------------------------------------------------------------------------

def test_judge_names_the_first_stage_that_failed():
    body_ok = {"hits": 2, "measured": 2, "problem": None}
    assert judge({"body": body_ok}, 2, False) == (None, None)
    assert judge({"frames_problem": "fewer than 2 frame times", "problem": "x"}, 0, False)[0] == "frames"
    assert judge({"problem": "slowed-down sound, refused: 4x"}, 0, False) == ("sound", "slowed-down sound, refused: 4x")
    assert judge({}, 0, False) == ("hits", "no racket hits found in the sound")
    assert judge({"watch_problem": "no watch file", "body": body_ok}, 2, False) == (None, None)
    assert judge({"watch_problem": "no watch file", "body": body_ok}, 2, True) == ("watch", "no watch file")
    assert judge({"body": {"hits": 3, "measured": 2}}, 3, False) == ("pose", "pose found no body at 1 of 3 contacts")
    assert judge({"body": {"hits": 2, "problem": "no video"}}, 2, False) == ("pose", "pose not run: no video")
    assert judge({}, 2, False)[0] == "pose"


def test_judge_checks_each_hits_numbers_then_hits_played_last():
    from measure.coverage import clip_coverage

    full = {"t_contact_s": 1.0, "contact_frame": 240, "src_contact": "auto", "t_wall_s": 1.1, "wall_x_m": 4.0,
            "wall_y_m": 1.0, "src_wall_time": "auto", "src_wall_point": "hand", "elbow_deg": 150.0,
            "shoulder_turn_deg": 70.0, "stance_deg": 30.0, "hand_vs_front_foot_m": 0.1, "hand_speed_mps": 15.0,
            "contact_height_m": 0.9, "forearm_roll_deg": 5.0, "roll_rate_dps": 300.0, "heading_change_deg": 60.0,
            "peak_rot_dps": 1500.0, "sync_unc_ms": 2.0, "hit_no": 1}
    ok = {"body": {"hits": 2, "measured": 2, "problem": None}}

    def cover(rows, watch=False, wall="auto"):
        return clip_coverage(rows, watch_required=watch, wall_points=wall)

    rows = [dict(full), dict(full, hit_no=2)]
    assert judge(ok, 2, True, cover=cover(rows, True), played=2) == (None, None)
    assert judge(ok, 2, False, cover=cover(rows), played=3) == (
        "hits", "hit count does not match hits played: 2 rows, 3 played")
    assert judge(ok, 2, False, cover=cover(rows)) == (None, None)  # no count: complete as far as it can tell
    no_contact = [dict(full, contact_frame=None, flags="contact outside the video"), dict(full, hit_no=2)]
    stage, reason = judge(ok, 2, False, cover=cover(no_contact), played=3)
    assert stage == "frames" and reason.startswith("contact numbers missing: 1 of 2 hits (hit 1)")
    no_watch = [dict(full, forearm_roll_deg=None, flags="no calibration pose"), dict(full, hit_no=2)]
    assert judge(ok, 2, False, cover=cover(no_watch)) == (None, None)  # no watch: entry, no watch numbers needed
    stage, reason = judge(ok, 2, True, cover=cover(no_watch, True))
    assert stage == "watch" and reason == "watch numbers missing: 1 of 2 hits (hit 1) (no calibration pose)"
    # In the order a clip meets them: contact, wall, watch, body.
    both = [dict(full, wall_x_m=None, src_wall_point="failed", elbow_deg=None)] * 2
    assert judge(ok, 2, False, cover=cover(both, wall="off"))[0] == "wall"
    assert judge(ok, 2, False, cover=cover([dict(full, elbow_deg=None)] * 2))[0] == "pose"
    # The clip-wide checks still come first.
    assert judge({"body": {"hits": 2, "measured": 1}}, 2, False, cover=cover(both))[0] == "pose"
    assert judge({"watch_problem": "no watch file", "body": ok["body"]}, 2, True, cover=cover(both))[0] == "watch"


def test_seconds_since_the_phone_stopped_recording():
    sc = sidecar(10.0)
    assert since_stop_s(sc, START_MS / 1000 + 10.0 + 42.5) == pytest.approx(42.5)
    assert since_stop_s(None, 0.0) is None and since_stop_s({"clock": {}}, 0.0) is None


def test_a_log_line_is_one_line_with_a_known_stage(tmp_path):
    with pytest.raises(ValueError):
        reliability.line(clip="a.mov", session="s", stage_failed="somewhere", reason="x")
    with pytest.raises(ValueError):
        reliability.line(clip="a.mov", session="s", played=2.5)
    with pytest.raises(ValueError):
        reliability.line(clip="a.mov", session="s", played=3, played_source="a guess")
    assert reliability.STAGES.index("hits") < reliability.STAGES.index("wall") < reliability.STAGES.index("watch")
    late = reliability.line(clip="a.mov", session="s", stage_failed="hits", reason="hit count does not match hits "
                            "played: 3 rows, 4 played", played=4, played_source="upload", rows_match_played=False,
                            numbers_complete=True)
    assert late["complete"] is False and late["numbers_complete"] is True and late["played_checked"] is True
    with pytest.raises(ValueError):
        reliability.line(clip="a.mov", session="s", stage_failed="pose")  # no reason
    ok = reliability.line(clip="a.mov", session="s", sidecar_app="GhostCapture", stages={"pose": 1.23456})
    assert ok["complete"] is True and ok["real"] is True and ok["stages"] == {"pose": 1.235}
    assert reliability.line(clip="GC_20261205T101500Z_B01.mov", session="s", stage_failed="sidecar",
                            reason="no sidecar")["real"] is True  # failed before its sidecar was read
    early = reliability.line(clip="IMG_0001.mov", session="s", stage_failed="sidecar", reason="no sidecar")
    assert early["real"] is False and "not a GhostCapture file name" in early["not_real"][0]
    mock = reliability.line(clip="a.mov\nb", session="s", sidecar_app="GhostCapture", mock=True)
    assert mock["real"] is False and mock["label"] == "MOCK" and mock["not_real"] == ["MOCK data"]
    path = tmp_path / "deep" / "log.jsonl"
    reliability.append(ok, path)
    reliability.append(mock, path)
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["clip"] == "a.mov\nb"


def test_the_log_defaults_to_data_processed(monkeypatch):
    monkeypatch.delenv("GHOST_RELIABILITY_LOG", raising=False)
    assert reliability.log_path() == reliability.REPO_ROOT / "data" / "processed" / "reliability.jsonl"


def test_each_live_hit_gets_its_skeleton_file_under_its_live_id(env):
    from measure.hit_files import swing_path

    body = send_both(env).json()
    table = body["table"]
    sk = table["skeletons"]
    assert sk["written"] == N_HITS and sk["hit_ids"] == table["hit_ids"] and sk["not_written"] == sk["removed"] == []
    assert "why" not in sk and "skeletons" in body["stages"]
    for hid in table["hit_ids"]:  # where the coach and the web app look for it, by the table's id
        data = json.loads(swing_path(SESSION, hid, env["out"]).read_text())
        assert data["id"] == hid and data["metadata"]["hit_id"] == hid and data["metadata"]["clip"] == f"{STEM}.mov"
        assert data["metadata"]["session"] == SESSION and data["frames"]
    assert sorted(p.stem for p in (env["out"] / SESSION / "swings").iterdir()) == table["hit_ids"]


def test_skeleton_files_can_be_switched_off(env, monkeypatch):
    monkeypatch.setenv("GHOST_CAPTURE_SKELETONS", "off")
    body = send_both(env).json()
    assert body["table"]["written"] and body["table"]["skeletons"] is None
    assert "skeletons" not in body["stages"] and not (env["out"] / SESSION / "swings").exists()
