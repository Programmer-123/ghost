"""scripts/reliability_count.py: claim C6 from a temp reliability log, and the older upload count against a
stub service. Every log line and service answer here is MOCK data, and every path is a temp folder."""

from __future__ import annotations

import importlib.util
import json
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "reliability_count.py"


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("reliability_count", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


@pytest.fixture(autouse=True)
def guarded(rc, tmp_path, monkeypatch):
    """Watch a temp public/swings, never the repo's, and don't wait between busy retries."""
    folder = tmp_path / "public-swings"
    folder.mkdir()
    (folder / "catalogue.json").write_text("{}")
    monkeypatch.setattr(rc, "PUBLIC_SWINGS", folder)
    monkeypatch.setattr(rc, "BUSY_RETRY_S", 0.0)
    return folder


SAME = object()


def answer(fault="over_rotation", fix=("turn_shoulders_less", 52.6), walls=(1.45, 1.44), *,
           ghost_fault=SAME, ghost_fix=SAME, written=1, rejected=(), predicted=True, note=None):
    """A MOCK 201 body shaped like services/pipeline/live.py process_live_clip's.

    By default the top fault is the one the ghost animates (ghost_fault) and the compare made its fix
    (ghost_fix); with no fix, there is no fault the ghost can show.
    """
    if ghost_fault is SAME:
        ghost_fault = fault if fix else None
    if ghost_fix is SAME:
        ghost_fix = fix[0] if fix else None
    def ball(height):
        return {"predicted": predicted, "label": "PREDICTED" if predicted else "MEASURED", "frontWallHeightM": height}
    return {
        "status": "complete", "written": written, "rejected": list(rejected), "swingId": "mock-swing-0001",
        "coach": {"stroke": "forehand", "stroke_source": "given", "fault": {"id": fault} if fault else None,
                  "ghost_fault": {"id": ghost_fault} if ghost_fault else None, "ghost_fix": ghost_fix,
                  "ghost_note": note},
        "compare": {"fix": {"id": fix[0] if fix else "straighten_elbow", "amount": fix[1] if fix else 0.0, "unit": "deg"},
                    "noCorrection": fix is None,
                    "you": {"ball": ball(walls[0]), "swing": {"metadata": {"strokeSource": "measured"}}},
                    "ghost": {"ball": ball(walls[1])}},
    }


class Stub(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health" and not self.server.dead:
            self._send(200, {"ok": True})
        else:
            self._send(500, {"detail": "down"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        boundary = re.search(r"boundary=(\S+)", self.headers["Content-Type"]).group(1).encode()
        parts = [p for p in body.split(b"--" + boundary) if p.strip(b"-\r\n")]
        fields, upload, name = {}, None, None
        for part in parts:
            header, content = part.split(b"\r\n\r\n", 1)
            content = content[:-2]  # the CRLF before the next boundary
            found = re.search(rb'filename="([^"]+)"', header)
            if found:
                name, upload = found.group(1).decode(), content
            else:
                fields[re.search(rb'name="([^"]+)"', header).group(1).decode()] = content.decode()
        self.server.received.append({"path": self.path, "name": name, "fields": fields, "upload": upload})
        status, payload = self.server.script[name].pop(0)
        if status is None:  # drop the connection without answering, as a crashed service does
            self.server.dead = True
            self.close_connection = True
            return
        if callable(payload):
            payload = payload()
        self._send(status, payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    server.received, server.script, server.dead = [], {}, False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    server.shutdown()
    server.server_close()


def clips(folder: Path, names: dict[str, bytes]) -> Path:
    folder.mkdir(exist_ok=True)
    for name, data in names.items():
        (folder / name).write_bytes(data)
    return folder


def state(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}


def test_counts_only_uploads_where_the_coach_names_a_fault_the_ghost_fixes(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"a.mov": b"A" * 3000, "b.MP4": b"B" * 10, "c.mov": b"C",
                                        "notes.txt": b"x", ".hidden.mov": b"x"})
    service.script = {"a.mov": [(201, answer())], "b.MP4": [(201, answer(fault=None, fix=None, walls=(1.2, 1.2)))],
                      "c.mov": [(422, {"detail": "No swing found in the clip"})]}
    before = state(folder)

    assert rc.main(["upload", str(folder), "--service", service.url]) == 0
    out = capsys.readouterr().out.splitlines()

    assert out[-1] == "1 of 3 uploads ran end to end with a coach call and ghost"
    assert out[-2] == ("Ran ok (201, coach and compare results, both balls PREDICTED): 2 of 3; "
                       "the coach named a fault the ghost fixes: 1 of 3.")
    assert "Skipped (not a clip): .hidden.mov, notes.txt" in out
    rows = {line.split()[1]: line for line in out if re.match(r"\d+ ", line)}
    assert rows["a.mov"].split()[2] == "yes" and "forehand (measured)" in rows["a.mov"]
    assert "over_rotation" in rows["a.mov"] and "turn_shoulders_less 52.6 deg" in rows["a.mov"]
    assert "1.45 → 1.44 m" in rows["a.mov"] and rows["a.mov"].rstrip().endswith("-")
    assert rows["b.MP4"].split()[2] == "yes" and "no fault" in rows["b.MP4"]
    assert rows["b.MP4"].rstrip().endswith("not counted: the coach named no fault; the ghost makes no fix")
    assert rows["c.mov"].split()[2] == "no" and rows["c.mov"].rstrip().endswith("HTTP 422: No swing found in the clip")
    # One at a time, in name order, every byte sent, nothing else sent, and the clips untouched.
    assert [r["name"] for r in service.received] == ["a.mov", "b.MP4", "c.mov"]
    assert {r["path"] for r in service.received} == {"/process"}
    assert service.received[0]["upload"] == b"A" * 3000 and service.received[0]["fields"] == {}
    assert state(folder) == before


def test_the_form_fields_go_with_every_clip(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"one clip.mov": b"1", "two.m4v": b"2"})
    service.script = {"one_clip.mov": [(201, answer())], "two.m4v": [(201, answer())]}
    assert rc.main(["upload", str(folder), "--service", service.url + "/", "--slowdown", "4", "--hand", "R",
                    "--stroke", "backhand"]) == 0
    assert [r["fields"] for r in service.received] == [{"slowdown": "4.0", "hand": "R", "stroke": "backhand"}] * 2
    assert capsys.readouterr().out.splitlines()[-1] == "2 of 2 uploads ran end to end with a coach call and ghost"


def test_a_busy_service_is_retried(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"a.mov": b"A"})
    service.script = {"a.mov": [(429, {"detail": "A clip is already processing"}), (201, answer())]}
    assert rc.main(["upload", str(folder), "--service", service.url]) == 0
    assert len(service.received) == 2
    assert capsys.readouterr().out.splitlines()[-1] == "1 of 1 uploads ran end to end with a coach call and ghost"


def test_still_busy_after_the_wait_is_reported(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"a.mov": b"A"})
    service.script = {"a.mov": [(429, {"detail": "A clip is already processing"})]}
    assert rc.main(["upload", str(folder), "--service", service.url, "--busy-wait", "0"]) == 0
    out = capsys.readouterr().out
    assert "HTTP 429: A clip is already processing" in out and out.endswith("0 of 1 uploads ran end to end with a coach call and ghost\n")


def test_empty_and_oversize_clips_are_not_sent_but_are_counted(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"empty.mov": b""})
    big = folder / "big.mov"
    with big.open("wb") as stream:
        stream.truncate(rc.MAX_UPLOAD_BYTES + 1)  # sparse: takes no disk space
    assert rc.main(["upload", str(folder), "--service", service.url]) == 0
    out = capsys.readouterr().out
    assert service.received == []
    assert "over the service's 250 MB upload limit; not sent" in out and "empty file; not sent" in out
    assert out.endswith("0 of 2 uploads ran end to end with a coach call and ghost\n")


def test_it_stops_when_public_swings_changes(rc, service, tmp_path, guarded, capsys):
    folder = clips(tmp_path / "clips", {"a.mov": b"A", "b.mov": b"B"})

    def save_into_public_swings():
        (guarded / "live-123" / "manifest.json").parent.mkdir()
        (guarded / "live-123" / "manifest.json").write_text("{}")
        return answer()

    service.script = {"a.mov": [(201, save_into_public_swings)], "b.mov": [(201, answer())]}
    assert rc.main(["upload", str(folder), "--service", service.url]) == 1
    out = capsys.readouterr().out
    assert [r["name"] for r in service.received] == ["a.mov"]
    assert "FAIL  public/swings changed after a.mov (added live-123/manifest.json)" in out
    assert "1 of 1 uploads ran end to end with a coach call and ghost" in out


def test_a_service_that_isnt_running_fails_before_anything_is_sent(rc, tmp_path, capsys):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # closed again before the run: nothing listens there
    folder = clips(tmp_path / "clips", {"a.mov": b"A"})
    assert rc.main(["upload", str(folder), "--service", f"http://127.0.0.1:{port}"]) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"FAIL  the service at http://127.0.0.1:{port} isn't answering")
    assert "uploads ran end to end" not in out


def test_a_service_that_dies_mid_run_stops_the_count(rc, service, tmp_path, capsys):
    folder = clips(tmp_path / "clips", {"a.mov": b"A", "b.mov": b"B", "c.mov": b"C"})
    service.script = {"a.mov": [(201, answer())], "b.mov": [(None, None)], "c.mov": [(201, answer())]}
    assert rc.main(["upload", str(folder), "--service", service.url]) == 1
    out = capsys.readouterr().out.splitlines()
    assert [r["name"] for r in service.received] == ["a.mov", "b.mov"]
    assert out[-1] == "INCOMPLETE: the service stopped answering; 1 clip(s) not sent"
    assert out[-2] == "1 of 2 uploads ran end to end with a coach call and ghost"
    assert any("the service stopped answering during this clip" in line for line in out)


@pytest.mark.parametrize("body,ran,ok,error", [
    (answer(predicted=False), False, False, "no PREDICTED ball for you; no PREDICTED ball for ghost"),
    (answer(fix=None, note="the fix would edit a guessed joint"), True, False,
     "not counted: the ghost makes no fix: the fix would edit a guessed joint"),
    (answer(written=2, rejected=[{"reason": "too short"}]), True, True,
     "note: 2 swings found; this row is the first; note: 1 candidate swing(s) rejected"),
    (answer(walls=(None, 1.3)), True, True, ""),
    ({"coach": None}, False, False, "the service answered 201 without a coach or compare result"),
])
def test_judge(rc, body, ran, ok, error):
    row = rc.judge(rc.Row("x.mov"), 201, body)
    assert (row.ran, row.ok, row.error) == (ran, ok, error)
    if body is not None and "compare" in body and body["compare"]["you"]["ball"]["frontWallHeightM"] is None:
        assert row.wall == "none → 1.30 m"  # the PREDICTED ball didn't reach the front wall


def test_an_unanimated_top_fault_counts_when_the_ghost_makes_the_ghost_faults_fix(rc):
    # The coach's top fault can't be animated; the ghost shows the next fault it can (agent.py).
    body = answer(fault="rolled_wrist", ghost_fault="over_rotation", ghost_fix="turn_shoulders_less",
                  fix=("turn_shoulders_less", 52.6), note="The ghost shows the next fault it can animate.")
    row = rc.judge(rc.Row("x.mov"), 201, body)
    assert (row.ran, row.ok, row.error) == (True, True, "")
    assert row.call == "rolled_wrist (ghost shows over_rotation)"
    assert row.ghost_fix == "turn_shoulders_less 52.6 deg"
    lines = rc.table([row])
    assert "rolled_wrist (ghost shows over_rotation)" in lines[2] and lines[2].split()[2] == "yes"


def test_a_compare_that_doesnt_make_the_coachs_ghost_fix_isnt_counted(rc):
    body = answer(fault="over_rotation", ghost_fix="turn_shoulders_less", fix=("straighten_elbow", 10))
    row = rc.judge(rc.Row("x.mov"), 201, body)
    assert (row.ran, row.ok) == (True, False)
    assert row.error == "not counted: the ghost makes straighten_elbow, but the coach's ghost_fix is turn_shoulders_less"
    assert row.call == "over_rotation" and row.ghost_fix == "straighten_elbow 10 deg"
    # The top fault's own fix doesn't count either when the ghost is meant to show another fault.
    body = answer(fault="rolled_wrist", ghost_fault="over_rotation", ghost_fix="turn_shoulders_less",
                  fix=("firm_wrist", 10))
    row = rc.judge(rc.Row("x.mov"), 201, body)
    assert not row.ok and row.call == "rolled_wrist (ghost shows over_rotation)"
    assert row.error == "not counted: the ghost makes firm_wrist, but the coach's ghost_fix is turn_shoulders_less"
    # And a fix the coach never asked for (no ghost_fault at all) is not counted.
    row = rc.judge(rc.Row("x.mov"), 201, answer(ghost_fault=None, ghost_fix=None))
    assert not row.ok and row.error.endswith("but the coach's ghost_fix is none")


def test_errors_without_any_clip(rc, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        rc.main(["upload", str(tmp_path / "empty")])
    with pytest.raises(SystemExit):
        rc.main(["upload", str(tmp_path / "missing")])


def test_the_upload_limit_matches_the_service(rc):
    server = (SCRIPT.parents[1] / "services" / "pipeline" / "server.py").read_text()
    assert "MAX_UPLOAD_BYTES = 250 * 1024 * 1024" in server and rc.MAX_UPLOAD_BYTES == 250 * 1024 * 1024


# ---- claim C6 from the reliability log -------------------------------------------------------------------

def logline(clip, *, stage=None, reason=None, app="GhostCapture", mock=False, session="2026-12-05-data1",
            since=30.0, seconds=25.0, authenticated=True, hits=None, played=5, played_source="upload",
            numbers_complete=None, block=None):
    """A line made by the service's own writer (services/pipeline/reliability.py), so the format is shared.
    By default 5 hits were played (sent with the upload), and a complete clip gave 5 rows."""
    from pipeline import reliability

    hits = (0 if stage else 5) if hits is None else hits
    return reliability.line(clip=clip, session=session, stage_failed=stage, reason=reason, hits=hits,
                            body_measured=hits, seconds=seconds, since_stop_s=since,
                            stages={"upload": 0.1, "sound": 0.5, "pose": 20.0}, sidecar_app=app, mock=mock,
                            authenticated=authenticated, block=block, played=played,
                            played_source=played_source if played is not None else None,
                            rows_match_played=None if played is None else hits == played,
                            numbers_complete=numbers_complete)


def old_line(clip, **kw):
    """A ghost-reliability/1 line, as the service wrote it before the complete-clip rule."""
    line = logline(clip, **kw)
    for key in ("block", "numbers_complete", "played", "played_source", "played_checked", "rows_match_played",
                "coverage"):
        line.pop(key)
    line["schema"] = "ghost-reliability/1"
    return line


def session_yaml(root, text, session="2026-12-05-data1"):
    (root / session).mkdir(parents=True, exist_ok=True)
    (root / session / "session.yaml").write_text("hand: right\n" + text)
    return root


def write_log(path, lines, junk=0):
    path.write_text("".join(json.dumps(l) + "\n" for l in lines) + "not json\n" * junk)
    return path


def test_c6_counts_each_real_clip_once_by_its_first_try_failures_included(rc, tmp_path, capsys):
    log = write_log(tmp_path / "reliability.jsonl", [
        logline("GC_1_B01.mov"),
        logline("GC_2_B02.mov", stage="pose", reason="pose found no body at 1 of 5 contacts"),
        logline("GC_2_B02.mov"),  # sent again and worked: still the failure above
        logline("GC_3_B03.mov", stage="sound", reason="slowed-down sound, refused: 4x"),
        logline("GC_3_B03.json", stage="sidecar", reason="the sidecar is not readable JSON"),  # same clip, later
        logline("GC_4_B04.mov", since=75.0),  # complete, but 75 s after the recording stopped
        logline("old.mov", app="hand-written for a timing test"),
        logline("mock.mov", mock=True),
        logline("GC_5.mov", stage="upload", reason="the upload token doesn't match", app=None, authenticated=False),
        logline("GC_6_B06.mov", stage="sidecar", reason="no sidecar: the phone sends the .json before the clip",
                app=None),  # failed before any sidecar was read: still a real clip, still counted
        logline("IMG_0001.mov", stage="sidecar", reason="no sidecar", app=None),  # not GhostCapture's name
    ], junk=1)
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c1": {"claim": "C1"}}))
    assert rc.main(["--log", str(log), "--results", str(results)]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert json.loads(results.read_text())["c1"] == {"claim": "C1"}  # other claims kept
    assert c6["clips"] == 5 and c6["complete"] == 2 and c6["complete_within_60_s"] == 1
    assert c6["complete_after_60_s"] == 1
    assert c6["result"].startswith("1 of 5 so far complete within 60 s (2 complete at any time)")
    assert "needs 40" in c6["result"]
    assert "1 log line(s) could not be read" in c6["result"] and c6["met"] is None
    assert c6["failed_by_stage"] == {"sidecar": 1, "sound": 1, "pose": 1}  # in stage order
    assert ["pose: pose found no body at 1 of 5 contacts", 1] in c6["reasons"]
    assert ["sound: slowed-down sound, refused", 1] in c6["reasons"]
    assert {f["clip"] for f in c6["failed_clips"]} == {"GC_2_B02.mov", "GC_3_B03.mov", "GC_6_B06.mov"}
    assert c6["retries_left_out"] == 2 and c6["unreadable_lines"] == 1 and c6["label"] == "MEASURED"
    assert c6["not_counted"]["MOCK data"] == 1 and sum(c6["not_counted"].values()) >= 4
    assert c6["seconds_on_laptop"] == {"n": 2, "median": 25.0, "max": 25.0}
    assert c6["stage_seconds_median"]["pose"] == 20.0
    assert "C6: 1 of 5 so far complete within 60 s" in capsys.readouterr().out


def test_c6_is_the_last_40_and_says_whether_the_target_was_met(rc, tmp_path):
    lines = [logline(f"GC_{i:02d}.mov", stage="hits", reason="no racket hits found in the sound") for i in range(5)]
    lines += [logline(f"GC_{i:02d}.mov") for i in range(5, 41)]  # 36 complete
    lines += [logline(f"GC_{i:02d}.mov", stage="watch", reason="no watch file") for i in range(41, 45)]
    results = tmp_path / "results.json"
    assert rc.main(["--log", str(write_log(tmp_path / "log.jsonl", lines)), "--results", str(results)]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["clips"] == 40 and c6["complete"] == 36 and c6["met"] is True  # the first 4 fell out of the window
    assert c6["first"]["clip"] == "GC_05.mov" and c6["last"]["clip"] == "GC_44.mov"
    assert c6["result"] == "36 of 40 consecutive clips complete within 60 s (36 complete at any time)"
    assert c6["failed_by_stage"] == {"watch": 4} and c6["complete_within_60_s"] == 36
    assert c6["target"].startswith("36 of 40 consecutive clips or better complete within 60 s")
    assert "18 of 43" in c6["target"]


def test_the_headline_is_complete_within_60_s_and_met_needs_36_of_them(rc, tmp_path):
    lines = [logline(f"GC_{i:02d}.mov") for i in range(34)]  # complete within 60 s
    lines += [logline(f"GC_{i:02d}.mov", since=75.0) for i in range(34, 36)]  # complete, but late
    lines += [logline("GC_36.mov", since=None)]  # complete, but no sidecar clock: not shown within 60 s
    lines += [logline(f"GC_{i:02d}.mov", stage="wall", reason="wall point off for this session: switch on "
                      "wall_points: auto in session.yaml after the pilot check; 5 of 5 hits have no wall point")
              for i in range(37, 40)]
    results = tmp_path / "results.json"
    assert rc.main(["--log", str(write_log(tmp_path / "log.jsonl", lines)), "--results", str(results),
                    "--sessions", str(tmp_path / "no-sessions")]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["clips"] == 40 and c6["complete"] == 37 and c6["complete_within_60_s"] == 34
    assert c6["met"] is False and c6["complete_after_60_s"] == 3
    assert c6["result"] == "34 of 40 consecutive clips complete within 60 s (37 complete at any time)"
    assert c6["reasons"] == [["wall: wall point off for this session", 3]]
    assert c6["played_from"] == {"upload": 40} and c6["log_schema"] == "ghost-reliability/2"
    assert c6["measured_at"] == lines[-1]["at_utc"]


def test_no_hits_played_is_not_complete_until_session_yaml_gives_it(rc, tmp_path, capsys):
    sessions = session_yaml(tmp_path / "sessions", "feed: tap\n")
    log = write_log(tmp_path / "log.jsonl", [logline("GC_20261205T101500Z_B01.mov", played=None, block="B01"),
                                              logline("GC_20261205T103000Z_B02.mov", played=None, block="B02")])
    results = tmp_path / "results.json"
    args = ["--log", str(log), "--results", str(results), "--sessions", str(sessions)]
    assert rc.main(args) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["complete"] == 0 and c6["failed_by_stage"] == {"hits": 2}
    assert c6["reasons"] == [["hits: hits played not given", 2]] and c6["played_from"] == {"not given": 2}
    assert c6["failed_clips"][0]["reason"] == "hits played not given: no played: entry for it in session.yaml"
    assert "2 clip(s) passed every other check but have no hits played" in capsys.readouterr().out
    # The count is added to session.yaml after the upload: the next count reads it.
    session_yaml(sessions, "feed: tap\nplayed:\n  B01: 5\n  GC_20261205T103000Z_B02: 6\n")
    assert rc.main(args) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["complete"] == 1 and c6["complete_within_60_s"] == 1 and c6["played_from"] == {"session.yaml": 2}
    assert c6["reasons"] == [["hits: hit count does not match hits played", 1]]
    assert c6["failed_clips"][0]["reason"] == "hit count does not match hits played: 5 rows, 6 played (session.yaml)"
    # No session.yaml for the session at all: still not given.
    assert rc.main(["--log", str(log), "--results", str(results), "--sessions", str(tmp_path / "elsewhere")]) == 0
    assert json.loads(results.read_text())["c6"]["reasons"] == [["hits: hits played not given", 2]]


def test_a_count_read_from_session_yaml_at_upload_is_read_again_when_counting(rc, tmp_path):
    from pipeline import capture_route

    reason = capture_route.judge({"body": {"hits": 5, "measured": 5}}, 5, False, played=4)[1]
    assert reason.split(":", 1)[0] == rc.MISMATCH
    wrong = logline("GC_20261205T101500Z_B01.mov", stage="hits", reason=reason, hits=5, played=4,
                    played_source="session.yaml", numbers_complete=True, block="B01")
    right = logline("GC_20261205T103000Z_B02.mov", played=5, played_source="session.yaml", block="B02")
    log = write_log(tmp_path / "log.jsonl", [wrong, right])
    results = tmp_path / "results.json"
    sessions = session_yaml(tmp_path / "sessions", "played:\n  B01: 5\n  B02: 5\n")  # corrected after the upload
    assert rc.main(["--log", str(log), "--results", str(results), "--sessions", str(sessions)]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["complete"] == 2 and c6["failed_by_stage"] == {}
    # Without session.yaml here, each line's own copy from upload time is used.
    assert rc.main(["--log", str(log), "--results", str(results), "--sessions", str(tmp_path / "none")]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["complete"] == 1 and c6["played_from"] == {"session.yaml at upload": 2}
    assert c6["reasons"] == [["hits: hit count does not match hits played", 1]]
    # A count sent with the upload is the person's word for that clip: session.yaml doesn't change it.
    sent = logline("GC_20261205T104500Z_B03.mov", stage="hits", reason=reason, hits=5, played=4,
                   numbers_complete=True, block="B03")
    session_yaml(sessions, "played:\n  B03: 5\n")
    assert rc.main(["--log", str(write_log(tmp_path / "log2.jsonl", [sent])), "--results", str(results),
                    "--sessions", str(sessions)]) == 0
    assert json.loads(results.read_text())["c6"]["complete"] == 0


def test_old_lines_are_left_out_and_a_later_try_of_their_clip_stays_a_later_try(rc, tmp_path):
    log = write_log(tmp_path / "log.jsonl", [
        old_line("GC_1_B01.mov", stage="pose", reason="pose found no body at 1 of 5 contacts"),
        logline("GC_1_B01.mov"),  # sent again after the change: never turns the old failure into a success
        old_line("GC_2_B02.mov"),
        logline("GC_3_B03.mov"),
        logline("GC_3_B03.mov", stage="upload", reason="this clip is already here, so it was not measured again",
                app=None),  # a retry of a counted clip: counted once
    ])
    results = tmp_path / "results.json"
    assert rc.main(["--log", str(log), "--results", str(results), "--sessions", str(tmp_path)]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["clips"] == 1 and c6["complete"] == 1 and c6["first"]["clip"] == "GC_3_B03.mov"
    assert c6["not_counted"] == {rc.OLD_LINE: 2} and c6["retries_left_out"] == 2
    assert rc.OLD_LINE.startswith("written before the complete-clip rule of 3 Dec 2026 (ghost-reliability/1)")
    only_old = write_log(tmp_path / "old.jsonl", [old_line("GC_9_B09.mov")])
    assert rc.main(["--log", str(only_old), "--results", str(tmp_path / "r2.json")]) == 2  # nothing to count


def test_the_results_table_reads_the_c6_entry(rc, tmp_path):
    spec = importlib.util.spec_from_file_location("results_table", SCRIPT.parent / "results_table.py")
    rt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rt
    try:
        spec.loader.exec_module(rt)
    finally:
        del sys.modules[spec.name]
    line = logline("GC_1_B01.mov")
    line["at_utc"] = "2026-12-05T10:20:00.000+00:00"
    entry = rc.c6_entry([line], 0, "log", sessions=tmp_path)
    [row] = rt.rows({"c6": entry}, [("C6", "It works every time")])
    assert row.result == "1 of 1 so far complete within 60 s (1 complete at any time); the claim needs 40 " \
                         "consecutive clips"
    assert (row.label, row.measured) == ("MEASURED", "2026-12-05")


def test_no_real_clip_writes_nothing(rc, tmp_path, capsys):
    results = tmp_path / "results.json"
    log = write_log(tmp_path / "log.jsonl", [logline("old.mov", app="hand-written for a timing test"),
                                              logline("mock.mov", mock=True)])
    assert rc.main(["--log", str(log), "--results", str(results)]) == 2
    assert rc.main(["--log", str(tmp_path / "missing.jsonl"), "--results", str(results)]) == 2
    assert not results.exists() and "c6 not written" in capsys.readouterr().out


def test_dry_run_and_since(rc, tmp_path, capsys):
    early = logline("GC_1.mov", stage="pose", reason="pose not run: no pose model")
    early["at_utc"] = "2026-12-04T10:00:00.000+00:00"
    later = logline("GC_2.mov")
    later["at_utc"] = "2026-12-05T09:00:00.000+00:00"
    log = write_log(tmp_path / "log.jsonl", [early, later])
    results = tmp_path / "results.json"
    assert rc.main(["--log", str(log), "--results", str(results), "--dry-run"]) == 0
    assert not results.exists() and '"complete": 1' in capsys.readouterr().out
    assert rc.main(["--log", str(log), "--results", str(results), "--since", "2026-12-05"]) == 0
    c6 = json.loads(results.read_text())["c6"]
    assert c6["clips"] == 1 and c6["complete"] == 1 and c6["not_counted"] == {"sent before 2026-12-05": 1}
    with pytest.raises(SystemExit):
        rc.main(["--log", str(log), "--since", "5 Dec"])


def test_c6_shares_the_services_names_and_defaults_to_the_repo(rc):
    from pipeline import capture_route, reliability

    from coach.hits import RAW_SESSIONS

    assert rc.LOG_SCHEMA == reliability.SCHEMA and rc.STAGE_ORDER == reliability.STAGES
    from measure.coverage import MAX_PLAYED

    assert rc.SESSIONS == RAW_SESSIONS and rc.MAX_PLAYED == MAX_PLAYED
    assert rc.TARGET_S == capture_route.TARGET_S
    assert rc.LOG == rc.REPO / "data" / "processed" / "reliability.jsonl" == reliability.DEFAULT_LOG
    assert rc.RESULTS == rc.REPO / "docs" / "showcase" / "results.json"
