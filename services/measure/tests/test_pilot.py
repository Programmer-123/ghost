"""measure.pilot: the session questions, the wall mapping, the group tests and the report's numbers.

Every hit table here is MOCK: made-up rows written with measure.build's own writer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from acoustic.geometry import load_geometry
from measure import pilot
from measure.build import empty_row, write_table
from measure.pilot import (QUESTIONS, PilotError, apply_h, ask, ask_one, blocks, fill_report, groups_for,
                           homography, parse_answer, pilot_numbers, run_numbers, separation, spearman,
                           wall_mapping_check)
from measure.session import load_session
from measure.timing import travel_s

ANSWERS = ["right", "1.78", "9.5", "3.2", "1.3", "9.6", "0.4", "1.25", "A", "5", "1.0", "1.0", "1.5", "", "drop",
           "IMG_0101", "IMG_0102", "IMG_0103.mov", "img_0104", "IMG_0105", "", "IMG_0107"]


def _folder(tmp_path: Path, name: str = "2026-12-03-pilot") -> Path:
    f = tmp_path / "raw" / name
    (f / "phone").mkdir(parents=True)
    (f / "watch").mkdir()
    for i in (1, 2, 3, 4, 5, 7):
        (f / "phone" / f"IMG_010{i}.MOV").write_bytes(b"")
    return f


def _scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


# ---- the questions ------------------------------------------------------------------------------

def test_the_questions_cover_what_the_prompt_asks_for():
    keys = [q.key for q in QUESTIONS]
    for k in ("hand", "phone.from_front_wall_m", "phone.height_m", "hitting_spot.from_front_wall_m",
              "hitting_spot.from_forehand_wall_m", "cross.height_m", "cross.from_forehand_wall_m", "temperature_c"):
        assert k in keys
    assert [k for k in keys if k.startswith("pilot.recordings.")] == [f"pilot.recordings.{n}" for n in range(1, 8)]
    assert len(set(keys)) == len(keys)
    assert len(ANSWERS) == len(QUESTIONS)


def test_answers_are_checked_as_they_are_given():
    q = next(q for q in QUESTIONS if q.key == "phone.from_front_wall_m")
    assert parse_answer(q, "9,5 m") == 9.5 and parse_answer(q, " 9.537 ") == 9.537
    for bad in ("40", "nine", "", "nan"):
        with pytest.raises(PilotError):
            parse_answer(q, bad)
    hand = QUESTIONS[0]
    assert parse_answer(hand, "Left") == "left"
    with pytest.raises(PilotError, match="right, left"):
        parse_answer(hand, "both")
    temp = next(q for q in QUESTIONS if q.key == "temperature_c")
    assert parse_answer(temp, "") is None and parse_answer(temp, "-2.5") == -2.5
    clip = next(q for q in QUESTIONS if q.key == "pilot.recordings.1")
    assert parse_answer(clip, "img_0101", ["IMG_0101.MOV", "IMG_0102.MOV"]) == "IMG_0101.MOV"
    with pytest.raises(PilotError, match="not one of the clips"):
        parse_answer(clip, "IMG_9999", ["IMG_0101.MOV"])
    assert parse_answer(clip, "IMG_0101.MOV", []) == "IMG_0101.MOV"  # nothing copied yet: checked later


def test_asking_in_a_terminal_writes_a_session_measure_build_can_read(tmp_path):
    folder = _folder(tmp_path)
    said: list[str] = []
    # A bad height first: it is refused and asked again.
    answers = ANSWERS[:11] + ["40"] + ANSWERS[11:]
    raw = ask(folder, input_fn=_scripted(answers), print_fn=said.append)
    assert any("outside 0.2 to 4.5 m" in s for s in said) and said[-1] == "All questions answered."
    assert raw["blocks"] == {"IMG_0101": "P1", "IMG_0102": "P2", "IMG_0103": "P3", "IMG_0104": "P4", "IMG_0105": "P5",
                             "IMG_0107": "P7"}
    assert raw["feeds"] == {"IMG_0107": "none"}
    s = load_session(folder)
    by = {t.clip.stem: t for t in s.takes}
    assert by["IMG_0101"].block == "P1" and by["IMG_0101"].feed == "drop" and by["IMG_0107"].feed == "none"
    assert s.cam_spot == "A" and s.player_height_m == 1.78 and s.geo.hand == "right"
    assert s.geo.cross is not None and s.geo.temperature_c is None
    text = (folder / "session.yaml").read_text()
    assert "temperature_c: null  # skipped" in text and "6: null  # skipped: recording 1 again" in text
    # Asked again: everything is answered, so nothing is asked.
    ask(folder, input_fn=_scripted([]), print_fn=said.append)
    # --redo one key: Enter would keep it, a new value replaces it.
    ask(folder, input_fn=_scripted(["1.35"]), print_fn=said.append, redo=["phone.height_m"])
    assert load_session(folder).geo.phone[1] == pytest.approx(1.35)


def test_asking_in_a_chat_one_answer_at_a_time(tmp_path):
    folder = _folder(tmp_path)
    text, code = ask_one(folder)
    assert code == 0 and text.startswith("Question 1 of 22") and (folder / "session.yaml").is_file()
    text, code = ask_one(folder, "sideways")
    assert code == 1 and "Not used" in text and "Question 1 of 22" in text
    for a in ANSWERS[:-1]:
        text, code = ask_one(folder, a)
        assert code == 0, text
    text, code = ask_one(folder, ANSWERS[-1])
    assert code == 0 and "All questions answered." in text
    text, code = ask_one(folder, "more")
    assert code == 1 and "already answered" in text
    # Changing recording 7 moves its block and its feed with it.
    (folder / "phone" / "IMG_0108.MOV").write_bytes(b"")
    text, code = ask_one(folder, "IMG_0108", redo=["pilot.recordings.7"])
    raw = pilot.load_answers(folder)
    assert raw["blocks"]["IMG_0108"] == "P7" and "IMG_0107" not in raw["blocks"]
    assert raw["feeds"] == {"IMG_0108": "none"}
    with pytest.raises(PilotError, match="not a question"):
        ask_one(folder, redo=["phone.colour"])


def test_a_missing_clip_or_a_double_recording_is_reported(tmp_path):
    folder = _folder(tmp_path)
    answers = list(ANSWERS)
    answers[16] = "IMG_0101"  # recording 2 is the same file as recording 1
    said: list[str] = []
    ask(folder, input_fn=_scripted(answers), print_fn=said.append)
    assert "recordings 1 and 2 are both IMG_0101.MOV" in said[-1]


# ---- arithmetic ---------------------------------------------------------------------------------

def _project(h: np.ndarray, pts) -> np.ndarray:
    return apply_h(h, pts)


def test_the_wall_mapping_puts_the_cross_back_where_it_was_taped():
    # A made-up camera: metres on the wall -> pixels, with perspective.
    to_px = np.array([[230.0, 4.0, 180.0], [6.0, -260.0, 920.0], [0.0004, 0.012, 1.0]])
    known = {k: _project(to_px, v)[0].tolist() for k, v in pilot.WALL_POINTS.items()}
    # A right-hander's cross 1.5 m from the forehand (right) wall, 1.0 m up: court x = 6.40 - 1.5.
    clicks = known | {"cross": _project(to_px, (4.9, 1.0))[0].tolist()}
    res = wall_mapping_check(clicks, 1.5, 1.0, "right")
    assert res["error_cm"] < 0.1 and res["within_5_cm"]
    # The same pixels for a left-hander: their forehand wall is the left one, so the cross is 4.9 m from it.
    assert wall_mapping_check(clicks, 4.9, 1.0, "left")["error_cm"] < 0.1
    # A cross clicked 40 px off lands well away, and the check says so.
    off = clicks | {"cross": [clicks["cross"][0] + 40.0, clicks["cross"][1]]}
    assert wall_mapping_check(off, 1.5, 1.0)["error_cm"] > 5
    with pytest.raises(PilotError, match="cross"):
        wall_mapping_check(known, 1.5, 1.0)
    in_line = {k: [float(i), float(i)] for i, k in enumerate(pilot.WALL_POINTS)} | {"cross": [1.0, 1.0]}
    with pytest.raises(PilotError, match="in a line"):
        wall_mapping_check(in_line, 1.5, 1.0)
    h = homography(np.array(list(known.values())), np.array(list(pilot.WALL_POINTS.values())))
    assert np.allclose(apply_h(h, list(known.values())), list(pilot.WALL_POINTS.values()), atol=1e-6)


def test_separation_and_rank_correlation():
    s = separation([1, 2, 3, 2], [10, 11, 12, 11])
    assert s["separate"] is True and not s["overlap"] and s["gap"] == pytest.approx(9.0) and s["d"] > 2
    s = separation([1, 2, 3], [2, 3, 4])
    assert s["separate"] is False and s["overlap"]
    assert separation([1], [2, 3])["separate"] is None
    assert separation([1, None, float("nan"), 2], [5, 6])["n"] == [2, 2]
    assert spearman([0, 0, 1, 1, 2, 2], [130, 128, 120, 121, 110, 112]) == pytest.approx(-0.956, abs=0.01)
    assert spearman([1, 2], [3, 4]) is None and spearman([1, 1, 1], [1, 2, 3]) is None


def test_groups_follow_the_plan_order_or_session_yaml():
    rows = [{"hit_id": i} for i in range(15)]
    g, how = groups_for(3, rows, None)
    assert [len(g[k]) for k in ("soft", "medium", "hard")] == [5, 5, 5] and g["hard"][0]["hit_id"] == 10
    g, how = groups_for(3, rows[:14], None)
    assert g == {} and "pilot.groups.3" in how
    given = ["soft"] * 4 + ["skip"] + ["medium"] * 5 + ["hard"] * 4
    g, how = groups_for(3, rows[:14], given)
    assert [len(g[k]) for k in ("soft", "medium", "hard")] == [4, 5, 4] and how.startswith("from session.yaml")
    g, how = groups_for(3, rows, given)
    assert g == {} and "lists 14 hits but the table has 15" in how


def test_the_level_dip_is_found_in_the_sound(tmp_path):
    from acoustic.audio import Audio

    rate = 48000
    rng = np.random.default_rng(1)
    x = 0.05 * rng.standard_normal(rate // 2)
    x[int(0.250 * rate):int(0.256 * rate)] = 0.0  # 6 ms of silence: the gain dropping out
    audio = Audio(samples=x, rate=rate, source="synthetic", original_rate=rate)
    rows = [{"t_wall_s": 0.262}, {"t_wall_s": 0.120}, {"t_wall_s": None}]
    clip = tmp_path / "IMG_0101.MOV"
    res = pilot.dip_check(clip, rows, lambda p: audio)
    assert res["checked"] == 2 and res["with_dip"] == 1 and res["depth_db"]["median"] > 15

    def broken(p):
        raise OSError("no sound stream")

    assert "sound not read" in pilot.dip_check(clip, rows, broken)["why"]
    assert pilot.dip_check(None, rows, broken)["why"] == "clip not in phone/"


def test_the_spot_b_sound_delay_comes_from_session_yaml():
    raw = {"hand": "right", "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
           "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
           "pilot": {"spot_b": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 0.4, "height_m": 1.3}}}
    d = pilot.spot_delay_ms(raw)
    from acoustic.geometry import geometry_from_dict

    ga = geometry_from_dict(raw)
    gb = geometry_from_dict(raw | {"phone": raw["pilot"]["spot_b"]})
    a, b = ga.distances(), gb.distances()
    want = 1000 * ((b["d3_m"] - b["d2_m"]) - (a["d3_m"] - a["d2_m"])) / 343.0
    assert d["ms"] == pytest.approx(want, abs=0.01) and 0 < abs(d["ms"]) < 3
    assert pilot.spot_delay_ms({"pilot": {}}) is None


# ---- the numbers, end to end on a MOCK table ------------------------------------------------------

class _Clock:
    """A stand-in frame clock: 240 frames a second from the clip's start."""

    fps = 240.0

    def index_of(self, t):
        return int(round(t * 240.0))


def _row(i: int, clip: str, block: str, t: float, **kw) -> dict:
    r = empty_row()
    r.update({"hit_id": f"2026-12-03-pilot-{i:03d}", "session": "2026-12-03-pilot", "player_id": "player1",
              "block": block, "hit_no": i, "event": "drive", "clip": clip, "contact_frame": int(round(t * 240)),
              "fps_real": 240.0, "cam_spot": "A", "feed": "drop", "t_contact_s": t, "src_contact": "auto",
              "src_wall_time": "auto", "src_wall_point": "failed", "side_wall_first": False, "clean": False,
              "flags": "wall point not measured yet"})
    r.update(kw)
    return r


def _mock_session(tmp_path: Path) -> tuple[Path, Path, str]:
    name = "2026-12-03-pilot"
    folder = _folder(tmp_path, name)
    ask(folder, input_fn=_scripted(ANSWERS), print_fn=lambda s: None)
    text = (folder / "session.yaml").read_text().replace("session: 2026-12-03-pilot", "session: 2026-12-03-pilot\nmock: true")
    (folder / "session.yaml").write_text(text)
    rows, i = [], 0

    def add(clip, block, n, gap_ms, **cols):
        nonlocal i
        for k in range(n):
            i += 1
            t = 2.0 + 3.0 * k
            extra = {c: (v[k] if isinstance(v, list) else v) for c, v in cols.items()}
            g = gap_ms[k] if isinstance(gap_ms, list) else gap_ms
            wall = None if g is None else t + g / 1000.0
            rows.append(_row(i, clip, block, t, t_wall_s=wall, flight_time_s=None if g is None else (g - 14.0) / 1000.0,
                             speed_launch_mps=None if g is None else 5.0 / ((g - 14.0) / 1000.0),
                             speed_launch_unc_mps=None if g is None else 1.0,
                             src_wall_time="auto" if g is not None else "failed", **extra))

    add("IMG_0101.MOV", "P1", 10, [130.0] * 9 + [None], elbow_deg=150.0, hand_vs_front_foot_m=0.2,
        sync_unc_ms=2.0, peak_rot_dps=[900.0 + 10 * k for k in range(10)])
    add("IMG_0102.MOV", "P2", 10, 131.0, cam_spot="B")
    add("IMG_0103.MOV", "P3", 15, [150.0] * 5 + [135.0] * 5 + [120.0] * 5)
    add("IMG_0104.MOV", "P4", 10, 130.0, hand_vs_front_foot_m=[0.30, 0.31, 0.29, 0.32, 0.30, 0.05, 0.06, 0.04, 0.07, 0.05],
        heading_change_deg=[40, 42, 38, 41, 39, 41, 39, 40, 42, 38], elbow_deg=150.0)
    add("IMG_0105.MOV", "P5", 10, 130.0, forearm_roll_deg=[-8, -9, -7, -8, -10, 12, 11, 13, 12, 10])
    add("IMG_0107.MOV", "P7", 3, 128.0, feed="none")
    processed = tmp_path / "processed"
    write_table(rows, processed / name / "hits.parquet")
    summary = {"session": name, "built_at": "2026-12-03T19:00:00+00:00", "label": "MEASURED", "hits": len(rows),
               "clean": 0, "top_reasons": [["wall point not measured yet", len(rows)]], "recordings": []}
    (processed / name / "summary.json").write_text(json.dumps(summary))
    # Read by eye, the ball meets the wall when it does, the wall sound's travel to the phone (measure/timing.py)
    # before the phone hears it at t_wall_s: hit 1 exactly there, hit 2 four frames later.
    t3 = _wall_travel(folder)
    (folder / "pilot_eye.yaml").write_text(
        f"wall_frames:\n  2026-12-03-pilot-001: {round((2.130 - t3) * 240)}\n"
        f"  2026-12-03-pilot-002: {round((5.130 - t3) * 240) + 4}\n"
        "ball_px_across: {A: 9}\n")
    return folder, processed, name


def _wall_travel(folder: Path) -> float:
    """The target's sound travel to the phone at spot A, from the session's own geometry."""
    return travel_s(load_geometry(folder / "session.yaml"))[1]


def test_numbers_from_a_mock_session(tmp_path):
    folder, processed, name = _mock_session(tmp_path)
    res = pilot_numbers(name, processed=processed, raw_dir=folder.parent, clock_fn=lambda p: _Clock(),
                        audio_fn=lambda p: (_ for _ in ()).throw(OSError("no sound in an empty file")))
    assert res["label"] == "MOCK"  # session.yaml says mock: true, though summary.json says MEASURED
    assert res["recordings"][1]["hits"] == 10 and res["recordings"][1]["with_wall_sound"] == 9
    assert res["recordings"][2]["spot"] == "B" and res["recordings"][6]["clip"] is None
    q1 = res["q1"]
    assert q1["all"] == {"hits": 58, "with_wall_sound": 57}
    pt = q1["pace_test"]
    assert pt["gap_shrinks_with_pace"] is True and pt["rank_correlation"] < -0.9
    assert pt["by_pace"]["soft"]["gap_ms"]["median"] == pytest.approx(150.0 - 14.0)  # flight time, sound travel taken off
    assert "sound not read" in q1["dip"][1]["why"] and 6 not in q1["dip"]
    q2 = res["q2"]
    assert len(q2["hits"]) == 10 and q2["judged"] == 2 and q2["within_one_frame"] == 1
    t3 = _wall_travel(folder)
    assert 0.025 < t3 < 0.035  # about 29 ms: 7 frames at 240 fps
    first = q2["hits"][0]
    assert first["wall_travel_ms"] == pytest.approx(1000 * t3, abs=0.01) and "target" in first["wall_travel_basis"]
    assert first["wall_frame_sound"] == round((2.130 - t3) * 240) and first["diff_frames"] == 0
    assert first["wall_frame_heard"] == round(2.130 * 240) == 511  # the frame the phone heard it on, 7 frames late
    assert first["diff_frames_heard"] == round((2.130 - t3) * 240) - 511 <= -6
    assert q2["hits"][1]["diff_frames"] == 4 and q2["within_one_frame_heard"] == 0
    spot_b = next(h for h in q2["hits"] if h["recording"] == 2)  # the phone at spot B, from pilot.spot_b
    assert "spot B" in spot_b["wall_travel_basis"] and spot_b["wall_travel_ms"] != first["wall_travel_ms"]
    assert "once the wall sound's travel to the phone (about" in blocks(res)["q2"]
    assert res["q3"]["A"]["failed"] == 48 and res["q3"]["A"]["ball_px_across"] == 9 and res["q3"]["B"]["hits"] == 10
    assert res["q4"] == {}
    assert res["q5"]["A"]["arm_at_contact"] == 20 and res["q5"]["B"]["arm_at_contact"] == 0
    q6 = res["q6"]
    assert q6["open_closed"]["forearm_roll_deg"]["separate"] is True
    assert q6["early_late"]["hand_vs_front_foot_m"]["separate"] is True
    assert q6["early_late"]["heading_change_deg"]["separate"] is False
    assert q6["flat_top"]["suspected"] is False and q6["sync_unc_ms"]["median"] == 2.0
    t = res["table"]
    assert t["found_automatically"]["ball speed"]["A"] == {"auto": 47, "of": 48}
    assert t["early or late best separation"]["column"] == "hand_vs_front_foot_m"
    assert t["errors"]["spot B sound delay against spot A (ms)"] is not None


def test_a_flat_topped_watch_is_suspected():
    peaks = [1999.0, 2000.0, 1998.5, 1500.0]
    top = max(peaks)
    assert sum(p >= top * (1 - pilot.FLAT_TOL) for p in peaks) == 3


def test_the_report_blocks_are_filled_and_the_prose_is_kept(tmp_path):
    folder, processed, name = _mock_session(tmp_path)
    template = Path(pilot.REPORT).read_text(encoding="utf-8")
    keys = set(re.findall(r"<!-- numbers:([a-z0-9]+) -->", template))
    assert keys == {"session", "q1", "q2", "q3", "q4", "q5", "q6", "table"}
    assert set(re.findall(r"<!-- /numbers:([a-z0-9]+) -->", template)) == keys
    report = tmp_path / "pilot-report.md"
    report.write_text(template)
    img = tmp_path / "img"
    res = run_numbers(name, processed=processed, raw_dir=folder.parent, report=report, img_dir=img,
                      clock_fn=lambda p: _Clock(), audio_fn=lambda p: (_ for _ in ()).throw(OSError("empty")))
    text = report.read_text()
    assert "_Not filled yet" not in text
    assert text.count("**MOCK: made-up input, not the pilot.") >= 2
    assert "**Answer.** _To write after the pilot._" in text  # hand-written parts untouched
    assert "| 3 | 5 soft, 5 medium, 5 hard | IMG_0103.MOV | A | 15 | 15 |" in text
    assert "Gap shrinks from soft to medium to hard: yes." in text
    assert (img / "pilot-mock-q1-pace.png").is_file() and (img / "pilot-mock-q6-groups.png").is_file()
    assert "img/pilot-mock-q1-pace.png" in text
    saved = json.loads((processed / name / pilot.NUMBERS_FILE).read_text())
    assert saved["label"] == "MOCK" and saved["q1"]["pace_test"]["gap_shrinks_with_pace"] is True
    # Run again: the blocks are replaced, not added to.
    run_numbers(name, processed=processed, raw_dir=folder.parent, report=report, clock_fn=lambda p: _Clock(),
                audio_fn=lambda p: (_ for _ in ()).throw(OSError("empty")))
    assert report.read_text().count("<!-- numbers:q1 -->") == 1
    assert res["written"][0].endswith(pilot.NUMBERS_FILE)


def test_mock_numbers_never_reach_the_real_report(tmp_path, monkeypatch):
    folder, processed, name = _mock_session(tmp_path)
    real = tmp_path / "docs" / "pilot-report.md"
    real.parent.mkdir()
    real.write_text(Path(pilot.REPORT).read_text())
    monkeypatch.setattr(pilot, "REPORT", real)
    with pytest.raises(PilotError, match="MOCK numbers never go into"):
        run_numbers(name, processed=processed, raw_dir=folder.parent, report=real, clock_fn=lambda p: _Clock(),
                    audio_fn=lambda p: (_ for _ in ()).throw(OSError("empty")))
    assert "_Not filled yet" in real.read_text()


def test_wall_clicks_and_a_missing_table(tmp_path):
    folder, processed, name = _mock_session(tmp_path)
    to_px = np.array([[230.0, 4.0, 180.0], [6.0, -260.0, 920.0], [0.0004, 0.012, 1.0]])
    pts = {k: [round(float(c), 2) for c in apply_h(to_px, v)[0]] for k, v in pilot.WALL_POINTS.items()}
    pts["cross"] = [round(float(c), 2) for c in apply_h(to_px, (6.40 - 1.5, 1.0))[0]]
    lines = "\n".join(f"    {k}: [{v[0]}, {v[1]}]" for k, v in pts.items())
    (folder / "pilot_eye.yaml").write_text(f"wall_px:\n  A:\n{lines}\n  B:\n    tin_left: [1, 2]\n")
    res = pilot_numbers(name, processed=processed, raw_dir=folder.parent, clock_fn=lambda p: None,
                        audio_fn=lambda p: None)
    assert res["q4"]["A"]["error_cm"] < 1.0 and res["q4"]["A"]["source"] == "hand-clicked points"
    assert "wall_px needs" in res["q4"]["B"]["error"]
    text = blocks(res)["q4"]
    assert "within C2's 5 cm" in text and "Spot B: not mapped" in text
    assert res["q2"]["hits"][0]["wall_frame_sound"] is None  # no frame clock: left empty, never guessed
    with pytest.raises(PilotError, match="run python -m measure.build"):
        pilot_numbers("2026-12-04-none", processed=processed, raw_dir=folder.parent)


def test_fill_report_says_which_blocks_are_missing():
    text = "a\n<!-- numbers:q1 -->\nold\n<!-- /numbers:q1 -->\nb\n"
    new, missing = fill_report(text, {"q1": "new", "q2": "x"})
    assert new == "a\n<!-- numbers:q1 -->\nnew\n<!-- /numbers:q1 -->\nb\n" and missing == ["q2"]
