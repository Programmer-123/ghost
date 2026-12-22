"""Reading, joining, grouping and counting the labels. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from coachyt import files, vocab
from coachyt.__main__ import main
from coachyt.inventory import inventory


def test_a_half_written_last_line_is_skipped_but_a_broken_middle_line_is_an_error(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a"')
    assert [r["a"] for r in files.read_jsonl(p)] == [1, 2]
    p.write_text('{"a": 1}\n{"a"\n{"a": 3}\n')
    with pytest.raises(ValueError, match="line 2"):
        files.read_jsonl(p)
    assert files.read_jsonl(tmp_path / "missing.jsonl") == []


def test_only_usable_checked_rows_are_kept(mock_root):
    judged = {r["key"]: r for r in files.read_jsonl(mock_root / "judged.jsonl")}
    rows = files.load_rows(mock_root)
    assert 0 < len(rows) == sum(r["usable"] for r in judged.values()) < len(judged)
    assert len(files.load_rows(mock_root, usable_only=False)) == len(judged)
    assert rows == files.load_rows(mock_root)  # fixed order


def test_groups_join_one_channel_and_the_same_video_posted_twice():
    labels = [{"video": v, "channel": c} for v, c in
              (("a", "Coach One"), ("b", "coach one!"), ("c", "Coach Two"), ("d", "Coach Three"), ("e", ""), ("f", ""))]
    title = "How to fix your forehand grip"
    cands = [{"id": "a", "title": "x", "duration": 60}, {"id": "b", "title": title, "duration": 100},
             {"id": "c", "title": title.upper() + "!", "duration": 101}, {"id": "d", "title": title, "duration": 300},
             {"id": "e", "title": "Tennis serve", "duration": 50}, {"id": "f", "title": "Tennis serve", "duration": 50}]
    g = files.channel_groups(labels, cands)
    assert g["a"] == g["b"] == g["c"]  # b and c are the same video on two channels, a shares b's channel
    assert len({g["a"], g["d"], g["e"], g["f"]}) == 4  # other length, and short titles never join


def test_bad_skeleton_files_give_none(tmp_path, mock_root):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    assert files.load_pose(bad) is None and files.load_pose(tmp_path / "none.npz") is None
    np.savez(bad, fps=30.0, t=np.arange(4), world=np.zeros((4, 33, 3)), vis=np.zeros((4, 33)))
    assert files.load_pose(bad) is None  # too short
    good = files.load_pose(mock_root / "pose" / files.load_rows(mock_root)[0]["skeleton"])
    assert good["world"].shape[1:] == (33, 3)


@pytest.mark.parametrize("text, group", [
    ("front foot", "feet"), ("back foot", "feet"), ("back shoulder", "shoulders"), ("lower back", "trunk"),
    ("back", "trunk"), ("bat and hands", "hands"),
    ("hips and shoulders", "hips"), ("racket head", "implement"), ("clubface", "implement"), ("bat face", "implement"),
    ("racket hand", "hands"), ("Head/eyes", "head"), ("lead arm (elbow)", "arms"), ("body weight", "whole"),
    ("weight on front foot", "feet"), ("lower body", "legs"), ("wrist", "hands"), ("nothing here", None), ("", None),
    (None, None), ("butt", "hips"), ("upper body", "trunk"), ("knees", "legs")])
def test_body_parts_map_to_groups(text, group):
    assert vocab.body_group(text) == group


@pytest.mark.parametrize("text, family", [
    ("forehand drive", "forehand"), ("two-handed backhand", "backhand"), ("driver swing", "drive"), ("jab", "jab"),
    ("bunker shot", "chip_pitch"), ("fast bowling action", "bowling"), ("kick serve", "serve"), ("golf swing", "swing"),
    ("forehand volley", "volley"), ("mystery", "other"), (None, "other")])
def test_strokes_map_to_families(text, family):
    assert vocab.stroke_family(text) == family


def test_inventory_counts_and_says_nothing_about_who_or_what_video(mock_root, capsys):
    out = inventory(mock_root, sample=20)
    text = files.canonical(out)
    assert out["rows"]["usable"] == len(files.load_rows(mock_root)) and out["all"]["groups"] == 16
    assert out["pose"]["unreadable"] == 0 and out["pose"]["posed"][2] > 0.8
    for secret in ("mock0", "Mock coach", "mock coach", "made up", "mock://"):
        assert secret not in text
    assert out["derived_from"] == "youtube_poc"
    assert main(["inventory", "--data", str(mock_root), "--sample", "20"]) == 0
    line, check = capsys.readouterr().out.strip().splitlines()
    assert json.loads(line) == json.loads(text) and check.split()[1] == files.stamp(out)


def test_the_command_never_writes_into_the_dataset(mock_root, tmp_path):
    assert main(["inventory", "--data", str(mock_root), "--out", str(mock_root / "x.json")]) == 2
    assert not (mock_root / "x.json").exists()
    assert main(["inventory", "--data", str(tmp_path)]) == 2


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_blind_answers_join_with_their_marks_and_new_channels_are_fresh(mock_root, tmp_path):
    new = tmp_path / "new"
    new.mkdir()
    labels, judged = files.read_jsonl(mock_root / "labels.jsonl"), files.read_jsonl(mock_root / "judged.jsonl")
    late = [{**labels[0], "video": v, "skeleton": f"{v}_0.npz", "channel": who, "lane": "learner"}
            for v, who in (("late1", "Mock Coach 3"), ("late2", "New person"))]
    _write(new / "labels.jsonl", labels + late)
    _write(new / "judged.jsonl", judged)
    _write(new / "judged_opus.jsonl", [{**judged[0], "key": files.key_of(r), "usable": True, "on_screen": "student",
                                        "frames_show": "fault"} for r in late])
    ff = [r for r in files.load_rows(new) if r["lane"] == "" and r["on_screen"] != "student"][:3]
    other = {"fault": "fix", "fix": "fault"}
    _write(new / "judged_blind.jsonl", [{"key": ff[0]["key"], "answer": ff[0]["frames_show"], "marked": False},
                                        {"key": ff[1]["key"], "answer": other[ff[1]["frames_show"]], "marked": False},
                                        {"key": ff[2]["key"], "answer": "fix", "marked": True},
                                        {"key": files.key_of(late[1]), "answer": "neither", "marked": False}])
    rows = {r["key"]: r for r in files.load_rows(new, before=mock_root)}
    assert [rows[r["key"]]["blind"] for r in ff] == [ff[0]["frames_show"], other[ff[1]["frames_show"]], "fix"]
    assert [rows[r["key"]]["marked"] for r in ff] == [False, False, True]
    assert {k for k, r in rows.items() if r["fresh"]} == {files.key_of(late[1])}  # coach 3 was there before
    assert not any(r["fresh"] for r in files.load_rows(new))
    out = inventory(new, sample=2, before=mock_root)
    assert out["blind"]["asked"] == 4 and out["blind"]["marked"] == 1
    assert out["blind"]["all"]["match"] == 0.5 and out["blind"]["learners"]["clear"] == 0
    assert out["fresh"]["rows"] == 1 and out["fresh"]["learner_blind"] == {"neither": 1}
    assert out["blind_wrong_stills"]["asked"] == 0
