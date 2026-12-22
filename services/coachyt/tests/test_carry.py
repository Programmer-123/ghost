"""Carrying the training set to another machine. All clips here are MOCK. Owner: aryan."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from coachyt import carry, files, fixture, pack, run


@pytest.fixture(scope="module")
def carried(tmp_path_factory):
    t = tmp_path_factory.mktemp("carry")
    root = fixture.build(t / "mock", channels=8, videos=2, clips=3)
    run.pack_all(root, t / "work", log=lambda *_: None)
    labels = files.read_jsonl(root / "labels.jsonl")
    (t / "older").mkdir()
    (t / "older" / "labels.jsonl").write_text(  # the older copy lacks the last two channels
        "".join(json.dumps(r) + "\n" for r in labels if r["channel"] not in ("Mock coach 6", "Mock coach 7")))
    (t / "work" / "measured.jsonl").write_text(
        json.dumps({"key": files.key_of(labels[4]), "measures": [["knee_busy", "contact", 1]]}) + "\n")
    carry.out(root, t / "work", t / "parts", t / "older", size=20, log=lambda *_: None)
    done = carry.back([t / "parts"], root, t / "data", t / "work2")
    return t, root, labels, done


def test_the_same_rows_and_movement_come_back(carried):
    t, root, labels, done = carried
    a, b = files.load_rows(root), files.load_rows(t / "data")
    at = {carry.code("clip", r["skeleton"]): r for r in a}
    assert len(a) == len(b) and {r["skeleton"] for r in b} == set(at)
    for r in b:
        for f in ("sport", "body_part", "phase", "frames_show", "cue", "fault", "confidence", "on_screen"):
            assert r[f] == at[r["skeleton"]][f]
        assert np.allclose(r["advice_in_clip"], at[r["skeleton"]]["advice_in_clip"], atol=0.02)
    assert len({r["group"] for r in b}) == len({r["group"] for r in a})
    with np.load(t / "work" / "clips.npz") as p, np.load(t / "work2" / "clips.npz") as q:
        where = {n: i for i, n in enumerate(q["names"])}
        i = [where[carry.code("clip", str(n))] for n in p["names"]]
        assert (p["mask"] == q["mask"][i]).all()
        assert np.abs(p["x"].astype(float) - q["x"][i]).max() <= 0.5 / carry.STEP + 0.002  # half floats round too
    assert done["rows"]["measured"] == 1 and not done["missing"]
    assert files.read_jsonl(t / "work2" / "measured.jsonl")[0]["key"] in {r["key"] for r in files.load_rows(
        t / "data", usable_only=False)}


def test_clips_with_a_fault_or_a_fix_travel_first(carried):
    t, root, _, _ = carried
    with np.load(t / "parts" / "b-clips-00.npz") as z:
        first = {str(n) for n in z["names"]}
    shown = {carry.code("clip", r["skeleton"]) for r in files.load_rows(root) if r["frames_show"] in ("fault", "fix")}
    assert first <= shown


def test_channels_new_since_the_older_copy_are_marked(carried):
    t, _, labels, done = carried
    new = {carry.code("clip", r["skeleton"]) for r in labels if r["channel"] in ("Mock coach 6", "Mock coach 7")}
    assert {r["skeleton"] for r in files.load_rows(t / "data", usable_only=False) if r["fresh"]} == new
    assert done["fresh_rows"] == len(new)


def test_no_name_leaves_the_machine(carried):
    t, _, _, _ = carried
    small = json.loads(carry.gzip.decompress((t / "parts" / "a-small.json.gz").read_bytes()))
    text = json.dumps(small) + (t / "parts" / "list.json").read_text()
    for p in (t / "parts").glob("*.npz"):
        with np.load(p) as z:
            text += " ".join(map(str, z["names"]))
    assert "mock0" not in text and "Mock coach" not in text


def test_a_damaged_file_is_refused_and_a_missing_one_is_named(carried, tmp_path):
    t, root, _, _ = carried
    shutil.copytree(t / "parts", tmp_path / "parts")
    last = tmp_path / "parts" / sorted(p.name for p in (t / "parts").glob("b-*"))[-1]
    raw = bytearray(last.read_bytes())
    raw[len(raw) // 2] ^= 1
    last.write_bytes(raw)
    with pytest.raises(ValueError, match=last.name):
        carry.back([tmp_path / "parts"], root, tmp_path / "d", tmp_path / "w")
    last.unlink()
    assert carry.back([tmp_path / "parts"], root, tmp_path / "d", tmp_path / "w")["missing"] == [f"parts/{last.name}"]


def test_a_second_export_adds_its_clips_once(carried, tmp_path):
    t, root, labels, _ = carried
    with np.load(t / "work" / "clips.npz") as z:
        x, m, names = z["x"][:7], z["mask"][:7], z["names"][:7]
    (tmp_path / "more").mkdir()
    np.savez(tmp_path / "more" / "clips.npz", x=x, mask=m, names=names)
    carry.out(root, tmp_path / "more", tmp_path / "parts2", log=lambda *_: None)
    done = carry.back([t / "parts", tmp_path / "parts2"], root, tmp_path / "d", tmp_path / "w")
    assert done["clips"] == len(labels) and done["rows"]["measured"] == 1 and done["fresh_rows"] > 0


def test_how_the_camera_saw_it_comes_across_on_the_same_frames(tmp_path):
    root = fixture.build(tmp_path / "mock", channels=6, videos=2, clips=2)
    run.pack_all(root, tmp_path / "work", log=lambda *a: None)
    carry.out(root, tmp_path / "work", tmp_path / "parts", log=lambda *a: None)
    carry.back([tmp_path / "parts"], root, tmp_path / "data", tmp_path / "away")
    made = carry.look_out(root, tmp_path / "look", size=10, log=lambda *a: None)
    got = carry.look_back(tmp_path / "look", tmp_path / "away")
    assert got["clips"] == made["clips"] and got["frames_differ"] == 0
    name = sorted({r["skeleton"] for r in files.read_jsonl(root / "labels.jsonl")})[0]
    look = {}
    _, mask = pack.pack_clip(files.load_pose(root / "pose" / name), look)
    with np.load(tmp_path / "away" / "clips.npz") as z:
        at = [str(n) for n in z["names"]].index(carry.code("clip", name))
    with np.load(tmp_path / "away" / "look.npz") as z:
        assert np.abs(z["flat"][at][mask] - look["flat"][mask]).max() < 2e-3
        assert np.abs(z["facing"][at][mask] - look["facing"][mask]).max() < 2e-3
        assert (z["seen"][at][mask] == np.rint(look["seen"][mask] * 15)).all()
