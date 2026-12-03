"""measure.live_rows: a clip's rows go into hits.parquet as soon as PUT /capture measures it.

Every recording here is MOCK: synthetic sound (acoustic.synth) and made-up sidecars, measured by the real
measure.build one clip at a time, as the capture route does. Every path is a temp folder.
"""

from __future__ import annotations

import copy
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from coach.hit_table import EXTRA_COLUMNS, HIT_TABLE_COLUMNS
from coach.hits import load_table, read_parquet
from measure import build, live_rows
from measure.build import TABLE_COLUMNS, build_session, write_table
from measure.hit_files import _file_name
from measure.live_rows import add_clip, clip_key, live_hit_id
from measure.tests.test_build import START_MS, _add_clip, _session

SESSION = "2026-12-05-synth"
A, B, W = "GC_20261205T100000Z_A1", "GC_20261205T101500Z_B2", "GC_20261205T094500Z_warmup"
N = {A: 3, B: 2, W: 1}


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """Each clip measured on its own (as the capture route does it), and the whole session by a full build."""
    root = tmp_path_factory.mktemp("live")
    folder = _session(root, name=SESSION)
    _add_clip(folder, A, "A1", seed=6, n_hits=N[A], start_ms=START_MS)
    _add_clip(folder, B, "B2", seed=7, n_hits=N[B], start_ms=START_MS + 15 * 60_000)
    _add_clip(folder, W, "warmup", seed=3, n_hits=N[W], start_ms=START_MS - 15 * 60_000)
    one = {stem: build_session(folder, only=[stem]) for stem in (A, B, W)}
    return {"folder": folder, "one": one, "full": build_session(folder)}


@pytest.fixture
def out(tmp_path):
    return tmp_path / "processed" / SESSION


def clip(measured, stem, **changes):
    """A fresh copy of one clip's rows and summary, so every test numbers its own."""
    rows, summary = copy.deepcopy(measured["one"][stem])
    for r in rows:
        r.update(changes)
    return rows, summary


def add(out, measured, stem, **kw):
    rows, summary = clip(measured, stem)
    return add_clip(out, rows, summary, raw_folder=measured["folder"], **kw), rows


def table(out):
    return read_parquet(out / "hits.parquet")


def ids(stem, n):
    return [f"{SESSION}-{stem}-{k:03d}" for k in range(1, n + 1)]


def test_the_first_clip_makes_the_table(measured, out):
    got, rows = add(out, measured, A)
    assert got["written"] is True and got["warnings"] == [] and got["label"] == "MEASURED"
    assert got["rows_added"] == N[A] and got["rows_replaced"] == 0 and got["rows_in_table"] == N[A]
    assert got["hit_ids"] == ids(A, N[A]) and got["removed_hit_ids"] == got["changed_hit_ids"] == []
    t = table(out)
    assert list(t[0]) == list(TABLE_COLUMNS)  # the same columns and order measure.build writes
    assert [r["hit_id"] for r in t] == ids(A, N[A]) and [r["hit_no"] for r in t] == [1, 2, 3]
    assert all(r["row_source"] == "live" and r["clip"] == f"{A}.wav" for r in t)
    ready = datetime.fromisoformat(t[0]["ready_utc"])
    assert ready.utcoffset().total_seconds() == 0 and abs((datetime.now(timezone.utc) - ready).total_seconds()) < 60
    assert [r["hit_id"] for r in rows] == got["hit_ids"]  # the caller's rows (the reply's) carry the table's ids
    for r, m in zip(t, measured["one"][A][0]):  # the measured numbers go in unchanged
        assert r["t_contact_s"] == pytest.approx(m["t_contact_s"]) and r["speed_launch_mps"] == pytest.approx(m["speed_launch_mps"])
        assert r["flags"] == m["flags"] and r["clean"] == m["clean"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["hits"] == N[A] and summary["label"] == "MEASURED" and summary["clips"] == 1
    assert [c["clip"] for c in summary["live"]["clips"]] == [f"{A}.wav"]


def test_a_second_clip_carries_on_the_numbering(measured, out):
    add(out, measured, A)
    before = table(out)
    got, _ = add(out, measured, B)
    assert got["written"] and got["hit_ids"] == ids(B, N[B]) and got["rows_in_table"] == N[A] + N[B]
    t = table(out)
    assert [r["hit_no"] for r in t] == [1, 2, 3, 4, 5]
    assert [r["hit_id"] for r in t] == ids(A, N[A]) + ids(B, N[B])
    assert t[:N[A]] == before  # rows already there are never changed
    summary = json.loads((out / "summary.json").read_text())
    assert summary["hits"] == 5 and summary["clips"] == 2 and set(summary["by_block"]) == {"A1", "B2"}


def test_a_clip_sent_again_replaces_its_rows_and_keeps_their_ids(measured, out):
    add(out, measured, A)
    add(out, measured, B)
    rows, summary = clip(measured, A, clip=f"{A.lower()}.MP4")  # the same clip, another case and extension
    got = add_clip(out, rows, summary, ready_utc="2026-12-05T10:30:00.000+00:00")
    assert got["written"] and got["rows_added"] == got["rows_replaced"] == N[A]
    assert got["hit_ids"] == [f"{SESSION}-{A.lower()}-{k:03d}" for k in (1, 2, 3)]
    assert got["removed_hit_ids"] == ids(A, N[A])  # the id spells the clip as it came this time
    t = table(out)
    assert len(t) == N[A] + N[B]  # never counted twice
    assert sorted(r["hit_no"] for r in t) == [1, 2, 3, 4, 5]  # the clip keeps its place
    rows, summary = clip(measured, A)
    got = add_clip(out, rows, summary)
    assert got["hit_ids"] == ids(A, N[A]) and got["rows_replaced"] == N[A]
    t = table(out)
    assert [r["hit_id"] for r in t] == ids(A, N[A]) + ids(B, N[B]) and [r["hit_no"] for r in t] == [1, 2, 3, 4, 5]
    assert json.loads((out / "summary.json").read_text())["clips"] == 2


def test_an_out_of_order_clip_changes_no_id(measured, out):
    add(out, measured, A)
    add(out, measured, B)
    before = table(out)
    got, _ = add(out, measured, W)  # filmed first, sent last
    assert got["written"] and got["removed_hit_ids"] == got["changed_hit_ids"] == []
    t = table(out)
    assert t[:5] == before and [r["hit_no"] for r in t] == [1, 2, 3, 4, 5, 6]  # arrival order until a full build
    assert t[-1]["hit_id"] == ids(W, 1)[0]
    # The same clips in another order give every hit the same id.
    other = out.parent.parent / "other" / SESSION
    for stem in (W, B, A):
        add(other, measured, stem)
    assert {r["hit_id"] for r in table(other)} == {r["hit_id"] for r in t}


def test_a_live_clip_after_the_warmup_gets_minutes_since_warmup_as_a_full_build_does(measured, out):
    add(out, measured, W)
    got, rows = add(out, measured, A)
    assert all(r["minutes_since_warmup"] is None for r in measured["one"][A][0])  # alone, it can't know
    full = {(r["clip"], round(r["t_contact_s"], 6)): r for r in measured["full"][0]}
    for r in table(out)[1:]:
        assert r["minutes_since_warmup"] == pytest.approx(full[(r["clip"], round(r["t_contact_s"], 6))]["minutes_since_warmup"])
    assert json.loads((out / "summary.json").read_text())["warmup_end"] == "the end of the last warmup clip"


def test_a_clip_sent_again_with_fewer_or_other_hits_warns_where_old_ids_are_named(measured, out):
    add(out, measured, A)
    gone, moved = ids(A, 3)[2], ids(A, 3)[1]
    fix = {"v": 1, "id": "fix-1", "at": "2026-12-05T10:20:00Z", "action": "fix", "session": SESSION, "hit_id": gone,
           "clip": f"{A}.wav", "sound_t_contact_s": 1.0, "contact": {"frame": 10}, "wall": None}
    (out / "fixes.jsonl").write_text(json.dumps(fix) + "\n" + json.dumps({**fix, "id": "fix-2", "hit_id": moved}) + "\n")
    trials = out.parent.parent / "trials"
    trials.mkdir()
    (trials / "predictions.jsonl").write_text(
        json.dumps({"kind": "trial_step", "session": SESSION, "trial": "T07", "step": "baseline", "hit_ids": [gone]}) + "\n"
        + json.dumps({"kind": "trial_step", "session": "2026-12-01-other", "trial": "T01", "hit_ids": [moved]}) + "\n")
    (out / "swings").mkdir()
    (out / "swings" / f"{gone}.json").write_text("{}")
    (measured["folder"] / "pilot_eye.yaml").write_text(f"wall_frames:\n  {gone}: 1234\n")
    try:
        rows, summary = clip(measured, A)
        rows = rows[:2]  # the clip measured again finds one hit fewer...
        rows[1]["t_contact_s"] += 0.2  # ...and its second hit somewhere else
        got = add_clip(out, rows, summary, raw_folder=measured["folder"])
    finally:
        (measured["folder"] / "pilot_eye.yaml").unlink()
    assert got["written"] and got["removed_hit_ids"] == [gone] and got["changed_hit_ids"] == [moved]
    [w_gone] = [w for w in got["warnings"] if gone in w]
    [w_moved] = [w for w in got["warnings"] if moved in w]
    assert "no longer in the hit table" in w_gone and "fixes.jsonl" in w_gone and "the trial log (T07)" in w_gone
    assert f"swings/{gone}.json" in w_gone and "pilot_eye.yaml wall_frames" in w_gone
    assert "now names a different hit" in w_moved and "fixes.jsonl" in w_moved
    assert "trial log" not in w_moved  # another session's line never counts
    assert len(table(out)) == 2


def test_mock_and_real_rows_never_share_a_table(measured, out):
    add(out, measured, A)
    rows, summary = clip(measured, B)
    summary["label"] = "MOCK"
    got = add_clip(out, rows, summary)
    assert got["written"] is False and "MOCK and real rows never share a table" in got["why"]
    assert got["warnings"] == [f"hit table not updated: {got['why']}"]
    assert len(table(out)) == N[A] and json.loads((out / "summary.json").read_text())["label"] == "MEASURED"
    mock_out = out.parent / "2026-12-05-mock"
    rows, summary = clip(measured, A, session=mock_out.name)
    summary["label"] = "MOCK"
    for rep in summary["recordings"]:
        rep["mock"] = True
    assert add_clip(mock_out, rows, summary)["written"]
    assert json.loads((mock_out / "summary.json").read_text())["label"] == "MOCK"
    rows, summary = clip(measured, B, session=mock_out.name)
    got = add_clip(mock_out, rows, summary)
    assert got["written"] is False and "this clip is MEASURED and the session's table is MOCK" in got["why"]
    assert len(table(mock_out)) == N[A]


def test_the_table_is_replaced_at_once_under_the_lock(measured, out, monkeypatch):
    add(out, measured, A)
    moves = []
    real_replace = build.os.replace

    def watch(src, dst):
        moves.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(build.os, "replace", watch)
    add(out, measured, B)
    table_move = next(m for m in moves if m[1].name == "hits.parquet")
    assert table_move[0].parent == table_move[1].parent and table_move[0].name.startswith(".hits.parquet.")
    assert (out / live_rows.LOCK_FILE).is_file()
    good = (out / "hits.parquet").read_bytes()

    import pyarrow.parquet as pq

    def broken(table, where, *a, **k):
        Path(where).write_bytes(b"half a table")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", broken)
    got, _ = add(out, measured, W)
    assert got["written"] is False and "disk full" in got["why"]
    assert (out / "hits.parquet").read_bytes() == good  # the old table, whole
    assert not list(out.glob(".hits.parquet.*"))  # and no temporary file left behind


def test_two_clips_at_once_both_land(measured, out):
    results = []
    threads = [threading.Thread(target=lambda s=s: results.append(add(out, measured, s)[0])) for s in (A, B, W)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r["written"] for r in results)
    t = table(out)
    assert len(t) == sum(N.values()) and sorted(r["hit_no"] for r in t) == [1, 2, 3, 4, 5, 6]


def test_the_loaders_read_a_table_with_or_without_the_new_columns(measured, out, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    assert EXTRA_COLUMNS[1:] == ("row_source", "ready_utc")
    rows = [{c: r.get(c) for c in HIT_TABLE_COLUMNS + ("flags",)} for r in measured["full"][0]]
    out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), out / "hits.parquet")  # an older table, from before these columns
    old = load_table(SESSION, sessions_dir=out.parent)
    assert len(old.rows) == sum(N.values()) and "row_source" not in old.rows[0]
    got, _ = add(out, measured, B)  # a live clip on top of an old build's table
    assert got["written"] and got["rows_replaced"] == N[B]
    new = load_table(SESSION, sessions_dir=out.parent)
    assert len(new.rows) == sum(N.values())
    assert {r["row_source"] for r in new.rows if r["clip"] == f"{B}.wav"} == {"live"}
    assert {r["row_source"] for r in new.rows if r["clip"] != f"{B}.wav"} == {"build"}
    assert all(r["ready_utc"] is None for r in new.rows if r["row_source"] == "build")
    from measure.fixes import FixSession

    page = FixSession(SESSION, out.parent, measured["folder"].parent)  # the fix page's reader
    page.load()
    assert set(page.by_id) == {r["hit_id"] for r in new.rows} and page.label == "MEASURED"


def test_build_rows_say_build_and_a_live_clip_replaces_them(measured, out):
    rows, _ = copy.deepcopy(measured["full"])
    write_table(rows, out / "hits.parquet")
    built = table(out)
    assert {r["row_source"] for r in built} == {"build"} and {r["ready_utc"] for r in built} == {None}
    b_rows = [r for r in built if r["clip"] == f"{B}.wav"]
    got, _ = add(out, measured, B)
    assert got["removed_hit_ids"] == [r["hit_id"] for r in b_rows]  # build ids go when their clip comes in live
    t = table(out)
    assert len(t) == len(built)
    assert sorted(r["hit_no"] for r in t if r["row_source"] == "live") == [r["hit_no"] for r in b_rows]
    # A full build afterwards puts build rows, with build ids, back in their place.
    write_table(copy.deepcopy(measured["full"][0]), out / "hits.parquet")
    assert table(out) == built


def test_live_ids_are_safe_and_never_look_like_build_ids(measured, out):
    got, _ = add(out, measured, A)
    for hid in got["hit_ids"]:
        assert _file_name(hid) == hid and len(hid) <= live_rows.MAX_ID_CHARS
        assert not re.fullmatch(rf"{re.escape(SESSION)}-\d{{3}}", hid)
    assert live_hit_id(SESSION, f"{A}.MOV", 7) == f"{SESSION}-{A}-007"
    assert clip_key(f"{A}.mov") == clip_key(f"{A.lower()}.MP4") == clip_key(A) != clip_key(B)
    rows, summary = clip(measured, B, clip="bad name.wav")
    assert "letters, digits" in add_clip(out, rows, summary)["why"]
    rows, summary = clip(measured, B, clip="GC_" + "x" * 90 + ".mov")
    assert "over 96 characters" in add_clip(out, rows, summary)["why"]
    rows, summary = clip(measured, B, session="2026-12-06-elsewhere")
    assert "not '2026-12-05-synth'" in add_clip(out, rows, summary)["why"]
    assert len(table(out)) == N[A]


# ---- skeleton files (write_skeletons) ------------------------------------------------------------------------

def _record(hid):
    """A skeleton record as build_session leaves it: its hit id in "id" and in metadata.hit_id."""
    return {"id": hid, "fps": 240.0, "contactFrame": 0, "frames": [], "metadata": {"hit_id": hid, "clip": "c.wav"}}


def test_build_ids_are_told_from_live_ids():
    assert live_rows.is_build_id(SESSION, f"{SESSION}-007") and live_rows.is_build_id(SESSION, f"{SESSION}-1234")
    assert not live_rows.is_build_id(SESSION, live_hit_id(SESSION, f"{A}.wav", 7))
    assert not live_rows.is_build_id(SESSION, "2026-12-06-data2-007")


def test_skeleton_files_take_the_live_ids_and_a_hit_with_none_loses_its_old_file(measured, out):
    rows, summary = clip(measured, A)
    build_ids = {id(r): r["hit_id"] for r in rows}
    third = build_ids[id(rows[2])]
    swings = {r["hit_id"]: _record(r["hit_id"]) for r in rows[:2]}  # the third hit couldn't make one
    got = add_clip(out, rows, summary, raw_folder=measured["folder"], managed=("swings",))
    assert got["written"]
    (out / "swings").mkdir()
    stale = out / "swings" / f"{got['hit_ids'][2]}.json"  # left by an earlier send of this clip
    stale.write_text("{}")
    build_file = out / "swings" / f"{SESSION}-001.json"  # measure.build's own: hit_files.write_swings looks after it
    build_file.write_text("{}")
    made = {"posed_hits": 3, "records": 2, "not_written": [{"hit_id": third, "why": "no frames round contact"}]}
    sk = live_rows.write_skeletons(out, rows, build_ids, swings, got, made)
    assert sk == {"written": 2, "hit_ids": got["hit_ids"][:2], "removed": [got["hit_ids"][2]],
                  "not_written": [{"hit_id": got["hit_ids"][2], "why": "no frames round contact"}]}
    for hid in got["hit_ids"][:2]:
        data = json.loads((out / "swings" / f"{hid}.json").read_text())
        assert data["id"] == hid and data["metadata"]["hit_id"] == hid and data["metadata"]["clip"] == "c.wav"
    assert not stale.exists() and build_file.exists()
    assert all(rec["id"] == k == rec["metadata"]["hit_id"] for k, rec in swings.items())  # the caller's records unchanged


def test_a_clip_sent_again_with_fewer_hits_loses_the_dropped_hits_skeleton_and_no_warning_names_it(measured, out):
    rows, summary = clip(measured, A)
    first = add_clip(out, rows, summary, raw_folder=measured["folder"], managed=("swings",))
    swings = {f"b{k}": _record(f"b{k}") for k in range(len(rows))}  # by the ids build_session gave them
    live_rows.write_skeletons(out, rows, {id(r): f"b{k}" for k, r in enumerate(rows)}, swings, first)
    assert sorted(p.name for p in (out / "swings").iterdir()) == [f"{h}.json" for h in first["hit_ids"]]
    rows2, summary2 = clip(measured, A)
    rows2 = rows2[:2]  # sent again, the last hit not found this time
    again = add_clip(out, rows2, summary2, raw_folder=measured["folder"], managed=("swings",))
    assert again["written"] and again["removed_hit_ids"] == [first["hit_ids"][2]]
    assert not any("swings/" in w for w in again["warnings"])  # the caller rewrites or removes those files itself
    sk = live_rows.write_skeletons(out, rows2, {id(r): f"b{k}" for k, r in enumerate(rows2)}, swings, again)
    assert sk["written"] == 2 and sk["removed"] == [first["hit_ids"][2]]
    assert sorted(p.name for p in (out / "swings").iterdir()) == [f"{h}.json" for h in first["hit_ids"][:2]]
    unmanaged = live_rows.named_elsewhere(out, SESSION, first["hit_ids"][:1])  # without managed, swings/ is still named
    assert unmanaged == {first["hit_ids"][0]: [f"swings/{first['hit_ids'][0]}.json"]}


def test_writing_skeletons_never_raises(measured, out):
    rows, summary = clip(measured, A)
    build_ids = {id(r): r["hit_id"] for r in rows}
    swings = {r["hit_id"]: {"id": r["hit_id"]} for r in rows}  # no metadata: can't be given a live id
    got = add_clip(out, rows, summary, raw_folder=measured["folder"], managed=("swings",))
    sk = live_rows.write_skeletons(out, rows, build_ids, swings, got)
    assert sk["written"] == 0 and sk["why"].startswith("KeyError")
