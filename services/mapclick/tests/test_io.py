"""Saving: the new clicks file, --apply's backup and merge, refusing to replace, and the path guards. Owner: aryan."""

from __future__ import annotations

import os

import pytest
import yaml

from measure.fixes import wall_map
from measure.pilot import load_eye

from mapclick import floormap as fm
from mapclick import io
from mapclick.tests.conftest import EYE_YAML, NAME, click_all, open_session


def _is_subsequence(old: list[str], new: list[str]) -> bool:
    it = iter(new)
    return all(any(line == x for x in it) for line in old)


def test_default_save_writes_only_the_new_clicks_file(court):
    eye_before = (court.folder / "pilot_eye.yaml").read_bytes()
    cs = open_session(court)
    click_all(cs, court.clicks)
    res = cs.save()
    out = court.processed_root / "mapclick" / NAME / "pilot_eye_clicks.yaml"
    assert res["file"]["path"] == str(out) and res["file"]["new_file"] and "session" not in res
    assert (court.folder / "pilot_eye.yaml").read_bytes() == eye_before
    assert sorted(p.name for p in court.folder.iterdir()) == ["phone", "pilot_eye.yaml", "session.yaml"]
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["mapclick"]["A"]["report_only"] is True and data["mapclick"]["A"]["verified_by_mapclick"] is False
    assert data["wall_px"]["A"]["source"] == "hand-clicked" and data["wall_px"]["A"]["clicked_by"] == "aryan"
    assert data["floor_px"]["A"]["frame"] == 2 and data["wall_px"]["A"]["clip"] == "clip.avi"
    assert wall_map(data, "A")[0] is not None
    assert res["file"]["read_back"]["bounce_floor_map_as_a_file"] == "PREDICTED"  # a file outside the session
    assert res["once_in_the_session"]["floor_label"] == fm.MEASURED_OK
    cs.frames.close()
    again = open_session(court)  # a new page: the spot is in the file, and this page did not write it
    click_all(again, court.clicks)
    with pytest.raises(io.MapClickError, match="already has spot A"):
        again.save()
    again.frames.close()


def test_apply_backs_up_merges_and_reads_back_through_measure_and_bounce(court):
    eye = court.folder / "pilot_eye.yaml"
    before = eye.read_bytes()
    cs = open_session(court, apply=True)
    click_all(cs, court.clicks)
    res = cs.save()
    s = res["session"]
    assert s["path"] == str(eye) and not s["new_file"] and s["replaced"] == []
    assert open(s["backup"], "rb").read() == before and os.path.basename(s["backup"]).startswith("pilot_eye.yaml.bak-")
    new = eye.read_text(encoding="utf-8")
    assert _is_subsequence(EYE_YAML.splitlines(), new.splitlines())  # every old line, comments too, kept in order
    assert len(s["comments_kept"]) == 4
    old, now = yaml.safe_load(EYE_YAML), yaml.safe_load(new)
    assert {k: v for k, v in now.items() if k not in ("wall_px", "floor_px")} == {
        k: v for k, v in old.items() if k not in ("wall_px", "floor_px")}
    assert now["wall_px"]["B"] == old["wall_px"]["B"]
    eye_data = load_eye(court.folder)
    assert wall_map(eye_data, "A")[0] is not None and wall_map(eye_data, "B")[0] is not None
    m = fm.read_back_session(court.folder, "A", (640, 360))
    assert m.label == fm.MEASURED_OK and m.details["provenance"]["clicked_by"] == "aryan"
    assert s["read_back"]["bounce_numbers_label"] == "MEASURED"
    # the same page may save its own block again, after a new backup
    res2 = cs.save()
    assert res2["session"]["backup"] != s["backup"] and res2["session"]["replaced"] == ["wall_px", "floor_px"]
    assert len([p for p in court.folder.iterdir() if ".bak-" in p.name]) == 2
    cs.frames.close()


def test_apply_refuses_to_replace_an_existing_spot_unless_replace(court):
    with pytest.raises(io.MapClickError, match="already has spot B"):
        open_session(court, spot="B", apply=True)
    cs = open_session(court, spot="b", apply=True, replace=True)
    click_all(cs, court.clicks)
    res = cs.save()
    assert res["session"]["replaced"] == ["wall_px"]
    now = yaml.safe_load((court.folder / "pilot_eye.yaml").read_text(encoding="utf-8"))
    assert now["wall_px"]["B"]["source"] == "hand-clicked" and now["ball_px_across"] == {"A": 9, "B": 7}
    assert "# spot B: typed in by hand from the pilot sheet" in (court.folder / "pilot_eye.yaml").read_text()
    cs.frames.close()


def test_a_flagged_click_blocks_the_save_unless_asked(court):
    cs = open_session(court)
    click_all(cs, court.clicks)
    cs.click("t_point", [court.clicks["t_point"][0] + 25.0, court.clicks["t_point"][1]], 2)
    with pytest.raises(io.MapClickError, match="t_point"):
        cs.save()
    res = cs.save(allow_flagged=True)
    assert res["flagged"] == ["t_point"]
    data = yaml.safe_load(open(res["file"]["path"], encoding="utf-8"))
    assert data["mapclick"]["A"]["saved_with_flagged_clicks"] is True and "t_point" in data["floor_px"]["A"]["note"]
    cs.frames.close()


def test_too_few_points_refuse_the_save_and_write_nothing(court):
    cs = open_session(court, apply=True, replace=True)
    for k in ("tin_left", "tin_right", "service_left", "front_left"):
        cs.click(k, court.clicks[k], 1)
    with pytest.raises(io.MapClickError, match="service_right"):
        cs.save()
    assert not (court.processed_root / "mapclick").exists()
    assert (court.folder / "pilot_eye.yaml").read_text(encoding="utf-8") == EYE_YAML
    cs.frames.close()


def test_a_file_changed_on_disk_while_the_page_was_open_is_not_overwritten(court):
    cs = open_session(court, apply=True, replace=True)
    click_all(cs, court.clicks)
    eye = court.folder / "pilot_eye.yaml"
    eye.write_text(EYE_YAML + "extra: 1\n", encoding="utf-8")
    with pytest.raises(io.MapClickError, match="changed on disk"):
        cs.save()
    assert eye.read_text(encoding="utf-8") == EYE_YAML + "extra: 1\n"
    cs.frames.close()


def test_a_failed_read_back_puts_the_old_file_back(tmp_path):
    target = tmp_path / "pilot_eye.yaml"
    target.write_text(EYE_YAML, encoding="utf-8")

    def bad(_p):
        raise ValueError("bounce refused it")

    with pytest.raises(io.MapClickError, match="put back"):
        io.write_spot(target, "A", {"wall_px": {"tin_left": [1.0, 2.0]}}, replace=False, verify=bad)
    assert target.read_text(encoding="utf-8") == EYE_YAML
    assert len(list(tmp_path.glob("pilot_eye.yaml.bak-*"))) == 1 and not list(tmp_path.glob(".*tmp*"))


def test_merge_text_layouts():
    blocks = {"wall_px": {"source": "hand-clicked", "tin_left": [1.5, 2.0]}}
    # no file, an empty file, a comment-only file, a missing top key
    for text in ("", "\n", "# nothing yet\n", "ball_px_across:\n  A: 9\n"):
        new = io.merged(text, yaml.safe_load(text) or {}, "A", blocks)
        assert yaml.safe_load(new)["wall_px"]["A"]["tin_left"] == [1.5, 2.0]
        assert all(line in new for line in text.splitlines())
    # an empty wall_px key, and a spot written in lower case is the same spot
    assert yaml.safe_load(io.merged("wall_px:\n", {"wall_px": None}, "A", blocks))["wall_px"] == {
        "A": blocks["wall_px"]}
    text = "wall_px:\n  a:\n    tin_left: [9, 9]\n  B:\n    tin_left: [3, 3]\n"
    assert yaml.safe_load(io.merged(text, yaml.safe_load(text), "A", blocks))["wall_px"] == {
        "A": blocks["wall_px"], "B": {"tin_left": [3, 3]}}
    # flow style: rewritten only when the file has no comments
    flow = "wall_px: {B: {tin_left: [3, 3]}}\nother: 1\n"
    assert yaml.safe_load(io.merged(flow, yaml.safe_load(flow), "A", blocks))["other"] == 1
    with pytest.raises(io.MapClickError, match="comments"):
        io.merged(flow + "# a note\n", yaml.safe_load(flow), "A", blocks)
    with pytest.raises(io.MapClickError, match="twice"):
        io.merge_text("wall_px:\n  B: 1\nwall_px:\n  C: 2\n", "A", blocks)


def test_guards_refuse_trials_symlinks_and_paths_outside_the_sessions(court, tmp_path):
    trials = tmp_path / "data" / "processed" / "trials"
    trials.mkdir(parents=True)
    (trials / "clip.avi").write_bytes(court.clip.read_bytes())
    with pytest.raises(io.UnsafePathError, match="trials"):
        io.find_video(trials / "clip.avi", court.folder)
    with pytest.raises(io.UnsafePathError, match="trials"):
        io.session_folder(trials, court.raw_root)
    elsewhere = tmp_path / "elsewhere" / NAME
    elsewhere.mkdir(parents=True)
    with pytest.raises(io.UnsafePathError, match="only on session folders"):
        io.session_folder(elsewhere, court.raw_root)
    (court.raw_root / "linked").symlink_to(elsewhere)
    with pytest.raises(io.UnsafePathError, match="symlink"):
        io.session_folder("linked", court.raw_root)
    for bad in ("..", "a b", "../" + NAME):
        with pytest.raises(io.MapClickError):
            io.session_folder(bad, court.raw_root)
    assert io.session_folder(NAME, court.raw_root) == court.folder
    assert io.session_folder(str(court.folder), court.raw_root) == court.folder
    # a symlinked pilot_eye.yaml, and a symlinked output folder
    other = tmp_path / "other.yaml"
    other.write_text(EYE_YAML, encoding="utf-8")
    eye = court.folder / "pilot_eye.yaml"
    eye.unlink()
    eye.symlink_to(other)
    with pytest.raises(io.UnsafePathError, match="symlink"):
        io.eye_path(court.folder, court.raw_root)
    eye.unlink()
    (court.processed_root / "mapclick").parent.mkdir(parents=True, exist_ok=True)
    (court.processed_root / "mapclick").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(io.UnsafePathError, match="symlink"):
        io.out_path(NAME, court.processed_root)
    # a clip found by name, and a phone/ folder that is a symlink is not searched
    assert io.find_video("clip", court.folder) == court.clip
    with pytest.raises(io.MapClickError, match="--spot"):
        io.check_spot("A/B")
    with pytest.raises(io.MapClickError, match="--by"):
        io.check_by("  ")
    assert io.check_by(" aryan   s ") == "aryan s"

