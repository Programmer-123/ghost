"""validate --real's exit codes and its court test on scratch sessions. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from synthview import validate
from synthview.render import render_clip
from synthview.settings import TRAIN, dev_seeds

NAME = "2026-12-05-data1"


def _rows(n: int, clip: str = "c1.mov", start: int = 30) -> list[dict]:
    from coach.hits import load_mock

    base = dict(load_mock().rows[0])
    rows = []
    for i in range(n):
        r = dict(base)
        r.update({"hit_id": f"{NAME}-{i:03d}", "session": NAME, "player_id": "player1", "block": "B01",
                  "event": "drive", "clean": True, "clip": clip, "contact_frame": start + 40 * i, "fps_real": 240.0})
        rows.append(r)
    return rows


def _session(tmp_path: Path, rows: list[dict], yaml_text: str | None = "player: player1\nhand: right\n") -> tuple:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sdir, rdir = tmp_path / "processed", tmp_path / "raw"
    (sdir / NAME).mkdir(parents=True)
    (rdir / NAME / "phone").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), sdir / NAME / "hits.parquet")
    if yaml_text is not None:
        (rdir / NAME / "session.yaml").write_text(yaml_text)
    return sdir, rdir


def _run(args: list[str], capsys) -> tuple[int, str]:
    code = validate.main(args)
    return code, capsys.readouterr().out


def test_no_session_is_not_run_exit_3(tmp_path, capsys):
    (tmp_path / "processed").mkdir()
    out_json = tmp_path / "r.json"
    code, out = _run(["--real", "--sessions-dir", str(tmp_path / "processed"), "--raw-dir", str(tmp_path / "raw"),
                      "--json", str(out_json)], capsys)
    assert code == 3 and "0 of 0 hits compared" in out and "exit 3" in out
    table = json.loads(out_json.read_text())
    assert table["report_only"] is True and table["checks"][0]["result"] == "NOT RUN"
    assert table["checks"][0]["details"] == {}
    code, out = _run(["--real", "--sessions-dir", str(tmp_path / "processed"), "--json", str(out_json)], capsys)
    assert code == 2 and "0 of 0 hits compared" in out  # never overwrites


def test_missing_clips_are_not_run_with_n_of_m(tmp_path, capsys):
    sdir, rdir = _session(tmp_path, _rows(3))
    code, out = _run(["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)], capsys)
    assert code == 3 and "0 of 3 hits compared" in out


@pytest.mark.parametrize("problem", ["yaml", "video", "missing_dir", "trial_name"])
def test_input_errors_exit_2(tmp_path, capsys, problem):
    rows = _rows(2)
    sdir, rdir = _session(tmp_path, rows, "player: [unclosed\n  - : :" if problem == "yaml" else "hand: right\n")
    if problem == "video":
        (rdir / NAME / "phone" / "c1.mov").write_bytes(b"\x00" * 64)
    args = ["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)]
    if problem == "missing_dir":
        args = ["--real", "--sessions-dir", str(tmp_path / "nowhere")]
    if problem == "trial_name":
        args += ["--session", "2026-12-09-trial1"]
    code, out = _run(args, capsys)
    assert code == 2 and "hits compared; exit 2" in out


def _court_video(rdir: Path) -> None:
    clip = render_clip(dev_seeds(1, offset=800)[0], TRAIN)
    writer = cv2.VideoWriter(str(rdir / NAME / "phone" / "c1.mov"), cv2.VideoWriter_fourcc(*"MJPG"), 240.0,
                             (640, 360))
    for f in np.concatenate([clip.frames] * 26)[:830]:
        writer.write(f)
    writer.release()


def _court_rows() -> list[dict]:
    """20 good drives, then one filmed at 120 fps and one whose window runs past the clip's 830 frames."""
    rows = _rows(22, start=30)
    rows[20]["fps_real"] = 120.0
    rows[21]["contact_frame"] = 825
    return rows


def test_court_test_runs_end_to_end_on_a_small_video(tmp_path, capsys, monkeypatch):
    rows = _court_rows()
    sdir, rdir = _session(tmp_path, rows)
    _court_video(rdir)
    _fake_real_features(tmp_path, rows[:20])
    real = validate.real
    monkeypatch.setattr(validate, "real", lambda *a, **k: real(*a, **{**k, "n_train": 6, "root": tmp_path}))
    out_json = tmp_path / "c1.json"
    code, out = _run(["--real", "--session", NAME, "--session", NAME, "--sessions-dir", str(sdir), "--raw-dir",
                      str(rdir), "--json", str(out_json)], capsys)
    assert code in (0, 1)
    assert "20 of 22 hits compared" in out and f"exit {code}" in out  # the repeated --session counts once
    table = json.loads(out_json.read_text())
    c1 = table["checks"][0]
    assert c1["id"] == "C1" and c1["details"]["compared"] == 20 and table["label"].startswith("PREDICTED")
    c2 = [c for c in table["checks"] if c["id"] == "C2"]
    assert len(c2) == 2  # dinov2 and vjepa2 have features; videomae2 has none and gets no row
    assert c2[0]["result"] in ("PASS", "FAIL") and c2[0]["details"]["model"] == "dinov2"
    assert c2[0]["value"].startswith("20 of 22 hits compared")
    assert c2[1]["result"] == "NOT RUN" and c2[1]["value"].startswith("19 of 22 hits compared")
    assert "1 feature files for another window" in c2[1]["value"] and c2[1]["details"] == {}
    assert code == (1 if any(c["result"] == "FAIL" for c in table["checks"]) else 0)


def _fake_real_features(root: Path, rows: list[dict]) -> None:
    """Random fixed 'real encoder' features for the first 6 MOCK training clips and for every hit's window; one
    vjepa2 hit is written for the wrong window, so C2 must refuse it and fall under 20 hits."""
    from synthview import io as sio
    from synthview.encoder import FeatureSet, make_meta
    from synthview.settings import seeds

    rng = np.random.default_rng(7)

    def fs(frames: list[int]) -> FeatureSet:
        meta = make_meta("fake", "0", "FAKE", frames, (3, 4), 5, (640, 360))
        return FeatureSet(features=rng.normal(size=(32, 60)).astype(np.float16), meta=meta)

    for model in ("dinov2", "vjepa2"):
        base = sio.own_folder(root) / "features" / model
        for seed in seeds(0).groups["train"][:6]:
            sio.write_features(base / "synthetic", str(seed), fs(list(range(32))), root)
        for i, r in enumerate(rows):
            start, _ = sio.window_start(r["hit_id"], r["contact_frame"], 8, 24)
            shift = 1 if (model == "vjepa2" and i == 0) else 0
            sio.write_features(base / "court" / NAME, r["hit_id"], fs(list(range(start + shift, start + shift + 32))),
                               root)


@pytest.mark.parametrize("link", ["features", "features/dinov2", "features/dinov2/court"])
def test_c2_refuses_a_symlinked_feature_folder(tmp_path, link):
    from synthview import io as sio

    root = tmp_path / "repo"
    target = tmp_path / "elsewhere" / "trials"
    target.mkdir(parents=True)
    own = sio.own_folder(root)
    place = own / link
    place.parent.mkdir(parents=True, exist_ok=True)
    place.symlink_to(target, target_is_directory=True)
    with pytest.raises(sio.SynthviewInputError, match="refusing feature folder"):
        validate._c2_rows([], [], 0, root)


def test_c2_without_features_is_one_not_run_row(tmp_path):
    rows = validate._c2_rows([], [], 5, tmp_path / "repo")
    assert [(c.id, c.result) for c in rows] == [("C2", "NOT RUN")] and "no real encoder features" in rows[0].value


def test_end_and_fps_skips_are_named(tmp_path):
    rows = _court_rows()
    sdir, rdir = _session(tmp_path, rows)
    _court_video(rdir)
    windows, skipped, m = validate.court_windows([NAME, NAME], sdir, rdir)
    assert (len(windows), m) == (20, 22)
    assert any("more than 5% off" in r for r in skipped) and any("too near the clip's end" in r for r in skipped)


def test_c2_failing_after_c1_prints_c1_first(tmp_path, capsys, monkeypatch):
    rows = _rows(20, start=30)
    sdir, rdir = _session(tmp_path, rows)
    _court_video(rdir)
    from synthview import io as sio

    def broken(*a, **k):
        raise sio.SynthviewInputError("features c.npy could not be read")

    class Middle:  # a stand-in T1 so the test spends no time training: this test is about what gets printed
        def predict(self, fs):
            return 16

    monkeypatch.setattr(validate, "_c2_rows", broken)
    monkeypatch.setattr(validate, "group", lambda *a, **k: [])
    monkeypatch.setattr(validate, "fit_heads", lambda items: (Middle(), None))
    code, out = _run(["--real", "--sessions-dir", str(sdir), "--raw-dir", str(rdir)], capsys)
    assert code == 2
    c1_line = out.index("C1  ")
    assert c1_line < out.index("input error in C2") and "20 of 20 hits compared; exit 2" in out
    assert "the C1 rows above finished, C2 stopped" in out


@pytest.mark.parametrize("which", ["--sessions-dir", "--raw-dir"])
def test_a_trials_folder_given_as_a_base_exits_2_unlisted(tmp_path, capsys, monkeypatch, which):
    sdir, rdir = _session(tmp_path, _rows(2))
    trials = tmp_path / "data" / "processed" / "trials"
    (trials / "2026-12-09-trial1").mkdir(parents=True)
    listed: list[Path] = []
    real_iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: listed.append(self) or real_iterdir(self))
    args = {"--sessions-dir": str(sdir), "--raw-dir": str(rdir), which: str(trials)}
    code, out = _run(["--real"] + [x for kv in args.items() for x in kv], capsys)
    assert code == 2 and "trials" in out and "0 of 0 hits compared; exit 2" in out
    assert not [p for p in listed if "trials" in str(p).casefold()]


def test_a_bad_real_command_line_still_prints_n_of_m(capsys):
    code, out = _run(["--real", "--seed-set", "x"], capsys)
    assert code == 2 and "0 of 0 hits compared; exit 2 (input error)" in out
