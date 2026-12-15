"""End to end: python -m report session on a synthetic session folder in measure.build's shape. Owner: aryan.

The session is MOCK throughout: the coach's 24-hit MOCK table (coach/tests/fixtures/mock_hits.json) renamed to a
new session, written as hits.parquet with summary.json, the skeletons written by measure.hit_files (the writer
measure.build uses) from physics/tests/swing_factory.py's made-up swing, and a raw session.yaml in a separate raw
folder. shotq runs for real on it, through the report's one command.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from coach.hits import MOCK_FIXTURE
from measure.hit_files import swing_record, write_swings
from physics.tests.swing_factory import make_swing
from report import check
from report.__main__ import main
from report.ledger import LABELS

NAME = "mock-2026-12-20"
WALL_COLS = ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m", "launch_elev_deg", "launch_dir_deg")
WALL_FLAG = "wall point not found: no turn in the ball's track near the wall sound"
CORNERS = "wall point not measured yet"


def _skeleton(row: dict, k: int) -> dict:
    """measure.build's skeleton file for one hit: the made-up swing placed at the hit's contact time."""
    s = make_swing(y_up=True, lean=0.08 + 0.01 * (k % 8))
    J = np.array([f["joints"] for f in s["frames"]], dtype=float)
    tip = np.array([f["racketTip"] for f in s["frames"]], dtype=float)
    throat = np.array([f["racketThroat"] for f in s["frames"]], dtype=float)
    ft = np.array([f["t"] for f in s["frames"]], dtype=float)
    tc = float(row["t_contact_s"])
    t = tc + ft - ft[s["contactFrame"]]
    return swing_record(row["hit_id"], t, J, t_contact_s=tc, axes="y-up", racket_tip=tip, racket_throat=throat,
                        fps=240.0, metadata={"session": NAME, "mock": True, "note": "MOCK: swing_factory"})


def make_session(tmp: Path, wall: str = "some", swings: bool = True) -> tuple[Path, Path]:
    """(processed session folder, raw session folder). wall: "some" (three drives lost their wall point, with
    measure.build's reason in flags), or "none" (no wall point on any drive: the corners were not mapped)."""
    data = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    rows = []
    for i, r in enumerate(data["rows"], start=1):
        r = dict(r, session=NAME, hit_id=f"{NAME}-{i:03d}", flags="MOCK")
        if wall == "none" or (wall == "some" and i in (4, 11, 17)):
            for c in WALL_COLS:
                r[c] = None
            r.update(clean=False, src_wall_point="failed",
                     flags="MOCK; " + (CORNERS if wall == "none" else WALL_FLAG))
        rows.append(r)
    proc = tmp / "processed" / "sessions" / NAME
    proc.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), proc / "hits.parquet")
    summary = {"session": NAME, "label": "MOCK", "hits": len(rows), "clean": sum(bool(r["clean"]) for r in rows),
               "wall_points": {"mode": "auto" if wall != "none" else "off", "basis": "MOCK"}}
    if swings:
        records = {r["hit_id"]: _skeleton(r, k) for k, r in enumerate(rows)}
        write_swings(NAME, records, proc / "swings")
        summary["skeletons"] = {"written": len(records)}
    (proc / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    raw = tmp / "raw" / "sessions" / NAME
    raw.mkdir(parents=True)
    info = dict(data["session"], session=NAME, mock=True, temperature_c=12.0)
    info["phone"] = dict(info["phone"], spot="A")
    (raw / "session.yaml").write_text(yaml.safe_dump(info), encoding="utf-8")
    return proc, raw


def _snapshot(*folders: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for f in folders for p in sorted(f.rglob("*"))}


def _run(proc: Path, raw: Path, out: Path, *extra: str) -> int:
    return main(["session", str(proc), "--player", "P00", "--raw", str(raw), "--out", str(out), *extra])


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    proc, raw = make_session(tmp)
    before = _snapshot(proc, raw)
    out = tmp / "reports" / f"{NAME}-P00"
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = _run(proc, raw, out)
    return {"tmp": tmp, "proc": proc, "raw": raw, "out": out, "code": code, "stdout": buf.getvalue(),
            "before": before}


def test_one_command_makes_the_report_and_runs_shotq(full_run):
    r = full_run
    assert r["code"] == 0, r["stdout"]
    out = r["out"]
    assert (out / "report.html").is_file() and (out / "report.json").is_file()
    assert (out / "shotq" / "labels.json").is_file() and (out / "shotq" / "contrast.json").is_file()
    s = r["stdout"]
    assert "[ran]" in s and "shotq label" in s and "shotq contrast" in s
    assert str(out / "report.html") in s and "consent: P00 is an owner code" in s
    assert "hit table" in s and "24 drives, 20 clean" in s
    assert "bounce: no bounces.json" in s


def test_the_page_is_bannered_mock_and_every_number_is_labelled_and_sourced(full_run):
    out = full_run["out"]
    text = (out / "report.html").read_text(encoding="utf-8")
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["mock"] is True and data["data_label"] == "MOCK"
    assert 'class="mock"' in text and "Made-up demo data" in text
    assert len(data["numbers"]) > 30
    for key, ent in data["numbers"].items():
        assert ent["label"] in LABELS, key
        assert ent["source"], key
        assert ent["unit"], key
    labels = {e["label"] for e in data["numbers"].values()}
    assert "MEASURED" not in labels and "PREDICTED" not in labels
    assert check.unsourced(text, data["numbers"]) == []
    assert check.external_urls(text) == []
    # shotq's labels were used for best against worst, and its skeletons drew the figure
    assert data["best_worst"]["basis"] == "shotq" and data["contrast"] is not None
    assert data["skeleton"]["typical"]["hit_id"].startswith(NAME)
    assert not any(n["what"] == "Skeleton figure" for n in data["not_measured"])


def test_the_not_measured_reasons_come_from_the_flags(full_run):
    data = json.loads((full_run["out"] / "report.json").read_text(encoding="utf-8"))
    left_out = next(n for n in data["not_measured"] if n["what"] == "Shots left out")
    assert left_out["why"] == WALL_FLAG
    assert data["numbers"]["unclean_n"]["value"] == 4  # the fixture's own unclean drive and the three above
    rows = {m["column"]: m for m in data["measured"]}
    assert rows["wall_y_m"]["partial_why"] == WALL_FLAG and rows["miss_m"]["partial_why"] == WALL_FLAG
    text = (full_run["out"] / "report.html").read_text(encoding="utf-8")
    assert WALL_FLAG in check.visible_text(text)


def test_nothing_is_written_into_the_session_or_raw_folder(full_run):
    assert _snapshot(full_run["proc"], full_run["raw"]) == full_run["before"]


def test_a_second_run_reuses_shotq_and_writes_the_same_report(full_run, capsys):
    out = full_run["out"]

    def content() -> dict:
        """report.json less when it was written (and the seal, which covers that time)."""
        data = json.loads((out / "report.json").read_text(encoding="utf-8"))
        assert data.pop("written_at") and data.pop("prediction_seal")
        return data

    first = content()
    assert _run(full_run["proc"], full_run["raw"], out) == 0
    s = capsys.readouterr().out
    assert "from an earlier run, not run again" in s
    assert content() == first


def test_half_empty_session_stops_with_one_clear_sentence(tmp_path, capsys):
    proc, raw = make_session(tmp_path, wall="none", swings=False)
    out = tmp_path / "reports" / "half"
    assert _run(proc, raw, out) == 2
    err = capsys.readouterr().err
    assert "Only 0 of 24 drives" in err and "python -m measure.build" in err
    assert f'"{CORNERS}"' in err  # the reason is the flag measure.build wrote
    assert not out.exists()


def test_no_skeletons_stops_unless_asked_and_then_the_page_says_why(tmp_path, capsys):
    proc, raw = make_session(tmp_path, swings=False)
    out = tmp_path / "reports" / "nosk"
    assert _run(proc, raw, out, "--no-shotq") == 2
    err = capsys.readouterr().err
    assert "No skeleton file" in err and "--no-skeleton" in err and not out.exists()
    assert _run(proc, raw, out, "--no-shotq", "--no-skeleton") == 0
    s = capsys.readouterr().out
    assert "shotq: --no-shotq given" in s
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    why = {n["what"]: n["why"] for n in data["not_measured"]}
    assert why["Skeleton figure"].startswith("no skeleton file")
    assert why["Shots left out"] == WALL_FLAG
    text = (out / "report.html").read_text(encoding="utf-8")
    assert check.unsourced(text, data["numbers"]) == [] and 'class="mock"' in text


def test_no_hit_table_stops(tmp_path, capsys):
    folder = tmp_path / "processed" / "sessions" / NAME
    folder.mkdir(parents=True)
    assert main(["session", str(folder), "--player", "P00", "--out", str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "No hits.parquet" in err and "python -m measure.build" in err


def test_out_inside_the_session_folder_is_refused(tmp_path, capsys):
    proc, raw = make_session(tmp_path)
    assert _run(proc, raw, proc / "report") == 2
    assert "never writes there" in capsys.readouterr().err and not (proc / "report").exists()


# ---- the consent gate -------------------------------------------------------------------------------------------

def _consent(tmp: Path, **over) -> Path:
    rec = {"schema": "ghost-consent-v1", "player": "P07", "date": "2026-12-20", "tiers": ["report", "keep_data"],
           "taken_by": "aryan"} | over
    p = tmp / f"consent-{len(list(tmp.glob('consent-*')))}.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return p


def test_a_friend_without_a_consent_record_is_refused(tmp_path, capsys):
    proc, raw = make_session(tmp_path)
    out = tmp_path / "reports" / "p07"
    args = ["session", str(proc), "--player", "P07", "--raw", str(raw), "--out", str(out), "--no-shotq"]
    assert main(args) == 2
    err = capsys.readouterr().err
    assert "consent record" in err and "startup consent and privacy kit" in err and "--consent" in err
    assert not out.exists()
    for bad, words in ((_consent(tmp_path, player="P08"), "not 'P07'"),
                       (_consent(tmp_path, name="Sam"), "never a name"),
                       (_consent(tmp_path, tiers=["keep_data"]), "did not tick 'report'"),
                       (_consent(tmp_path, tiers=["report", "sell"]), "unknown tier"),
                       (_consent(tmp_path, date="20/12/2026"), "YYYY-MM-DD")):
        assert main(args + ["--consent", str(bad)]) == 2
        assert words in capsys.readouterr().err
        assert not out.exists()
    assert main(["session", str(proc), "--player", "Sam", "--raw", str(raw), "--out", str(out)]) == 2
    assert "never a name" in capsys.readouterr().err


def test_a_friend_with_a_consent_record_gets_a_report_that_keeps_the_record(tmp_path, capsys):
    proc, raw = make_session(tmp_path)
    out = tmp_path / "reports" / "p07"
    rec = _consent(tmp_path)
    assert main(["session", str(proc), "--player", "P07", "--raw", str(raw), "--out", str(out), "--no-shotq",
                 "--consent", str(rec)]) == 0
    assert "record" in capsys.readouterr().out
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["player"] == "P07" and data["consent"]["tiers"] == ["report", "keep_data"]
    assert set(data["consent"]) <= {"schema", "player", "date", "tiers", "taken_by", "kit_version", "file"}


def test_owner_codes_can_be_set(tmp_path, capsys):
    proc, raw = make_session(tmp_path)
    out = tmp_path / "reports" / "p03"
    assert main(["session", str(proc), "--player", "P03", "--owner", "P00,P03", "--raw", str(raw), "--out",
                 str(out), "--no-shotq"]) == 0
    assert "P03 is an owner code" in capsys.readouterr().out


def test_a_rebuild_makes_shotq_run_again(tmp_path, capsys):
    proc, raw = make_session(tmp_path)
    out = tmp_path / "reports" / "rebuild"
    assert _run(proc, raw, out) == 0
    capsys.readouterr()
    old = (out / "shotq" / "labels.json").stat().st_mtime
    hits = proc / "hits.parquet"
    os.utime(hits, (old + 60, old + 60))  # measure.build wrote the hit table again after shotq ran
    assert _run(proc, raw, out) == 0
    s = capsys.readouterr().out
    assert "from an earlier run, not run again" not in s
    assert (out / "shotq" / "labels.json").stat().st_mtime >= old


def test_stale_labels_in_the_session_folder_are_not_used(tmp_path):
    from report import inputs

    proc, _ = make_session(tmp_path)
    (proc / "shotq").mkdir()
    lab = proc / "shotq" / "labels.json"
    lab.write_text(json.dumps({"session": NAME, "shots": []}), encoding="utf-8")
    t = (proc / "hits.parquet").stat().st_mtime
    os.utime(lab, (t - 60, t - 60))
    sess = inputs.load(str(proc), None, None)
    assert sess.shotq_labels is None
    assert any("older than hits.parquet" in n for n in sess.notes)


def test_the_stop_names_what_the_clean_rule_blames(tmp_path, capsys):
    proc, raw = make_session(tmp_path, wall="none", swings=False)
    summ = json.loads((proc / "summary.json").read_text(encoding="utf-8"))
    summ["not_clean_because"] = [["no front-wall point", 24], ["MOCK", 24]]
    (proc / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    assert _run(proc, raw, tmp_path / "reports" / "x") == 2
    assert '"no front-wall point"' in capsys.readouterr().err
