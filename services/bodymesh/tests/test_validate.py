"""Tests for the validate command: smoke prints SMOKE only, --real's exit codes and its counts. Owner: aryan."""

from __future__ import annotations

import json
import re

from bodymesh import validate
from bodymesh.tests.helpers import fake_session


def _results(text: str) -> list[str]:
    return re.findall(r"  (PASS \(MARGINAL\)|PASS|FAIL|REPORT|NOT RUN|SMOKE) \[", text)


def test_smoke_never_says_pass_or_fail(capsys):
    assert validate.main(["--smoke"]) == 0
    out = capsys.readouterr().out
    res = _results(out)
    assert "SMOKE" in res and not any(r.startswith(("PASS", "FAIL")) for r in res)
    assert out.strip().splitlines()[-1].endswith("exit 0")


def test_real_with_no_session_is_not_run(tmp_path, capsys):
    (tmp_path / "sessions").mkdir()
    code = validate.main(["--real", "--sessions-dir", str(tmp_path / "sessions"), "--outputs-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3
    assert "0 of 0 clips have model outputs" in out and "exit 3" in out.splitlines()[-1]


def test_real_counts_clips_without_outputs(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0], with_output=False)
    outputs.mkdir()  # the runner's folder exists but holds nothing yet (a missing folder is an input error)
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 3
    assert "0 of 1 clips have model outputs" in capsys.readouterr().out


def test_real_with_an_output_compares_but_r1_needs_watch_hits(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0])
    target = tmp_path / "report.json"
    code = validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs), "--json",
                          str(target)])
    out = capsys.readouterr().out
    assert code == 3
    assert "1 of 1 clips have model outputs; 1 entered" in out
    rows = {c["id"]: c for c in json.loads(target.read_text())["checks"]}
    assert rows["R1"]["result"] == "NOT RUN" and rows["R1"]["details"]["not_a_result"] == {"hits": 0}
    assert re.search(r"R1 .* 0 hits with a watch", out)


def test_damaged_output_exits_2(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0])
    path = outputs / "2026-12-05-data1" / "h001.json"
    d = json.loads(path.read_text())
    d["frames"][0]["joints"][2] = None
    path.write_text(json.dumps(d))
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 2
    path.write_text("{not json")
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 2
    assert "exit 2" in capsys.readouterr().out


def test_json_path_is_checked_before_any_work(capsys):
    assert validate.main(["--synthetic", "--json", str(validate.bio.REPO_ROOT / "data" / "raw" / "x.json")]) == 2
    assert "data/raw" in capsys.readouterr().err


# ---- added after the review ------------------------------------------------------------------------------------------

def _with_watch_files(tmp_path, clip, sync: object, yaml_text: str = "player_height_m: 1.8\n"):
    """A data session with a hit table row, a sync file and a raw session folder, all under tmp_path."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sessions, outputs = fake_session(tmp_path, clip)
    d1 = sessions / "2026-12-05-data1"
    pq.write_table(pa.table({"hit_id": ["h001"], "clip": ["c1.mov"], "t_contact_s": [0.0]}), d1 / "hits.parquet")
    (d1 / "sync").mkdir()
    if sync is not None:
        (d1 / "sync" / "c1.json").write_text(sync if isinstance(sync, str) else json.dumps(sync))
    raw = tmp_path / "raw" / "sessions"
    (raw / "2026-12-05-data1").mkdir(parents=True)
    (raw / "2026-12-05-data1" / "session.yaml").write_text(yaml_text)
    return ["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs), "--raw-dir", str(raw)], outputs


def test_court_input_errors_exit_2_not_1(tmp_path, clips, capsys):
    args, _ = _with_watch_files(tmp_path / "yaml", clips[0], {"offset_s": 0.0}, "a: [1, 2\n  b: :\n")
    assert validate.main(args) == 2  # a session.yaml that will not parse
    args, _ = _with_watch_files(tmp_path / "sync", clips[0], {"nothing": 1})
    assert validate.main(args) == 2  # a sync file without offset_s
    args, outputs = _with_watch_files(tmp_path / "ragged", clips[0], None)
    path = outputs / "2026-12-05-data1" / "h001.json"
    d = json.loads(path.read_text())
    d["root_world"] = [{"t": 0.0, "p": [0, 0, 1]}, {"t": 0.1, "p": [0, 0]}]
    path.write_text(json.dumps(d))
    assert validate.main(args) == 2  # a ragged root_world
    out = capsys.readouterr().out
    assert out.count("1 of 1 clips have model outputs; nothing was compared") == 3


def test_a_sync_file_that_links_into_the_trials_is_never_opened(tmp_path, clips, capsys):
    trial = tmp_path / "processed" / "trials" / "2026-12-09-trial1" / "sync"
    trial.mkdir(parents=True)
    (trial / "c1.json").write_text("SECRET-TRIAL-ORDER not json")  # fusion would fail on it if it were opened
    args, _ = _with_watch_files(tmp_path / "s", clips[0], None)
    (tmp_path / "s" / "sessions" / "2026-12-05-data1" / "sync" / "c1.json").symlink_to(trial / "c1.json")
    target = tmp_path / "report.json"
    assert validate.main(args + ["--json", str(target)]) == 3
    row = json.loads(target.read_text())["details"]["rows"][0]
    assert row["watch"].startswith("watch skipped") and "trials" in row["watch"]


def test_a_missing_sessions_or_outputs_folder_exits_2(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0])
    assert validate.main(["--real", "--sessions-dir", str(tmp_path / "none"), "--outputs-dir", str(outputs)]) == 2
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(tmp_path / "none")]) == 2
    out = capsys.readouterr().out
    assert out.count("clips not counted: the input error came first") == 2 and "exit 2" in out


def test_r1_verdicts_from_hit_rows():
    rows = lambda ref, n: [{"gyro_ref": ref, "gyro_mp": 1.0}] * n  # noqa: E731
    check, code = validate.r1_check(rows(0.5, 20), "MOCK rows")
    assert (check.result, code) == ("PASS", 0) and check.value.startswith("0.500")
    check, code = validate.r1_check(rows(0.9, 25), "MOCK rows")
    assert (check.result, code) == ("FAIL", 1)
    check, code = validate.r1_check(rows(0.1, 19), "MOCK rows")
    assert (check.result, code) == ("NOT RUN", 3) and check.details["not_a_result"] == {"hits": 19}
    assert "0.1" not in check.value + check.details["message"]
