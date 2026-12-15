"""The follow-up report: last time's fix, tested, and its teach-episode-v1 record. Owner: aryan.

MOCK throughout, except where a refusal needs a real-looking session. The previous report is the MOCK demo report
(python -m report build mock, whose fix is PREDICTED (MOCK)); the new session is the coach's 24-hit MOCK table
renamed to a later session, written as hits.parquet, with its distances from target replaced by made-up ones:
the first nine drives as usual, the rest with the cue (--cue-from the tenth).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from coach.hits import MOCK_FIXTURE
from report import check
from report.__main__ import main
from report.ledger import LABELS
from report.retest import EPISODE_FILE, judge, prediction_seal

SERVICES = Path(__file__).resolve().parents[2]
NAME = "mock-2026-12-20"
USUAL = [0.92, 0.88, 0.95, 0.85, 0.90, 0.93, 0.87, 0.91, 0.89]  # MOCK misses as usual, metres
JIT = [0.02, -0.03, 0.01, -0.01, 0.03, -0.02, 0.0, 0.02, -0.01, 0.01, -0.03, 0.02, 0.0, -0.02, 0.01]
OLD = 1765000000  # a file time before the new session (Dec 2025), for the previous report.json


def make_session(tmp: Path, cue_misses: list[float], name: str = NAME, mock: bool = True) -> tuple[Path, Path]:
    data = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    misses = USUAL + cue_misses
    rows = []
    for i, r in enumerate(data["rows"], start=1):
        r = dict(r, session=name, hit_id=f"{name}-{i:03d}", flags="MOCK" if mock else "")
        if i <= len(misses):
            r["miss_m"] = misses[i - 1]
        rows.append(r)
    proc = tmp / "processed" / "sessions" / name
    proc.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), proc / "hits.parquet")
    summary = {"session": name, "label": "MOCK" if mock else "MEASURED", "hits": len(rows)}
    (proc / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    raw = tmp / "raw" / "sessions" / name
    raw.mkdir(parents=True)
    info = dict(data["session"], session=name, temperature_c=12.0)
    if mock:
        info["mock"] = True
    info["phone"] = dict(info["phone"], spot="A")
    (raw / "session.yaml").write_text(yaml.safe_dump(info), encoding="utf-8")
    return proc, raw


def previous(tmp: Path, player: str = "P07") -> Path:
    out = tmp / "prev"
    assert main(["build", "mock", "--player", player, "--out", str(out)]) == 0
    p = out / "report.json"
    os.utime(p, (OLD, OLD))
    return p


def run(proc: Path, raw: Path, out: Path, prev: Path | None, *extra: str, player: str = "P07",
        cue: str | None = f"{NAME}-010") -> tuple[int, str, str]:
    argv = ["session", str(proc), "--player", player, "--raw", str(raw), "--out", str(out), "--no-shotq",
            "--no-skeleton", *extra]
    if prev is not None:
        argv += ["--previous", str(prev)]
    if cue is not None:
        argv += ["--cue-from", cue]
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        code = main(argv)
    return code, o.getvalue(), e.getvalue()


def consent(tmp: Path, tiers: list[str], player: str = "P07") -> Path:
    p = tmp / f"consent-{'-'.join(tiers)}.json"
    p.write_text(json.dumps({"schema": "ghost-consent-v1", "player": player, "date": "2026-12-20",
                             "tiers": tiers, "taken_by": "aryan"}), encoding="utf-8")
    return p


def _report(out: Path) -> tuple[str, dict]:
    """(the page's visible text, report.json)."""
    page = (out / "report.html").read_text(encoding="utf-8")
    return re.sub(r"\s+", " ", check.visible_text(page)), json.loads((out / "report.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("retest")
    prev = previous(tmp)
    rec = consent(tmp, ["report", "research"])
    out = {}
    for case, cue in (("worked", [0.30 + j for j in JIT]), ("did_not_work", [0.90 + j for j in JIT]),
                      ("too_few", [0.30 + j for j in JIT])):
        base = tmp / case
        proc, raw = make_session(base, cue)
        o = base / "out"
        code, so, se = run(proc, raw, o, prev, "--consent", str(rec),
                           cue=f"{NAME}-022" if case == "too_few" else f"{NAME}-010")
        out[case] = {"code": code, "stdout": so, "stderr": se, "out": o}
    out["prev"] = prev
    return out


def test_worked(cases):
    c = cases["worked"]
    assert c["code"] == 0, c["stdout"] + c["stderr"]
    text, data = _report(c["out"])
    r = data["retest"]
    assert r["verdict"] == "worked" and r["beats_chance"] is True
    assert len(r["usual_ids"]) == 9 and len(r["cue_ids"]) == 15
    n = data["numbers"]
    assert n["retest.gain"]["direction"] == "closer" and n["retest.gain"]["value"] == 60
    assert n["retest.gain"]["value"] > n["retest.band"]["value"]
    assert r["against_prediction"] == "inside"
    assert "Last time’s fix, tested" in text and " Worked " in text
    assert "Bigger than chance? Yes" in text
    assert text.index("Last time’s fix, tested") < text.index("The key improvement") < text.index("The detail")
    assert "[ok]" in c["stdout"] and "worked (9 drives as usual, 15 with the cue)" in c["stdout"]


def test_did_not_work(cases):
    c = cases["did_not_work"]
    assert c["code"] == 0, c["stdout"] + c["stderr"]
    text, data = _report(c["out"])
    r, n = data["retest"], data["numbers"]
    assert r["verdict"] == "did_not_work" and r["beats_chance"] is False
    assert n["retest.gain"]["value"] + n["retest.band"]["value"] < n["retest.pred_low"]["value"]
    assert "Didn't work" in text and "did not work as predicted" in text


def test_too_few_says_cant_tell_and_how_many_more(cases):
    c = cases["too_few"]
    assert c["code"] == 0, c["stdout"] + c["stderr"]
    text, data = _report(c["out"])
    r, n = data["retest"], data["numbers"]
    assert r["verdict"] == "cant_tell" and r["why"] == "too_few"
    assert n["retest.cue_n"]["value"] == 3 and n["retest.more_cue"]["value"] == 2
    assert n["retest.more_usual"]["value"] == 0
    assert "Can't tell yet: too few drives" in text and "Bigger than chance? Not judged yet" in text
    assert "Play 2 drives more with the cue next time." in text


def test_close_to_chance_says_how_many_more():
    usual = [0.9, 0.5, 1.2, 0.7, 1.0, 0.6]
    cue = [0.75, 0.4, 1.1, 0.55, 0.9, 0.5]
    r = judge(usual, cue, pred_low_cm=20.0)
    assert r["verdict"] == "cant_tell" and r["why"] == "close_to_chance"
    assert r["more_total"] >= 1 and r["more_usual"] + r["more_cue"] == r["more_total"]
    clear = judge([0.9] * 3 + [0.95] * 3, [0.3] * 3 + [0.35] * 3, pred_low_cm=20.0)
    assert clear["verdict"] == "worked"


def test_every_number_is_in_the_ledger_with_a_label_and_mock_labels(cases):
    for case in ("worked", "did_not_work", "too_few"):
        text, data = _report(cases[case]["out"])
        assert check.unsourced(text, data["numbers"], is_html=False) == []
        for k, ent in data["numbers"].items():
            assert ent["label"] in LABELS and ent["unit"] and ent["source"], k
            if k.startswith("retest."):
                assert ent["label"] in ("MOCK", "PREDICTED (MOCK)", "COUNT", "ASSUMED"), (k, ent["label"])
        assert data["numbers"]["retest.pred_middle"]["label"] == "PREDICTED (MOCK)"


def test_the_episode_record_passes_teachloops_checker(cases):
    out = cases["worked"]["out"]
    p = out / EPISODE_FILE
    assert p.is_file()
    done = subprocess.run([sys.executable, "-m", "teachloop", "check", str(p)], cwd=SERVICES, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0 and "VALID: 2 lines" in done.stdout, done.stdout
    seal, result = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert seal["kind"] == "seal" and result["kind"] == "result" and result["seal_hash"] == seal["hash"]
    assert seal["who"] == "P07" and seal["instruction"]["id"] == "turn_shoulders_more"
    assert seal["forecast"]["value"] == 65 and seal["forecast"]["interval"] == [34, 93]
    assert seal["forecast"]["label"] == "MOCK" and result["measured"]["label"] == "MOCK"
    assert result["measured"]["value"] == pytest.approx(60, abs=1)
    assert not list(out.glob("*.tmp"))
    assert (cases["did_not_work"]["out"] / EPISODE_FILE).is_file()
    assert (cases["too_few"]["out"] / EPISODE_FILE).is_file()  # a gain was measured, on too few drives


def test_a_broken_episode_file_is_caught_by_teachloops_checker(cases, tmp_path):
    lines = (cases["worked"]["out"] / EPISODE_FILE).read_text(encoding="utf-8").splitlines()
    bad = json.loads(lines[1])
    bad["measured"]["value"] = 99.0
    p = tmp_path / "bad.jsonl"
    p.write_text(lines[0] + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "teachloop", "check", str(p)], cwd=SERVICES, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 1 and "INVALID" in done.stdout


def test_episode_only_with_the_research_tier_or_for_the_owner(tmp_path):
    prev = previous(tmp_path)
    cue = [0.30 + j for j in JIT]
    proc, raw = make_session(tmp_path / "a", cue)
    code, so, _ = run(proc, raw, tmp_path / "no-research", prev, "--consent", str(consent(tmp_path, ["report"])))
    assert code == 0 and not (tmp_path / "no-research" / EPISODE_FILE).exists()
    assert "no research tier" in so
    code, so, _ = run(proc, raw, tmp_path / "owner", prev, "--owner", "P07")
    assert code == 0 and (tmp_path / "owner" / EPISODE_FILE).is_file(), so


def test_refuses_another_players_report(tmp_path):
    prev = previous(tmp_path, player="P05")
    proc, raw = make_session(tmp_path / "a", [0.3] * 15)
    code, _, err = run(proc, raw, tmp_path / "o", prev, "--owner", "P07")
    assert code == 2 and "is a report for 'P05', not 'P07'" in err and "player it was made for" in err
    assert not (tmp_path / "o").exists()


def test_refuses_mock_against_real_both_ways(tmp_path):
    prev = previous(tmp_path)
    proc, raw = make_session(tmp_path / "real", [0.3] * 15, name="2026-12-20-data", mock=False)
    code, _, err = run(proc, raw, tmp_path / "o", prev, "--owner", "P07", cue="2026-12-20-data-010")
    assert code == 2 and "previous report is MOCK" in err and "this session is real" in err
    data = json.loads(prev.read_text(encoding="utf-8"))
    data["mock"] = False
    data["prediction_seal"]["sha256"] = prediction_seal(data)
    real_prev = tmp_path / "real-prev.json"
    real_prev.write_text(json.dumps(data), encoding="utf-8")
    proc, raw = make_session(tmp_path / "mock", [0.3] * 15)
    code, _, err = run(proc, raw, tmp_path / "o2", real_prev, "--owner", "P07")
    assert code == 2 and "previous report is from real data and this session is MOCK" in err


def test_refuses_an_edited_prediction_and_a_report_with_no_fix(tmp_path):
    prev = previous(tmp_path)
    data = json.loads(prev.read_text(encoding="utf-8"))
    data["numbers"]["fix.gain_middle"]["value"] = 5
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(data), encoding="utf-8")
    proc, raw = make_session(tmp_path / "a", [0.3] * 15)
    code, _, err = run(proc, raw, tmp_path / "o", edited, "--owner", "P07")
    assert code == 2 and "seal does not match" in err
    data = json.loads(prev.read_text(encoding="utf-8"))
    data["fix"] = {"on": "worst", "none_why": "no change is backed"}
    data["numbers"] = {k: v for k, v in data["numbers"].items() if not k.startswith("fix.")}
    data["prediction_seal"]["sha256"] = prediction_seal(data)
    nofix = tmp_path / "nofix.json"
    nofix.write_text(json.dumps(data), encoding="utf-8")
    code, _, err = run(proc, raw, tmp_path / "o", nofix, "--owner", "P07")
    assert code == 2 and "backed no fix" in err


def test_needs_cue_from_and_a_drive_that_exists(tmp_path):
    prev = previous(tmp_path)
    proc, raw = make_session(tmp_path / "a", [0.3] * 15)
    code, _, err = run(proc, raw, tmp_path / "o", prev, "--owner", "P07", cue=None)
    assert code == 2 and "--cue-from <hit_id>" in err
    code, _, err = run(proc, raw, tmp_path / "o", prev, "--owner", "P07", cue="nope-001")
    assert code == 2 and "no drive with that hit_id" in err
    code, _, err = run(proc, raw, tmp_path / "o", None, "--owner", "P07")
    assert code == 2 and "--cue-from goes with --previous" in err


def test_the_same_session_is_refused(tmp_path):
    prev = previous(tmp_path)
    proc, raw = make_session(tmp_path / "a", [0.3] * 15, name="mock-2026-12-05")
    code, _, err = run(proc, raw, tmp_path / "o", prev, "--owner", "P07", cue="mock-2026-12-05-010")
    assert code == 2 and "this same session" in err


def test_reports_carry_a_prediction_seal(cases):
    data = json.loads(cases["prev"].read_text(encoding="utf-8"))
    assert data["prediction_seal"]["sha256"] == prediction_seal(data)
    _, new = _report(cases["worked"]["out"])
    assert new["written_at"] and new["prediction_seal"]["sha256"] == prediction_seal(new)
