"""No overwrite, no symlinked file, bad input exits 2, the quick run never gives a verdict, pooled rows are REPORT
only. Everything is written under tmp_path. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from autocal import io as aio
from autocal import synth
from autocal import validate as va
from autocal.errors import InputError, UnsafePathError

GOOD = {"session": "t", "hand": "right", "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2,
                                                    "height_m": 1.3},
        "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0}}
REPORT = {"report_only": True, "label": "MOCK", "x": 1}


def test_an_existing_file_is_never_overwritten(tmp_path):
    victim = tmp_path / "package.json"
    victim.write_text('{"name": "not autocal"}\n')
    with pytest.raises(InputError, match="exists"):
        aio.write_json(victim, REPORT)
    assert victim.read_text() == '{"name": "not autocal"}\n'
    out = tmp_path / "out"
    aio.write_suggestion(out, REPORT, "phone: {}\n")
    before = {p.name: p.read_text() for p in out.iterdir()}
    with pytest.raises(InputError, match="exists"):
        aio.write_suggestion(out, dict(REPORT, x=2), "changed: true\n")
    assert {p.name: p.read_text() for p in out.iterdir()} == before  # nothing was written the second time


def test_a_symlinked_suggested_yaml_into_data_raw_is_refused_and_nothing_is_written(tmp_path):
    target = tmp_path / "data" / "raw" / "sessions" / "s1" / "session.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("phone: {from_front_wall_m: 9.5}\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "suggested.yaml").symlink_to(target)
    with pytest.raises(UnsafePathError, match="symlink"):
        aio.write_suggestion(out, REPORT, "# autocal\n")
    assert target.read_text() == "phone: {from_front_wall_m: 9.5}\n"
    assert sorted(p.name for p in out.iterdir()) == ["suggested.yaml"]  # no suggested.json either
    link = tmp_path / "r.json"
    link.symlink_to(tmp_path / "elsewhere.json")  # a dangling link: still never followed
    with pytest.raises(UnsafePathError):
        aio.write_json(link, REPORT)
    assert not (tmp_path / "elsewhere.json").exists()


def test_a_session_yaml_linking_into_the_trials_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    trial = tmp_path / "data" / "processed" / "trials" / "t1" / "session.yaml"
    trial.parent.mkdir(parents=True)
    trial.write_text(yaml.safe_dump(dict(GOOD, session="SECRET")))
    sess = tmp_path / "innocent"
    sess.mkdir()
    (sess / "session.yaml").symlink_to(trial)
    import acoustic.geometry as geometry

    def never(*_a, **_k):
        raise AssertionError("the trials' session.yaml was opened")

    monkeypatch.setattr(geometry, "load_geometry", never)
    with pytest.raises(UnsafePathError):
        aio.read_session(sess)
    (sess / "session.yaml").unlink()
    (sess / "session.yaml").write_text(yaml.safe_dump(GOOD))
    (sess / "pilot_eye.yaml").symlink_to(trial)
    with pytest.raises(UnsafePathError):
        aio.read_session(sess)
    assert va.main(["--real", str(sess)]) == 2


def _real(tmp_path, capsys, folder) -> tuple[int, str]:
    code = va.main(["--real", str(folder)])
    cap = capsys.readouterr()
    return code, cap.out + cap.err


@pytest.mark.parametrize("case", ["missing folder", "a file as the folder", "bad session.yaml", "bad pilot_eye.yaml"])
def test_real_exits_2_on_a_bad_input(tmp_path, capsys, case):
    d = tmp_path / "s"
    if case == "a file as the folder":
        d.write_text("x\n")
    elif case != "missing folder":
        d.mkdir()
        (d / "session.yaml").write_text("phone: [unclosed\n  - : :\n" if case == "bad session.yaml"
                                        else yaml.safe_dump(GOOD))
        if case == "bad pilot_eye.yaml":
            (d / "pilot_eye.yaml").write_text("wall_px: {A: [unclosed\n")
    code, text = _real(tmp_path, capsys, d)
    assert code == 2, text
    assert "Traceback" not in text and "autocal.validate:" in text


def test_real_exits_3_when_read_fine_but_nothing_to_compare(tmp_path, capsys):
    d = tmp_path / "s"
    (d / "phone").mkdir(parents=True)
    (d / "session.yaml").write_text(yaml.safe_dump(GOOD))  # no clips in phone/
    code, text = _real(tmp_path, capsys, d)
    assert code == 3 and "NOT RUN: 0 of 1 spots compared" in text


def _run(kind: str = "normal", err: float = 0.01) -> dict:
    return {"found": True, "why": "found", "err": [err, -err, 0.5 * err], "sd": [0.01, 0.01, 0.01],
            "err_m": abs(err) * 1.5, "wall_err_px": [0.5] * 4, "wall_z": [0.5] * 8, "kind": kind,
            "lines_in_view": 9, "mirror": False, "seconds": 0.1}


@pytest.fixture
def stub_runs(monkeypatch):
    """validate's view runs replaced by fixed stand-ins (no frame is drawn), and A6 by a fixed PASS."""
    rng = np.random.default_rng(3)
    monkeypatch.setattr(va, "normal_runs", lambda seed, n, *a, **k: [
        _run(err=0.01 * float(rng.standard_normal())) for _ in range(n)])
    monkeypatch.setattr(va, "hard_runs", lambda seed, n, *a, **k: [
        _run(synth.HARD_KINDS[i % 6], 0.02) for i in range(n)])
    monkeypatch.setattr(va, "check_a6", lambda *a, **k: va.Check("A6", "tests", "1.0 s", "<= 25 s", va.PASS))


def test_the_quick_run_prints_smoke_never_pass_or_fail(tmp_path, capsys, stub_runs):
    assert va.main(["--synthetic", "--quick", "--json", str(tmp_path / "x.json")]) == 2  # name must end in _quick
    code = va.main(["--synthetic", "--quick", "--json", str(tmp_path / "x_quick.json")])
    out = capsys.readouterr().out
    assert code == 0 and va.QUICK_HEAD in out.splitlines()[0]
    rows = [ln for ln in out.splitlines() if ln[:4].strip() in ("A1", "A2", "A3", "A4", "A5", "A6", "T")]
    assert rows and all(ln.split()[1] == "SMOKE" for ln in rows)
    assert " PASS" not in out and " FAIL" not in out and va.NOT_ALONE not in out
    table = json.loads((tmp_path / "x_quick.json").read_text())
    assert table["quick"] is True and {c["status"] for c in table["checks"]} == {"SMOKE"}
    assert va.exit_code([va.Check("A1", "", "", "", va.SMOKE, numbers={"errors_cm": [float("inf")]})],
                        real=False) == 3


def test_a_full_run_says_one_seed_set_is_not_the_verdict_and_pools_only_as_report(tmp_path, capsys, stub_runs):
    a, b = tmp_path / "set0.json", tmp_path / "set1.json"
    assert va.main(["--synthetic", "--json", str(a)]) == 0
    assert va.main(["--synthetic", "--seed-set", "1", "--json", str(b)]) == 0
    out = capsys.readouterr().out
    assert out.count(va.NOT_ALONE[:40]) == 2 and "easy by construction" in out and "RMS of z about zero" in out
    assert va.main(["--pool", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    rows = [ln for ln in out.splitlines() if ln.startswith(("A4p", "A5p"))]
    assert len(rows) == 2 and all(ln.split()[1] == "REPORT" for ln in rows) and "not a verdict" in out
    assert "0 of 400" in out
    assert va.main(["--pool", str(a), str(a)]) == 2  # the same seed set twice is refused
    capsys.readouterr()
