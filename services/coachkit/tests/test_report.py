"""Matching the film to the radar, the before and after report, and the command line. Owner: aryan."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from coachkit import __main__ as cli
from coachkit import core, join, report, validate
from coachkit.store import Store

SERVICES = Path(__file__).resolve().parents[2]
DOC = SERVICES.parent / "docs" / "frontier" / "COACHKIT.md"


def _row(side, y=None, mark="", speed=30.0, player="", label=core.MOCK):
    return {"set": side, "player": player, "label": label, "speed_mps": speed, "mark": mark,
            "landing_x_m": None if y is None else 0.0, "landing_y_m": y, "landing_unc_m": 0.05}


def _rows(before, after, n=40, speed=(30.0, 30.0)):
    return [_row("before", 1.0 if i < before else 6.0, speed=speed[0]) for i in range(n)] + \
        [_row("after", 1.0 if i < after else 6.0, speed=speed[1]) for i in range(n)]


# ---- matching ----------------------------------------------------------------------------------------------------

def test_matches_two_clocks_with_missing_and_extra_hits():
    rng = core.rng_for("test", 40)
    t = np.cumsum(rng.uniform(2.5, 7.0, 40))
    radar = np.delete(t, [3, 17])
    film = np.delete(t * (1 + 5e-5) - 812.4 + rng.normal(0, 0.005, 40), [9, 30])
    m = join.match(list(radar), list(film))
    assert m.ok and len(m.pairs) == 36
    ids_r, ids_f = np.delete(np.arange(40), [3, 17]), np.delete(np.arange(40), [9, 30])
    assert all(ids_r[i] == ids_f[j] for i, j in m.pairs)
    assert m.shift_s == pytest.approx(-812.4, abs=0.05)


def test_the_order_of_the_rows_does_not_matter():
    rng = core.rng_for("test", 41)
    t = np.cumsum(rng.uniform(2.5, 7.0, 20))
    order = rng.permutation(20)
    m = join.match(list(t[order]), list(t + 5.0))
    assert m.ok and all(order[i] == j for i, j in m.pairs)


def test_an_even_machine_is_refused_until_both_clocks_are_set():
    t = [3.0 * k for k in range(30)]
    late = [x + 0.01 for x in t]
    assert not join.match(t[:28], late[2:]).ok
    m = join.match(t[:28], late[2:], clocks_within_s=1.0)
    assert m.ok and all(j == i - 2 for i, j in m.pairs)


def test_strangers_and_short_lists_are_refused():
    rng = core.rng_for("test", 42)
    a, b = (list(np.cumsum(rng.uniform(2.5, 7.0, 25))) for _ in range(2))
    assert not join.match(a, b).ok
    assert not join.match(a[:3], b[:3]).ok


def test_whole_seconds_from_a_ready_made_radar_are_enough():
    rng = core.rng_for("test", 43)
    t = np.cumsum(rng.uniform(2.5, 7.0, 40))
    m = join.match(list(np.floor(t + 1.8e9 + 0.37)), list(t + 33.2 + rng.normal(0, 0.008, 40)))
    assert m.ok and len(m.pairs) >= 37 and all(i == j for i, j in m.pairs)


@pytest.mark.parametrize("a,b", [("1/9/2027 10:15:30 AM", "1/9/2027, 10:15:34 AM"),
                                 ("21/12/26 9:00:00", "21/12/26 9:00:04"),
                                 ("10:15:30", "10:15:34"), ("2027-01-09T10:15:30.5", "2027-01-09T10:15:34.5")])
def test_times_as_spreadsheets_write_them(a, b):
    assert join._when(b) - join._when(a) == pytest.approx(4.0)
    with pytest.raises(core.KitError):
        join._when("half past ten")


# ---- the report --------------------------------------------------------------------------------------------------

def test_fisher_by_hand():
    """3 of 4 against 1 of 4, one sided: (16 + 1) / 70."""
    assert report.luck(1, 4, 3, 4) == pytest.approx(17 / 70)


def test_power_is_a_chance_and_grows_with_balls():
    few, many = report.power(0.35, 0.55, 20), report.power(0.35, 0.55, 80)
    assert 0.0 < few < many < 1.0
    assert report.power(0.4, 0.4, 40) <= 0.05


@pytest.mark.parametrize("rows,verdict", [
    (_rows(12, 26), "BETTER"),
    (_rows(12, 15), "NOT SHOWN"),
    (_rows(26, 12), "NOT SHOWN"),
    (_rows(12, 26, speed=(30.0, 27.0)), "MORE IN, SLOWER"),
    (_rows(12, 26, speed=(30.0, None)), "MORE IN, SPEED UNKNOWN"),
    (_rows(5, 10, n=14), "NOT ENOUGH BALLS"),
    (_rows(12, 26) + [_row("after")] * 11, "TOO MANY MISSED"),
])
def test_verdicts(rows, verdict):
    out = report.compare(rows, report.TARGETS["deep"])
    assert out["verdict"] == verdict and out["label"] == core.MOCK and out["report_only"] is True


def test_a_ball_in_the_net_counts_when_the_coach_marks_it():
    rows = _rows(12, 26, n=36) + [_row("before", mark="out")] * 4 + [_row("after", mark="out")] * 4
    out = report.compare(rows, report.TARGETS["deep"])
    assert out["before"]["judged"] == 40 and out["before"]["by_hand"] == 4 and out["before"]["in_target"] == 12


def test_the_film_wins_and_a_disagreement_is_counted():
    rows = _rows(12, 26)
    rows[0]["mark"], rows[1]["mark"] = "out", "in"
    side = report.compare(rows, report.TARGETS["deep"])["before"]
    assert side["film_and_hand_differ"] == 1 and side["in_target"] == 12


def test_two_players_are_never_mixed():
    rows = [{**r, "player": "A"} for r in _rows(12, 26)] + [{**r, "player": "B"} for r in _rows(30, 2)]
    with pytest.raises(core.KitError, match="several players"):
        report.compare(rows, report.TARGETS["deep"])
    assert report.compare(rows, report.TARGETS["deep"], "A")["verdict"] == "BETTER"


# ---- files and the command line ------------------------------------------------------------------------------------

@pytest.fixture
def session(tmp_path):
    """Thirty hits a side in a kit session, and a film of them in rallytrack's shape."""
    rng = core.rng_for("test", 50)
    st = Store(tmp_path / "s", core.MOCK, {"ball": "tennis", "behind_m": 2.5})
    t, film = 1.8e9, []
    for k in range(60):
        st.choose("before" if k < 30 else "after", "Alex")
        t += float(rng.uniform(2.5, 7.0))
        good = k % 30 < (9 if k < 30 else 21)
        st.add(30.0 + 0.1 * (k % 5), 0.3, "", t_unix=t)
        st.mark(k + 1, "in" if good else "out")
        film.append({"shot_id": f"f{k}", "t_hit_s": t - 1.8e9 + 33.0, "hit_end": "far", "label": core.MOCK,
                     "landing_x_m": 0.5, "landing_y_m": 1.0 if good else 7.0, "landing_unc_m": float("nan")})
    (tmp_path / "film.json").write_text(json.dumps({"rows": film}))
    return tmp_path


def test_report_from_the_film_and_from_the_marks(session, capsys):
    base = ["report", "--radar", str(session / "s" / "shots.jsonl")]
    assert cli.main([*base, "--phone", str(session / "film.json"), "--json", str(session / "o.json")]) == 0
    out = json.loads((session / "o.json").read_text())
    assert out["verdict"] == "BETTER" and out["before"]["by_film"] == 30 and out["after"]["in_target"] == 21
    assert out["rows"][0]["landing_unc_m"] is None and out["matched"]["pairs"] == 60
    assert cli.main(base) == 0
    said = capsys.readouterr().out
    assert "[MOCK]" in said and "marked by hand: BETTER" in said


def test_a_ready_made_radars_spreadsheet(session, capsys):
    rows = [json.loads(ln) for ln in (session / "s" / "shots.jsonl").read_text().splitlines()]
    shots = [r for r in rows if r["schema"] == "coachkit-shot-v1"]
    sheet = session / "gun.csv"
    sheet.write_text("Time,Speed (mph),set\n" + "\n".join(f"{r['t_unix_s']},{r['speed_mps'] / core.MPH:.1f},{r['set']}"
                                                          for r in shots))
    args = ["report", "--radar", str(sheet), "--phone", str(session / "film.json"), "--time-col", "Time",
            "--speed-col", "Speed (mph)", "--units", "mph"]
    assert cli.main(args) == 0 and "BETTER" in capsys.readouterr().out
    assert cli.main(args[:-4]) == 2 and "--speed-col" in capsys.readouterr().err


@pytest.mark.parametrize("args", [
    ["report", "--radar", "no-such.jsonl"], ["again", "no-such-folder"], ["run"],
    ["report", "--radar", "no-such.jsonl", "--target", "moon"],
])
def test_bad_input_exits_2_with_words(args, capsys):
    assert cli.main(args) == 2
    assert capsys.readouterr().err.startswith("coachkit: ")


def test_the_film_side_still_speaks_the_same_language(tmp_path):
    """The real contract: the landing tracker's own MOCK run, through its own command line, read here."""
    path = tmp_path / "run.json"
    subprocess.run([sys.executable, "-m", "rallytrack", "run", "--mock", "--seed", "3", "--json", str(path)],
                   cwd=SERVICES, check=True, capture_output=True, timeout=120)
    rows = join.phone_rows(path)
    assert len(rows) >= 5 and all(r["label"] == core.MOCK for r in rows)
    radar = [{"shot": k + 1, "set": "before", "player": "", "t_unix_s": 1.8e9 + r["t_hit_s"], "speed_mps": 30.0,
              "sd_mps": 0.3, "label": core.MOCK} for k, r in enumerate(rows)]
    m, got = join.joined(radar, rows)
    assert m.ok and [g["phone_shot"] for g in got] == [r["shot_id"] for r in rows]


# ---- the registered bars -------------------------------------------------------------------------------------------

def test_the_bars_are_the_ones_the_doc_wrote_down():
    text = DOC.read_text(encoding="utf-8")
    for cid, (what, kind, bar) in validate.BARS.items():
        want = f"| {cid} | {what} | {'at least' if kind == 'min' else 'at most'} {100 * bar:.0f}% |"
        assert want in text, want


def test_the_doc_shows_every_result_with_its_status():
    text = DOC.read_text(encoding="utf-8").split("## 5. Results")[1]
    for cid in validate.BARS:
        assert re.search(rf"\| {cid} \| (PASS|\*\*FAIL\*\*) \| \d", text), cid


def test_validate_runs_small_and_reports_failures(tmp_path, capsys):
    small = {"tennis": 8, "swing": 4, "golf": 4, "curve": 1, "join": 2, "report": 40}
    code = validate.synthetic(7, str(tmp_path / "v.json"), small)
    d = json.loads((tmp_path / "v.json").read_text())
    failed = [b["id"] for b in d["bars"] if b["status"] != core.PASS]
    assert code == (core.EXIT_FAIL if failed else core.EXIT_PASS)
    assert [b["id"] for b in d["bars"]] == list(validate.BARS) and d["label"] == core.MOCK and d["skips"]
    assert "MOCK only" in capsys.readouterr().out
