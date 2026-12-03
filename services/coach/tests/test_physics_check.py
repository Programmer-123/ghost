"""Assumed against measured (coach/physics_check.py, scripts/physics_check.py) on made-up drives.

Every hit here is made up in the test, or comes from model/synthetic.py (MOCK). The sessions, the lock and
results.json all live in pytest's temporary folders: nothing under data/ or docs/showcase is written.
"""

from __future__ import annotations

import importlib.util
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from coach import height_lock
from coach import physics_check as pc
from coach.baseline import build as build_baseline
from coach.baseline import save as save_baseline
from coach.hits import REPO_ROOT, HitTable, load_mock, load_table
from coach.tools import CoachTools, ToolContext
from model import synthetic
from model.tests.conftest import write_session

SCRIPT = REPO_ROOT / "scripts" / "physics_check.py"
# Named by the session rule (date, role, a suffix), with a suffix no real session has, so no real session.yaml is read.
SAT, SUN, TRIAL, PILOT = "2026-12-05-data1-syn", "2026-12-06-data2-syn", "2026-12-09-trial-syn", "2026-12-03-pilot-syn"
SUNDAY_EVENING = datetime(2026, 12, 6, 21, 10, tzinfo=timezone.utc)


def drive(session: str, block: str, roll: float | None, elev: float | None, **kw: Any) -> dict[str, Any]:
    return {"session": session, "block": block, "event": "drive", "clean": True, "player_id": "player1",
            "forearm_roll_deg": roll, "launch_elev_deg": elev, **kw}


def made_up(*, slope: float, between: float, blocks: int = 8, per_block: int = 14, noise: float = 0.3,
            seed: int = 1, session: str = SAT) -> list[dict[str, Any]]:
    """Drives whose launch follows `slope` x roll inside a block, while the blocks' own means lie on a line of
    `between` degrees of launch per degree of roll: the between-block trend a pooled fit would pick up."""
    rng = random.Random(seed)
    rows = []
    for b in range(blocks):
        centre = 120.0 + 6.0 * b  # each block is told to hold the forearm differently
        level = 10.0 + between * (centre - 120.0)  # and the block's launch moves with its instruction
        for _ in range(per_block):
            roll = rng.gauss(centre, 5.0)
            rows.append(drive(session, f"B{b:02d}", roll, level + slope * (roll - centre) + rng.gauss(0.0, noise)))
    return rows


def exact(slopes: list[float], session: str = SAT) -> list[dict[str, Any]]:
    """One block per slope, 13 drives each, the launch exactly on that block's own line: no noise, so the fit
    and its interval are the same on every machine."""
    return [drive(session, f"E{b:02d}", 130.0 + 3.0 * b + dx, 8.0 + b + k * dx)
            for b, k in enumerate(slopes) for dx in range(-6, 7)]


def pooled_slope(rows: list[dict[str, Any]]) -> float:
    """Ordinary least squares over every hit at once, ignoring blocks: what the method must not do."""
    xs, ys = [r["forearm_roll_deg"] for r in rows], [r["launch_elev_deg"] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def table(rows: list[dict[str, Any]], session: str = SAT, mock: bool = False) -> HitTable:
    base = load_mock()
    for i, r in enumerate(rows):
        r.setdefault("hit_id", f"{session}-{i:03d}")
    return HitTable(session=session, rows=rows, source="test", mock=mock, geometry=base.geometry,
                    geometry_label="MEASURED", player="player1")


# ---- the slope within blocks ----------------------------------------------------------------------

def test_the_within_block_slope_recovers_a_known_slope() -> None:
    rows = made_up(slope=-0.5, between=+1.0)
    out = pc.slope_check(rows, "MEASURED")
    assert out["reported"] and out["n_hits"] == 8 * 14 and out["n_blocks"] == 8
    assert out["slope"] == pytest.approx(-0.5, abs=0.03)
    assert out["interval80"][0] <= out["slope"] <= out["interval80"][1]
    assert out["interval80"][1] - out["interval80"][0] < 0.1
    assert out["excludes_assumed"] and out["same_sign_as_assumed"] and not out["interval_includes_zero"]
    assert pooled_slope(rows) > 0.5  # the test bites: a fit that ignores blocks gets the sign wrong
    assert len(out["points"]) == out["n_hits"]
    # the points are centred: each block's mean was taken off both numbers
    assert abs(statistics.fmean(p[0] for p in out["points"])) < 0.01
    assert abs(statistics.fmean(p[1] for p in out["points"])) < 0.01


def test_a_difference_between_blocks_cannot_fake_a_slope() -> None:
    rows = made_up(slope=0.0, between=-0.3)  # blocks differ as the ASSUMED slope says; hits inside a block do not
    assert pooled_slope(rows) < -0.2
    out = pc.slope_check(rows, "MEASURED")
    assert out["slope"] == pytest.approx(0.0, abs=0.02)
    assert out["excludes_assumed"]


def test_drives_exactly_on_a_line_give_exactly_that_slope() -> None:
    out = pc.slope_check(exact([-0.5] * 8), "MEASURED")
    assert (out["slope"], out["interval80"]) == (-0.5, [-0.5, -0.5])
    assert (out["n_hits"], out["n_blocks"]) == (8 * 13, 8)
    assert out["assumed"] == -0.3 and out["assumed_range"] == [-0.45, -0.15] and out["assumed_label"] == "ASSUMED"
    assert out["fitted_label"] == "FITTED"


def test_the_assumed_slope_is_kept_when_the_interval_includes_it() -> None:
    out = pc.slope_check(exact([-0.25, -0.35] * 4), "MEASURED")  # blocks either side of -0.3
    assert out["slope"] == -0.3
    assert out["interval80"][0] < pc.ASSUMED_SLOPE < out["interval80"][1] and not out["excludes_assumed"]
    v = pc.verdict(out)
    assert v["switch"] is False and v["words"].startswith("keep the ASSUMED -0.3") and "includes it" in v["words"]


def test_the_verdict_switches_only_when_the_interval_excludes_the_assumed_slope() -> None:
    v = pc.verdict(pc.slope_check(exact([-0.45, -0.55] * 4), "MEASURED"))
    assert v["switch"] is True and v["words"].startswith("switch to the FITTED slope -0.5") and "excludes" in v["words"]
    assert "--lock" in v["applies"]
    weaker = pc.verdict(pc.slope_check(exact([-0.1, -0.2] * 4), "MEASURED"))  # the interval can exclude it on either side
    assert weaker["switch"] is True and "includes zero" not in weaker["words"]
    flat = pc.verdict(pc.slope_check(exact([-0.05, +0.05] * 4), "MEASURED"))
    assert flat["switch"] is True and "includes zero" in flat["words"]  # said plainly: roll shows no effect
    other_way = pc.verdict(pc.slope_check(exact([+0.35, +0.45] * 4), "MEASURED"))
    assert other_way["switch"] is True and "opposite sign" in other_way["words"]


def test_too_few_hits_or_blocks_reports_no_slope_and_keeps_the_assumed_one() -> None:
    few_blocks = pc.slope_check(made_up(slope=-0.5, between=0.0, blocks=pc.MIN_BLOCKS - 1, per_block=30), "MEASURED")
    assert not few_blocks["reported"] and "slope" not in few_blocks and "needs 60 in 6 blocks" in few_blocks["why"]
    few_hits = pc.slope_check(made_up(slope=-0.5, between=0.0, blocks=6, per_block=9), "MEASURED")
    assert not few_hits["reported"] and few_hits["n_hits"] == 54
    for out in (few_blocks, few_hits):
        v = pc.verdict(out)
        assert v["switch"] is False and "no fitted slope" in v["words"]


def test_a_block_needs_three_hits_with_both_numbers_and_some_spread_in_roll() -> None:
    rows = made_up(slope=-0.5, between=0.0)
    rows += [drive(SAT, "tiny", 130.0, 9.0), drive(SAT, "tiny", 135.0, 8.0)]
    rows += [drive(SAT, "stuck", 130.0, 9.0 + i) for i in range(5)]
    rows += [drive(SAT, "no-watch", None, 9.0) for _ in range(5)]
    used, left_out = pc.centred_blocks(rows)
    assert len(used) == 8 and set(left_out) == {f"{SAT}/tiny", f"{SAT}/stuck"}
    assert "needs 3" in left_out[f"{SAT}/tiny"] and "same on every hit" in left_out[f"{SAT}/stuck"]
    assert pc.slope_check(rows, "MEASURED")["n_hits"] == 8 * 14  # the no-watch hits never count


def test_the_same_block_name_in_two_sessions_is_two_blocks() -> None:
    rows = made_up(slope=-0.5, between=0.0, blocks=3, per_block=12, session=SAT)
    rows += made_up(slope=-0.5, between=0.0, blocks=3, per_block=12, seed=2, session=SUN)
    out = pc.slope_check(rows, "MEASURED")
    assert out["n_blocks"] == 6 and out["reported"]


# ---- the block bootstrap ---------------------------------------------------------------------------

def test_the_bootstrap_draws_whole_blocks_from_the_seed() -> None:
    def seen(idx: list[int]) -> float:
        return float(sum(10 ** i for i in idx))  # which blocks were drawn, and how often

    rng = random.Random(7)
    expected = sorted(seen([rng.randrange(4) for _ in range(4)]) for _ in range(25))
    assert pc.block_bootstrap(4, seen, draws=25, seed=7) == expected
    assert pc.block_bootstrap(4, seen, draws=25, seed=8) != expected
    assert pc.block_bootstrap(3, lambda idx: None, draws=5, seed=1) == []  # a draw with no value is left out


def test_the_interval_is_the_same_every_time_for_one_seed_and_moves_with_another() -> None:
    rows = exact([-0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9])
    a, b = pc.slope_check(rows, "MEASURED"), pc.slope_check(rows, "MEASURED")
    assert a == b and a["interval80"][0] < a["slope"] < a["interval80"][1]
    few = [pc.slope_check(rows, "MEASURED", draws=30, seed=seed) for seed in (1, 1, 2)]
    assert few[0] == few[1] and few[0]["slope"] == few[2]["slope"] and few[0]["interval80"] != few[2]["interval80"]
    la, lb = pc.launch_check(rows, "MEASURED"), pc.launch_check(rows, "MEASURED")
    assert la == lb and la["median_interval80_deg"] is not None
    assert (pc.DRAWS, pc.SEED) == (10_000, 20261206)


# ---- the launch angle ------------------------------------------------------------------------------

def test_the_launch_check_reports_the_measured_angles_beside_the_assumed_twelve() -> None:
    rows = made_up(slope=-0.2, between=0.0)
    rows += [drive(SAT, "normal", 130.0, 9.0 + 0.1 * i) for i in range(8)]
    out = pc.launch_check(rows, "MEASURED")
    elevs = sorted(r["launch_elev_deg"] for r in rows)
    assert out["reported"] and out["n_hits"] == len(rows) and out["n_blocks"] == 9
    assert out["median_deg"] == round(statistics.median(elevs), 2)
    assert out["p10_deg"] < out["median_deg"] < out["p90_deg"]
    lo, hi = out["median_interval80_deg"]
    assert lo <= out["median_deg"] <= hi
    assert (out["assumed_deg"], out["assumed_label"], out["label"]) == (12.0, "ASSUMED", "MEASURED")
    assert out["assumed_inside_interval"] is False and out["median_minus_assumed_deg"] < 0
    assert out["reported_only"] is True and "never uses it" in out["assumed_used_by"]
    assert sorted(out["values_deg"]) == [round(v, 2) for v in elevs]
    assert out["normal_blocks"] == {"n_hits": 8, "n_blocks": 1, "median_deg": 9.35, "p10_deg": 9.07, "p90_deg": 9.63}


def test_the_launch_check_needs_twenty_hits_in_six_blocks() -> None:
    out = pc.launch_check(made_up(slope=-0.2, between=0.0, blocks=5, per_block=10), "MEASURED")
    assert not out["reported"] and "50 clean drives" in out["why"] and "20 in 6 blocks" in out["why"]
    assert "median_deg" not in out and "values_deg" not in out


# ---- which rows are used ---------------------------------------------------------------------------

def test_only_clean_drives_outside_reference_blocks_are_used() -> None:
    rows = made_up(slope=-0.5, between=0.0)
    extra = [drive(SAT, "B00", 130.0, 40.0, event="shadow"), drive(SAT, "B00", 130.0, 40.0, clean=False),
             drive(SAT, "REF-1", 130.0, 40.0), drive(SAT, "ref-L2", 130.0, 40.0, player_id="ref1")]
    kept, counts = pc.usable([table(rows + extra)])
    assert len(kept) == len(rows) and all(r["launch_elev_deg"] < 40 for r in kept)
    assert counts == {"rows": len(rows) + 4, "drives": len(rows) + 1, "clean_drives": len(rows),
                      "dropped": {"reference block": 2, "not a drive": 1, "not clean": 1}}


def test_the_entry_names_its_inputs_method_and_code() -> None:
    entry = pc.check([table(made_up(slope=-0.5, between=0.0), SAT),
                      table(made_up(slope=-0.5, between=0.0, seed=2, session=SUN), SUN)],
                     clock=lambda: SUNDAY_EVENING)
    assert entry["label"] == "MEASURED" and entry["script"] == "scripts/physics_check.py"
    i = entry["inputs"]
    assert i["sessions"] == [SAT, SUN] and i["player"] == "player1" and i["clean_drives"] == 2 * 8 * 14
    assert len(i["blocks"]) == 16 and i["blocks"][f"{SAT}/B00"] == 14
    assert len(i["code_sha12"]) == 12 and i["code_sha12"] == pc.code_sha12() and i["code"] == list(pc.CODE)
    assert (entry["method"]["draws"], entry["method"]["seed"]) == (pc.DRAWS, pc.SEED)
    assert entry["slope"]["n_blocks"] == 16 and entry["verdict"]["switch"] is True
    assert entry["lock"]["locked"] is False and "ASSUMED" in entry["lock"]["in_use"]
    assert entry["result"].startswith("launch angle: median") and "switch rule: switch to the FITTED" in entry["result"]
    assert "excludes" in entry["rule"] and "never trial data" in entry["rule"]
    json.dumps(entry)  # every value is plain JSON


def test_sessions_must_be_one_player_and_named_once() -> None:
    a = table(made_up(slope=-0.5, between=0.0), SAT)
    other = table(made_up(slope=-0.5, between=0.0, session=SUN), SUN)
    other.player = "player2"
    with pytest.raises(pc.PhysicsCheckError, match="different players"):
        pc.check([a, other])
    with pytest.raises(pc.PhysicsCheckError, match="named twice"):
        pc.check([a, a])
    with pytest.raises(pc.PhysicsCheckError, match="no hit tables"):
        pc.check([])


@pytest.mark.parametrize("session,mock,label", [(SAT, False, "MEASURED"), (SUN, False, "MEASURED"),
                                                 (SAT, True, "MOCK"), (PILOT, False, "DRY RUN"),
                                                 ("2026-12-04-data1", False, "DRY RUN"), ("old-session", False, "DRY RUN"),
                                                 (TRIAL, False, "DRY RUN")])
def test_only_real_data_sessions_from_the_first_data_day_on_are_measured(session: str, mock: bool, label: str) -> None:
    assert pc.label_for([table([drive(session, "B00", 130.0, 9.0)], session, mock=mock)]) == label


# ---- nothing from MOCK, and the script ---------------------------------------------------------------

@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("physics_check_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sessions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("physics-sessions")
    write_session(d, SAT, seed=0)
    write_session(d, SUN, seed=1)
    write_session(d, TRIAL, seed=3)
    write_session(d, PILOT, seed=4)
    return d


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """The real results.json and baselines folder, pointed at a temporary folder for every test."""
    p = {"results": tmp_path / "docs" / "results.json", "baselines": tmp_path / "baselines"}
    monkeypatch.setattr(pc, "RESULTS", p["results"])
    return p


def run(script, sessions: Path, paths: dict[str, Path], *args: str, now: datetime = SUNDAY_EVENING) -> int:
    return script.main([*args, "--sessions-dir", str(sessions), "--baselines", str(paths["baselines"])],
                       clock=lambda: now)


def test_a_mock_entry_is_never_written_to_results_json(script, sessions: Path, paths, capsys) -> None:
    entry = pc.check([synthetic.session()])
    assert entry["label"] == "MOCK" and entry["result"].startswith("MOCK: ")
    with pytest.raises(pc.PhysicsCheckError, match="never written"):
        pc.write_results(pc.RESULTS, entry)
    assert run(script, sessions, paths, "--mock") == 0
    assert not paths["results"].exists() and not paths["baselines"].exists()
    assert "results.json not touched: these rows are MOCK" in capsys.readouterr().out
    # a copy somewhere else is allowed (the page's test fixture is made this way), and says MOCK
    copy = paths["results"].with_name("copy.json")
    assert run(script, sessions, paths, "--mock", "--results", str(copy)) == 0
    assert json.loads(copy.read_text(encoding="utf-8"))["physics_check"]["label"] == "MOCK"
    assert not paths["results"].exists()
    for bad in (["--mock", "--lock"], ["--mock", SAT], [], [SAT, "--lock", "--no-write"]):
        with pytest.raises(SystemExit):
            script.main(bad)


def test_the_made_up_session_gives_back_the_slope_it_was_made_with() -> None:
    slope = pc.check([synthetic.session()])["slope"]
    assert slope["slope"] == pytest.approx(-synthetic.ELEV_PER_ROLL, abs=0.03)
    assert slope["interval80"][0] <= -synthetic.ELEV_PER_ROLL <= slope["interval80"][1]


def test_a_pilot_or_trial_session_prints_and_writes_nothing(script, sessions: Path, paths, capsys) -> None:
    for name in (PILOT, TRIAL):
        assert run(script, sessions, paths, name) == 0
        assert "these rows are DRY RUN" in capsys.readouterr().out
    assert not paths["results"].exists()
    assert run(script, sessions, paths, "2026-12-05-nosuch") == 2
    assert "Nothing was written" in capsys.readouterr().out and not paths["results"].exists()


def test_saturdays_look_writes_the_entry_keeps_the_others_and_locks_nothing(script, sessions: Path, paths, capsys) -> None:
    paths["results"].parent.mkdir(parents=True)
    paths["results"].write_text(json.dumps({"c1": {"claim": "C1", "result": "not measured yet"}}), encoding="utf-8")
    assert run(script, sessions, paths, SAT, now=datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)) == 0
    out = capsys.readouterr().out
    assert "FITTED against ASSUMED" in out and "In use now: the ASSUMED slope -0.3" in out
    results = json.loads(paths["results"].read_text(encoding="utf-8"))
    assert results["c1"] == {"claim": "C1", "result": "not measured yet"}
    entry = results["physics_check"]
    assert entry["label"] == "MEASURED" and entry["inputs"]["sessions"] == [SAT]
    assert entry["launch"]["reported"] and entry["slope"]["reported"] and entry["lock"]["locked"] is False
    assert not paths["baselines"].exists()
    assert run(script, sessions, paths, SAT, "--no-write") == 0


def lock_state(paths: dict[str, Path]) -> tuple[bool, bool]:
    return paths["baselines"].exists(), paths["results"].exists()


def test_the_lock_is_refused_off_the_sunday_after_the_deadline_and_for_other_sessions(script, sessions: Path, paths,
                                                                                       capsys) -> None:
    saturday = datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc)
    late = datetime(2026, 12, 6, 21, 31, tzinfo=timezone.utc)
    for args, now, why in (((SAT, "--lock"), saturday, "written on Sunday"),
                           ((SAT, SUN, "--lock"), late, "lock time has passed"),
                           ((SAT, TRIAL, "--lock"), SUNDAY_EVENING, "never trial data"),
                           ((PILOT, "--lock"), SUNDAY_EVENING, "this needs a data session")):
        assert run(script, sessions, paths, *args, now=now) == 3
        out = capsys.readouterr().out
        assert "Not locked" in out and why in out and "Nothing was written" in out
        assert lock_state(paths) == (False, False)


def test_sundays_lock_is_written_once_and_the_coach_reads_it(script, sessions: Path, paths, capsys) -> None:
    assert run(script, sessions, paths, SAT, SUN, "--lock") == 0
    out = capsys.readouterr().out
    assert "LOCKED in" in out and "FITTED slope" in out
    lock = height_lock.load("player1", paths["baselines"])
    assert lock is not None and lock.switched and lock.sessions == (SAT, SUN)
    entry = json.loads(paths["results"].read_text(encoding="utf-8"))["physics_check"]
    assert entry["lock"]["locked"] is True and entry["lock"]["switched"] is True
    assert (entry["lock"]["slope"], entry["lock"]["interval80"]) == (lock.slope, list(lock.interval80))
    assert (lock.slope, list(lock.interval80)) == (entry["slope"]["slope"], entry["slope"]["interval80"])
    assert (lock.hits, lock.blocks) == (entry["slope"]["n_hits"], entry["slope"]["n_blocks"]) and lock.blocks == 20
    assert entry["lock"]["file"] == "player1.height-slope.json" and "FITTED" in entry["lock"]["in_use"]

    # a second lock is refused and changes nothing, whatever the rows say
    before = height_lock.lock_path("player1", paths["baselines"]).read_bytes()
    assert run(script, sessions, paths, SAT, "--lock") == 3
    assert "a lock already exists" in capsys.readouterr().out
    assert height_lock.lock_path("player1", paths["baselines"]).read_bytes() == before

    # a later look shows the lock, not a new verdict
    assert run(script, sessions, paths, SAT) == 0
    again = json.loads(paths["results"].read_text(encoding="utf-8"))["physics_check"]
    assert again["lock"] == entry["lock"] and again["inputs"]["sessions"] == [SAT]

    # and the coach, finding its frozen baseline in the same folder, predicts with the fitted slope
    training = load_table(SAT, sessions_dir=sessions)
    save_baseline(build_baseline(training.rows, player="player1", sessions=[SAT, SUN], mock=False), paths["baselines"])
    ctx = ToolContext(table=load_table(PILOT, sessions_dir=sessions), baselines_dir=paths["baselines"],
                      trials_dir=paths["baselines"] / "t", players_dir=paths["baselines"] / "p", blind=False,
                      vision=False, analysis=False, own_swing=False)
    assert ctx.height_lock == lock
    hit = next(r for r in ctx.table.rows if r["clean"])
    sim = CoachTools(ctx).simulate(hit["hit_id"], "close_face", 5.0)
    assert sim["model"].startswith("FITTED") and f"{lock.hits} drives in {lock.blocks} blocks" in sim["model"]
    aim = CoachTools(ctx).simulate(hit["hit_id"], "contact_forward", 0.05)
    assert aim["model"].startswith("ASSUMED")  # the lock is about the height model only


def test_a_lock_that_keeps_the_assumed_slope_is_still_written(script, sessions: Path, paths, monkeypatch, capsys) -> None:
    monkeypatch.setattr(pc, "MIN_BLOCKS", 99)  # no slope can be reported, so the rule keeps -0.3
    assert run(script, sessions, paths, SAT, SUN, "--lock") == 0
    lock = height_lock.load("player1", paths["baselines"])
    assert lock is not None and lock.switched is False and lock.slope is None and "no fitted slope" in lock.why
    entry = json.loads(paths["results"].read_text(encoding="utf-8"))["physics_check"]
    assert entry["lock"]["locked"] and entry["lock"]["switched"] is False and "ASSUMED" in entry["lock"]["in_use"]
    assert entry["result"].startswith("not measured yet")


def test_the_page_fixture_has_the_shape_the_script_writes() -> None:
    """tests/fixtures/evidence/results-physics_check.json is `--mock --results` output: same keys, MOCK."""
    fixture = json.loads((REPO_ROOT / "tests" / "fixtures" / "evidence" / "results-physics_check.json")
                         .read_text(encoding="utf-8"))["physics_check"]
    fresh = pc.check([synthetic.session()])

    def keys(x: Any) -> Any:
        return {k: keys(v) for k, v in x.items()} if isinstance(x, dict) else type(x).__name__
    volatile = ("blocks", "dropped", "blocks_left_out")  # their keys are the data's own block names and reasons
    for d in (fixture, fresh):
        for k in volatile:
            d["inputs"].pop(k, None)
            d["slope"].pop(k, None)
    assert keys(fixture) == keys(fresh)
    assert fixture["label"] == "MOCK" and fixture["result"].startswith("MOCK: ")
