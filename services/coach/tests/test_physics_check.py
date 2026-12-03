"""Assumed against measured (coach/physics_check.py, scripts/physics_check.py) on made-up drives.

Reported only: the fitted slope is set beside the ASSUMED one and nothing can switch. So these tests check
that `verdict` never switches and names where the interval lies, that the script refuses --lock, and that it
writes results.json and nothing else.

Every hit here is made up in the test, or comes from model/synthetic.py (MOCK). The sessions, the baseline
and results.json all live in pytest's temporary folders: nothing under data/ or docs/showcase is written.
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
from coach.rules_fix import AIM_K_SPREAD
from coach.tools import CoachTools, ToolContext
from model import synthetic
from model.tests.conftest import pa, pq, write_session

SCRIPT = REPO_ROOT / "scripts" / "physics_check.py"
# Named by the session rule (date, role, a suffix), with a suffix no real session has, so no real session.yaml is read.
SAT, SUN, TRIAL, PILOT = "2026-12-05-data1-syn", "2026-12-06-data2-syn", "2026-12-09-trial-syn", "2026-12-03-pilot-syn"
# The same two data days with a slope steeper than the ASSUMED -0.3 built in (write_steep_session).
STEEP_SAT, STEEP_SUN = "2026-12-05-data1-steep", "2026-12-06-data2-steep"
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


# ---- where the fit lies against the assumed slope: reported only, never a switch ---------------------

KEEPS = "; the coach keeps the ASSUMED -0.3"
# case -> (the slope of each block's own line, the 80% interval those drives give, what the words must say)
EXACT_CASES: dict[str, tuple[list[float], list[float], str]] = {
    "steeper": ([-0.45, -0.55] * 4, [-0.525, -0.475],
                "the fitted slope's whole 80% interval (-0.525 to -0.475) is steeper than the ASSUMED -0.3"),
    "includes": ([-0.25, -0.35] * 4, [-0.325, -0.275],
                 "the fitted slope's 80% interval (-0.325 to -0.275) includes the ASSUMED -0.3"),
    "shallower": ([-0.1, -0.2] * 4, [-0.175, -0.125],
                  "the fitted slope's whole 80% interval (-0.175 to -0.125) is shallower than the ASSUMED -0.3 and "
                  "below zero"),
    "reaches_zero": ([-0.05, +0.05] * 4, [-0.025, 0.025],
                     "the fitted slope's 80% interval (-0.025 to 0.025) is above the ASSUMED -0.3 and reaches zero, so "
                     "these drives can't rule out that forearm roll does nothing to the launch"),
    "other_sign": ([+0.35, +0.45] * 4, [0.375, 0.425],
                   "the fitted slope's whole 80% interval (0.375 to 0.425) is above zero, the other sign to the ASSUMED "
                   "-0.3: on these drives more forearm roll went with a higher launch"),
}


@pytest.mark.parametrize("case", list(EXACT_CASES))
def test_the_verdict_never_switches_and_names_where_the_interval_lies(case: str) -> None:
    slopes, interval, found = EXACT_CASES[case]
    out = pc.slope_check(exact(slopes), "MEASURED")
    assert out["reported"] and out["interval80"] == interval and out["reported_only"] is True
    assert pc.verdict(out) == {"switch": False, "case": case, "words": f"reported only: {found}{KEEPS}"}
    # the older yes-or-no fields still say the same thing as the case
    assert out["excludes_assumed"] is (case != "includes")
    assert out["interval_includes_zero"] is (case == "reaches_zero")


def test_with_no_slope_to_report_the_verdict_says_so_and_still_never_switches() -> None:
    out = pc.slope_check(made_up(slope=-0.5, between=0.0, blocks=3), "MEASURED")
    assert not out["reported"]
    assert pc.verdict(out) == {"switch": False, "case": "no_slope", "words":
                               f"reported only: no fitted slope to set beside the ASSUMED -0.3 ({out['why']}){KEEPS}"}
    assert set(EXACT_CASES) | {"no_slope"} == set(pc.CASES)  # every case the code names is tested here


def test_an_interval_that_only_touches_the_assumed_slope_includes_it() -> None:
    assert pc.ASSUMED_SLOPE == -0.3
    wide = pc.slope_check(exact([-0.1, -0.7] * 4), "MEASURED")  # steeper in the middle, but it reaches back past -0.3
    assert wide["slope"] == -0.4 and wide["interval80"] == [-0.55, -0.25] and pc.verdict(wide)["case"] == "includes"
    on_it = pc.slope_check(exact([-0.2, -0.6] * 4), "MEASURED")  # the upper end is exactly on -0.3
    assert on_it["slope"] == -0.4 and on_it["interval80"] == [-0.5, -0.3] and pc.verdict(on_it)["case"] == "includes"
    for lo, hi, case in ((-0.5, -0.3, "includes"), (-0.3, -0.1, "includes"), (-0.3, -0.3, "includes"),
                         (-0.5, -0.301, "steeper"), (-0.299, -0.001, "shallower"), (-0.299, 0.0, "reaches_zero"),
                         (-0.1, -0.0, "reaches_zero"), (0.0, 0.2, "reaches_zero"), (0.0, 0.0, "reaches_zero"),
                         (0.001, 0.2, "other_sign"), (-0.4, 0.1, "includes")):
        assert pc.interval_case(lo, hi) == case, (lo, hi)
    both = pc.verdict({"reported": True, "interval80": [-0.4, 0.1]})["words"]  # so wide it holds -0.3 and zero
    assert both == ("reported only: the fitted slope's 80% interval (-0.4 to 0.1) includes the ASSUMED -0.3, and zero "
                    f"as well{KEEPS}")


def test_every_cases_words_are_true_for_every_interval_it_covers() -> None:
    """A sweep of intervals over both sides of -0.3 and of zero. Whatever the interval, nothing switches, and
    what the words claim about it can be checked against its two ends."""
    assumed = pc.ASSUMED_SLOPE
    ends = [round(-0.8 + 0.025 * i, 3) for i in range(65)]  # -0.8 to 0.8, with -0.3 and 0 among them
    seen = set()
    for lo in ends:
        for hi in (h for h in ends if h >= lo):
            v = pc.verdict({"reported": True, "interval80": [lo, hi]})
            words, case = v["words"], v["case"]
            seen.add(case)
            assert v["switch"] is False and set(v) == {"switch", "case", "words"}
            assert words.startswith("reported only: ") and words.endswith(KEEPS) and "switch" not in words
            assert f"({lo:g} to {hi:g})" in words
            holds_assumed, holds_zero = lo <= assumed <= hi, lo <= 0 <= hi
            assert ("includes the ASSUMED -0.3" in words) is holds_assumed
            assert ("is steeper than the ASSUMED -0.3" in words) is (hi < assumed)
            assert ("is shallower than the ASSUMED -0.3 and below zero" in words) is (assumed < lo and hi < 0)
            assert ("is above zero, the other sign" in words) is (lo > 0)
            assert ("reaches zero" in words) is (assumed < lo and holds_zero)
            assert ("zero as well" in words) is (holds_assumed and holds_zero)
            # "whole" is said only when every value in the interval is on one side of both -0.3 and zero
            assert ("whole 80% interval" in words) is (hi < assumed or (assumed < lo and hi < 0) or lo > 0)
            # exactly one case fits any interval, and it is the one named
            fits = {"includes": holds_assumed, "steeper": hi < assumed, "shallower": assumed < lo and hi < 0,
                    "reaches_zero": assumed < lo and holds_zero, "other_sign": lo > 0}
            assert [name for name, true in fits.items() if true] == [case], (lo, hi)
    assert seen == set(pc.CASES) - {"no_slope"}


def test_the_rule_the_entry_carries_says_reported_only() -> None:
    assert pc.RULE.startswith("docs/showcase/CLAIMS.md (C2): reported only. The RULES height model keeps the ASSUMED -0.3")
    assert "with its range -0.45 to -0.15" in pc.RULE and pc.ASSUMED_RANGE == (-0.45, -0.15) and AIM_K_SPREAD == 0.5
    assert "Nothing reads the fit back into the coach" in pc.RULE and "it is dropped" in pc.RULE
    assert "model gate (C4)" in pc.RULE and "--lock" not in pc.RULE
    for gone in ("lock_from", "lock_refusal", "lock_entry"):
        assert not hasattr(pc, gone), gone


def test_claims_c2_gives_the_numbers_the_code_uses() -> None:
    claims = (REPO_ROOT / "docs" / "showcase" / "CLAIMS.md").read_text(encoding="utf-8")
    c2 = claims.split("## C2 ")[1].split("## C3 ")[0]
    assert "Both are reported only." in c2 and "--lock" not in c2
    assert f"{pc.DRAWS:,} draws, seed {pc.SEED}" in c2
    assert f"{pc.MIN_SLOPE_HITS} or more clean drives in {pc.MIN_BLOCKS} or more blocks" in c2
    assert f"keeps {pc.ASSUMED_SLOPE:g}, varied by half either way" in c2 and AIM_K_SPREAD == 0.5
    assert int(pc.INTERVAL_PCT[1] - pc.INTERVAL_PCT[0]) == 80 and "an 80% interval from a block bootstrap" in c2


def test_too_few_hits_or_blocks_reports_no_slope_and_keeps_the_assumed_one() -> None:
    few_blocks = pc.slope_check(made_up(slope=-0.5, between=0.0, blocks=pc.MIN_BLOCKS - 1, per_block=30), "MEASURED")
    assert not few_blocks["reported"] and "slope" not in few_blocks and "needs 60 in 6 blocks" in few_blocks["why"]
    few_hits = pc.slope_check(made_up(slope=-0.5, between=0.0, blocks=6, per_block=9), "MEASURED")
    assert not few_hits["reported"] and few_hits["n_hits"] == 54
    for out in (few_blocks, few_hits):
        v = pc.verdict(out)
        assert v["switch"] is False and v["case"] == "no_slope" and "no fitted slope" in v["words"]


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
    assert entry["slope"]["n_blocks"] == 16 and entry["slope"]["reported_only"] is True
    # made with -0.5, wholly steeper than the ASSUMED -0.3: named, and still no switch and no lock
    v = entry["verdict"]
    assert v["switch"] is False and v["case"] == "steeper" and "is steeper than the ASSUMED -0.3" in v["words"]
    assert "lock" not in entry and set(v) == {"switch", "case", "words"}
    assert entry["result"].startswith("launch angle: median") and entry["result"].endswith(f"; {v['words']}")
    assert "switch" not in entry["result"] and "FITTED -0.5" in entry["result"]
    assert entry["rule"] == pc.RULE
    json.dumps(entry)  # every value is plain JSON


def test_the_result_line_says_reported_only_when_only_the_launch_angle_is_reported() -> None:
    entry = pc.check([table(made_up(slope=-0.5, between=0.0, blocks=6, per_block=9))])  # 54 drives: too few for a slope
    assert entry["launch"]["reported"] and not entry["slope"]["reported"] and entry["verdict"]["case"] == "no_slope"
    assert entry["result"].startswith("launch angle: median")
    assert entry["result"].endswith("it needs 60 in 6 blocks); reported only: the coach keeps the ASSUMED -0.3")
    neither = pc.check([table(made_up(slope=-0.5, between=0.0, blocks=2, per_block=5))])
    assert neither["result"].startswith("not measured yet: ") and neither["verdict"]["switch"] is False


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


def write_steep_session(sessions_dir: Path, name: str, seed: int, extra: float = -0.35) -> None:
    """The made-up session with a steeper slope built in: every drive's launch is moved `extra` degrees for
    each degree its forearm roll is from 130, on top of the session's own -0.25 (so about -0.6 in all)."""
    t = synthetic.session(seed=seed, name=name)
    for r in t.rows:
        if r.get("forearm_roll_deg") is not None and r.get("launch_elev_deg") is not None:
            r["launch_elev_deg"] = float(r["launch_elev_deg"] + extra * (r["forearm_roll_deg"] - 130.0))
    folder = sessions_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(t.rows), folder / "hits.parquet")


@pytest.fixture(scope="module")
def sessions(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("physics-sessions")
    write_session(d, SAT, seed=0)
    write_session(d, SUN, seed=1)
    write_session(d, TRIAL, seed=3)
    write_session(d, PILOT, seed=4)
    write_steep_session(d, STEEP_SAT, seed=0)
    write_steep_session(d, STEEP_SUN, seed=1)
    return d


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """The real results.json pointed at a temporary folder for every test, and a baselines folder the script is
    never told about. A lock written anywhere fails the test: the script has no lock to write."""
    p = {"root": tmp_path, "results": tmp_path / "docs" / "results.json", "baselines": tmp_path / "baselines"}
    monkeypatch.setattr(pc, "RESULTS", p["results"])
    monkeypatch.setattr(height_lock, "save", lambda *a, **kw: pytest.fail("the script wrote a height-slope lock"))
    return p


def run(script, sessions: Path, paths: dict[str, Path], *args: str, now: datetime = SUNDAY_EVENING) -> int:
    return script.main([*args, "--sessions-dir", str(sessions)], clock=lambda: now)


def files_written(paths: dict[str, Path]) -> list[Path]:
    return sorted(f for f in paths["root"].rglob("*") if f.is_file())


def test_a_mock_entry_is_never_written_to_results_json(script, sessions: Path, paths, capsys) -> None:
    entry = pc.check([synthetic.session()])
    assert entry["label"] == "MOCK" and entry["result"].startswith("MOCK: ")
    with pytest.raises(pc.PhysicsCheckError, match="never written"):
        pc.write_results(pc.RESULTS, entry)
    assert run(script, sessions, paths, "--mock") == 0
    assert files_written(paths) == []
    assert "results.json not touched: these rows are MOCK" in capsys.readouterr().out
    # a copy somewhere else is allowed (the page's test fixture is made this way), and says MOCK
    copy = paths["results"].with_name("copy.json")
    assert run(script, sessions, paths, "--mock", "--results", str(copy)) == 0
    assert json.loads(copy.read_text(encoding="utf-8"))["physics_check"]["label"] == "MOCK"
    assert not paths["results"].exists()
    for bad in (["--mock", SAT], [], [SAT, "--baselines", str(paths["baselines"])]):
        with pytest.raises(SystemExit):
            script.main(bad)


def test_the_made_up_session_gives_back_the_slope_it_was_made_with() -> None:
    entry = pc.check([synthetic.session()])
    slope = entry["slope"]
    assert slope["slope"] == pytest.approx(-synthetic.ELEV_PER_ROLL, abs=0.03)
    assert slope["interval80"][0] <= -synthetic.ELEV_PER_ROLL <= slope["interval80"][1]
    # made with -0.25, shallower than -0.3: the page's MOCK fixture shows that case, reported only
    assert entry["verdict"]["switch"] is False and entry["verdict"]["case"] == "shallower"


def test_a_pilot_or_trial_session_prints_and_writes_nothing(script, sessions: Path, paths, capsys) -> None:
    for name in (PILOT, TRIAL):
        assert run(script, sessions, paths, name) == 0
        assert "these rows are DRY RUN" in capsys.readouterr().out
    assert not paths["results"].exists()
    assert run(script, sessions, paths, "2026-12-05-nosuch") == 2
    assert "Nothing was written" in capsys.readouterr().out and not paths["results"].exists()


def test_saturdays_look_writes_the_entry_keeps_the_others_and_nothing_else(script, sessions: Path, paths, capsys) -> None:
    paths["results"].parent.mkdir(parents=True)
    paths["results"].write_text(json.dumps({"c1": {"claim": "C1", "result": "not measured yet"}}), encoding="utf-8")
    assert run(script, sessions, paths, SAT, now=datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)) == 0
    out = capsys.readouterr().out
    assert "FITTED against ASSUMED" in out and "assumed: -0.3 (its range -0.45 to -0.15)" in out
    assert "   Reported only: the fitted slope's whole 80% interval (" in out
    assert "; the coach keeps the ASSUMED -0.3." in out
    assert "Both checks are reported only" in out and "Nothing here is read back into the coach." in out
    for gone in ("Switch rule", "In use now", "LOCKED", "--lock"):
        assert gone not in out, gone
    results = json.loads(paths["results"].read_text(encoding="utf-8"))
    assert results["c1"] == {"claim": "C1", "result": "not measured yet"}
    entry = results["physics_check"]
    assert entry["label"] == "MEASURED" and entry["inputs"]["sessions"] == [SAT]
    assert entry["launch"]["reported"] and entry["slope"]["reported"] and "lock" not in entry
    assert entry["verdict"]["switch"] is False and entry["verdict"]["case"] == "shallower"
    assert files_written(paths) == [paths["results"]]
    assert run(script, sessions, paths, SAT, "--no-write") == 0


def test_lock_is_refused_at_any_time_and_nothing_is_read_or_written(script, sessions: Path, paths, capsys) -> None:
    saturday = datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc)
    late = datetime(2026, 12, 6, 21, 31, tzinfo=timezone.utc)
    for args, now in (((SAT, "--lock"), saturday), ((SAT, SUN, "--lock"), SUNDAY_EVENING), ((SAT, SUN, "--lock"), late),
                      ((STEEP_SAT, STEEP_SUN, "--lock"), SUNDAY_EVENING), ((SAT, TRIAL, "--lock"), SUNDAY_EVENING),
                      ((PILOT, "--lock"), SUNDAY_EVENING), (("2026-12-05-nosuch", "--lock"), SUNDAY_EVENING),
                      (("--lock",), SUNDAY_EVENING), (("--mock", "--lock"), SUNDAY_EVENING),
                      ((SAT, "--lock", "--no-write"), SUNDAY_EVENING)):
        assert run(script, sessions, paths, *args, now=now) == 2, args
        out = capsys.readouterr().out
        assert out.startswith("There is no --lock any more, and nothing was read or written.")
        assert "the coach's RULES height model keeps the ASSUMED -0.3" in out and "without --lock" in out
        assert "Sessions:" not in out and "FITTED" not in out  # it stops before it reads a hit table
        assert files_written(paths) == []
    with pytest.raises(SystemExit):
        script.main(["--help"])
    assert "--lock" not in capsys.readouterr().out  # and the help no longer offers it


def coach_on(sessions: Path, baselines: Path, **kw: Any) -> ToolContext:
    """The coach's tools on a real session, finding its frozen baseline in `baselines` by itself."""
    return ToolContext(table=load_table(PILOT, sessions_dir=sessions), baselines_dir=baselines,
                       trials_dir=baselines / "t", players_dir=baselines / "p", blind=False, vision=False,
                       analysis=False, own_swing=False, **kw)


@pytest.mark.parametrize("days,case", [((SAT, SUN), "shallower"), ((STEEP_SAT, STEEP_SUN), "steeper")])
def test_sundays_run_reports_the_fit_writes_no_lock_and_the_coach_keeps_the_assumed_slope(
        script, sessions: Path, paths, capsys, days: tuple[str, str], case: str) -> None:
    """Both data days, at the time the dropped rule would have locked. Each fit excludes -0.3, one on each
    side, so the first rule would have switched for both and the one-sided draft for the steeper one."""
    assert run(script, sessions, paths, *days) == 0
    out = capsys.readouterr().out
    assert "Reported only: the fitted slope's whole 80% interval" in out and "LOCKED" not in out
    entry = json.loads(paths["results"].read_text(encoding="utf-8"))["physics_check"]
    assert entry["label"] == "MEASURED" and entry["inputs"]["sessions"] == list(days) and entry["slope"]["n_blocks"] == 20
    assert entry["slope"]["excludes_assumed"] is True and "lock" not in entry
    assert entry["verdict"]["switch"] is False and entry["verdict"]["case"] == case
    if case == "steeper":
        assert entry["slope"]["slope"] == pytest.approx(-0.6, abs=0.03) and entry["slope"]["interval80"][1] < -0.3
    assert files_written(paths) == [paths["results"]]  # the entry, and no lock beside it

    # the coach, finding its frozen baseline, predicts with the ASSUMED slope and holds no lock
    training = load_table(days[0], sessions_dir=sessions)
    save_baseline(build_baseline(training.rows, player="player1", sessions=list(days), mock=False), paths["baselines"])
    ctx = coach_on(sessions, paths["baselines"])
    assert ctx.height_lock is None
    hit = next(r for r in ctx.table.rows if r["clean"])
    sim = CoachTools(ctx).simulate(hit["hit_id"], "close_face", 5.0)
    assert sim["model"].startswith("ASSUMED face model") and "lowers the launch 0.3 degrees" in sim["model"]
    handed_none = CoachTools(coach_on(sessions, paths["baselines"], height_lock=None))
    assert sim == handed_none.simulate(hit["hit_id"], "close_face", 5.0)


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
