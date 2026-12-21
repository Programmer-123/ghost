"""From a recording to a verdict, on MOCK recordings with a known answer."""

import json

import numpy as np
import pytest

from buzz import analyse as an, check, report, sim
from buzz.plan import EARLY, LATE, MIN_SWINGS, PRIMARY, SILENT, draws
from buzz.trials import BuzzError, Swing, load


@pytest.fixture(scope="module")
def recs(tmp_path_factory):
    d = tmp_path_factory.mktemp("buzz")
    sim.make(d / "null_watch", 214, seed=5)
    sim.make(d / "harder_watch", 214, seed=5, effect=0.10)
    sim.make(d / "short_watch", 40, seed=9)
    sim.make_check(d / "check_watch")
    return d


def fakes(rng, n=200, effect=0.0, late_effect=0.0, lead=0.8):
    """Swings with made-up numbers: five normal ones, one of them moved by `effect` SDs in the early swings."""
    out = []
    for d in draws(int(rng.integers(1 << 60)), n):
        v = dict(zip(PRIMARY, 10 + rng.standard_normal(5)), follow_g=float(rng.normal()))
        v["peak_g"] += {EARLY: effect, LATE: late_effect, SILENT: 0.0}[d.arm]
        c = 10.0 * d.index
        buzz = {EARLY: c - lead, LATE: c - 0.16, SILENT: None}[d.arm]
        out.append(Swing("r", d.index, d.group, d.arm, d.delay_ms, c - 1.0, c, buzz, v))
    return out


def test_no_change_is_dropped_and_a_ten_percent_harder_swing_is_kept(recs, capsys):
    args = ["--check", str(recs / "check_watch")]
    assert report.main([str(recs / "null_watch"), *args]) == 0
    out = capsys.readouterr().out
    assert out.startswith("MOCK: DROP IT") and "from the bench check" in out
    assert report.main([str(recs / "harder_watch"), *args]) == 0
    assert capsys.readouterr().out.startswith("MOCK: KEEP GOING")


def test_nothing_is_compared_before_200_swings(recs, capsys):
    assert report.main([str(recs / "short_watch")]) == 0
    out = capsys.readouterr().out
    assert "NOT ENOUGH YET" in out and "p =" not in out and "p <" not in out and "g;" not in out
    assert an.analyse(fakes(np.random.default_rng(0), MIN_SWINGS - 1)).verdict == an.WAIT


def test_the_numbers_are_the_ones_put_in(recs):
    r = load(recs / "null_watch")
    assert r.label == "MOCK" and r.learn_hits == 8 and r.seen_again == len(r.swings) and not r.notes
    v = {k: np.median([s.values[k] for s in r.swings if s.values]) for k in PRIMARY}
    assert v["peak_g"] == pytest.approx(31, rel=0.05) and 150 < v["forward_ms"] < 210 and 900 < v["ready_ms"] < 1000
    assert v["roll_turn_deg"] > 0 and v["peak_turn_dps"] > 500


def _tamper(src, dst, change):
    dst.mkdir()
    (dst / "WristMotion.csv").write_bytes((src / "WristMotion.csv").read_bytes())
    side = json.loads((src / "watch.json").read_text())
    change(side["buzz"])
    (dst / "watch.json").write_text(json.dumps(side))
    return dst


def test_a_log_that_does_not_match_its_draw_is_refused(recs, tmp_path):
    src = recs / "short_watch"
    trials = json.loads((src / "watch.json").read_text())["buzz"]["trials"]
    silent = next(i for i, tr in enumerate(trials) if tr["arm"] == SILENT)
    early = next(i for i, tr in enumerate(trials) if tr["arm"] == EARLY)
    for k, change in enumerate((
            lambda b: b["trials"].pop(0),  # one swing missing
            lambda b: b["trials"][silent].update(arm=EARLY),
            lambda b: b["trials"][silent].update(buzz_called_s=1.0),
            lambda b: b["trials"][early].update(buzz_called_s=None),
            lambda b: b.update(seed="12"),
            lambda b: b.update(schema="ghost-buzz/2"))):
        with pytest.raises(BuzzError):
            load(_tamper(src, tmp_path / f"{k}_watch", change))


def test_an_ordinary_recording_and_a_mixed_or_double_set_are_refused(recs, tmp_path, capsys):
    src = recs / "short_watch"
    plain = _tamper(src, tmp_path / "plain_watch", lambda b: b.clear())
    other = _tamper(src, tmp_path / "other_watch", lambda b: b.update(haptic="click"))
    side = json.loads((other / "watch.json").read_text())
    (other / "watch.json").write_text(json.dumps({**side, "recording_id": "other"}))
    assert report.main([str(plain)]) == 1
    assert report.main([str(src), str(src)]) == 1
    assert report.main([str(src), str(other)]) == 1
    assert report.main([str(recs / "check_watch")]) == 1
    err = capsys.readouterr().err
    assert "twice" in err and "different buzz types" in err and "--check" in err


def test_the_bench_check_times_each_kind_of_buzz(recs):
    for k in check.kinds(load(recs / "check_watch")):
        assert k.felt == k.plays == 8
        assert k.start_ms == pytest.approx(1000 * sim.DELAY_S, abs=12)
        assert k.end_ms == pytest.approx(1000 * (sim.DELAY_S + sim.LAST_S), abs=12)
        assert k.shake_g == pytest.approx(0.3, rel=0.15)


def test_no_effect_is_called_an_effect_about_one_time_in_twenty():
    rng = np.random.default_rng(11)
    kept = sum(an.analyse(fakes(rng), perms=400, boots=0).verdict != an.DROP for _ in range(300))
    assert kept / 300 < 0.09  # 5% expected, 9% is three standard errors above


def test_the_smallest_change_it_quotes_is_one_it_catches_most_of_the_time():
    rng = np.random.default_rng(12)
    quoted = an.analyse(fakes(rng), perms=2000, boots=0).primary[0].smallest
    assert 0.4 < quoted < 0.7  # in SDs, with 200 swings
    caught = sum(an.analyse(fakes(rng, effect=quoted), perms=400, boots=0).verdict == an.KEEP for _ in range(150))
    assert 0.68 < caught / 150 < 0.92


def test_a_change_the_too_late_buzz_makes_too_may_be_the_sensor():
    rng = np.random.default_rng(13)
    both = fakes(rng, effect=1.5, late_effect=1.5)
    assert an.analyse(both, shake_s=(0.05, 0.9), boots=0).verdict == an.UNSURE
    assert an.analyse(both, shake_s=(0.05, 0.4), boots=0).verdict == an.KEEP  # over long before contact
    alone = fakes(rng, effect=1.5)
    assert an.analyse(alone, shake_s=(0.05, 0.9), boots=0).verdict == an.KEEP
