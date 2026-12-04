"""The scatter law: the variance fit, the within-block test, out-of-fold residuals and the report (S1 to S6, fast
versions). Owner: aryan."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from mechanics import io as mio
from mechanics import scatter as sc
from mechanics import scatter_sim as ss
from mechanics import validate as va
from mechanics.errors import ScatterError
from mechanics.tests.conftest import QUICK


def _law(n: int, a: float, b: float, seed: int, spread: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rho = 26.0 * np.maximum(1.0 + spread * rng.normal(size=n), 0.2)
    return np.sqrt(a + b * rho ** 2) * rng.normal(size=n), rho


def test_units_and_the_worked_example():
    assert float(sc.dps_to_rad_s(-180.0)) == pytest.approx(math.pi)
    c = sc.jitter_to_c(0.002, 0.3, 5.0)
    assert sc.c_to_jitter(c, 0.3, 5.0) == pytest.approx(0.002, abs=1e-15)
    check = va.check_s4()  # S4: the doc's worked example against the code
    assert check.status == "PASS" and float(check.value.split()[0]) <= 1e-9 and "31.4159 rad/s" in check.value


def test_the_fit_finds_a_planted_law():
    a, b = 0.004, 0.003 ** 2
    e, rho = _law(6000, a, b, seed=1)
    fit = sc.fit_law(e, rho)
    assert fit.a == pytest.approx(a, rel=0.15) and fit.b == pytest.approx(b, rel=0.15)
    low, high = sc.b_interval(e, rho, fit)
    assert low < b < high


def test_the_fit_is_the_maximum_likelihood():
    e, rho = _law(300, 0.004, 0.002 ** 2, seed=2)
    fit = sc.fit_law(e, rho)

    def neg(p: np.ndarray) -> float:
        v = math.exp(p[0]) + math.exp(p[1]) * rho ** 2
        return 0.5 * float(np.sum(np.log(v) + e * e / v))

    direct = minimize(neg, [math.log(0.004), math.log(4e-6)], method="Nelder-Mead",
                      options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
    mine = neg(np.log([max(fit.a, 1e-300), max(fit.b, 1e-300)]))
    assert mine <= direct.fun + 1e-6
    assert fit.a >= 0 and fit.b >= 0 and fit.lr >= 0


def test_no_law_gives_b_near_zero_and_an_interval_from_zero():
    e, rho = _law(400, 0.004, 0.0, seed=3)
    fit = sc.fit_law(e, rho)
    assert fit.lr < 3.84  # this seeded draw is not significant at 5% by the chi-square cut
    low, high = sc.b_interval(e, rho, fit)
    assert low == 0.0 and high > fit.b


def test_shuffles_never_leave_their_block():
    codes = np.repeat(np.arange(5), [3, 7, 1, 9, 4])
    orders = sc.within_block_orders(codes, 50, np.random.default_rng(0))
    assert np.all(codes[orders] == codes[None, :])
    assert np.all(np.sort(orders, axis=1) == np.arange(len(codes)))
    assert np.any(orders != np.arange(len(codes)))


def test_s2_fast_false_alarm_rate_under_the_null():
    rng = np.random.default_rng(11)
    codes = np.repeat(np.arange(10), 19)
    ps = []
    for _ in range(200):
        rho = 26.0 * np.maximum(1.0 + 0.3 * rng.normal(size=190), 0.2)
        e = 0.07 * rng.normal(size=190)
        x = rho ** 2
        ps.append(sc.permutation_p(e * e, x / x.mean(), codes, 99, rng)[0])
    rate = float(np.mean(np.array(ps) < 0.05))
    assert 0.01 <= rate <= 0.10  # 200 runs only (binomial 99.9% range): the 400-run bar (2% to 8%) is in validate


def test_s1_fast_a_planted_jitter_comes_back(wide_design):
    got = ss.recover(2.0, [wide_design], copies=12, seed=5, spread=0.30)
    assert got["runs"] == 12 and got["n"] == 190
    assert abs(got["median_ms"] - 2.0) / 2.0 <= 0.30


def test_s6_in_sample_residuals_bias_b_and_are_not_used(mock_data):
    bias = ss.in_sample_bias(copies=150, seed=9)
    assert bias["in_sample"]["mean_b_over_true"] + 2 * bias["in_sample"]["se"] < 1.0
    assert abs(bias["out_of_fold"]["mean_b_over_true"] - 1.0) < abs(bias["in_sample"]["mean_b_over_true"] - 1.0)
    assert va.held_out_is_blind() <= 1e-9  # a held-out block's own balls never reach its prediction
    # the analysis's residuals are the out-of-fold ones, not the in-sample ones
    held = ss.held_out_residuals(mock_data.ds.X, mock_data.ds.y(sc.OUTCOME), mock_data.ds.groups)[:, 0]
    inside = ss.in_sample_residuals(mock_data.ds.X, mock_data.ds.y(sc.OUTCOME))[:, 0]
    assert np.allclose(mock_data.e, held, atol=1e-9)
    assert not np.allclose(mock_data.e, inside, atol=1e-6)


def test_s5_the_report_runs_on_the_mock_session_and_its_null(mock_report, mock_table):
    for report in (mock_report, sc.scatter_report(mio.synthetic_tables(null=True), QUICK)):
        assert report["report_only"] is True and report["label"] == "MOCK"
        assert report["verdict"]["code"] in ("SUPPORTED", "FALSIFIED", "NOT DECIDED")
        assert report["data"]["hits_used"] >= sc.MIN_HITS
        assert report["units"]["share"]["label"] == "ASSUMED"
        lo, hi = report["timing_jitter_ms"]["range_over_share"]
        assert lo <= report["timing_jitter_ms"]["at_mid_share"] <= hi
    text = sc.format_report(mock_report)
    assert "SCATTER LAW  [MOCK]" in text and "LOW POWER" in text and "Timing jitter" not in text
    assert "Rho-scaled scatter as a jitter (includes the watch clock's error, B2)" in text


def test_the_direct_check_is_compared_with_the_law(mock_table):
    windows = [dict(w, block=str(r["block"])) for w, r in zip(ss.watch_windows(2.0, hits=40, seed=4), mock_table.rows)]
    report = sc.scatter_report(mock_table, QUICK, windows)
    cmp_ = report["direct_check"]["compared_with_the_law"]
    assert cmp_["implied_range_ms"][0] <= cmp_["implied_s_t_ms"] <= cmp_["implied_range_ms"][1]
    assert "Direct check against the law  [MOCK]" in sc.format_report(report)
    assert any("January" in n and "Saturday's plan does not change" in n for n in report["notes"])


def test_the_verdict_words_never_claim_the_player():
    settings = sc.DEFAULT
    code, words = sc.verdict(0.01, 0.0, 0.2, settings)
    assert code == "SUPPORTED" and "watch clock" in words and "not the player's timing jitter" in words
    code, words = sc.verdict(0.4, 0.0, 0.9, settings)
    assert code == "FALSIFIED" and "does not falsify a player jitter" in words and "falsified at" not in words
    code, words = sc.verdict(0.4, 1e-6, 0.9, settings)
    assert code == "NOT DECIDED" and "disagree" in words and "only" not in words
    code, words = sc.verdict(0.4, 0.0, 0.2, settings)
    assert code == "NOT DECIDED" and "could not tell" in words


def test_the_block_level_check_and_the_speed_sensitivity_report_their_numbers(mock_data):
    rng = np.random.default_rng(0)
    block = sc.block_level(mock_data.e, mock_data.rho, mock_data.codes, rng, draws=2000)
    assert block["available"] and 0.0 < block["p_one_sided"] <= 1.0
    speed = sc.speed_sensitivity(mock_data.e, mock_data.rho, mock_data.speed, mock_data.codes, 49, rng)
    assert speed["b"] >= 0 and speed["d_m2_per_m2s2"] >= 0 and 0 < speed["p"] <= 1


def test_the_direct_check_reads_a_planted_jitter():
    found = sc.direct_check(ss.watch_windows(2.0, seed=3))
    assert found["available"] and 1.5 < found["sd_ms"] < 3.0
    assert not sc.direct_check(ss.watch_windows(2.0, hits=5))["available"]


def test_the_power_table_is_reproduced_from_its_seed(world):
    a = ss.power_cell(2.0, 0.30, 190, world, runs=20, perms=49, seed=3)
    b = ss.power_cell(2.0, 0.30, 190, world, runs=20, perms=49, seed=3)
    assert a == b and 0.0 <= a["power"] <= 1.0


def test_bad_inputs_say_what_is_wrong(mock_table):
    with pytest.raises(ScatterError, match="same length"):
        sc.fit_law(np.zeros(3), np.zeros(4))
    with pytest.raises(ScatterError, match="finite"):
        sc.fit_law(np.array([0.1, np.nan, 0.2]), np.ones(3))
    small = type(mock_table)(**{**mock_table.__dict__, "rows": mock_table.rows[:10]})
    with pytest.raises(ScatterError):
        sc.scatter_data(small)


def test_the_command_runs_on_the_mock_session(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sc, "DEFAULT", QUICK)
    out = tmp_path / "scatter.json"
    assert sc.main(["--synthetic", "--json", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["label"] == "MOCK" and written["report_only"] is True
    assert "VERDICT  [MOCK]" in capsys.readouterr().out
