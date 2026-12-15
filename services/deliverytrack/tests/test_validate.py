"""validate on the tests' own seeds, tiny: every bar line is made, scored and written; the bootstrap, G2 and the
pairing on hand-made cases. Owner: aryan."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from deliverytrack import core
from deliverytrack import validate as vd

BAR_IDS = ("C1", "C1f", "C2a", "C2b", "C3", "C4w", "C4u", "C5", "C6", "C6s", "C7", "C7m", "G2")
TINY = {"verdict": 2, "fps120": 1, "mismatch": 1, "windows": 3}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("validate") / "tiny.json"
    code, payload = vd.synthetic(0, str(out), sizes=TINY, quiet=True, family="test")
    return code, payload, out


def test_a_tiny_validate_makes_every_bar_line_and_writes_report_only_json(tiny):
    code, payload, out = tiny
    ids = [ln["id"] for ln in payload["lines"]]
    assert all(i in ids for i in BAR_IDS)
    bars = [ln for ln in payload["lines"] if ln["id"] in BAR_IDS]
    assert all(ln["status"] in (core.PASS, core.FAIL) and ln["label"] == core.MOCK for ln in bars)
    assert code == (core.EXIT_PASS if all(ln["status"] == core.PASS for ln in bars) else core.EXIT_FAIL)
    for rid in ("R1", "R2", "R4", "R5", "R6", "R7", "R8se", "R8sp", "R9", "R10", "R3", "R3.C1", "R3.C7"):
        assert rid in ids, rid
    assert "0.12 m" in next(ln for ln in payload["lines"] if ln["id"] == "R2")["what"]
    assert any(ln["id"] == "T" and ln["label"] == core.TIMING for ln in payload["lines"])
    assert payload["family"] == "test" and payload["deliveries"] == TINY["verdict"] * 6
    body = json.loads(out.read_text())
    assert body["report_only"] is True and body["exit_code"] == code and body["label"] == core.MOCK
    c7 = next(ln for ln in payload["lines"] if ln["id"] == "C7")
    if c7["status"] == core.FAIL:
        assert "Ghost's whole case against Fulltrack" in c7["value"]


def test_refusals_come_before_any_work(tmp_path):
    with pytest.raises(core.InputError):
        vd.synthetic(-1, quiet=True, family="test")
    with pytest.raises(core.InputError):
        vd.synthetic(0, str(tmp_path / "x.csv"), quiet=True, family="test")
    with pytest.raises(core.DeliveryError):
        vd.synthetic(0, quiet=True, family="holdout")


def test_the_bootstrap_is_seeded_and_resamples_the_items():
    x = np.arange(40, dtype=float)
    a = vd.boot(len(x), lambda i: float(np.mean(x[i])))
    b = vd.boot(len(x), lambda i: float(np.mean(x[i])))
    assert a == b and a[0] == pytest.approx(19.5) and a[1] < 19.5 < a[2]
    assert all(np.isnan(v) for v in vd.boot(0, lambda i: 0.0))


def _win(found: list[bool], list_found: list[bool], err: float, sig: float) -> dict:
    fr = [{"d": 5.0, "streak": 1.0, "snr": 10.0, "p": 0.9, "sig": sig, "list_found": lf, "found": f,
           "err": (err, -err) if f else None} for f, lf in zip(found, list_found)]
    return {"di": 0, "frames": fr, "origin": (0, 0)}


def test_g2_passes_alike_worlds_and_names_the_side_that_fails():
    rng = np.random.default_rng(3)
    same = [_win(list(rng.random(6) < 0.9), list(rng.random(6) < 0.9), 0.05 * rng.normal(), 0.05) for _ in range(60)]
    ln, rd = vd.g2_lines(same)
    assert rd["n_pitches"] == 60 and ln["status"] == core.PASS, ln["value"]
    kind = [_win([True] * 3 + [False] * 3, [True] * 6, 0.05 * rng.normal(), 0.05) for _ in range(60)]
    ln, _ = vd.g2_lines(kind)
    assert ln["status"] == core.FAIL and "finds more (kinder)" in ln["value"]
    harsh = [_win([True] * 6, [True] * 6, 0.5 * rng.normal(), 0.05) for _ in range(60)]
    ln, _ = vd.g2_lines(harsh)
    assert ln["status"] == core.FAIL and "smaller (kinder)" in ln["value"]
    assert vd.g2_lines([])[0]["status"] == core.FAIL


def test_rows_pair_with_deliveries_one_to_one_by_the_pitch_instant():
    truth = SimpleNamespace(d_clip=0.01, deliveries=[SimpleNamespace(t_pitch=1.0), SimpleNamespace(t_pitch=8.0)])
    rows = [{"pitch_x_m": 0.0, "t_video_s": 0.99}, {"pitch_x_m": 0.1, "t_video_s": 0.995},
            {"pitch_x_m": 0.2, "t_video_s": 8.2}, {"pitch_x_m": None, "t_video_s": None}]
    m, reported = vd.match_rows(rows, truth)  # the video clock is the audio clock minus d_clip
    assert m == {0: rows[0]} and len(reported) == 3  # the second row is spare; 8.2 s is beyond MATCH_S of 7.99 s
