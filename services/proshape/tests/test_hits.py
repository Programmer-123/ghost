"""The hit check (hits.py): pose evidence, pseudo-labels from the rally, the model's flag and where it is used.

All synthetic: no clip, no network, no trained model from this computer.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from proshape import hits, labelpage
from proshape.manifest import parse_row
from proshape.match import DRIVE, wanted
from proshape.shape import load_sensitivity
from proshape.swings import analyse
from proshape.tests.test_proshape import raw_from_gl, swing_gl

FPS = 120


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


def _flick(fps: float = FPS, n: int = 168, at: int = 84) -> dict:
    """A still player whose racket wrist jumps away for one frame and back: a tracking glitch, not a stroke."""
    t = np.arange(n) / fps
    P = swing_gl(t, contacts=())
    raw = raw_from_gl(P, fps)
    for key, step in (("img", 160.0), ("world", 0.4)):
        raw[key][at, 16, 0] += step
    return raw


def test_features_tell_a_stroke_from_a_lone_wrist_flick(sens):
    t = np.arange(int(2.0 * FPS)) / FPS
    res = analyse(raw_from_gl(swing_gl(t, contacts=(1.0,)), FPS), sens, hand="R", slowdown=1.0, clip_id="syn")
    stroke = next(s for s in res["swings"] if s.get("marks"))
    f = stroke["_hit_f"]
    assert all(isinstance(v, float) for v in f.values())
    assert any(k.startswith("pose:") for k in f) and f["peak"] > 0
    assert f["tracked"] == pytest.approx(1.0)

    raw = _flick()
    sig = hits.signals(raw, "R", 1.0)
    g = hits.features(sig, {"peak_frame": int(np.nanargmax(sig["sp"]))})
    assert not any(k.startswith("pose:") for k in g)
    assert np.isnan(g["top_to_contact_s"])                     # no phase marks given: not measurable, not zero
    # A stroke builds up speed over a tenth of a second; a glitch is already gone 80 ms either side of its peak.
    assert f["r-0.08"] > 0.3 > g["r-0.08"]
    assert f["r+0.08"] > g["r+0.08"]
    assert f["wrist_extent"] > g["wrist_extent"]


def test_slowdown_reads_the_curve_in_real_seconds():
    raw = _flick(fps=240, n=336, at=168)
    fast, slow = hits.signals(raw, "R", 1.0), hits.signals(raw, "R", 2.0)
    assert slow["fps_real"] == 480 and slow["t"][-1] == pytest.approx(fast["t"][-1] / 2)


def _hit(t, slot, x, i=None):
    return {"id": i or f"s{t}", "t_clip": t, "slot": slot, "floor": (x, 7.0)}


def test_pseudo_labels_come_from_the_rally_alone():
    swings = [_hit(1.0, 0, 5.0), _hit(2.0, 1, 1.2), _hit(3.0, 0, 5.2), _hit(4.0, 1, 1.0), _hit(5.0, 0, 5.1),
              _hit(2.5, 1, 3.3, "waiting"),         # on the middle line: the player waiting at the T
              _hit(3.2, 0, 4.0, "twice"),           # 0.2 s after a swing farther from the middle: one hit counted twice
              _hit(9.0, 1, 1.1),                    # 4 s later: the rally had ended
              {"id": "nobody", "t_clip": 6.0}]      # no player slot: not a match swing
    before = [dict(s) for s in swings]
    y = hits.pseudo_labels(swings)
    assert swings == before                                    # judged on copies
    assert y == {"s2.0": 1, "s3.0": 1, "s4.0": 1, "waiting": 0}
    # The first and last hits, the double count and the hit after the gap have no opponent on both sides: unlabelled.


def _rows(seed=0, groups=("m0", "m1", "m2"), n=80):
    rng = np.random.default_rng(seed)
    rows = []
    for g in groups:
        for k in range(n):
            y = k % 2
            rows.append({"f": {"a": float(rng.normal(2.0 * y, 0.5)), "b": float(rng.normal())}, "y": y, "group": g})
    return rows


def test_fit_is_leave_one_match_out_and_mark_flags_with_a_reason(tmp_path):
    model, report = hits.fit(_rows())
    assert set(report["by_match"]) == {"m0", "m1", "m2"} and report["shots"] == report["no_shots"] == 120
    assert report["auc"] > 0.9 and 0 < model["threshold"] < 1 and model["names"] == ["a", "b"]
    for m in report["by_match"].values():
        assert m["shots_kept"] >= 0.8 and m["no_shots_flagged"] > 0.5
    assert "| m1 |" in hits.report_md(report)

    swings = [{"id": "shot", "_hit_f": {"a": 2.5, "b": 0.0}},
              {"id": "flick", "_hit_f": {"a": -0.5, "b": 0.0}},
              {"id": "no-marks"},                              # analyse could not mark it: not judged
              {"id": "stale", "real_shot": False, "not_real_why": "old", "_hit_f": {"a": 2.5}}]
    hits.mark(swings, model)
    by = {s["id"]: s for s in swings}
    assert by["shot"]["real_shot"] and by["shot"]["p_hit"] >= model["threshold"]
    assert by["flick"]["real_shot"] is False and by["flick"]["p_hit"] < model["threshold"]
    assert by["flick"]["not_real_why"].startswith("the pose does not look like a shot (P shot")
    assert by["no-marks"]["real_shot"] is True and by["no-marks"]["p_hit"] is None
    assert by["stale"]["real_shot"] is True and "not_real_why" not in by["stale"]   # a missing feature is NaN

    hits.mark(swings, None)                                    # no model: nothing flagged, as before
    assert all(s["real_shot"] is True and s["p_hit"] is None and "not_real_why" not in s for s in swings)

    path = hits.model_path(tmp_path)
    assert hits.load_model(path) is None
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    assert hits.load_model(path)["threshold"] == model["threshold"]


def test_fit_needs_two_matches_and_both_kinds():
    with pytest.raises(ValueError):
        hits.fit(_rows(groups=("m0",)))
    with pytest.raises(ValueError):
        hits.fit([r for r in _rows() if r["y"] == 1])


def test_template_and_label_page_leave_flagged_swings_out():
    s = {"ok": True, "shot": "forehand", "intent": DRIVE, "intent_from": "clip list", "hand": "R",
         "hand_from": "clip list", "p_forehand": 0.9, "id": "c-s1", "t_clip": 1.0}
    flagged = dict(s, id="c-s2", t_clip=2.0, real_shot=False, not_real_why="the pose does not look like a shot")
    assert wanted(s) == (True, "") and wanted(dict(s, real_shot=True)) == (True, "")
    assert wanted(flagged) == (False, "not a real shot: the pose does not look like a shot")
    assert wanted(flagged, "any")[0] is False
    cands = labelpage.candidates([{"clip": "c", "swings": [s, flagged]}])
    assert [c["id"] for c in cands] == ["c-s1"]


class _Constant:
    """Stands in for a trained classifier: the same P(shot) for every swing."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def test_the_run_flags_swings_and_keeps_them_out_of_the_template(tmp_path, sens):
    from proshape.run import process, report
    from proshape.skeleton import save_raw

    t = np.arange(int(1.6 * FPS)) / FPS
    save_raw(raw_from_gl(swing_gl(t, contacts=(0.8,)), FPS), tmp_path / "syn.npz", clip="syn")
    clip = parse_row({"id": "syn", "file": "x.mp4", "people": "1", "shots": "straight-drive"})
    summaries, recs = process([clip], sens, raw_dir=tmp_path)
    assert len(recs) == 1 and summaries[0]["hit_check"] == "none" and summaries[0]["not_real"] == 0
    assert "no model trained yet" in report(summaries, None)

    unlikely = {"model": _Constant(0.1), "names": ["peak"], "threshold": 0.5}
    summaries, recs = process([clip], sens, raw_dir=tmp_path, hit_model=unlikely)
    s = summaries[0]["swings"][0]
    assert recs == [] and s["real_shot"] is False and s["p_hit"] == pytest.approx(0.1)
    assert any(r.startswith("not a real shot") for r in s["reasons"])
    assert summaries[0]["not_real"] == 1 and "1 of 1 swings do not look like a real shot" in report(summaries, None)

    likely = dict(unlikely, model=_Constant(0.9))
    summaries, recs = process([clip], sens, raw_dir=tmp_path, hit_model=likely)
    assert len(recs) == 1 and summaries[0]["swings"][0]["real_shot"] is True
