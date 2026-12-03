"""The shot model (shots.py): fit and predict, inert without a model, fills unknown intents only, and the report.

All synthetic: no clip, no label from this computer, no trained model from this computer.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from proshape import shots
from proshape.court import Court, save as save_court
from proshape.manifest import parse_row
from proshape.match import DRIVE, set_intent, wanted
from proshape.shape import load_sensitivity
from proshape.tests.test_proshape import raw_from_gl, swing_gl

MATCH = parse_row({"id": "m1", "url": "https://www.youtube.com/watch?v=x", "people": "2", "shots": "mixed"})


class _Constant:
    """Stands in for a trained classifier: the same P(straight drive) for every swing."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def _model(p, match_open=True, solo_open=False):
    return {"model": _Constant(p), "names": ["h_y"], "threshold": 0.8, "trained_at": "test",
            "gate": {"match": {"open": match_open, "text": "9 of 10 right"},
                     "solo": {"open": solo_open, "text": "1 of 2 right"}}}


def _rows(seed=0, groups=("m0", "m1", "m2"), n=40):
    rng = np.random.default_rng(seed)
    rows = []
    for g in groups:
        for k in range(n):
            y = k % 2
            kind = "label" if k < 8 else "weak"
            rows.append({"f": {"a": float(rng.normal(3.0 * y, 0.4)), "b": float(rng.normal())}, "y": y,
                         "w": shots.LABEL_W if kind == "label" else shots.WEAK_W, "group": g, "kind": kind})
    rows.append({"f": {"a": 3.0, "b": 0.0}, "y": None, "w": 3.0, "group": "m1", "kind": "label"})   # no shot type
    rows.append({"f": {"a": 3.0, "b": 0.0}, "y": None, "w": 3.0, "group": "solo-a", "kind": "label"})  # solo test
    return rows


def test_fit_and_predict_on_a_tiny_synthetic_set(tmp_path):
    model, rows = shots.fit(_rows())
    assert model["names"] == ["a", "b"] and model["rows"] == {"label": 24, "weak": 96}
    assert 0.5 <= model["threshold"] <= 0.9 and "next-ball rule" in model["threshold_from"]
    assert all(np.isfinite(r["p"]) for r in rows)                  # every row predicted: its match left out, or solo
    hi, lo = shots.predict(model, [{"a": 3.0, "b": 0.0}, {"a": -0.5, "b": 0.0}])
    assert hi > model["threshold"] > lo
    assert shots.predict(model, []).shape == (0,)
    with pytest.raises(ValueError):
        shots.fit(_rows(groups=("m0",)))                            # one match cannot be left out
    with pytest.raises(ValueError):
        shots.fit([r for r in _rows() if r["y"] != 1])
    path = shots.model_path(tmp_path)
    assert shots.load_model(path) is None
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    assert shots.load_model(path)["threshold"] == model["threshold"]


def _sw(i, label, t=1.0, slot=0, floor=(5.2, 7.8), **kw):
    s = {"id": i, "t_clip": t, "slot": slot, "floor": floor, "ok": True, "shot": "forehand", "hand": "R",
         "hand_from": "clip list", "p_forehand": 0.95, "hit": True, "peak_frame": int(t * 50),
         "outcome": {"label": label, "zone": "back" if floor is None or floor[1] >= 5.44 else "front"}}
    s.update(kw)
    return s


def _rally():
    return [_sw("rule-drive", DRIVE, 1.0), _sw("rule-cross", "crosscourt-drive", 3.0),
            _sw("unknown", "unknown", 5.0), _sw("not-hit", "unknown", 7.0, hit=False),
            _sw("not-real", "unknown", 9.0, real_shot=False), _sw("backhand", "unknown", 11.0, shot="backhand"),
            _sw("front", "unknown", 13.0, floor=(5.2, 3.0))]


def _intents(swings, shots_kind="mixed"):
    for s in swings:
        set_intent(s, shots_kind)
    return {s["id"]: (s["intent"], s["intent_from"]) for s in swings}


def test_no_model_means_intent_is_unchanged(monkeypatch):
    before = _intents(_rally())
    swings = _rally()
    assert shots.mark(swings, None, clip=MATCH) == {"mode": "none"}
    assert not any(k in s for s in swings for k in ("p_drive", "drive_call", "_drive_use"))
    assert _intents(swings) == before
    swings = _rally()
    monkeypatch.setenv(shots.ENV, "off")                            # a model, switched off
    assert shots.mark(swings, _model(0.99), clip=MATCH) == {"mode": "off"}
    assert _intents(swings) == before
    assert shots.report_lines([{"shot_check": {"mode": "none"}, "swings": swings}])[0].startswith(
        "Shot played: the clip list and the next ball (rally.py) alone; no shot model")


def test_a_model_fills_unknown_intents_only(monkeypatch):
    monkeypatch.delenv(shots.ENV, raising=False)
    swings = _rally()
    check = shots.mark(swings, _model(0.95), clip=MATCH)
    assert check["mode"] == "fill" and check["gate_open"] and check["judged"] == 3   # not-hit, not-real, backhand,
    got = _intents(swings)                                                            # front never reach the model
    assert got["unknown"] == (DRIVE, "shot model")
    assert got["rule-drive"] == (DRIVE, "next ball") and got["rule-cross"] == ("crosscourt-drive", "next ball")
    for i in ("not-hit", "not-real", "backhand", "front"):
        assert got[i][0] == "unknown"
    by = {s["id"]: s for s in swings}
    assert by["unknown"]["p_drive"] == pytest.approx(0.95) and by["unknown"]["drive_call"] is True
    assert "p_drive" not in by["backhand"] and wanted(by["unknown"]) == (True, "")
    lines = shots.report_lines([{"shot_check": check, "swings": swings}])
    assert "match open (9 of 10 right)" in lines[0] and "1 intents came from the model" in lines[0]
    assert "shot model 1" in lines[1]

    swings = _rally()                                               # override: the model beats the rule's other shot
    shots.mark(swings, _model(0.95), clip=MATCH, mode="override")
    got = _intents(swings)
    assert got["rule-cross"] == (DRIVE, "shot model") and got["unknown"] == (DRIVE, "shot model")
    assert next(s for s in swings if s["id"] == "rule-cross")["rule_intent"] == "crosscourt-drive"

    for model in (_model(0.95, match_open=False), _model(0.5)):     # gate closed, or P below the threshold
        swings = _rally()
        shots.mark(swings, model, clip=MATCH)
        assert _intents(swings)["unknown"] == ("unknown", "next ball")
    solo = [_sw("solo", "unknown", slot=None, floor=None)]
    solo[0].pop("outcome")
    shots.mark(solo, _model(0.95), clip=parse_row({"id": "s1", "file": "x.mp4", "people": "1", "shots": "unknown"}))
    assert _intents(solo, "unknown")["solo"] == ("unknown", "not labelled")   # the solo gate is closed here


def test_report_with_no_model_says_so(tmp_path, capsys):
    assert shots.main(["--report"], out_dir=tmp_path) == 0
    assert "No shot model trained yet" in capsys.readouterr().out
    (tmp_path / "shot_report.md").write_text("# Shot model\n")
    shots.main(["--report"], out_dir=tmp_path)
    assert "No shot_model.pkl here, so the run does not use a shot model" in capsys.readouterr().out


def test_label_classes_follow_the_comments():
    assert shots.label_class({"stroke": "skip", "comment": ""}) == "not a shot"
    assert shots.label_class({"stroke": "forehand", "comment": "No shot, just waiting"}) == "not a shot"
    assert shots.label_class({"stroke": "forehand", "comment": "wrong player tracked"}) == "wrong player"
    assert shots.label_class({"stroke": "forehand", "comment": "shot happens way earlier"}) == "timing far"
    assert shots.label_class({"stroke": "backhand", "comment": "nice length"}) == "clean"
    assert shots.label_truth({"shot_type": "straight drive"}, "clean") == 1
    assert shots.label_truth({"shot_type": "boast"}, "clean") == 0
    assert shots.label_truth({"shot_type": ""}, "clean") is None
    assert shots.label_truth({"shot_type": "straight drive"}, "wrong player") == 0   # a call there would be wrong


def _item(y, p, cls="clean", rule="unknown", eligible=True, domain="match", clip="m1", pick="random"):
    return {"clip": clip, "domain": domain, "pick": pick, "cls": cls, "y": y, "p": p, "eligible": eligible,
            "rule_drive": rule == DRIVE, "rule_known": rule != "unknown", "kept_before": rule == DRIVE,
            "kept_model": eligible, "has_f": True, "why_out": "" if eligible else "not a hit (who hit it)",
            "rule_from": "next ball"}


def test_the_check_scores_the_models_own_calls_and_sets_the_gate():
    items = ([_item(1, 0.9) for _ in range(9)] + [_item(0, 0.95, cls="wrong player")]   # 9 of 10 own calls right
             + [_item(1, 0.5), _item(1, 0.99, rule=DRIVE), _item(0, 0.99, rule="crosscourt-drive")]
             + [_item(1, 0.99, eligible=False), _item(None, 0.99)]
             + [_item(1, 0.9, domain="solo", clip="s1"), _item(0, 0.9, domain="solo", clip="s1")])
    cands = [{"clip": "m1", "domain": "match", "unknown": True, "rule_drive": False, "kept_before": False,
              "kept_model": True, "p": 0.9},
             {"clip": "m1", "domain": "match", "unknown": False, "rule_drive": False, "kept_before": False,
              "kept_model": True, "p": 0.9}]
    rep = shots.evaluate(items, cands, 0.8, [{"clip": "m1", "domain": "match", "cls": "clean", "pick": "random",
                                              "t_clip": 3.0, "slot": 1, "why": "no swing"}], template_before=5)
    g = rep["gate"]
    assert (g["match"]["calls"], g["match"]["right"], g["match"]["open"]) == (10, 9, True)
    assert g["match"]["calls_no_type"] == 1
    assert (rep["override"]["match"]["calls"], rep["override"]["match"]["right"]) == (1, 0)   # the crosscourt
    assert (g["solo"]["calls"], g["solo"]["open"]) == (2, False)                  # 1 of 2: too few and too low
    m = rep["shot_type"][0]
    assert m["rule"]["calls"] == 1 and m["rule"]["right"] == 1                   # the crosscourt is no drive call
    assert m["both"]["calls"] == 11 and m["both"]["right"] == 10 and m["drives"] == 12
    allrows = {(r["subset"], r["when"]): r for r in rep["classes"]}
    assert allrows[("all labels", "next-ball rule")]["kept"] == 1
    after = allrows[("all labels", "+ shot model")]                             # 11 match and 2 solo own calls
    assert after["kept"] == 14 and after["wrong player"] == 1 and after["clean_drive"] == 11
    assert rep["template"] == {"before": 5, "fill_added": 1, "fill_added_by_domain": {"match": 1, "solo": 0},
                               "fill_added_by_clip": {"m1": 1}, "override_added": 1}
    assert rep["labels"]["unmatched"] == 1 and rep["labels"]["rule_unknown_not_reaching_model"] == {
        "not a hit (who hit it)": 1}
    sweep = {s["threshold"]: s for s in rep["sweep"]}
    assert sweep[0.5]["match"]["calls"] == 11 and sweep[0.9]["match"]["calls"] == 10
    rep.update(trained_at="t", rows={"label": 10, "weak": 0}, threshold_from="test", weak=True, label_w=3.0,
               weak_w=0.5, n_features=3)
    md = shots.report_md(rep)
    assert "| match | 10 | 9 | 90% | open: fills unknown intents |" in md
    assert "1 matched none" in md and "unmatched: m1 slot 1 at 3.00 s (clean, random): no swing" in md


# ---------- training end to end on a synthetic match (pose, court, swings.json, labels)

FPS = 50


def _player(t, contacts, foot):
    raw = raw_from_gl(swing_gl(t, contacts=contacts), FPS)
    raw["img"][:, 27:33, 0], raw["img"][:, 27:33, 1] = foot[0] * 100, foot[1] * 100     # 1 px = 1 cm court
    return raw


def _match(tmp_path, clip, n=8):
    """A rally of n alternating hits from the back of the court, its pose saved, and its swings as run.py writes."""
    from proshape.skeleton import save_raw

    t = np.arange(int((2.0 * n + 2) * FPS)) / FPS
    contacts = [1.0 + 2.0 * k for k in range(n)]
    a, b = _player(t, contacts[0::2], (5.1, 7.9)), _player(t, contacts[1::2], (1.3, 8.4))
    raw2 = {"fps": FPS, "size": (1280, 720), "t": t, "img": np.stack([a["img"], b["img"]], axis=1),
            "world": np.stack([a["world"], b["world"]], axis=1), "vis": np.stack([a["vis"], b["vis"]], axis=1),
            "main": np.ones(len(t), bool), "cut": np.zeros(len(t), bool)}
    save_raw(raw2, tmp_path / "raw" / f"{clip}.npz", clip=clip)
    save_court(Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0), tmp_path / "court" / f"{clip}.json")
    swings = []
    for k, tc in enumerate(contacts):
        slot = k % 2
        floor = (5.1, 7.9) if slot == 0 else (1.3, 8.4)
        label = "crosscourt-drive" if k + 1 < n else "unknown"   # every ball goes to the other side
        if k in (2, 3):
            label = "unknown"                                     # the rule is silent: the model may be asked
        swings.append(_sw(f"{clip}-p{slot + 1}-s{k}", label, tc, slot, floor, peak_frame=int(round(tc * FPS)),
                          marks={"top_to_contact_s": 0.3, "swing_s": 0.8, "forward_s": 0.1}, accepted=False))
    return {"clip": clip, "shots": "mixed", "view": "behind", "swings": swings}


def test_train_checks_on_your_labels_and_counts_unmatched_ones(tmp_path):
    summaries = [_match(tmp_path, "m1"), _match(tmp_path, "m2")]
    records = []
    for c in summaries:
        for k, s in enumerate(c["swings"]):
            shot = "straight drive" if k in (2, 3) else "crosscourt drive"
            records.append({"key": f"{c['clip']}|{s['slot']}|{s['t_clip']:.2f}", "clip": c["clip"], "slot": s["slot"],
                            "t_clip": s["t_clip"], "stroke": "forehand", "shot_type": shot, "comment": "",
                            "pick": "random"})
    records.append({"key": "m1|0|30.00", "clip": "m1", "slot": 0, "t_clip": 30.0, "stroke": "skip", "comment": "",
                    "pick": "random"})                                          # its swing is gone after a rerun
    (tmp_path / "swings.json").write_text(json.dumps(summaries))
    with open(tmp_path / "stroke_labels.jsonl", "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in records) + "\n")
    assert shots.main(["--train"], out_dir=tmp_path) == 0
    rep = json.loads((tmp_path / "shot_report.json").read_text())
    assert rep["labels"]["matched"] == 16 and rep["labels"]["unmatched"] == 1
    assert rep["labels"]["unmatched_by"] == {"match": {"not a shot": 1}}
    assert rep["rows"]["label"] == 16 and rep["rows"]["weak"] == 0                 # labelled swings are not weak rows
    assert rep["shot_type"][0]["subset"] == "match, all" and rep["shot_type"][0]["drives"] == 4
    assert rep["shot_type"][0]["rule"]["calls"] == 0                                # the rule called no straight drive
    assert set(rep["gate"]) == {"match", "solo"} and rep["gate"]["match"]["open"] is False   # 4 calls at most: < 10
    assert {r["when"] for r in rep["classes"]} == {"next-ball rule", "+ shot model"}
    md = (tmp_path / "shot_report.md").read_text()
    assert "1 matched none" in md and "unmatched: m1 slot 0 at 30.00 s (not a shot, random): no swing" in md
    model = shots.load_model(shots.model_path(tmp_path))
    assert model["gate"]["match"]["open"] is False and model["report"]["template"]["before"] == 0
    assert shots.main(["--report"], out_dir=tmp_path) == 0


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


def test_the_run_fills_intent_only_through_an_open_gate(tmp_path, sens):
    from proshape.run import process, report
    from proshape.skeleton import save_raw

    t = np.arange(int(1.6 * 120)) / 120
    save_raw(raw_from_gl(swing_gl(t, contacts=(0.8,)), 120), tmp_path / "syn.npz", clip="syn")
    clip = parse_row({"id": "syn", "file": "x.mp4", "people": "1", "shots": "unknown"})
    summaries, recs = process([clip], sens, raw_dir=tmp_path)
    assert recs == [] and summaries[0]["shot_check"] == {"mode": "none"}
    assert "no shot model trained" in report(summaries, None)
    summaries, recs = process([clip], sens, raw_dir=tmp_path, shot_model=_model(0.95))   # solo gate closed
    assert recs == [] and summaries[0]["swings"][0]["p_drive"] == pytest.approx(0.95)
    summaries, recs = process([clip], sens, raw_dir=tmp_path, shot_model=_model(0.95, solo_open=True))
    assert len(recs) == 1 and summaries[0]["swings"][0]["intent_from"] == "shot model"
    assert "1 intents came from the model" in report(summaries, None)
