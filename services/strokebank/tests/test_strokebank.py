"""Stroke bank: features on synthetic swings, licence gates, per-person stats, file parsing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from strokebank import analysis, features, rows, sources, thetis
from strokebank.features import L_WR, R_WR, stroke_features


def synthetic_swing(n: int = 60, fps: float = 30.0, side: str = "R", speed: float = 1.0,
                    rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A standing figure (y down, metres) whose hitting wrist sweeps an arc once."""
    rng = rng or np.random.default_rng(0)
    w = np.zeros((n, 33, 3))
    base = {0: (0, -0.75, 0), 11: (-0.2, -0.5, 0), 12: (0.2, -0.5, 0), 13: (-0.3, -0.25, 0),
            14: (0.3, -0.25, 0), 15: (-0.35, 0.0, 0), 16: (0.35, 0.0, 0), 23: (-0.1, 0, 0),
            24: (0.1, 0, 0), 25: (-0.12, 0.45, 0), 26: (0.12, 0.45, 0), 27: (-0.15, 0.9, 0),
            28: (0.15, 0.9, 0)}
    for j, xyz in base.items():
        w[:, j] = xyz
    t = np.linspace(0, np.pi, n)
    wr = R_WR if side == "R" else L_WR
    sgn = 1 if side == "R" else -1
    w[:, wr, 0] = sgn * 0.6 * np.cos(speed * t)
    w[:, wr, 2] = 0.6 * np.sin(speed * t)
    w += rng.normal(0, 0.002, w.shape)
    return w, np.ones((n, 33))


def test_features_find_the_hitting_side_and_scale_by_size():
    for side in ("R", "L"):
        w, v = synthetic_swing(side=side)
        f, q = stroke_features(w, v, 30.0)
        assert q["usable"] and q["hitting_side"] == side and q["side_source"] == "longer wrist path"
        assert f["wrist_speed_peak"] > 0
    w, v = synthetic_swing()
    f1, _ = stroke_features(w, v, 30.0)
    f2, _ = stroke_features(w * 2.0, v, 30.0)  # same swing, twice the size
    assert f2["wrist_speed_peak"] == pytest.approx(f1["wrist_speed_peak"], rel=0.05)


def test_given_side_overrides_the_path_rule():
    w, v = synthetic_swing(side="R")
    _, q = stroke_features(w, v, 30.0, side="L")
    assert q["hitting_side"] == "L" and q["side_source"] == "given"
    with pytest.raises(ValueError):
        stroke_features(w, v, 30.0, side="X")


def test_faster_swing_reads_faster():
    slow, v = synthetic_swing(speed=0.6)
    fast, _ = synthetic_swing(speed=1.0)
    assert stroke_features(fast, v, 30.0)[0]["wrist_speed_peak"] > stroke_features(slow, v, 30.0)[0]["wrist_speed_peak"]


def test_unposed_clip_gives_no_numbers():
    w, v = synthetic_swing()
    w[:40] = np.nan
    f, q = stroke_features(w, v, 30.0)
    assert not q["usable"] and all(x is None for x in f.values())
    _, q = stroke_features(*synthetic_swing(), 17.0)
    assert q["timing"] == "coarse"


def test_every_source_has_a_licence_and_downloaded_ones_are_research_only():
    cat = sources.catalogue()
    for s in cat.values():
        assert s["licence"] and isinstance(s["commercial_ok"], bool)
        if not s["licence_checked"]:
            assert s["commercial_ok"] is False or s["id"] == "mediapipe_pose"
    for sid in ("thetis", "obp_hitting", "golfdb", "cricshot10"):
        assert cat[sid]["commercial_ok"] is False


def test_rows_copy_the_licence_and_commercial_export_drops_research_rows():
    r = rows.make_row(source="thetis", sport="tennis", family="forehand", stroke="forehand_flat",
                      subject="p1", skill="beginner", clip="p1_foreflat_s1", fps=17.0,
                      features={"a": float("nan"), "b": 1.0}, quality={"usable": True},
                      outcome={}, ball="none")
    assert r["commercial_ok"] is False and r["licence"].startswith("none stated")
    assert r["features"]["a"] is None and r["subject"] == "thetis:p1"
    assert rows.commercial_only([r]) == []
    forged = dict(r, commercial_ok=True)  # a row can't promote itself past sources.json
    assert rows.commercial_only([forged]) == []
    with pytest.raises(ValueError):
        rows.make_row(source="thetis", sport="tennis", family="f", stroke="s", subject="p", skill="pro",
                      clip="c", fps=1, features={}, quality={}, outcome={}, ball="")
    with pytest.raises(KeyError):
        rows.make_row(source="nope", sport="t", family="f", stroke="s", subject="p", skill="beginner",
                      clip="c", fps=1, features={}, quality={}, outcome={}, ball="")


def test_thetis_names_and_skill_split():
    meta = thetis.parse_clip(Path("/x/VIDEO_RGB/forehand_flat/p31_foreflat_s2.avi"))
    assert meta == {"clip": "p31_foreflat_s2", "subject": "p31", "skill": "beginner",
                    "family": "forehand", "stroke": "forehand_flat", "repeat": 2}
    assert thetis.skill_of(32) == "expert" and thetis.skill_of(55) == "expert"
    with pytest.raises(ValueError):
        thetis.skill_of(56)
    with pytest.raises(ValueError):
        thetis.parse_clip(Path("/x/VIDEO_RGB/unknown/p1_x_s1.avi"))


def _row(subject, skill, value, stroke="forehand_flat"):
    return {"schema": "stroke-row-v1", "source": "thetis", "sport": "tennis", "family": "forehand",
            "stroke": stroke, "subject": subject, "skill": skill,
            "quality": {"usable": True, "ruler": features.RULER},
            "features": {"wrist_speed_peak": value}, "licence": "x", "commercial_ok": False}


def test_skill_compare_counts_people_not_clips_and_finds_a_real_gap():
    rng = np.random.default_rng(1)
    rs = []
    for stroke in ("forehand_flat", "forehand_slice"):
        for i in range(10):
            for _ in range(3):
                rs.append(_row(f"b{i}", "beginner", 2.0 + rng.normal(0, 0.1), stroke))
                rs.append(_row(f"e{i}", "expert", 2.6 + rng.normal(0, 0.1), stroke))
    res = analysis.skill_compare(rs, "beginner", "expert")
    t = [t for t in res["tests"] if t["feature"] == "wrist_speed_peak"]
    assert all(x["n_low"] == 10 and x["n_high"] == 10 for x in t)  # 30 clips each, 10 people
    assert all(x["clear"] and x["g"] > 0 for x in t)
    assert res["candidates"][0]["feature"] == "wrist_speed_peak"
    assert res["candidates"][0]["direction"] == "expert higher"


def test_skill_compare_finds_nothing_in_noise():
    rng = np.random.default_rng(2)
    rs = [_row(f"{g}{i}", sk, 2.0 + rng.normal(0, 0.3), st)
          for st in ("forehand_flat", "forehand_slice") for g, sk in (("b", "beginner"), ("e", "expert"))
          for i in range(12) for _ in range(2)]
    assert analysis.skill_compare(rs, "beginner", "expert")["candidates"] == []


def test_bh_is_monotone_and_bounded():
    q = analysis.bh([0.01, 0.04, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in q) and q[0] <= q[2] <= q[1] <= q[3]


def test_hedges_g_sign_and_degenerate():
    assert analysis.hedges_g(np.array([3.0, 4, 5]), np.array([1.0, 2, 3])) > 0
    assert np.isnan(analysis.hedges_g(np.array([1.0, 1]), np.array([1.0, 1])))


def test_report_is_labelled_research_only(tmp_path):
    rng = np.random.default_rng(3)
    rs = [_row(f"{g}{i}", sk, v + rng.normal(0, 0.1), st)
          for st in ("forehand_flat", "forehand_slice") for g, sk, v in (("b", "beginner", 2.0), ("e", "expert", 2.5))
          for i in range(8)]
    res = analysis.skill_compare(rs, "beginner", "expert")
    j, m = analysis.write_report(res, rs, tmp_path)
    text = m.read_text()
    assert "RESEARCH USE ONLY" in text and "commercial use NOT allowed" in text
    assert json.loads(j.read_text())["candidates"]


def test_obp_reads_csvs_and_finds_a_within_hitter_link(tmp_path):
    from strokebank import obp

    d = tmp_path / "baseball_hitting" / "data" / "poi"
    d.mkdir(parents=True)
    rng = np.random.default_rng(4)
    meta = ["session_swing,highest_playing_level,hitter_side,session_mass_lbs,user"]
    poi = ["session_swing,session,bat_speed_mph_max_x,exit_velo_mph_x,hip_turn_x,noise_x"]
    for a in range(25):
        lvl = ("high_school", "college", "milb")[a % 3]
        for s in range(5):
            hip = rng.normal(0, 1)
            sid = f"{a}_{s}"
            meta.append(f"{sid},{lvl},R,200,{a:06d}")
            poi.append(f"{sid},{a},{60 + a * 0.2 + 3 * hip:.3f},,{hip:.3f},{rng.normal():.3f}")
    (d.parent / "metadata.csv").write_text("\n".join(meta) + "\n")
    (d / "poi_metrics.csv").write_text("\n".join(poi) + "\n")
    (d / "hittrax.csv").write_text("session_swing,pitch,la,dist\n")
    swings = obp.load(tmp_path)
    assert len(swings) == 125
    res = obp.analyse(swings)
    top = res["within"][0]
    assert top["feature"] == "hip_turn_x" and top["r_within"] > 0.8
    out = obp.to_rows(swings)
    assert out[0]["commercial_ok"] is False and "exit_velo_mph_x" not in out[0]["features"]
    assert "RESEARCH USE ONLY" in obp.write_report(res, tmp_path / "out").read_text()


def _tweak(**kw):
    rec = {"schema": "coach-tweak-v1", "coach": "C01", "player": "P12", "sport": "tennis",
           "stroke": "forehand", "player_level": "recreational", "before_clip": "C01-P12-0001-before.mov",
           "after_clip": "C01-P12-0001-after.mov", "tweak": "Turn earlier", "coach_verdict": "better",
           "player_under_18": False, "coach_tiers": ["improve_ghost", "commercial"],
           "player_tiers": ["research", "commercial"]}
    rec.update(kw)
    return rec


def test_coach_tweak_gate():
    from strokebank.coachtweak import TweakError, check

    assert check(_tweak()) == {"usable": True, "commercial_ok": True}
    assert check(_tweak(player_under_18=True))["commercial_ok"] is False
    assert check(_tweak(player_tiers=["research"]))["commercial_ok"] is False
    assert check(_tweak(player_tiers=["keep_data"]))["usable"] is False
    for bad in (_tweak(player="Sam Smith"), _tweak(email="a@b.c"), _tweak(coach_verdict="great"),
                _tweak(after_clip="C01-P12-0001-before.mov"), _tweak(before_clip="sam-forehand.mov"),
                _tweak(coach_tiers=["everything"]), _tweak(tweak=" ")):
        with pytest.raises(TweakError):
            check(bad)


def test_skill_analysis_keeps_only_the_phone_pose_ruler():
    a = _row("b1", "beginner", 2.0)
    b = dict(_row("x1", "expert", 9.0), quality={"usable": True, "ruler": "marker motion capture (not MediaPipe)"})
    assert analysis.same_ruler([a, b]) == [a]


def test_hypotheses_are_untested_research_with_no_fitted_numbers(tmp_path):
    from strokebank import hypotheses

    res = {"low": "beginner", "high": "expert", "candidates": [
        {"sport": "tennis", "family": "backhand", "feature": "hip_turn_range", "direction": "expert higher",
         "median_g": 1.35, "strokes_clear": ["a", "b"], "strokes_tested": 3},
        {"sport": "tennis", "family": "backhand", "feature": "elbow_angle_at_peak", "direction": "expert lower",
         "median_g": -1.1, "strokes_clear": ["a", "b"], "strokes_tested": 3}]}
    hs = hypotheses.from_skill_compare(res)
    assert [h["change"] for h in hs] == [hypotheses.WORDS["hip_turn_range"][0], hypotheses.WORDS["elbow_angle_at_peak"][0]]
    for h in hs:
        assert h["status"] == "untested" and h["label"] == hypotheses.LABEL
        assert h["evidence"]["commercial_ok"] is False
        assert not any(k in h for k in ("threshold", "target", "value"))
    text = hypotheses.write(hs, tmp_path).read_text()
    assert "TO BE TESTED ON COURT" in text and "never ships" in text


def test_nothing_outside_strokebank_imports_it():
    import re

    pkg = Path(strokebank_pkg := __import__("strokebank").__file__).resolve().parent
    rx = re.compile(r"^\s*(from\s+strokebank\b|import\s+[^#\n]*\bstrokebank\b)", re.M)
    users = [p for p in pkg.parent.rglob("*.py") if pkg not in p.parents and ".venv" not in p.parts
             and rx.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []


# ---------------------------------------------------------------- YouTube proof of concept
VTT = """WEBVTT
Kind: captions

00:00:01.000 --> 00:00:03.000
so today we're going to

00:00:03.000 --> 00:00:05.500
so today we're going to
<00:00:03.500><c>talk about the forehand.</c>

00:00:06.000 --> 00:00:09.000
Keep your elbow away from your body

00:00:09.000 --> 00:00:10.000
at contact.
"""


def test_youtube_vtt_dedupes_rolling_lines_and_finds_advice():
    from strokebank import youtube as yt

    cues = yt.parse_vtt(VTT)
    texts = [c[2] for c in cues]
    assert texts.count("so today we're going to") == 1
    sents = yt.sentences(cues)
    advice = [s for s in sents if yt.is_advice(s[2])]
    assert len(advice) == 1 and "elbow" in advice[0][2] and advice[0][0] == 6.0
    assert not yt.is_advice("talk about the forehand.")  # names a stroke part, but no directive
    assert "elbow" in yt.tags_of(advice[0][2]) or yt.tags_of(advice[0][2])


def test_youtube_windows_merge_and_cap():
    from strokebank import youtube as yt

    ms = [{"t0": 10.0, "t1": 12.0, "k": 0}, {"t0": 13.0, "t1": 14.0, "k": 1}, {"t0": 60.0, "t1": 61.0, "k": 2}]
    ws = yt.windows(ms, per_video=6)
    assert len(ws) == 2 and ws[0].ks == [0, 1]
    assert all(w.t1 - w.t0 <= yt.MAX_CLIP_S + 1e-9 for w in ws)
    assert len(yt.windows(ms, per_video=1)) == 1


def test_youtube_source_is_never_commercial():
    from strokebank import youtube as yt
    from strokebank.sources import source_info

    assert source_info(yt.SOURCE)["commercial_ok"] is False
    assert "never shown" in yt.LABEL and yt.PROVENANCE["product_use"] == "coaching_model_only_no_media"
    assert sum(len(v) for v in yt.QUERIES.values()) >= 250


def test_pro_stroke_peaks_find_each_swing():
    import numpy as np
    from strokebank.proclips import hand_speed, stroke_peaks

    t = np.arange(0, 10, 1 / 30)
    world = np.zeros((len(t), 33, 3))
    for c in (2.0, 5.0, 8.0):  # three quick swings of the right wrist
        world[:, 16, 0] += 0.6 * np.tanh((t - c) / 0.08)
    peaks = stroke_peaks(hand_speed(world, t), t)
    assert [round(t[i]) for i in peaks] == [2, 5, 8]


def test_pro_queries_name_players_and_strokes():
    from strokebank.proclips import queries

    qs = queries()
    assert len(qs) > 50 and all("slow motion" in q[3] for q in qs)


def test_cueset_split_is_by_video_and_stable():
    from strokebank.cueset import split_of

    assert split_of("abc123") == split_of("abc123")
    splits = [split_of(f"v{i}") for i in range(2000)]
    assert 0.1 < splits.count("test") / 2000 < 0.2 and splits.count("train") > 1300


def test_cuejudge_prompt_has_caption_and_frames(tmp_path, monkeypatch):
    from strokebank import cuejudge

    monkeypatch.setattr(cuejudge, "WORK", tmp_path)
    (tmp_path / "frames").mkdir()
    for i in range(2):
        (tmp_path / "frames" / f"v_0_{i}.jpg").write_bytes(b"\xff\xd8fake")
    row = {"sport": "tennis", "title": "t", "advice": "Keep your elbow up", "frames": ["v_0_0.jpg", "v_0_1.jpg"],
           "skeleton": "v_0.npz", "advice_t": [1.0, 2.0]}
    c = cuejudge._content(row)
    assert "Keep your elbow up" in c[0]["text"] and sum(b["type"] == "image" for b in c) == 2
    assert cuejudge.key_of(row) == "v_0.npz#1.0"
    fields = cuejudge.CueJudgement.model_fields
    assert {"usable", "frames_show", "cue", "phase", "scope", "applies_to", "conditions"} <= set(fields)


def test_cuejudge_redoes_empty_cues_and_caps_spend(tmp_path, monkeypatch):
    import json
    from strokebank import cuejudge

    rows = [{"skeleton": f"v_{i}.npz", "advice_t": [1.0, 2.0], "sport": "tennis", "advice": "Keep it", "frames": []}
            for i in range(5)]
    monkeypatch.setattr(cuejudge, "WORK", tmp_path)
    monkeypatch.setattr(cuejudge, "OUT", tmp_path / "judged.jsonl")
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "judged.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"key": "v_0.npz#1.0", "caption_is_coaching": True, "cue": "", "scope": "shot_specific"},
        {"key": "v_1.npz#1.0", "caption_is_coaching": True, "cue": "Keep it", "scope": "shot_specific"}]))
    seen = []
    monkeypatch.setattr(cuejudge, "_client", lambda: None)
    monkeypatch.setattr(cuejudge, "judge_one", lambda c, r, m: seen.append(cuejudge.key_of(r)) or (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(cuejudge, "stats", lambda: 0)
    cuejudge.run(None, "m", max_total=3)
    assert seen == ["v_0.npz#1.0", "v_2.npz#1.0"]  # empty cue redone; cap 3 leaves room for 2 more


def _judged(key, **kw):
    return {"key": key, "caption_is_coaching": True, "caption_matches_frames": "yes", "on_screen": "coach_demo",
            "frames_show": "fix", "sport": "squash", "stroke": "Forehand drive", "scope": "stroke_general",
            "applies_to": "forehand drive", "conditions": "", "body_part": "racket", "phase": "preparation",
            "cue": "Get the racket back early", "fault": "late preparation", "level_hint": "any", "usable": True,
            "confidence": "high", "model": "claude-sonnet-5-5", **kw}


def _bank(tmp_path, monkeypatch, judged, plan=()):
    """A tiny YouTube bank on disk: one label per judged key 'v<video>_0.npz#<t>', channel = video number mod 3."""
    from strokebank import cuejudge, cuelibrary, cueset, proclips

    labels = []
    for j in judged:
        skel, t = j["key"].split("#")
        vid = skel[:-len("_0.npz")]
        labels.append({"skeleton": skel, "advice_t": [float(t), float(t) + 1], "video": vid, "advice": j["cue"],
                       "channel": f"ch{int(vid[1:]) % 3}", "sport": j["sport"], "frames": [], "window_s": [0, 1],
                       "url": f"https://www.youtube.com/watch?v={vid}"})
    for name, rows in (("labels.jsonl", labels), ("judged.jsonl", judged), ("judged_opus.jsonl", plan)):
        (tmp_path / name).write_text("\n".join(map(json.dumps, rows)))
    for m in (cuejudge, cuelibrary, cueset):
        monkeypatch.setattr(m, "WORK", tmp_path)
    monkeypatch.setattr(proclips, "PRO_WORK", tmp_path / "pro")
    monkeypatch.setattr(cueset, "PRO_WORK", tmp_path / "pro")
    monkeypatch.setattr(cuejudge, "OUT", tmp_path / "judged.jsonl")
    monkeypatch.setattr(cuejudge, "PLAN_OUT", tmp_path / "judged_opus.jsonl")
    monkeypatch.setattr(cuelibrary, "APPROVALS", tmp_path / "cue_approvals.json")
    return labels


def _draft(members, **kw):
    from strokebank.cuelibrary import CardDraft

    return CardDraft(**{**dict(fault="late preparation", fix="Get the racket back early", scope="stroke_general",
                               applies_to="forehand drive", conditions="", levels=["any"], phase="preparation",
                               body_part="racket", disagreement=""), **kw}, members=members)


def test_plan_claude_never_carries_the_api_key_and_reads_the_checked_answer(monkeypatch):
    from strokebank import planclaude as pc
    from strokebank.cuelibrary import PairVerdicts

    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "secret")
    assert not set(pc.KEYS) & set(pc.child_env()) and "PATH" in pc.child_env()
    ok = {"type": "result", "is_error": False, "result": "", "total_cost_usd": 0.02,
          "structured_output": {"pairs": [{"pair": 0, "verdict": "same"}]},
          "usage": {"input_tokens": 2, "cache_creation_input_tokens": 100, "output_tokens": 9}}
    got, use = pc.parse_result('{"type":"system"}\n' + json.dumps(ok), "", PairVerdicts)
    assert got.pairs[0].verdict == "same" and use == {"in": 102, "out": 9, "list_price_usd": 0.02}
    with pytest.raises(pc.PlanLimit):
        pc.parse_result(json.dumps({"type": "result", "is_error": True, "api_error_status": 429}), "", PairVerdicts)
    with pytest.raises(RuntimeError, match="no checked answer"):
        pc.parse_result(json.dumps({**ok, "structured_output": None}), "", PairVerdicts)
    with pytest.raises(RuntimeError, match="no result"):
        pc.parse_result("", "boom", PairVerdicts)


def test_plan_order_is_kept_clips_first_then_new_then_dropped(tmp_path, monkeypatch):
    from strokebank import cuejudge

    judged = [_judged("v1_0.npz#1.0", usable=False), _judged("v2_0.npz#1.0", sport="golf"),
              _judged("v3_0.npz#1.0"), _judged("v4_0.npz#1.0"), _judged("v5_0.npz#1.0")]
    labels = _bank(tmp_path, monkeypatch, judged, plan=[_judged("v5_0.npz#1.0")])
    (tmp_path / "judged.jsonl").write_text("\n".join(json.dumps(j) for j in judged[:3]))
    assert [r["video"] for r in cuejudge.plan_todo(labels)] == ["v3", "v2", "v4", "v1"]  # v5 is done


def test_plan_run_saves_what_came_back_and_stops_at_the_limit(tmp_path, monkeypatch):
    from strokebank import cuejudge
    from strokebank.planclaude import PlanLimit

    labels = _bank(tmp_path, monkeypatch, [_judged(f"v{i}_0.npz#1.0") for i in range(20)])
    calls = []

    def fake(rows, model, effort):
        calls.append(len(rows))
        if len(calls) == 2:
            raise PlanLimit("resets at 21:00")
        return ({cuejudge.key_of(r): {k: v for k, v in _judged("x").items() if k not in ("key", "model")}
                 for r in rows}, {"in": 10, "out": 5, "list_price_usd": 0.1})

    monkeypatch.setattr(cuejudge, "judge_batch_plan", fake)
    assert cuejudge.plan(None, "m", "medium", workers=1) == 3
    assert calls == [8, 8] and len(cuejudge.plan_todo(labels)) == 12
    assert all(r["derived_from"] == "youtube_poc" for r in cuejudge._read_jsonl(tmp_path / "judged_opus.jsonl"))


def test_plan_answers_for_clips_we_did_not_send_are_dropped(monkeypatch):
    from strokebank import cuejudge, planclaude

    rows = [{"skeleton": f"v{i}_0.npz", "advice_t": [1.0, 2.0], "sport": "squash", "advice": "x", "frames": []}
            for i in range(2)]
    j = {k: v for k, v in _judged("x").items() if k not in ("key", "model")}
    batch = cuejudge.PlanBatch(clips=[{**j, "clip": 1}, {**j, "clip": 1, "cue": "again"}, {**j, "clip": 7}])
    monkeypatch.setattr(planclaude, "ask", lambda *a: (batch, {}))
    got, _ = cuejudge.judge_batch_plan(rows, "m", "medium")
    assert list(got) == ["v1_0.npz#1.0"] and got["v1_0.npz#1.0"]["cue"] == "Get the racket back early"


def test_opus_answer_wins_and_agreement_is_kept(tmp_path, monkeypatch):
    from strokebank import cuejudge

    first = [_judged("v1_0.npz#1.0"), _judged("v2_0.npz#1.0"), _judged("v3_0.npz#1.0", usable=False)]
    _bank(tmp_path, monkeypatch, first, plan=[_judged("v1_0.npz#1.0", cue="Opus words"),
                                              _judged("v2_0.npz#1.0", usable=False)])
    best = cuejudge.best_judgements()
    assert best["v1_0.npz#1.0"]["cue"] == "Opus words" and best["v1_0.npz#1.0"]["agreed"] is True
    assert best["v2_0.npz#1.0"]["usable"] is False and best["v2_0.npz#1.0"]["agreed"] is False
    assert best["v3_0.npz#1.0"]["agreed"] is None


def test_half_written_last_line_is_skipped_but_a_broken_middle_is_not(tmp_path):
    from strokebank.youtube import _read_jsonl

    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": ')
    assert _read_jsonl(p) == [{"a": 1}]
    p.write_text('{"a": \n{"a": 1}\n')
    with pytest.raises(ValueError):
        _read_jsonl(p)


def test_a_cue_backs_one_card_only():
    from strokebank.cuelibrary import chunks, each_once

    assert each_once([[0, 1, 9], [1, 2]], 4) == ([[0, 1], [2]], [3])
    parts = chunks(list(range(250)), 120)
    assert [len(p) for p in parts] == [83, 83, 84] and sum(parts, []) == list(range(250))


def test_cuelibrary_builds_merges_and_counts_in_code(tmp_path, monkeypatch):
    from strokebank import cuelibrary as cl

    monkeypatch.setattr(cl, "GROUP_CHUNK", 3)
    judged = [_judged(f"v{i}_0.npz#1.0", stroke="Forehand drive" if i % 2 else "straight drive (forehand)")
              for i in range(6)]
    judged += [_judged("v7_0.npz#1.0", cue="Bend your knees", fault="", body_part="knees", phase="stance")]
    _bank(tmp_path, monkeypatch, judged)
    asked = []

    def ask(system, text, out):
        asked.append(system)
        if out is cl.Families:
            return cl.Families(families=[cl.Family(stroke="Forehand Drive", names=[0, 1])])
        ids = [int(x.split(" | ")[0]) for x in text.splitlines()[2:]]
        same = [i for i in ids if "Get the racket back early" in text.splitlines()[2 + i]]
        return cl.CardDrafts(cards=[_draft(same)] if same else [])  # the knees cue is never claimed

    assert cl.build(["squash", "tennis"], 2, ask) == 0
    doc = json.loads((tmp_path / "cuelibrary.json").read_text())
    every = json.loads((tmp_path / "cuelibrary_all.json").read_text())["cards"]
    assert [c["support"] for c in doc["cards"]] == [
        {"channels": 3, "videos": 6, "clips": 6, "clips_showing_the_fix": 6}]
    assert doc["cards"][0]["stroke"] == "forehand drive" and doc["product_use"] == "coaching_model_only_no_media"
    assert {c["fix"] for c in every} == {"Get the racket back early", "Bend your knees"}  # nothing is lost
    text = (tmp_path / "cuelibrary.json").read_text() + (tmp_path / "CUELIBRARY.md").read_text()
    assert not any(x in text for x in ("youtube.com", ".npz", "v1_0", "ch1"))
    assert len(json.loads((tmp_path / "cuelibrary_members.json").read_text())[doc["cards"][0]["id"]]) == 6


def test_cues_about_moving_around_the_court_become_one_group(tmp_path, monkeypatch):
    from strokebank import cuelibrary as cl

    split = {"cue": "Split as they hit", "fault": "Standing still", "phase": "footwork"}
    judged = [_judged("v1_0.npz#1.0", stroke="volley", **split), _judged("v2_0.npz#1.0", stroke="forehand drive", **split),
              _judged("v3_0.npz#1.0", stroke="forehand drive", cue="Step into it", phase="footwork"),
              _judged("v4_0.npz#1.0", stroke="forehand drive")]
    _bank(tmp_path, monkeypatch, judged)

    def ask(system, text, out):
        if out is cl.Families:
            return cl.Families(families=[])
        lines = text.splitlines()
        if out is cl.Moving:
            assert "squash" in system and len(lines) == 3  # only cues about the feet or getting back are looked at
            return cl.Moving(moving=[int(x.split()[0]) for x in lines if "Split" in x] + [77])
        return cl.CardDrafts(cards=[_draft([int(x.split()[0]) for x in lines[2:]])])

    cl.build(["squash"], 2, ask)
    cards = json.loads((tmp_path / "cuelibrary_all.json").read_text())["cards"]
    assert {(c["stroke"], c["support"]["channels"]) for c in cards} == {("movement", 2), ("forehand drive", 2)}


def test_a_card_is_no_more_general_than_its_cues():
    from strokebank.cuelibrary import scope_of

    s, g, w = ({"scope": x} for x in ("shot_specific", "stroke_general", "sport_general"))
    assert scope_of("stroke_general", [g, g, s]) == "stroke_general"
    assert scope_of("stroke_general", [g, s]) == "shot_specific"
    assert scope_of("sport_general", [w, g, g]) == "stroke_general"
    assert scope_of("shot_specific", [w, w]) == "shot_specific"  # Claude may narrow a card, never widen it


def test_card_says_when_no_coach_named_the_fault():
    from strokebank import cuelibrary as cl

    m = {**_judged("v1_0.npz#1.0", fault=""), "video": "v1", "channel": "a", "skeleton": "v1_0.npz"}
    c = cl.finish("squash", "drive", cl.card_from(_draft([0], fix="Bend your knees.", conditions="on the T"), [m]))
    assert c["fault_from"] == "inferred"
    assert cl.line(c) == ("- **Bend your knees.** Likely fault: late preparation. For: forehand drive (on the T); "
                          "stroke general. Said by 1 channel in 1 video.")
    assert cl.finish("squash", "drive", cl.card_from(_draft([0]), [{**m, "fault": "late"}]))["fault_from"] == "coaches"


def test_plan_limit_words_stop_the_run():
    from strokebank import planclaude as pc
    from strokebank.cuelibrary import PairVerdicts

    def answer(text):
        return json.dumps({"type": "result", "is_error": True, "result": text})

    for text in ("You've hit your limit, resets 9pm", "Claude usage limit reached", "Please run /login"):
        with pytest.raises(pc.PlanLimit):
            pc.parse_result(answer(text), "", PairVerdicts)
    with pytest.raises(RuntimeError) as e:
        pc.parse_result(answer("image exceeds the size limit"), "", PairVerdicts)
    assert not isinstance(e.value, pc.PlanLimit)


def test_players_see_only_approved_wording(tmp_path, monkeypatch):
    from strokebank import cuelibrary as cl

    _bank(tmp_path, monkeypatch, [_judged(f"v{i}_0.npz#1.0") for i in range(3)])

    def ask(system, text, out):
        if out is cl.Families:
            return cl.Families(families=[cl.Family(stroke="forehand drive", names=[0])])
        return cl.CardDrafts(cards=[_draft([0, 1, 2])])

    cl.build(["squash"], 2, ask)
    card = cl.load_cards(for_player=False)[0]
    assert card["status"] == "candidate" and cl.load_cards(for_player=True) == []
    assert cl.approve([card["id"]], "a coach") == 0
    assert [c["id"] for c in cl.load_cards(for_player=True)] == [card["id"]]
    doc = json.loads((tmp_path / "cuelibrary.json").read_text())
    doc["cards"][0]["fix"] = "Get the racket back late"
    assert cl.card_id("squash", "forehand drive", doc["cards"][0]) != card["id"]  # new words need a new approval

    def answer(verdict, words=""):
        (tmp_path / "answers.json").write_text(json.dumps([{"id": card["id"], "verdict": verdict, "words": words}]))
        return cl.main(["verdicts", str(tmp_path / "answers.json"), "--by", "a coach"])

    assert answer("changed", "Racket up early") == 0
    assert [c["fix"] for c in cl.load_cards(for_player=True)] == ["Racket up early"]
    assert cl.approvals()[card["id"]]["was"] == card["fix"]
    assert answer("wrong") == 0
    assert cl.load_cards(for_player=True) == cl.load_cards(for_player=False) == []  # refused: nobody is offered it
    assert answer("maybe") == 1


def test_library_answers_are_cached_so_a_stopped_build_resumes(tmp_path, monkeypatch):
    from strokebank import cuelibrary as cl, planclaude

    monkeypatch.setattr(cl, "WORK", tmp_path)
    calls = []
    monkeypatch.setattr(planclaude, "ask", lambda text, out, *a: calls.append(text) or (
        cl.PairVerdicts(pairs=[]), {"in": 1, "out": 1, "list_price_usd": 0.0}))
    cl.Asker()("sys", "q", cl.PairVerdicts)
    cl.Asker()("sys", "q", cl.PairVerdicts)
    cl.Asker(effort="medium")("sys", "q", cl.PairVerdicts)
    assert calls == ["q", "q"]


def test_questions_asked_side_by_side_stay_in_order_and_stop_at_the_limit(tmp_path, monkeypatch):
    import threading
    import time

    from strokebank import cuelibrary as cl, planclaude

    monkeypatch.setattr(cl, "WORK", tmp_path)
    now, most, sent, lock = [0], [0], [], threading.Lock()

    def ask(text, out, *a):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
            sent.append(text)
        time.sleep(0.02)
        with lock:
            now[0] -= 1
        if text == "stop":
            raise planclaude.PlanLimit("resets later")
        return cl.PairVerdicts(pairs=[cl.PairVerdict(pair=int(text), verdict="same")]), {
            "in": 1, "out": 1, "list_price_usd": 0.0}

    monkeypatch.setattr(planclaude, "ask", ask)
    asker = cl.Asker(workers=3)
    got = cl.together(asker, lambda t: asker("sys", t, cl.PairVerdicts).pairs[0].pair, [str(i) for i in range(9)])
    assert got == list(range(9)) and 1 < most[0] <= 3
    assert len((tmp_path / "cuelibrary_cache.jsonl").read_text().splitlines()) == asker.asked == 9
    with pytest.raises(planclaude.PlanLimit):
        asker("sys", "stop", cl.PairVerdicts)
    with pytest.raises(planclaude.PlanLimit):  # nothing new is sent once the limit is known
        asker("sys", "10", cl.PairVerdicts)
    assert sent[-1] == "stop"
    assert asker("sys", "3", cl.PairVerdicts).pairs[0].pair == 3  # an answer already on file still comes back


def test_every_training_row_can_be_traced_to_youtube(tmp_path, monkeypatch):
    from strokebank import cueset

    _bank(tmp_path, monkeypatch, [_judged("v1_0.npz#1.0"), _judged("v2_0.npz#1.0", usable=False)])
    (tmp_path / "pro").mkdir()
    (tmp_path / "pro" / "labels.jsonl").write_text(json.dumps(
        {"video": "p", "sport": "squash", "stroke": "forehand", "player": "A", "skeleton": "p.npz",
         "window_s": [0, 1], "url": "u"}))
    cueset.build()
    rows = cueset._read_jsonl(tmp_path / "cueset.jsonl")
    assert [r["kind"] for r in rows] == ["cue", "pro"]
    assert all(r["derived_from"] == "youtube_poc" and r["product_use"] == "coaching_model_only_no_media" for r in rows)


def test_training_rows_take_the_stills_answer_where_it_is_clear(tmp_path, monkeypatch):
    from strokebank import cueset

    keys = [f"v{i}_0.npz#1.0" for i in range(6)]
    label = ["fault", "fault", "fault", "fix", "fix", "neutral"]
    _bank(tmp_path, monkeypatch, [_judged(k, frames_show=f) for k, f in zip(keys, label)])
    said = {0: "fault", 1: "fix", 2: "cant_tell", 3: "fix"}
    (tmp_path / "judged_blind.jsonl").write_text("\n".join(json.dumps({"key": keys[i], "answer": a})
                                                           for i, a in said.items()))
    cueset.build()
    rows = {r["skeleton"][:2]: r for r in cueset._read_jsonl(tmp_path / "cueset.jsonl")}
    got = {v: (r["body_shows"], r["body_shows_from"], r["body_shows_weight"]) for v, r in sorted(rows.items())}
    assert got == {"v0": ("fault", "stills_and_label", 1.0), "v1": ("fix", "stills", 1.0),
                   "v2": ("fault", "label", 0.5),  # one of the two clear fault labels was right
                   "v3": ("fix", "stills_and_label", 1.0), "v4": ("fix", "label", 1.0), "v5": ("neutral", "label", None)}


# ---------------------------------------------------------------- the learner search
def test_learner_titles_and_children_left_out():
    from strokebank import learners as ln

    for t in ("Fixing a student's backhand", "Reacting to your golf swings", "Tennis lesson with a 3.5 player",
              "20 handicap golf swing fixed", "Squash forehand before and after", "Full tennis lesson"):
        assert ln.LEARNER_TITLE.search(t), t
    for t in ("Fix your forehand in 5 minutes", "Transform your serve", "Federer forehand slow motion"):
        assert not ln.LEARNER_TITLE.search(t), t
    for t in ("Kids tennis lesson", "U12 cricket batting", "11 year old golf swing", "Junior squash session",
              "High school pitcher lesson"):
        assert not ln.for_adults(t), t
    for t in ("70 year old golfer lesson", "My 2 year tennis progress", "Lesson with a 45-year-old beginner"):
        assert ln.for_adults(t), t
    assert sum(len(ln.queries(s)) for s in __import__("strokebank.youtube", fromlist=["x"]).STROKES) >= 200


def _learner_bank(tmp_path, monkeypatch, videos):
    """videos: id -> (title, number of advice moments, who is on screen). Download, pose and Claude are faked."""
    import numpy as np

    from strokebank import cuejudge, learners as ln, youtube as yt

    _bank(tmp_path, monkeypatch, [])
    monkeypatch.setattr(yt, "WORK", tmp_path)
    monkeypatch.setattr(yt, "RAW", tmp_path / "raw")
    (tmp_path / "pose").mkdir()
    (tmp_path / "subs").mkdir()
    yt._write_jsonl(tmp_path / ln.CANDS, [{"id": v, "sport": "squash", "title": t, "url": "u", "channel": "c"}
                                          for v, (t, _, _) in videos.items()])

    def captions(c):
        n = videos[c["id"]][1]
        (tmp_path / "subs" / f"{c['id']}.vtt").write_text("WEBVTT\n\n" + "\n\n".join(
            f"00:{i // 2:02d}:{30 * (i % 2):02d}.000 --> 00:{i // 2:02d}:{30 * (i % 2) + 4:02d}.000\n"
            f"Keep your elbow up number {i}." for i in range(n)))

    def clip(vid, j, w, fps, model, raw_dir=None):
        made.append((vid, j))
        with (tmp_path / "pose" / f"{vid}_{j}.npz").open("wb") as f:
            np.savez(f, world=np.zeros((3, 33, 3)), window=[w.t0, w.t1], moments=w.ks, fps=15.0)
        return True

    def ask(rows, model, effort):
        return ({cuejudge.key_of(r): {k: v for k, v in _judged("x", on_screen=videos[r["video"]][2]).items()
                                      if k not in ("key", "model")} for r in rows},
                {"in": 1, "out": 1, "list_price_usd": 0.0})

    made: list = []
    monkeypatch.setattr(yt, "fetch_captions", captions)
    monkeypatch.setattr(yt, "make_clip", clip)
    monkeypatch.setattr(cuejudge, "judge_batch_plan", ask)
    return made


def _collect(**kw):
    from strokebank import learners as ln

    return ln.collect(**{**dict(target=1000, chunk=60, probe=3, deep=20, model="m", effort="medium", workers=1,
                                fps=15.0, pose_model=None, sleep=lambda s: None), **kw})


def test_learner_search_probes_every_video_and_digs_only_where_a_learner_is_seen(tmp_path, monkeypatch):
    from strokebank import cuejudge, youtube as yt

    made = _learner_bank(tmp_path, monkeypatch, {
        "learn-er_1": ("Lesson with a club player", 40, "student"), "coach1": ("Lesson tips", 40, "coach_demo"),
        "kid1": ("Kids lesson with a coach", 40, "student"), "quiet1": ("Lesson with an amateur", 0, "student")})
    assert _collect() == 0
    assert sum(v == "coach1" for v, _ in made) == 3
    deep = [j for v, j in made if v == "learn-er_1"]
    assert len(set(deep)) == len(deep) == 40  # always the learner, so twice the usual depth: here the whole video
    assert not any(v in ("kid1", "quiet1") for v, _ in made)
    from strokebank import learners as ln
    assert ln.hits(cuejudge.best_judgements()) == len(deep)

    n = len(made)
    assert _collect() == 0 and len(made) == n  # a second run finds nothing left to do
    yt.labels()  # the main job's labels step picks the learner clips up
    rows = yt._read_jsonl(tmp_path / "labels.jsonl")
    assert len(rows) == n and {r["lane"] for r in rows} == {"learner"}
    assert all(r["derived_from"] == "youtube_poc" for r in rows)


def test_learner_digging_goes_outwards_from_where_the_learner_was():
    from strokebank import learners as ln

    def js(**at):
        return [{"window": int(k[1:]), "on_screen": v} for k, v in at.items()]

    probe = js(w5="coach_demo", w20="student", w35="several_people")
    assert ln.dig(40, probe, 20, {5, 20, 35, 21}) == [19, 18, 22, 17, 23, 16]
    assert ln.dig(40, probe, 4, set()) == [19]  # room for one more
    assert len(ln.dig(40, js(**{f"w{i}": "student" for i in range(20)}), 20, set())) == 6  # paying off: keep going
    assert ln.dig(40, js(**{f"w{i}": "coach_demo" for i in range(19)}, w19="student"), 20, set()) == []
    assert not ln.has_learner(js(w1="several_people", w2="several_people"))


def test_learner_search_stops_at_the_target(tmp_path, monkeypatch):
    made = _learner_bank(tmp_path, monkeypatch, {f"v{i}": ("Lesson with an amateur", 40, "student") for i in range(9)})
    assert _collect(target=10, chunk=12) == 0
    assert len(made) == 12


def test_learner_search_waits_when_youtube_says_slow_down_and_gives_up_politely(tmp_path, monkeypatch):
    from strokebank import youtube as yt

    _learner_bank(tmp_path, monkeypatch, {"v1": ("Lesson with an amateur", 40, "student")})
    monkeypatch.setattr(yt, "make_clip", lambda *a, **k: (_ for _ in ()).throw(yt.Blocked("HTTP Error 429")))
    waits: list = []
    assert _collect(sleep=waits.append) == 4
    assert waits == [3600, 7200, 14400, 28800]
    drops: list = []

    def flaky(*a, **k):
        drops.append(1)
        if len(drops) < 40:
            raise yt.Offline("Connection reset by peer")
        return False

    monkeypatch.setattr(yt, "make_clip", flaky)
    waits.clear()
    assert _collect(sleep=waits.append) == 0 and waits == [300] * 39
    failed = yt._read_jsonl(tmp_path / "learner_failed.jsonl")
    assert len(failed) == 3 and len(drops) == 39 + 6  # the drops are not the videos' fault; two real failures are


def test_a_bad_night_does_not_mark_videos_as_captionless(tmp_path, monkeypatch):
    from strokebank import youtube as yt

    monkeypatch.setattr(yt, "WORK", tmp_path)
    yt._write_jsonl(tmp_path / "candidates.jsonl", [{"id": v, "url": v} for v in ("a", "b", "c")])
    said = ["ERROR: Connection reset by peer", "ERROR: Sign in to confirm you\u2019re not a bot. Use --cookies",
            "", "ERROR: [youtube] b: Private video", "HTTP Error 429: Too Many Requests"]

    def run(cmd, **k):
        assert "cookies" not in " ".join(cmd)
        return type("R", (), {"stderr": said.pop(0) if said else "", "stdout": "", "returncode": 1})()

    monkeypatch.setattr(yt.subprocess, "run", run)
    waits: list = []
    assert yt.subs(None, sleep=waits.append) == 0
    assert waits == [300, 3600, 3600] and {p.name for p in (tmp_path / "subs").iterdir()} == {"a.none", "b.none", "c.none"}


def test_one_caption_track_is_asked_for_and_never_a_machine_translation(tmp_path, monkeypatch):
    from strokebank import youtube as yt

    def track(q):
        return [{"ext": "vtt", "url": f"https://x/{q}"}]

    heard = {"en-orig": track("lang=en"), "en": track("lang=en"), "fr": track("lang=en&tlang=fr")}
    assert yt.one_track({"subtitles": {"de": track(""), "en-GB": track("")}, "automatic_captions": heard}) == "en-GB"
    assert yt.one_track({"subtitles": {}, "automatic_captions": heard}) == "en-orig"
    spanish = {"automatic_captions": {"es-orig": track("lang=es"), "en": track("lang=es&tlang=en")}}
    assert yt.one_track(spanish) == yt.one_track({}) == ""

    monkeypatch.setattr(yt, "WORK", tmp_path)
    pages, asked = {"a": {"automatic_captions": heard, "webpage_url": "u"}, "b": spanish}, []

    def run(cmd, **k):
        asked.append(cmd)
        out = ""
        if "-J" in cmd:
            out = json.dumps(pages[cmd[-1]])
        else:  # the page is not asked for again if the track fails
            assert "webpage_url" not in json.loads(open(cmd[cmd.index("--load-info-json") + 1]).read())
            assert cmd[cmd.index("--sub-langs") + 1] == "en-orig"
            (tmp_path / "subs" / "a.en-orig.vtt").write_text("WEBVTT")
        return type("R", (), {"stderr": "", "stdout": out, "returncode": 0})()

    monkeypatch.setattr(yt.subprocess, "run", run)
    assert yt.fetch_captions({"id": "a", "url": "a"}) and not yt.fetch_captions({"id": "b", "url": "b"})
    assert len(asked) == 3 and {p.name for p in (tmp_path / "subs").iterdir()} == {"a.vtt", "b.none"}
    assert "translation" in (tmp_path / "subs" / "b.none").read_text()


def test_learner_search_survives_the_plan_limit_and_a_silent_answer(tmp_path, monkeypatch):
    from strokebank import cuejudge
    from strokebank.planclaude import PlanLimit

    made = _learner_bank(tmp_path, monkeypatch, {"v1": ("Lesson with an amateur", 40, "student")})
    ask, calls = cuejudge.judge_batch_plan, []

    def limited(rows, model, effort):
        calls.append(1)
        if len(calls) <= 2:
            raise PlanLimit("resets later")
        return ask(rows, model, effort)

    waits: list = []
    monkeypatch.setattr(cuejudge, "judge_batch_plan", limited)
    assert _collect(sleep=waits.append) == 0
    assert waits == [1800] and len(made) >= 20
    monkeypatch.setattr(cuejudge, "judge_batch_plan", lambda *a: ({}, {"in": 0, "out": 0, "list_price_usd": 0.0}))
    (tmp_path / "judged_opus.jsonl").unlink()
    assert _collect() == 0  # Claude never answers: let go after three tries, no endless loop


# ---------------------------------------------------------------- the blind fault-or-fix check
def _blind_bank(tmp_path, monkeypatch, n=20):
    from strokebank import blind, cuejudge

    judged = [_judged(f"v{i}_0.npz#1.0", frames_show="fault" if i % 4 == 0 else "fix",
                      on_screen="student" if i >= n - 2 else "coach_demo") for i in range(n)]
    labels = _bank(tmp_path, monkeypatch, judged)
    (tmp_path / "frames").mkdir()
    for r in labels:
        r["frames"], r["title"] = [f"{r['video']}_{q}.jpg" for q in range(4)], "SECRET TITLE"
        for f in r["frames"]:
            (tmp_path / "frames" / f).write_bytes(f.encode())
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    return blind, cuejudge


def test_blind_question_carries_no_words_about_the_clip_and_flips_a_fair_coin(tmp_path, monkeypatch):
    blind, _ = _blind_bank(tmp_path, monkeypatch)
    rows = [{**r, "key": k, "fault_looks": "At contact the elbow is on the ribs", "fix_looks": "At contact the elbow is clear"}
            for k, r in blind.pool().items()]
    text = " ".join(b["text"] for b in blind.look_content(rows) if b["type"] == "text")
    for word in ("SECRET", "late preparation", "Get the racket back", "Forehand", "squash", "fault", "fix", "coach"):
        assert word.lower() not in text.lower(), word
    flips = [blind.swapped(f"v{i}_0.npz#1.0") for i in range(400)]
    assert 150 < sum(flips) < 250
    for k in ("v1_0.npz#1.0", "v2_0.npz#1.0", "v3_0.npz#1.0", "v4_0.npz#1.0"):
        first = "fix" if blind.swapped(k) else "fault"
        assert blind.as_label(k, "A") == first and blind.as_label(k, "B") != first
        assert blind.as_label(k, "neither") == "neither"


def test_blind_run_balances_tops_up_and_resumes(tmp_path, monkeypatch, capsys):
    from strokebank.planclaude import PlanLimit

    blind, cuejudge = _blind_bank(tmp_path, monkeypatch, n=40)
    asked = []

    def ask(content, out, system, model, effort):
        use = {"in": 1, "out": 1, "list_price_usd": 0.0}
        if out is blind.Pairs:
            lines = content.split("\n")
            asked.append(len(lines))
            words = ["elbow on the ribs", "elbow clear of the ribs"]
            return blind.Pairs(pairs=[blind.Pair(item=i, visible=i % 5 != 0, fault_looks=words[0] if i % 7 else
                                                 "elbow too low", fix_looks=words[1]) for i in range(len(lines))]), use
        if limited:
            raise PlanLimit("later")
        n = sum(b["type"] == "text" for b in content) - 1
        return blind.Looks(clips=[blind.Look(clip=i, seen="x", answer="A", sure="low", marked=False)
                                  for i in range(n)]), use

    limited = [1]
    monkeypatch.setattr(blind, "ask", ask)
    assert blind.run(12, "m", "low", 1, control=False) == 3
    limited.clear()
    before = len(asked)
    assert blind.run(12, "m", "low", 1, control=False) == 0
    rows, pairs = blind.pool(), {p["key"]: p for p in cuejudge._read_jsonl(tmp_path / blind.PAIRS)}
    ok = [k for k, p in pairs.items() if p["ok"] and rows[k]["group"] == "comparison"]
    assert sum(rows[k]["frames_show"] == "fix" for k in ok) >= 6
    assert any(p["why_not"] == "gives it away" for p in pairs.values())
    got = cuejudge._read_jsonl(tmp_path / blind.OUT)
    assert {r["key"] for r in got} == {k for k, p in pairs.items() if p["ok"]}
    assert {r["answer"] for r in got} <= {"fault", "fix"} and all(r["derived_from"] == "youtube_poc" for r in got)
    assert blind.run(12, "m", "low", 1, control=True) == 0
    control = cuejudge._read_jsonl(tmp_path / blind.CONTROL)
    assert {r["key"] for r in control} == set(ok)
    assert blind.main(["run", "--all", "--workers", "1"]) == 0
    assert {p["key"] for p in cuejudge._read_jsonl(tmp_path / blind.PAIRS)} == set(blind.pool())
    assert "control, wrong stills" in capsys.readouterr().out and len(asked) >= before
    assert cuejudge._read_jsonl(tmp_path / "judged.jsonl")[0]["cue"] == "Get the racket back early"  # nothing else changed


def test_blind_control_never_shows_the_clips_own_stills_and_kappa_is_zero_for_a_constant():
    from strokebank import blind

    rows = [{"key": f"k{i}", "video": f"v{i // 2}", "sport": "golf" if i < 6 else "squash", "stroke": "drive",
             "frames": [f"v{i // 2}_{i}.jpg"]} for i in range(12)]
    for r in blind.with_other_stills(rows):
        assert not r["frames"][0].startswith(r["video"] + "_")
    assert blind.kappa([("fault", "fix"), ("fix", "fix")] * 10) == 0.0
    assert blind.kappa([("fault", "fault"), ("fix", "fix")] * 10) == 1.0


# ---------------------------------------------------------------- moving the data to a cloud machine
def test_cloudsync_packs_needed_stills_first_checks_parts_and_keeps_answers_made_here(tmp_path, monkeypatch, capsys):
    from strokebank import cloudsync, cuejudge

    mac, packs, cloud = tmp_path / "mac", tmp_path / "packs", tmp_path / "cloud"
    (mac / "frames").mkdir(parents=True)
    judged = [_judged(f"v{i}_0.npz#1.0", usable=i != 4, frames_show="neutral") for i in range(5)]
    plan = [_judged("v0_0.npz#1.0", frames_show="fix", on_screen="student"),
            _judged("v1_0.npz#1.0", frames_show="unclear")]
    labels = _bank(mac, monkeypatch, judged, plan=plan)
    for r in labels:
        r["frames"] = [f"{r['video']}_0_{q}.jpg" for q in range(4)]
        for f in r["frames"]:
            (mac / "frames" / f).write_bytes(f.encode())
    (mac / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    (mac / "judged.jsonl").write_text("\n".join(json.dumps(j) for j in judged if j["key"] != "v3_0.npz#1.0"))
    for f, text in (("subs/v0.vtt", "WEBVTT"), ("subs/v9.none", ""), ("pro/labels.jsonl", '{"player": "A"}')):
        (mac / f).parent.mkdir(exist_ok=True)
        (mac / f).write_text(text)
    want = {t: sorted({f[:2] for f in fs}) for t, fs in cloudsync.wanted(mac).items()}
    assert want == {1: ["v0"], 4: ["v2"], 5: ["v3"], 6: ["v4"], 7: ["v1"]}  # v1 is judged: last

    monkeypatch.setattr(cloudsync, "PART", 5000)
    assert cloudsync.pack(mac, packs) == 0
    parts = sorted(p.name for p in packs.glob("stills_*.tar"))
    assert parts[0].endswith("_p1.tar") and parts[-1].endswith("_p7.tar")
    assert not list(packs.glob("captions_*"))  # one new video waits for more to fill the part
    monkeypatch.setattr(cloudsync, "HOLD_S", 0)
    cloudsync.pack(mac, packs)
    assert sorted(p.name for p in packs.glob("stills_*.tar")) == parts  # nothing packed twice
    assert [p.name for p in packs.glob("captions_*")] == ["captions_0000.tar.gz"]

    cloud.mkdir()
    here = _judged("v2_0.npz#1.0", cue="Judged in the cloud")
    (cloud / "judged_opus.jsonl").write_text(json.dumps(here))  # no newline at the end: a write that was cut short
    late = packs / next(p for p in parts if p.endswith("_p6.tar"))
    held = late.read_bytes()
    late.unlink()
    broken = packs / parts[0]
    good = broken.read_bytes()
    broken.write_bytes(good[:-1] + b"x")
    assert cloudsync.unpack(packs, cloud) == 1
    out = capsys.readouterr().out
    assert "1 parts not here yet" in out and f"BROKEN, copy again: {parts[0]}" in out
    for m in ("WORK", "PLAN_OUT", "OUT"):
        monkeypatch.setattr(cuejudge, m, cloud / {"WORK": "", "PLAN_OUT": "judged_opus.jsonl", "OUT": "judged.jsonl"}[m])
    # v4's stills are not here, so it waits instead of being judged without them
    assert [r["video"] for r in cuejudge.plan_todo(cuejudge._read_jsonl(cloud / "labels.jsonl"))] == ["v3"]
    broken.write_bytes(good)
    late.write_bytes(held)
    assert cloudsync.unpack(packs, cloud) == 0
    assert {p.name for p in (cloud / "frames").iterdir()} == {f for r in labels for f in r["frames"]}
    assert [p.name for p in (cloud / "subs").iterdir()] == ["v0.vtt"]
    assert (cloud / "pro" / "labels.jsonl").read_text() == '{"player": "A"}'
    rows = {r["key"]: r for r in cuejudge._read_jsonl(cloud / "judged_opus.jsonl")}
    assert len(rows) == 3 and rows["v2_0.npz#1.0"]["cue"] == "Judged in the cloud"


# ---------------------------------------------------------------- before-and-after pairs from one video
def _pair_bank(tmp_path, monkeypatch, shown):
    """shown: {video: [(frames_show, body_part, stroke), ...]}, one clip each, ten seconds apart."""
    from strokebank import cuejudge

    judged, labels = [], []
    for v, clips in shown.items():
        for i, (show, part, stroke) in enumerate(clips):
            judged.append(_judged(f"{v}_{i}.npz#{i * 10.0}", frames_show=show, body_part=part, stroke=stroke,
                                  fault="Elbow tucked in", cue="Reach the elbow away"))
            stills = [f"{v}_{i}_{q}.jpg" for q in range(4)]
            labels.append({"skeleton": f"{v}_{i}.npz", "advice_t": [i * 10.0, i * 10.0 + 2], "video": v, "frames": stills,
                           "window_s": [i * 10.0, i * 10.0 + 8], "sport": "squash", "advice": "SECRET CAPTION", "title": "SECRET TITLE"})
            (tmp_path / "frames").mkdir(exist_ok=True)
            for f in stills:
                (tmp_path / "frames" / f).write_bytes(f.encode())
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    (tmp_path / "judged.jsonl").write_text("\n".join(map(json.dumps, judged)))
    monkeypatch.setattr(cuejudge, "WORK", tmp_path)
    monkeypatch.setattr(cuejudge, "OUT", tmp_path / "judged.jsonl")
    monkeypatch.setattr(cuejudge, "PLAN_OUT", tmp_path / "judged_opus.jsonl")


def test_tweak_pairs_need_one_video_one_stroke_and_the_same_body_part(tmp_path, monkeypatch):
    from strokebank import tweakpairs as tp

    drive = "forehand drive"
    _pair_bank(tmp_path, monkeypatch, {
        "a": [("fault", "front knee", drive), ("fix", "elbow", drive), ("fix", "knees", drive), ("fix", "knee", drive)],
        "b": [("fault", "elbow", drive), ("fix", "elbow", "backhand drive")],
        "c": [("fix", "elbow", drive), ("fix", "hitting elbow", drive)]})
    assert [p["key"] for p in tp.candidates(3)] == ["a_0.npz#0.0|a_2.npz#20.0"]  # the closest fix, each clip once
    assert [p["video"] for p in tp.same_label_pairs(9)] == ["a", "c"]
    p = {**tp.candidates(3)[0], "fault_looks": "the knee is straight", "fix_looks": "the knee is bent"}
    said = " ".join(b["text"] for b in tp.content([p]) if b["type"] == "text")
    assert "SECRET" not in said and "fault" not in said and "fix" not in said and "Reach" not in said


def test_tweak_answers_are_read_back_through_both_coin_flips():
    from strokebank import tweakpairs as tp

    flips = {tp.flips(f"k{i}") for i in range(60)}
    assert len(flips) == 4
    for key in (f"k{i}" for i in range(60)):
        after_first, fix_is_a = tp.flips(key)
        fix, fault = ("A", "B") if fix_is_a else ("B", "A")
        truth = (fix, fault) if after_first else (fault, fix)
        assert tp.read(key, f"1={truth[0]} 2={truth[1]}") == "as_labelled"
        assert tp.read(key, f"1={truth[1]} 2={truth[0]}") == "reversed"
        assert tp.read(key, f"both {fix}") == "both_fix" and tp.read(key, f"both {fault}") == "both_fault"
        assert tp.read(key, "cant_tell") == "cant_tell"


def test_tweak_run_verifies_only_one_person_one_stroke_and_resumes(tmp_path, monkeypatch, capsys):
    from strokebank import blind, cuejudge
    from strokebank import tweakpairs as tp
    from strokebank.planclaude import PlanLimit

    clips = [("fault", "elbow", "forehand drive"), ("fix", "elbow", "forehand drive")]
    _pair_bank(tmp_path, monkeypatch, {f"v{i}": clips for i in range(12)})
    use, looks = {"in": 1, "out": 1, "list_price_usd": 0.0}, []

    def write(content, out, system, model, effort):
        n = content.count("Coach asks")
        return blind.Pairs(pairs=[blind.Pair(item=i, visible=i != 0, fault_looks="the elbow is on the ribs",
                                             fix_looks="the elbow is off the ribs") for i in range(n)]), use

    def look(content, out, system, model, effort):
        looks.append(1)
        if len(looks) == 2:
            raise PlanLimit("later")
        n = sum(b["type"] == "text" and b["text"].startswith("--- pair") for b in content)
        return tp.Comparisons(pairs=[tp.Compared(pair=i, seen="x", same_person="no" if i == 0 else "yes",
                                                 same_stroke="yes", answer="1=A 2=B", marked=False)
                                     for i in range(n)]), use

    monkeypatch.setattr(blind, "ask", write)
    monkeypatch.setattr(tp, "ask", look)
    argv = ["run", "--workers", "1", "--model", "m"]
    assert tp.main(argv) == 3 and tp.main(argv) == 0
    rows = cuejudge._read_jsonl(tmp_path / tp.OUT)
    assert len(rows) == 11 and len({r["key"] for r in rows}) == 11  # one could not be seen in stills
    assert all(r["product_use"] == "coaching_model_only_no_media" and not r["commercial_ok"] for r in rows)
    for r in rows:
        assert r["verified"] == (r["shows"] == "as_labelled" and r["same_person"] == "yes")
    assert sum(r["same_person"] == "no" for r in rows) == 3
    assert "verified" in capsys.readouterr().out


# ---------------------------------------------------------------- the fault and the fix inside one clip
def test_inside_pairs_need_one_person_and_both_descriptions(tmp_path, monkeypatch, capsys):
    from strokebank import blind, cuejudge
    from strokebank import insidepairs as ip

    both = [("both_side_by_side", "elbow", "forehand drive")]
    _pair_bank(tmp_path, monkeypatch, {f"v{i}": both for i in range(8)} | {"w": [("fix", "elbow", "forehand drive")]})
    use = {"in": 1, "out": 1, "list_price_usd": 0.0}
    rows = ip.candidates()
    assert len(rows) == 8 and {ip.fix_is_a(f"k{i}") for i in range(20)} == {True, False}
    assert ip.still_times({"window_s": [10.0, 18.0], "frames": ["x_0.jpg", "x_3.jpg"]}) == [11.0, 17.0]

    monkeypatch.setattr(blind, "ask", lambda content, *a: (blind.Pairs(pairs=[
        blind.Pair(item=i, visible=True, fault_looks="the elbow is on the ribs", fix_looks="the elbow is off the ribs")
        for i in range(content.count("Coach asks"))]), use))
    asked = []

    def look(content, *a):
        said = " ".join(b["text"] for b in content if b["type"] == "text")
        asked.append(said)
        n = said.count("--- clip")
        first = ["A", "cant_tell", "neither", "B"]
        return ip.Splits(clips=[ip.Split(
            clip=i, seen="x", people="two_in_one_picture" if i == 0 else "one", marked=False,
            stills=first if i != 1 else ["A", "A", "cant_tell", "cant_tell"]) for i in range(n)]), use

    monkeypatch.setattr(ip, "ask", look)
    assert ip.main(["run", "--workers", "1"]) == 0 and ip.main(["run", "--workers", "1"]) == 0
    assert len(asked) == 2 and "SECRET" not in " ".join(asked) and "fault" not in " ".join(asked)
    got = cuejudge._read_jsonl(tmp_path / ip.OUT)
    assert len(got) == 8 and all(r["product_use"] == "coaching_model_only_no_media" for r in got)
    for r in got:
        assert r["verified"] == (r["people"] == "one" and {"fault", "fix"} <= set(r["stills_say"]))
    assert sum(r["verified"] for r in got) == 4  # two bodies in one picture, or only one side seen, do not count
    by = {r["key"]: r["frames"] for r in rows}
    assert all(c["frames"] == o["frames"] != by[c["key"]] and c["video"] != o["video"] for c, o in ip.others(rows))
    assert "fault first" in capsys.readouterr().out


# ---------------------------------------------------------------- the short list a coach picks from
def test_regroove_entries_fit_the_page_and_keep_their_ids(tmp_path, monkeypatch):
    from strokebank import cuelibrary as cl
    from strokebank import regroove as rg

    monkeypatch.setattr(cl, "WORK", tmp_path)
    monkeypatch.setattr(cl, "APPROVALS", tmp_path / "none.json")
    monkeypatch.setattr(rg, "CHECKED", tmp_path / "checked.json")

    def library(cards):  # (id, fix, coaches, cues)
        doc = {"schema": cl.SCHEMA, "cards": [{
            "id": i, "sport": "squash", "stroke": "drive", "fault": "f", "fix": fix, "scope": "shot_specific",
            "applies_to": "drive", "conditions": "", "phase": "contact", "disagreement": "",
            "support": {"channels": n, "videos": n}} for i, fix, n, _ in cards]}
        for f in ("cuelibrary.json", "cuelibrary_all.json"):
            (tmp_path / f).write_text(json.dumps(doc))
        (tmp_path / "cuelibrary_members.json").write_text(json.dumps({i: cues for i, *_, cues in cards}))
        monkeypatch.setattr(cl, "cue_rows", lambda: [
            {"key": k, "channel": f"ch{k}", "video": k, "applies_to": "drive", "fault": "other", "sport": sport,
             "cue": "near miss" if k == "3" else f"{fix} racket"}
            for sport in ("squash", "tennis") for _, fix, _, cues in cards for k in cues])

    asked, looks, bodies = [], [], []

    def objects(line, turn):
        return ""

    def ask(system, text, out):
        if out is rg.Clashes:
            n = text.count("\n")
            return rg.Clashes(clashes=[rg.Clash(a=0, b=1, a_when="near the wall", b_when="mid court"),
                                       rg.Clash(a=1, b=2, a_when="", b_when="")] if n > 2 else [])
        if out is rg.Apart:  # every fault here is "Late racket"; see the next test
            return rg.Apart(entries=[])
        if out is rg.Looks:
            looks.append(text)
            return rg.Looks(entries=[rg.Look(entry=int(line.split(" | ")[0]), why="no",
                                             verdict=objects(line, len(looks)) or "good")
                                     for line in text.splitlines()[1:]])
        if out is rg.Backings:
            return rg.Backings(entries=[rg.Backing(entry=i, same=[
                int(x.split(":")[0]) for x in part.splitlines()[1:]
                if f"] {part.splitlines()[0].split(' | ')[4]} racket" in x]) for i, part in enumerate(
                    text.split("\n\n")[1:])])
        if out is rg.Bodies:  # the two readings agree on the knee only
            bodies.append(text)
            other = rg.Moves(number="lean", way="more" if len(bodies) % 2 else "less")
            return rg.Bodies(entries=[rg.Body(entry=0, moves=[rg.Moves(number="knee", way="more"), other]),
                                      rg.Body(entry=99, moves=[other])])
        asked.append(text)
        again = "did not fit" in text
        rows = []
        for line in text.split("\n\n")[0].splitlines()[1:]:
            i, fix = int(line.split()[1]), line.split("| do: ")[1].split(" |")[0]
            rows.append(rg.Entry(card=i, keep=fix != "vague", fault="Late racket", shots=["straight-drive"], words=[],
                                 side="either", when="", tag="racket up",
                                 cue=fix if again or fix != "long" else "Bend your left knee " * 6))
        return rg.Entries(entries=rows)

    library([("aa", "early", 5, ["1", "2", "3"]), ("bb", "long", 3, ["4", "5"]), ("cc", "low", 2, ["6"]),
             ("dd", "vague", 2, ["7"]), ("ee", "early", 1, ["8"])])
    assert rg.make(["squash"], 30, tmp_path / "out", ask) == 0
    assert len(asked) == 2 and "left or right" in asked[1] and "at most 90" in asked[1]
    doc = json.loads((tmp_path / "out" / "squash.json").read_text())
    got = [(c["id"], c["cue"], c["when"], c["coaches"]) for c in doc["cards"]]
    # vague and one-coach cards are out; of two that cannot be told apart the one with fewer coaches goes; coaches are
    # the channels that teach exactly this: not the near miss on its own card, but the same cue on another card
    assert got == [("sq-racket-up-1", "early", "near the wall", 3), ("sq-racket-up-2", "long", "mid court", 2)]
    assert set(doc["cards"][0]) == {"id", "fault", "shots", "words", "side", "cue", "when", "drill", "drill_id", "body",
                                    "coaches", "checked"}
    assert [c["body"] for c in doc["cards"]] == [[{"number": "knee", "way": "more"}], []]
    assert json.loads((tmp_path / rg.BACKING).read_text()) == {"sq-racket-up-1": ["1", "2", "8"],
                                                               "sq-racket-up-2": ["4", "5"]}

    # the drill: the first linked one that fits the page, for entries whose card has one
    drill = {"sport": "squash", "short": "Drive ten into the box.", "dose_said": [{"dose": "ten", "channels": 1}]}
    (tmp_path / "drillbook_all.json").write_text(json.dumps({"cards": [
        {**drill, "id": "d1", "page_ok": False, "support": {"channels": 1, "videos": 1}},
        {**drill, "id": "d2", "page_ok": True, "support": {"channels": 3, "videos": 9}},
        {**drill, "id": "d3", "sport": "golf", "support": {"channels": 3, "videos": 9}},
        {**drill, "id": "d4", "page_ok": False, "steps": "Pause the video.", "support": {"channels": 3, "videos": 9}},
        {**drill, "id": "d5", "page_ok": True, "fixes": ["clip it"], "support": {"channels": 3, "videos": 9}}]}))
    (tmp_path / "cue_drills.json").write_text(json.dumps({"aa": ["gone", "d1", "d2"], "bb": ["d1"]}))
    assert rg.main(["drills", "--out", str(tmp_path / "out")]) == 0
    doc = json.loads((tmp_path / "out" / "squash.json").read_text())
    assert [(c["drill"], c["drill_id"]) for c in doc["cards"]] == [("Drive ten into the box.", "d2"), ("", "")]
    first, second = (c["id"] for c in doc["cards"])
    book = json.loads((tmp_path / "out" / "drills-squash.json").read_text())["drills"]
    assert [(d["id"], d["coaches"], d["cues"], d["doses"]) for d in book] == [
        ("d2", 3, [first], ["ten"]), ("d1", 1, [first, second], ["ten"])]
    assert "videos" not in str(book) and "support" not in book[0]

    # a rebuild: new wording and new card ids, the same cues behind them, and one new card
    library([("zz", "new", 9, ["9", "12", "13", "14"]), ("b2", "longer", 4, ["4", "5", "10"]),
             ("a2", "earlier", 2, ["1", "2"]), ("c2", "one coach", 2, ["15"])])
    monkeypatch.setattr(rg, "settle_clashes", lambda rows, sport, ask: rows)
    rg.make(["squash"], 30, tmp_path / "out", ask)
    doc = json.loads((tmp_path / "out" / "squash.json").read_text())
    assert [(c["id"], c["cue"]) for c in doc["cards"]] == [
        ("sq-racket-up-3", "new"), ("sq-racket-up-2", "longer"), ("sq-racket-up-1", "earlier")]
    assert "youtube" not in json.dumps(doc).lower()

    def objects(line, turn):  # one reading finds "new" unclear, both find "longer" unclear, one calls "earlier" wrong
        if "earlier" in line:
            return "wrong" if turn % 2 else ""
        return "unclear" if "longer" in line or ("new" in line and turn % 2) else ""

    looks.clear()
    rg.make(["squash"], 30, tmp_path / "out", ask)
    assert [c["cue"] for c in json.loads((tmp_path / "out" / "squash.json").read_text())["cards"]] == ["new"]
    doubts = json.loads((tmp_path / "regroove_doubts.json").read_text())["squash"]
    assert [(d["cue"], d["left_out"], len(d["doubts"])) for d in doubts] == [
        ("new", False, 1), ("longer", True, 2), ("earlier", True, 1)]

    # a person's answer beats both readings, in exactly the words they approved, and lasts through rebuilds
    entry = {"fault": "Slow start", "shots": ["drop"], "side": "either", "cue": "longer", "when": "", "drill": "x"}
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps([
        {"id": "sq-racket-up-2", "verdict": "changed", "words": " Racket up sooner ", "entry": entry},
        {"id": "sq-racket-up-3", "verdict": "wrong", "words": "", "entry": entry}]))
    assert rg.main(["checked", str(answers), "--by", "A Person"]) == 0
    looks.clear()
    rg.make(["squash"], 30, tmp_path / "out", ask)
    got = json.loads((tmp_path / "out" / "squash.json").read_text())["cards"]
    assert [(c["id"], c["cue"], c["fault"], c["shots"], c["checked"]) for c in got] == [
        ("sq-racket-up-2", "Racket up sooner", "Slow start", ["drop"], True)]

    # a rebuild that spreads the cues over other cards: the approved cue stays, the wrong one does not come back
    wrong = json.loads((tmp_path / "regroove_ids.json").read_text())["sq-racket-up-3"]["cues"]
    library([("n1", "fresh", 3, ["50", "51", "52"]), ("n2", "again", 9, [wrong[0], "60", "61"])])
    rg.make(["squash"], 30, tmp_path / "out", ask)
    got = json.loads((tmp_path / "out" / "squash.json").read_text())["cards"]
    assert {(c["cue"], c["checked"]) for c in got} == {("fresh", False), ("Racket up sooner", True)}
    assert "n1" in json.loads((tmp_path / "regroove_from.json").read_text()).values()
    answers.write_text(json.dumps([{"id": "sq-nobody-1", "verdict": "approved", "words": "", "entry": entry}]))
    assert rg.main(["checked", str(answers), "--by", "A Person"]) == 1


def test_one_shot_has_one_name():
    from strokebank import regroove as rg

    rows = [{"shots": s, "words": ["w"], "checked": c} for s, c in (
        (["chip shot"], False), (["chip", "pitch"], False), (["chip"], False), (["chip shot"], True), (["full swing"], False),
        (["chip", "chip shot"], False))]
    assert [(r["shots"], r["words"]) for r in rg.one_name(rows)] == [
        (["chip"], ["w", "chip shot"]), (["chip", "pitch"], ["w"]), (["chip"], ["w"]), (["chip shot"], ["w"]),
        (["full swing"], ["w"]), (["chip"], ["w", "chip shot"])]


def test_no_two_entries_show_a_coach_the_same_fault():
    from strokebank import regroove as rg

    rows = [{"id": i, "shots": ["drop"], "fault": f, "cue": i, "when": "", "coaches": n} for i, f, n in (
        ("ok", "Too tense", 9), ("a", "Racket up too late", 3), ("b", "racket up too  late", 5), ("c", "Racket up too late", 2),
        ("d", "Racket up too late", 8), ("p", "Racket up too late", 0))]
    texts = []

    def ask(system, text, out):
        texts.append(text)
        if len(texts) > 1:
            return out(entries=[rg.Told(entry=1, fault="Still low at the bounce", same_as=-1)])
        assert "ok" not in text and "5 | fixed" in text and "1 | free" in text
        return out(entries=[
            rg.Told(entry=0, fault="not asked", same_as=-1), rg.Told(entry=1, fault="Left arm late", same_as=-1),
            rg.Told(entry=2, fault="Racket still low at the bounce", same_as=-1), rg.Told(entry=3, fault="x", same_as=5),
            rg.Told(entry=4, fault="Drop: racket late " * 5, same_as=2), rg.Told(entry=5, fault="new", same_as=-1)])

    got = rg.tell_apart(rows, "squash", {"p"}, ask)
    # c says what a person approved, b and d are one piece of advice: the one more coaches teach stays
    assert [(r["id"], r["fault"]) for r in got] == [
        ("ok", "Too tense"), ("a", "Still low at the bounce"), ("d", "Racket up too late"), ("p", "Racket up too late")]
    assert len(texts) == rg.TRIES and rows[1]["fault"] == "Racket up too late"


# ---------------------------------------------------------------- searching again without asking twice
def test_search_skips_what_was_asked_and_stops_when_told_to_slow_down(tmp_path, monkeypatch):
    from strokebank import youtube as yt

    monkeypatch.setattr(yt, "WORK", tmp_path)
    monkeypatch.setattr(yt, "QUERIES", {"squash": ["old", "empty", "new", "blocked", "never"], "padel": ["lob"]})
    yt._write_jsonl(tmp_path / "candidates.jsonl", [{"id": "a", "sport": "squash", "query": "old"}])
    yt._write_jsonl(tmp_path / yt.SEARCHES, [{"query": "empty", "sport": "squash", "new": 0}])
    asked = []

    def run(cmd, **_):
        q = cmd[-1].split(":", 1)[1]
        asked.append(q)
        out = "\n".join(json.dumps({"id": i, "duration": 100, "title": "t", "channel": "c"}) for i in ("a", f"v{q}"))
        return subprocess.CompletedProcess(cmd, 0, "" if q == "blocked" else out,
                                           "ERROR: confirm you're not a bot" if q == "blocked" else "")

    monkeypatch.setattr(yt.subprocess, "run", run)
    assert yt.main(["search", "--sports", "squash"]) == 4
    assert asked == ["new", "blocked"]  # what found something, or nothing, before is not asked again
    assert yt.main(["search", "--sports", "padel"]) == 0
    assert [(r["id"], r["sport"]) for r in yt._read_jsonl(tmp_path / "candidates.jsonl")] == [
        ("a", "squash"), ("vnew", "squash"), ("vlob", "padel")]

    fetched = []
    monkeypatch.setattr(yt, "fetch_captions", lambda c: fetched.append(c["id"]))
    yt.main(["subs", "--sports", "padel", "squash", "--limit", "2"])
    assert fetched == ["vlob", "a"]


# ---------------------------------------------------------------- many questions about one clip
def test_many_questions_come_from_other_channels_and_the_repeat_turns_them_round(tmp_path, monkeypatch):
    from strokebank import blind, cuejudge
    from strokebank import manyasks as ma

    monkeypatch.setattr(cuejudge, "WORK", tmp_path)
    parts = ["elbow", "wrist", "head", "elbow", "hips"]
    rows = {f"v{i}_0.npz#1.0": {
        "key": f"v{i}_0.npz#1.0", "video": f"v{i}", "channel": f"c{i // 2}", "skeleton": f"v{i}_0.npz", "sport": "squash",
        "stroke": "drive", "family": "drive", "body_part": p, "phase": "contact", "on_screen": "coach_demo",
        "frames": [f"v{i}_0_0.jpg", f"v{i}_0_2.jpg"], "window_s": [0.0, 8.0]} for i, p in enumerate(parts)}
    rows["v0_0.npz#4.0"] = {**rows["v0_0.npz#1.0"], "key": "v0_0.npz#4.0"}  # a second cue over the same clip
    rows["v9_0.npz#1.0"] = {**rows["v0_0.npz#1.0"], "key": "v9_0.npz#1.0", "skeleton": "v9_0.npz", "video": "v9",
                            "on_screen": "several_people"}
    monkeypatch.setattr(ma, "rows_with_family", lambda asker: rows)
    for i in range(5):
        cuejudge._append(tmp_path / blind.PAIRS, {"key": f"v{i}_0.npz#1.0", "ok": i != 1, "fault_looks": f"bent {i}",
                                                  "fix_looks": f"straight {i}"})
    clips = {r["skeleton"]: r for r in ma.ready(None)}
    assert sorted(clips) == [f"v{i}_0.npz" for i in range(5)]  # one person, each clip once
    first = [q["asked_key"][:2] for q in clips["v0_0.npz"]["asks"]]
    assert first[0] == "v0" and set(first[1:]) == {"v2", "v4"}  # its own, then other body parts, never its channel
    assert "v1" not in {q["asked_key"][:2] for r in clips.values() for q in r["asks"]}  # stills cannot show that one

    asked = []

    def ask(blocks, out, system, model, effort):
        text = blocks[-1]["text"]
        asked.append(text)
        assert "squash" not in str(blocks) and "drive" not in str(blocks)
        n = text.count("Question")
        a_is_bent = [q.split("\nA: ")[1].startswith("bent") for q in text.split("\n\n")]
        # the first still always shows the bent one; the second cannot be told
        return ma.ClipAnswers(people="one", marked=False, answers=[
            ma.Answer(question=i, seen="x", stills=["A" if a_is_bent[i] else "B", "cant_tell"], sure="high")
            for i in range(n)]), {"in": 1, "out": 1, "list_price_usd": 0.0}

    monkeypatch.setattr(ma, "ask", ask)
    monkeypatch.setattr(cuejudge, "_image_block", lambda p: {"type": "image"})
    monkeypatch.setattr(cuejudge, "best_judgements", lambda: {k: {"frames_show": "fault"} for k in rows})
    monkeypatch.setattr(ma.cl, "Asker", lambda *a: None)
    for step in ("run", "again"):
        assert ma.main([step]) == 0
    got = {s: [json.loads(x) for x in (tmp_path / ma.OUT[s]).read_text().splitlines()] for s in ("run", "again")}
    assert all(r["stills_say"] == ["fault", "cant_tell"] and r["still_t"] == [1.0, 5.0] for s in got.values() for r in s)
    assert len(got["run"]) == len(got["again"]) and set(asked[:5]).isdisjoint(asked[5:])  # A and B changed places
    assert ma.compare(got["run"], got["again"]).endswith("(kappa 0.00)") and "100%" in ma.compare(got["run"], got["again"])
    assert {ma.verdict({"stills_say": s}) for s in (["fix", "fault"], ["neither"])} == {"both", "unclear"}
    n = len(asked)
    ma.main(["run"])
    assert len(asked) == n  # nothing is asked twice
    wrong = ma.other_stills(ma.ready(None))
    assert all(w["frames"][0][:2] != w["video"] for w in wrong)

    # a list picked by another model: what "run" has not asked, eight about a clip in a call, half of the clips each
    new = {k: {**rows["v0_0.npz#1.0"], "key": k, "skeleton": k[:7]} for k in (f"w{i:02}.npz#1.0" for i in range(12))}
    rows.update(new)
    pairs = {f"p{i}": {"asked_key": f"p{i}", "fault_looks": f"bent {i}", "fix_looks": f"straight {i}",
                       "body_part": "elbow", "phase": "contact"} for i in range(9)}
    monkeypatch.setattr(ma, "bank", lambda r: pairs)
    old = got["run"][0]
    asks = [{"key": k, "asked_key": q} for k in new for q in pairs] + [{"key": "gone", "asked_key": "p1"},
                                                                      {k: old[k] for k in ("key", "asked_key")}]
    (tmp_path / "asks.jsonl").write_text("\n".join(map(json.dumps, asks)))
    for share in ("1/2", "2/2"):
        assert ma.main(["list", str(tmp_path / "asks.jsonl"), "--share", share]) == 0
    more = [json.loads(x) for x in (tmp_path / ma.MORE).read_text().splitlines()]
    assert {(r["key"], r["asked_key"]) for r in more} == {(k, q) for k in new for q in pairs} and len(more) == 108
    assert set(more[0]) == set(old) and [t.count("Question") for t in asked[n:]].count(8) == 12  # 8 and then 1
    n = len(asked)
    assert ma.main(["list", str(tmp_path / "asks.jsonl")]) == 0 and len(asked) == n


# ---------------------------------------------------------------- the widest search within YouTube's limits
def test_wide_search_spreads_over_coaches_keeps_its_pace_and_waits_when_told(tmp_path, monkeypatch):
    from strokebank import cuejudge, wide
    from strokebank import youtube as yt

    monkeypatch.setattr(yt, "WORK", tmp_path)
    monkeypatch.setattr(wide, "SHARE", {"squash": 3, "golf": 3})
    monkeypatch.setattr(wide, "QUERIES", {"squash": ["old", "new"], "golf": []})
    monkeypatch.setattr(wide, "SEARCHES_A_ROUND", 1)

    def cand(i, channel, title, sport="squash"):
        return {"id": i, "sport": sport, "query": "old", "title": title, "channel": channel, "duration": 90,
                "url": f"https://www.youtube.com/watch?v={i}"}

    yt._write_jsonl(tmp_path / "candidates.jsonl", [
        cand("g1", "Good", "How to hit the drive"), cand("g2", "Good", "Final highlights"),
        cand("n1", "New", "Drive tips"), cand("k1", "New", "Junior drive tips")])
    yt._write_jsonl(tmp_path / "labels.jsonl", [
        {"skeleton": f"g{n}_0.npz", "advice_t": [1.0], "channel": "Good"} for n in range(6)])
    monkeypatch.setattr(wide, "best_judgements", lambda: {
        f"g{n}_0.npz#1.0": {"usable": True, "sport": "squash"} for n in range(6)})
    useful = wide.usefulness()
    assert useful == {("Good", "squash"): (6, 6)}
    cands = yt._read_jsonl(tmp_path / "candidates.jsonl")
    # the proven channel first, then a new coach, then a match; a children's video never
    assert [c["id"] for c in wide.best_first(cands, "squash", useful)] == ["g1", "n1", "g2"]
    many = [cand(f"m{n:02}", "Good", "How to hit") for n in range(30)] + [cand("n9", "Other", "How to hit")]
    assert "n9" in [c["id"] for c in wide.best_first(many, "squash", useful)][5:15]  # not after all thirty
    # tennis: the serve before the other strokes, but not a return of serve or a match
    tennis = [cand(i, i, t, "tennis") for i, t in (("a", "Fix your forehand"), ("b", "Fix your serve"),
                                                   ("c", "Fix your return of serve"), ("d", "Best serves highlights"),
                                                   ("e", "Fix your padel serve"), ("f", "Volleyball serve tips"),
                                                   ("Pong Table Tennis", "Backhand serve tips"))]
    assert [c["id"] for c in wide.best_first(tennis, "tennis", {})] == ["b", "a", "c",
                                                                              "Pong Table Tennis", "e", "f", "d"]

    now, slept, asked = [0.0], [], []

    def sleep(s):
        slept.append(s)
        now[0] += s

    def run(cmd, **_):
        asked.append(cmd[-1])
        now[0] += 5
        if cmd[-1].endswith("/videos"):
            infos = [("u1", "Squash lob lesson"), ("u2", "My holiday"), ("u3", "Learn this backhand"),
                     ("u4", "Squash final highlights"), ("n1", "Drive tips")]
        else:
            infos = [("s1", "Boast")]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(
            {"id": i, "title": t, "duration": 60, "channel": "Found"}) for i, t in infos), "")

    fetched = []

    def captions(c):
        if len(fetched) == 1 and "blocked" not in asked:
            asked.append("blocked")
            raise yt.Blocked("not a bot")
        fetched.append(c["id"])
        now[0] += 5
        (tmp_path / "subs").mkdir(exist_ok=True)
        (tmp_path / "subs" / f"{c['id']}.vtt").touch()
        return True

    monkeypatch.setattr(wide.subprocess, "run", run)
    monkeypatch.setattr(wide, "channel_url", lambda url: "https://www.youtube.com/@good")
    monkeypatch.setattr(yt, "fetch_captions", captions)
    assert wide.run(40, 18, sleep, lambda: now[0]) == 0
    assert asked[:2] == [f"ytsearch{wide.PER_QUERY}:new", "https://www.youtube.com/@good/videos"]
    assert sorted(fetched) == ["g1", "g2", "n1", "s1", "u1", "u3"] and "k1" not in fetched
    assert 3600 in slept and {13.0} <= set(slept) and 31.0 in slept  # 18 s apart, 36 s apart after the warning
    known = yt._read_jsonl(tmp_path / "candidates.jsonl")
    assert len(known) == len({c["id"] for c in known}) == 7
    asked.clear()
    assert wide.run(40, 18, sleep, lambda: now[0]) == 0 and not asked  # nothing is asked twice

    yt._write_jsonl(tmp_path / "candidates.jsonl", known + [cand("z", "New", "Lob tips")])
    monkeypatch.setattr(yt, "fetch_captions", lambda c: (_ for _ in ()).throw(yt.Blocked("429")))
    slept.clear()
    assert wide.run(400, 18, sleep, lambda: now[0]) == 4
    assert [s for s in slept if s >= 3600] == [3600, 7200, 14400, 28800]
