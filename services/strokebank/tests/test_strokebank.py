"""Stroke bank: features on synthetic swings, licence gates, per-person stats, file parsing."""

from __future__ import annotations

import json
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


def test_cuejudge_cli_parses_batch_answer():
    import json
    from strokebank import cuejudge

    rows = [{"skeleton": "a.npz", "advice_t": [1.0, 2.0], "sport": "tennis", "advice": "x", "frames": []},
            {"skeleton": "b.npz", "advice_t": [3.0, 4.0], "sport": "tennis", "advice": "y", "frames": []}]
    good = {"caption_is_coaching": True, "caption_matches_frames": "yes", "on_screen": "coach_demo",
            "frames_show": "fix", "sport": "tennis", "stroke": "volley", "scope": "shot_specific",
            "applies_to": "forehand volley", "conditions": "", "body_part": "wrist", "phase": "contact",
            "cue": "Keep the wrist firm", "fault": "floppy wrist", "level_hint": "any", "usable": True,
            "confidence": "high"}
    text = "Here you go:\n" + json.dumps([{"key": "a.npz#1.0", **good}, {"key": "zzz", **good},
                                          {"key": "b.npz#3.0", "usable": True}])
    got = cuejudge._parse_cli(text, rows)
    assert list(got) == ["a.npz#1.0"] and got["a.npz#1.0"].cue == "Keep the wrist firm"
    assert "a.npz#1.0" in cuejudge._cli_prompt(rows)


def test_cuelibrary_counts_support_itself_and_drops_thin_cards(tmp_path, monkeypatch):
    import json
    from strokebank import cuejudge, cuelibrary

    labels, judged = [], []
    for i in range(4):
        lab = {"skeleton": f"v{i}_0.npz", "advice_t": [1.0, 2.0], "video": f"v{i}", "channel": f"ch{i % 2}"}
        labels.append(lab)
        judged.append({"key": cuejudge.key_of(lab), "usable": True, "scope": "shot_specific", "sport": "cricket",
                       "stroke": "Cut shot", "cue": "Play it late", "fault": "early", "applies_to": "cut",
                       "conditions": "", "level_hint": "any", "phase": "contact", "body_part": "hands",
                       "frames_show": "fix" if i else "fault"})
    monkeypatch.setattr(cuelibrary, "WORK", tmp_path)
    monkeypatch.setattr(cuelibrary, "JUDGED", tmp_path / "judged.jsonl")
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    (tmp_path / "judged.jsonl").write_text("\n".join(map(json.dumps, judged)))
    card = dict(fault="early", fix="Play it late", scope="shot_specific", applies_to="cut", conditions="",
                levels=["any"], phase="contact", body_part="hands", disagreement="")
    monkeypatch.setattr(cuelibrary, "_ask", lambda text, b, m: cuelibrary.Cards(cards=[
        cuelibrary.Card(members=[0, 1, 2, 99], **card), cuelibrary.Card(members=[3], **card)]))
    cuelibrary.build("api", "m", min_support=2)
    out = json.loads((tmp_path / "cuelibrary.json").read_text())
    assert len(out["cards"]) == 1 and out["dropped_low_support"] == 1
    c = out["cards"][0]
    assert c["support"] == {"clips": 3, "coaches": 2, "videos": 3, "shows_fix": 2}  # id 99 ignored
    assert c["product_use"] == "coaching_model_only_no_media" and "not advice to quote" in c["label"]
