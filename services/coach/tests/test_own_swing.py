"""Add-on 1: the ghost built from the player's own swings (coach/own_swing.py and its use in the tools).

Every skeleton here is SYNTHETIC (own_swing.demo_swing) and every hit row is made up or the MOCK table.
No API calls and no real data."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coach import own_swing as osw
from coach.baseline import Baseline
from coach.hit_table import FEATURE_COLUMNS
from coach.hits import HitTable, load_mock
from coach.session_agent import OWN_SWING_PROMPT, system_prompt
from coach.tools import CoachTools, ToolContext
from physics.skeleton import ARM

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]
ROOT = Path(__file__).resolve().parents[3]


def clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def as_real(table: HitTable, session: str = "2026-12-05-sat") -> HitTable:
    rows = [{**r, "session": session} for r in table.rows]
    return HitTable(session=session, rows=rows, source="hits.parquet", mock=False, geometry=table.geometry,
                    geometry_label="MEASURED", player=table.player)


def frozen(sessions: tuple[str, ...] = ("2026-12-03",), mock: bool = False) -> Baseline:
    return Baseline(player="player1", sessions=sessions, mock=mock, built="2026-12-04T09:00:00+00:00", drives=40,
                    own_ranges={}, normal={}, miss_sd_m=0.3, miss_blocks=2, normal_miss_sd_m=0.3)


def swings(n: int, seed: int = 3, **kw: Any) -> dict[str, tuple[dict[str, Any], float]]:
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        tc = 0.40 + 0.0125 * i  # contact at a different clip time for every hit
        out[f"h{i:03d}"] = (osw.demo_swing(rng, f"h{i:03d}", t_contact_s=tc, **kw), tc)
    return out


def row(i: int, session: str = "2026-12-03", **values: float) -> dict[str, Any]:
    base = {c: 0.0 for c in FEATURE_COLUMNS}
    base.update(values)
    return {"hit_id": f"{session}-{i:03d}", "session": session, "block": "normal", "event": "drive", "clean": True,
            "t_contact_s": 0.40 + 0.0125 * (i % 8), **base}


def pool_rows(n: int = 30, seed: int = 5) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        vals = {c: float(rng.normal(0.0, 1.0)) for c in FEATURE_COLUMNS}
        r = row(i, **vals)
        # the miss shrinks as shoulder_turn_deg grows: the "real" effect the agreement rule should see
        r.update(miss_m=0.6 - 0.1 * vals["shoulder_turn_deg"], speed_launch_mps=40.0 + vals["hand_speed_mps"],
                 wall_y_m=0.9 + 0.05 * vals["contact_height_m"], wall_x_m=0.4)
        rows.append(r)
    return rows


# ---- 2. alignment and the averaged skeleton ----------------------------------------------------------------

def test_align_puts_sound_contact_at_time_zero() -> None:
    a = osw.demo_swing(np.random.default_rng(1), "a", t_contact_s=0.4)
    b = osw.demo_swing(np.random.default_rng(1), "b", t_contact_s=0.6)  # the same swing, 200 ms later in its clip
    qa, how_a = osw.align(a, 0.4)
    qb, how_b = osw.align(b, 0.6)
    assert how_a == how_b == "sound"
    assert qa.shape == (len(osw.tau()), 35, 3)
    assert np.allclose(qa, qb, equal_nan=True)
    hip = (qa[:, 23] + qa[:, 24]) / 2
    assert np.allclose(hip, 0.0)  # hip-centred


def test_align_falls_back_to_contact_frame_without_a_usable_sound_time() -> None:
    s = osw.demo_swing(np.random.default_rng(1), "a", t_contact_s=0.5)
    q_sound, _ = osw.align(s, 0.5)
    for tc in (None, 9.0, float("nan")):
        q, how = osw.align(s, tc)
        assert how.startswith("contactFrame")
        assert np.allclose(q, q_sound, equal_nan=True)


def test_align_takes_off_the_sound_travel_the_skeleton_file_records() -> None:
    s = osw.demo_swing(np.random.default_rng(1), "a", t_contact_s=0.5)
    q_moment, _ = osw.align(s, 0.5)
    s["metadata"] = {**(s.get("metadata") or {}), "sound_travel_s": 0.0146}  # measure.build's files say this
    q, how = osw.align(s, 0.5146)  # the hit table's t_contact_s: when the racket's sound reached the phone
    assert how == "sound" and np.allclose(q, q_moment, equal_nan=True)
    late, _ = osw.align({**s, "metadata": {}}, 0.5146)  # read at the heard time instead: 3.5 frames late
    assert not np.allclose(late, q_moment, equal_nan=True)


def test_align_refuses_frames_out_of_order() -> None:
    s = osw.demo_swing(np.random.default_rng(1), "a")
    s["frames"][3]["t"] = s["frames"][1]["t"]
    with pytest.raises(osw.OwnSwingError, match="increasing"):
        osw.align(s, 0.5)


def test_average_keeps_every_bone_at_the_players_median_length() -> None:
    sw = swings(8, drop_jitter=0.05, bone_jitter=0.01)
    avg = osw.average_swing(sw, "R")
    assert abs(avg.worst_bone_error) <= osw.BONE_TOL
    assert avg.swing["metadata"]["label"] == osw.REAL
    assert len(avg.swing["frames"]) == len(osw.tau())
    assert avg.swing["frames"][avg.swing["contactFrame"]]["t"] == pytest.approx(0.0, abs=1e-9)
    assert all(h == "sound" for h in avg.contact_from.values())
    aligned = [osw.align(s, tc)[0] for s, tc in sw.values()]
    el, wr = ARM["R"]["el"], ARM["R"]["wr"]
    ref = np.median(np.concatenate([np.linalg.norm(q[:, wr] - q[:, el], axis=1) for q in aligned]))
    got = np.linalg.norm(avg.P[:, wr] - avg.P[:, el], axis=1)
    assert np.allclose(got, ref, rtol=1e-6)


def test_average_falls_back_when_a_bone_shrinks_more_than_three_percent() -> None:
    sw = swings(4, seed=1)
    sw.update({f"x{k}": v for k, v in swings(4, seed=2, timing_jitter_s=0.18).items()})  # half swing a beat late
    with pytest.raises(osw.OwnSwingError, match="off the player's median"):
        osw.average_swing(sw, "R")


def test_average_needs_six_recorded_skeletons() -> None:
    with pytest.raises(osw.OwnSwingError, match="only 5"):
        osw.average_swing(swings(5), "R")


def test_average_refuses_skeletons_with_opposite_up() -> None:
    sw = swings(6)
    for hid in list(sw)[:3]:
        s, tc = sw[hid]
        for f in s["frames"]:
            f["joints"] = [[x, -y, z] for x, y, z in f["joints"]]
            f["racketTip"] = [f["racketTip"][0], -f["racketTip"][1], f["racketTip"][2]]
            f["racketThroat"] = [f["racketThroat"][0], -f["racketThroat"][1], f["racketThroat"][2]]
    with pytest.raises(osw.OwnSwingError, match="opposite"):
        osw.average_swing(sw, "R")


# ---- 1. neighbours, 3. measured on similar swings, 4. the agreement rule ---------------------------------------

def test_neighbours_are_the_nearest_training_drives_within_the_radius() -> None:
    pool = pool_rows()
    pool.append({**row(99, shoulder_turn_deg=0.0), "clean": False})  # unclean: never a neighbour
    pool.append({**row(98, shoulder_turn_deg=0.0), "event": "shadow"})  # a shadow swing: never a neighbour
    current = [row(200 + i, session="today", **{c: 0.0 for c in FEATURE_COLUMNS}) for i in range(5)]
    nb = osw.neighbours("shoulder_turn_deg", 0.5, current, pool)
    assert nb.target["shoulder_turn_deg"] == pytest.approx(0.5)
    assert len(nb.rows) <= osw.K_DEFAULT
    assert nb.distances == sorted(nb.distances)
    assert all(d <= osw.RADIUS for d in nb.distances)
    assert not {"2026-12-03-099", "2026-12-03-098"} & {r["hit_id"] for r in nb.rows}
    assert nb.pool_size == 30


def test_neighbours_need_the_changed_column() -> None:
    current = [{**row(1), "shoulder_turn_deg": None}]
    with pytest.raises(osw.OwnSwingError, match="no shoulder_turn_deg"):
        osw.neighbours("shoulder_turn_deg", 5.0, current, pool_rows())


def test_empirical_is_neighbours_minus_current() -> None:
    near = [{"miss_m": m, "speed_launch_mps": 40.0, "wall_y_m": 1.0, "wall_x_m": 0.3} for m in (0.2, 0.3, 0.4)]
    current = [{"miss_m": m, "speed_launch_mps": 38.0, "wall_y_m": 1.2, "wall_x_m": 0.5} for m in (0.5, 0.6)]
    emp = osw.empirical(near, current)
    assert emp["miss_m"]["change"]["mean"] == pytest.approx(-0.25)
    assert emp["speed_launch_mps"]["change"]["mean"] == pytest.approx(2.0)
    assert emp["miss_m"]["similar"]["p10"] == pytest.approx(0.22)


@pytest.mark.parametrize("gain_cm, miss_change_m, agree", [
    (12.0, -0.08, True),   # model: closer; similar swings: the miss shrank 8 cm
    (12.0, 0.08, False),   # the similar swings missed by more
    (-5.0, 0.05, True),    # both say further away
    (12.0, 0.0, False),    # no measured direction: not backed
])
def test_agreement_rule(gain_cm: float, miss_change_m: float, agree: bool) -> None:
    emp = {"miss_m": {"change": {"mean": miss_change_m}, "similar": {"hits": 8}}}
    out = osw.agreement(gain_cm, emp)
    assert out["checked"] and out["agree"] is agree
    assert out["measured_gain_cm"] == pytest.approx(-100.0 * miss_change_m)


def test_agreement_is_not_checked_without_numbers() -> None:
    assert osw.agreement(None, {"miss_m": None})["checked"] is False
    assert osw.agreement(10.0, None)["checked"] is False


# ---- 5. fallbacks and the real ghost ---------------------------------------------------------------------------

def test_too_few_neighbours_falls_back_to_the_geometric_edit() -> None:
    table = as_real(load_mock())
    current = [row(200, session="today")]
    far = [row(i, **{c: 10.0 for c in FEATURE_COLUMNS}) for i in range(20)]  # all far from the changed swing
    out = osw.build_ghost("shoulder_turn_deg", 1.0, table, current, frozen(), pool=far)
    assert out["ghost"] == osw.GEOMETRIC and out["empirical"] is None
    assert "within" in out["why"]


def test_no_skeleton_files_falls_back_to_the_geometric_edit() -> None:
    table = as_real(load_mock())
    current = [row(200 + i, session="today") for i in range(5)]
    out = osw.build_ghost("shoulder_turn_deg", 0.5, table, current, frozen(), pool=pool_rows(),
                          swing_loader=lambda r: None)
    assert out["ghost"] == osw.GEOMETRIC and out["empirical"] is None
    assert "only 0 of the similar swings have a recorded skeleton" in out["why"]


def test_real_swing_ghost_from_skeleton_files(tmp_path: Path) -> None:
    table = as_real(load_mock())
    pool = pool_rows()
    rng = np.random.default_rng(11)
    for r in pool:
        path = osw.swing_path(r["session"], r["hit_id"], tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(osw.demo_swing(rng, r["hit_id"], t_contact_s=r["t_contact_s"], drop_jitter=0.03)))
    current = [{**row(200 + i, session="today"), "miss_m": 0.7, "speed_launch_mps": 39.0, "wall_y_m": 0.9,
                "wall_x_m": 0.4} for i in range(5)]
    out = osw.build_ghost("shoulder_turn_deg", 0.5, table, current, frozen(), sessions_dir=tmp_path, pool=pool)
    assert out["ghost"] == osw.REAL, out.get("why")
    assert out["empirical_label"] == osw.SIMILAR
    assert out["empirical"]["miss_m"]["change"]["mean"] < 0  # the shoulder-turn neighbours missed by less
    assert set(out["averaged"].hits) == {r["hit_id"] for r in out["neighbours"].rows}
    saved = osw.save_ghost(out["swing"], table.session, "turn_shoulders_more-5", tmp_path)
    assert saved == tmp_path / table.session / "ghosts" / "turn_shoulders_more-5.json"
    assert json.loads(saved.read_text())["metadata"]["label"] == osw.REAL


def test_a_malformed_skeleton_file_falls_back(tmp_path: Path) -> None:
    table = as_real(load_mock())
    current = [row(200 + i, session="today") for i in range(5)]
    bad = {"id": "x", "fps": 240, "contactFrame": 0, "frames": [{"t": 0.0, "joints": [[0, 0]]}, {"t": 0.1}]}
    out = osw.build_ghost("shoulder_turn_deg", 0.5, table, current, frozen(), pool=pool_rows(),
                          swing_loader=lambda r: bad)
    assert out["ghost"] == osw.GEOMETRIC


# ---- the tools ------------------------------------------------------------------------------------------------

def ctx(tmp_path: Path, table: HitTable | None = None, **kw: Any) -> ToolContext:
    return ToolContext(table=table or load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                       clock=clock, sessions_dir=tmp_path / "sessions", **kw)


def test_own_swing_is_off_on_mock_unless_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(osw.OWN_SWING_ENV, raising=False)
    assert ctx(tmp_path).own_swing is False
    monkeypatch.setenv(osw.OWN_SWING_ENV, "1")
    assert ctx(tmp_path).own_swing is True


def test_own_swing_is_on_for_a_real_session_with_a_frozen_baseline(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(osw.OWN_SWING_ENV, raising=False)
    real = as_real(load_mock())
    assert ctx(tmp_path, real, baseline=frozen()).own_swing is True
    assert ctx(tmp_path, real, baseline=None).own_swing is False
    monkeypatch.setenv(osw.OWN_SWING_ENV, "0")
    assert ctx(tmp_path, real, baseline=frozen()).own_swing is False


def test_the_mock_late_block_fix_is_backed_by_its_similar_swings(tmp_path: Path) -> None:
    tools = CoachTools(ctx(tmp_path, own_swing=True))
    res = tools.find_smallest_fix(LATE)
    top = res["candidates"][0]
    assert res["recommended"]["fix"] == top["fix"] == "turn_shoulders_more"
    sim = top["similar_swings"]
    assert sim["checked"] and sim["agrees_with_model"] is True
    assert sim["label"] == "MEASURED ON SIMILAR SWINGS (MOCK)"
    assert sim["measured_gain"]["label"] == sim["label"]
    assert not set(sim["nearest"]) & set(LATE)  # the current hits are never their own neighbours


def test_a_disagreement_unbacks_the_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worse = {"miss_m": {"similar": {"mean": 0.9, "p10": 0.8, "p90": 1.0, "hits": 8},
                        "current": {"mean": 0.5, "p10": 0.4, "p90": 0.6, "hits": 8},
                        "change": {"mean": 0.4, "p10": 0.4, "p90": 0.4}},
             "speed_launch_mps": None, "wall_y_m": None, "wall_x_m": None}
    fake = osw.Neighbours(rows=[{"hit_id": f"n{i}"} for i in range(8)], distances=[0.1] * 8, within_radius=8,
                          target={}, scale={}, pool_size=16)
    monkeypatch.setattr(osw, "similar_swings", lambda *a, **k: {"available": True, "label": "MOCK",
                                                                 "neighbours": fake, "empirical": worse})
    tools = CoachTools(ctx(tmp_path, own_swing=True))
    res = tools.find_smallest_fix(LATE)
    top = res["candidates"][0]
    assert top["backed"] is False
    assert "other way" in top["not_backed_because"]
    assert top["similar_swings"]["measured_gain"]["value"] == -40
    assert top["similar_swings"]["agrees_with_model"] is False
    assert res["recommended"] is None and "own similar swings" in res["decline"]


def test_off_means_no_similar_swings(tmp_path: Path) -> None:
    res = CoachTools(ctx(tmp_path, own_swing=False)).find_smallest_fix(LATE)
    assert all("similar_swings" not in c for c in res["candidates"])
    assert res["recommended"]["fix"] == "turn_shoulders_more"


def test_show_says_why_the_ghost_is_the_geometric_edit(tmp_path: Path) -> None:
    tools = CoachTools(ctx(tmp_path, own_swing=True))
    out = tools.show("ghost", LATE[-1], "Turn the shoulders more", fix="turn_shoulders_more", size=5)
    ghost = out["display"]["ghost"]
    assert ghost["source"] == osw.GEOMETRIC and ghost["why_not_real"]
    assert "measured_on_similar_swings" not in ghost


def test_show_serves_the_real_swing_ghost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    avg = osw.average_swing(swings(8), "R")
    emp = {"speed_launch_mps": {"similar": {"mean": 41.0, "p10": 40.0, "p90": 42.0, "hits": 8}},
           "wall_y_m": None, "wall_x_m": None, "miss_m": None}
    monkeypatch.setattr(osw, "build_ghost", lambda *a, **k: {"ghost": osw.REAL, "why": None, "swing": avg.swing,
                                                              "averaged": avg, "empirical": emp,
                                                              "empirical_label": osw.SIMILAR})
    c = ctx(tmp_path, own_swing=True)
    out = CoachTools(c).show("both", LATE[-1], "Turn the shoulders more", fix="turn_shoulders_more", size=5)
    ghost = out["display"]["ghost"]
    assert ghost["source"] == osw.REAL and ghost["hits_averaged"] == avg.hits
    assert ghost["measured_on_similar_swings"]["speed_launch_mps"]["similar"]["value"] == 41.0
    saved = c.sessions_dir / c.table.session / "ghosts" / "turn_shoulders_more-5.json"
    assert saved.is_file() and ghost["swing_file"] == saved.name
    assert "own swings" in ghost["note"]


def test_system_prompt_mentions_own_swings_only_when_on(tmp_path: Path) -> None:
    assert OWN_SWING_PROMPT not in system_prompt(ctx(tmp_path, own_swing=False))
    assert system_prompt(ctx(tmp_path, own_swing=True)).endswith(OWN_SWING_PROMPT)


def test_demo_figure_is_stamped_synthetic(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("own_swing_figure", ROOT / "scripts" / "own_swing_figure.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "fig.png"
    assert mod.main(["--demo", "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_ghost_is_trimmed_to_frames_with_every_joint() -> None:
    sw = swings(6)
    for s, _ in sw.values():  # every clip starts only 0.2 s before contact: the window's start is missing
        tc = sw[s["id"]][1]
        s["frames"] = [f for f in s["frames"] if f["t"] >= tc - 0.2]
    avg = osw.average_swing(sw, "R")
    ts = [f["t"] for f in avg.swing["frames"]]
    assert ts[0] >= -0.2 - 1e-9 and avg.swing["frames"][avg.swing["contactFrame"]]["t"] == pytest.approx(0.0)
    assert all(np.isfinite(f["joints"]).all() for f in avg.swing["frames"])
    assert avg.P.shape[0] == len(ts)
