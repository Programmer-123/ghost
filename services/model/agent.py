"""What the coach's find_smallest_fix and log_prediction call when the stored model has earned it. Owner: aryan.

learned_finder(table) gives the learned fix finder, or None, and then the coach stays on coach/rules_fix.py,
"RULES, not learned". It is decided at run time, every call, from the stored model's held-out result
(model/store.py decide), and only for:
- a real table (never the MOCK one) whose player has a stored model labelled MEASURED (real clean drives,
  not a dry run on old recordings, not made-up data);
- a stored model whose held-out result passes the gate fixed on 3 Dec 2026 (model/store.py decide,
  docs/showcase/TRIAL_RULES.md): on unseen real swings only (MEASURED rows the model was never fitted on, so
  a test on another session, not leave one block out), wall height and wall sideways each beat
  predict-the-average with shuffle p < 0.025, tested separately, and both must pass;
- in a blind trial, a model that never trained on the trial's own session;
- a table read from a session's hits.parquet, whose sessions folder also holds every session the model
  trained on (so a made-up table, or one in a test's temporary folder, never picks up the real stored model).
  The hits' skeletons are read from that same folder;
- a stored model that reads no feature the table's session left out on purpose (coach/hit_table.py LEFT_OUT:
  hand speed in a 4K60 session). A model fitted with hand speed on 240 fps sessions can't predict a 60 fps hit
  without inventing it, so the coach stays on RULES there and says why (model_left_out).

The learned finder returns the same shapes as rules_fix.smallest_fix and rules_fix.predict_change, so the
tools change only which function they call. On top of the model's own range, the coach's rules still apply
(coach/baseline.py): a change is backed only when the low end of its gain beats what a 5-ball retest can
tell from noise, and when the changed swing is near ones the player has played.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from coach.baseline import DETECT_SE, NEAR_K, Z80, Baseline, Noise, median_swing, noise_for
from coach.hits import HitTable, features_left_out
from coach.rules_fix import RULES_BASIS, Change, FixError
from coach.trial_design import RETEST_BALLS
from model import fix as fixes
from model.store import ModelStoreError, StoredModel, decide, load

LEARNED_SOURCE = ("learned model: the player's own drives predict the ball, the edited skeleton is re-measured, and "
                  "the change in wall point is added to the measured one")
SPEED_NOTE = "the learned model's PREDICTED change in launch speed for this change"


def basis_text(model: StoredModel) -> str:
    return f"learned from {', '.join(model.sessions)}: {decide(model.held_out)[1]}"


def sessions_folder(table: HitTable) -> Path | None:
    """The folder holding this table's session folder, when the table was read from its hits.parquet."""
    src = Path(table.source)
    if src.name == "hits.parquet" and src.parent.name == table.session and src.is_file():
        return src.parent.parent
    return None


def _passing_model(table: HitTable, *, blind: bool = False, models_dir: Path | None = None) -> StoredModel | None:
    """The stored model that passes every rule in the module doc but the last (left-out features), or None."""
    if table.mock:
        return None
    folder = sessions_folder(table)
    if folder is None:
        return None
    try:
        model = load(table.player, models_dir)
    except ModelStoreError:
        return None  # an unreadable file never breaks the coach: it stays on RULES
    if model is None or model.label != "MEASURED" or model.player != table.player:
        return None
    if not decide(model.held_out)[0]:
        return None
    if blind and table.session in model.sessions:
        return None
    if not all((folder / s / "hits.parquet").is_file() for s in model.sessions):
        return None
    return model


def model_left_out(table: HitTable, *, blind: bool = False, models_dir: Path | None = None) -> dict[str, str]:
    """{feature: why} for the features a stored model that would otherwise drive this table reads but the table's
    session left out (hand speed at 4K60). Empty when there is no such model or nothing is left out."""
    model = _passing_model(table, blind=blind, models_dir=models_dir)
    return {} if model is None else features_left_out(table.rows, model.features)


def stored_model(table: HitTable, *, blind: bool = False, models_dir: Path | None = None) -> StoredModel | None:
    """The stored model that may drive this table's fix finder, or None (RULES)."""
    model = _passing_model(table, blind=blind, models_dir=models_dir)
    if model is None or features_left_out(table.rows, model.features):
        return None  # it reads a feature this session left out: never filled in, so RULES
    return model


def learned_finder(table: HitTable, *, blind: bool = False, models_dir: Path | None = None) -> "LearnedFinder | None":
    model = stored_model(table, blind=blind, models_dir=models_dir)
    if model is None:
        return None
    return LearnedFinder(model, sessions_folder(table))


def fix_finder_basis(table: HitTable, *, blind: bool = False, models_dir: Path | None = None) -> str:
    """The fix finder's mark for this table: the learned one's, or "RULES, not learned"."""
    model = stored_model(table, blind=blind, models_dir=models_dir)
    return RULES_BASIS if model is None else basis_text(model)


def _judge(c: dict[str, Any], rows: list[dict[str, Any]], baseline: Baseline | None, noise: Noise,
           balls_after: int) -> dict[str, Any]:
    """The coach's rules on top of the model's gain: what a retest can see (H5) and near swings (M7)."""
    g = c["gain"]
    se = noise.se_cm(g["hits"], balls_after)
    half = Z80 * se
    near = None
    if baseline is not None and baseline.near_columns:
        swing = median_swing(rows, baseline.near_columns)
        for col, d in (c.get("changes") or {}).items():
            if swing.get(col) is not None:
                swing[col] += d
        near = baseline.near_count(swing)
    off = near is not None and near < NEAR_K
    beats = g["low"] > DETECT_SE * se
    return {"noise": noise, "se_cm": se, "detectable_cm": DETECT_SE * se, "balls_before": g["hits"],
            "balls_after": balls_after, "near_hits": near, "off_manifold": off, "beats_noise": beats,
            "backed": beats and not off and g["low"] > 0, "clears_zero": g["low"] > 0,
            "measured_range": (g["mid"] - math.hypot(g["mid"] - g["low"], half),
                               g["mid"] + math.hypot(g["high"] - g["mid"], half))}


class LearnedFinder:
    def __init__(self, model: StoredModel, sessions_dir: Path | None = None) -> None:
        self.model = model
        self.sessions_dir = sessions_dir
        self.basis = basis_text(model)

    def _candidate(self, c: dict[str, Any], rows: list[dict[str, Any]], baseline: Baseline | None, noise: Noise,
                   balls_after: int) -> dict[str, Any]:
        out = {"fix": c["fix"], "column": c["column"], "size": c["size"], "source": f"{LEARNED_SOURCE} ({c['method']})",
               "fires_on": f"{c['gain']['hits']} of {len(rows)} hits have every model feature and a measured wall point",
               "capped_by_own_range": c.get("capped_by_own_range", False), "own_range": c.get("own_range"),
               "gain": {k: c["gain"][k] for k in ("mid", "low", "high", "hits")}, "basis": self.basis,
               "method": c["method"], "changes": c["changes"], "speed_change_mps": c["gain"].get("speed_change_mps")}
        out.update(_judge(out, rows, baseline, noise, balls_after))
        return out

    def smallest_fix(self, table: HitTable, rows: list[dict[str, Any]], baseline: Baseline | None = None,
                     noise: Noise | None = None, balls_after: int = RETEST_BALLS) -> dict[str, Any]:
        """rules_fix.smallest_fix's shape, from the learned model: backed changes first, then the highest low end."""
        noise = noise or noise_for(baseline)
        found = fixes.search(self.model, table, rows, self.sessions_dir)
        cands = [self._candidate(c, rows, baseline, noise, balls_after) for c in found["tried"]]
        cands.sort(key=lambda c: (not c["backed"], -c["gain"]["low"]))
        best = next((c for c in cands if c["backed"]), None)
        return {"candidates": cands, "recommended": best, "not_checked": found["not_checked"], "noise": noise}

    def predict_change(self, table: HitTable, rows: list[dict[str, Any]], change: Change, *,
                       baseline: Baseline | None = None, noise: Noise | None = None,
                       balls_after: int = RETEST_BALLS) -> dict[str, Any]:
        """rules_fix.predict_change's shape: the PREDICTED gain for one change, and whether it is backed."""
        noise = noise or noise_for(baseline)
        hits = fixes.Hits(self.model, table, rows, self.sessions_dir)
        res = fixes.evaluate_change(hits, change.fix, change.size)
        if not res["available"]:
            raise FixError(f"no PREDICTED ball for {change.fix} on these hits: {res['why']}")
        c = self._candidate(res, rows, baseline, noise, balls_after)
        g = res["gain"]
        return {**{k: v for k, v in c.items() if k not in ("fix", "column", "size")},
                "miss_now_m": g["miss_now_m"], "miss_after_m": g["miss_after_m"], "column_now": res["column_now"],
                "speed_change_mps": g.get("speed_change_mps"), "speed_note": SPEED_NOTE}


__all__ = ["LearnedFinder", "fix_finder_basis", "learned_finder", "model_left_out", "stored_model"]
