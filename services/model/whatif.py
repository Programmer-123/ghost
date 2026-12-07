"""The what-if slider: one fix at one size on the hits given, PREDICTED. Owner: aryan.

For the ghost page: a viewer drags a fix's size and watches the PREDICTED front-wall point and its range
move, beside the coach's own pick. It asks the finder's own functions, read-only, so its numbers are the
numbers the finder would compute for that fix at that size.

Which finder answers is decided the way the coach decides it, every call (model/agent.py learned_finder,
the decision behind fix_finder_basis):

- learned, when the stored model's held-out result has earned it: what model/fix.py evaluate_change does, on
  the same Hits the search builds (edit_hit for each hit, then predict_gain). The edited skeleton is
  re-measured, the GP's change is added to each hit's MEASURED wall point, and the point's range comes from
  the same DRAWS draws the gain's range comes from.
- "RULES, not learned" otherwise, and always on the MOCK table: coach/rules_fix.py judge, the prediction
  for one change that predict_change wraps. Each hit is flown as measured and changed, the change is added
  to its MEASURED wall point, and the ASSUMED ratio is varied either way.

The hits: the hit ids given (at most 30, the coach's own limit), or one block's, or the table's last block.
Hits that struck the front wall past its middle are refused, as the coach refuses them.

The size
- share: a share of the room left between the hits' median and the edge of the player's own range (its
  10th or 90th percentile) of the column the fix changes, the idea behind model/fix.py SIZE_STEPS. The
  room is the finder's own: model/fix.py sizes_for when learned (the stored model's training rows), and
  coach/rules_fix.py capped_size on RULES (the baseline's frozen range, else today's clean hits).
- or size: the column change itself, positive, in the column's unit.
A size beyond the room is refused with the reason: nothing is extrapolated. A fix with no own range for
its column is refused too, because without a range there is no edge to stay inside.

The wall point
- measured: the mean of the used hits' own wall points (MEASURED, or MOCK on the MOCK table).
- predicted: that point plus the mean PREDICTED change, as model/fix.py adds the change to the measured point.
- range: the 10th, 50th and 90th percentile of the point, across and up. Learned: of the hits' mean point
  over the draws. RULES: of every (hit, ratio) change, added to the measured point (with one hit, the ratio
  sweep itself). The gain's own range is the finder's. On RULES its low end is the lowest of the three mean
  gains, not a percentile (coach/rules_fix.py low_end_of_gain).

What it never does
- It never searches or ranks fixes, never changes what the coach picks, never logs a prediction and never
  writes the trial log. It writes no file at all.
- It refuses a blind or trial table (coach/tools.py is_blind_table, or a session whose role is "trial",
  measure/session_name.py), so nothing can be explored during the blind trials.

    s = setup(table)                      the last block's hits (or hit_ids=, or block=)
    options(s)                            every fix: its column, the room left, or why it can't be explored
    explore(s, "close_face", share=0.5)   the PREDICTED point, its range and the gain for half the room

The routes are in model/whatif_api.py.
"""

from __future__ import annotations

import copy
import math
import statistics
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from coach import rules_fix
from coach.baseline import BASELINES_DIR, Baseline, BaselineError, Noise, noise_for
from coach.baseline import for_table as baseline_for_table
from coach.baseline import path_for as baseline_path
from coach.hit_table import unit_of
from coach.hits import REPO_ROOT, HitTable, HitTableError, finite, percentile
from coach.rules_fix import FIX_COLUMNS, RULES_BASIS, FixError
from coach.tools import MAX_HITS_PER_CALL, STRAIGHT_MAX_WALL_X_M, is_blind_table
from coach.trial_design import RETEST_BALLS
from measure.session_name import role_of
from model import fix as fixes
from model.agent import LearnedFinder, learned_finder
from model.store import ModelStoreError
from model.store import path_for as model_path
from physics.ghost import EDITS, FIXES

LABEL = "PREDICTED"
PCTS = (10.0, 50.0, 90.0)
MAX_SETUPS = 4  # the last few (table, hits) set-ups are kept, so a dragged slider doesn't build them again
MAX_RESULTS = 256  # per set-up: one answer per (fix, size) already asked
MOCK_WARNING = "MOCK data: made-up hits for building the page, not measurements"
LEARNED_RANGE = ("the 10th, 50th and 90th percentile of the hits' mean wall point over {draws} draws of the "
                 "learned model's uncertainty about the change")
RULES_RANGE = ("the 10th, 50th and 90th percentile of every hit's change at the ASSUMED ratio and at 50% "
               "lower and higher, added to the measured point")
RULES_RANGE_ONE = "the ASSUMED ratio 50% lower and 50% higher, on this one hit"


class WhatIfRefused(ValueError):
    """The slider won't answer, and why. kind: "blind" (a blind or trial table), "hits" (the hits asked for),
    "fix" (the fix can't be explored on these hits), "range" (a size outside the player's own range) or
    "data" (a file the answer needs can't be read)."""

    def __init__(self, why: str, kind: str) -> None:
        self.why, self.kind = why, kind
        super().__init__(why)


@dataclass
class Setup:
    """What one slider works on: the hits, and the finder that would answer for them."""

    table: HitTable
    rows: list[dict[str, Any]]
    block: str | None  # the block the hits were taken from, or None when hit ids were given
    baseline: Baseline | None
    noise: Noise
    finder: LearnedFinder | None  # None: RULES
    hits: fixes.Hits | None  # the learned search's own per-hit set-up (skeletons, base measurements)
    results: "OrderedDict[tuple[str, float], dict[str, Any]]" = field(default_factory=OrderedDict)

    @property
    def basis(self) -> str:
        return self.finder.basis if self.finder else RULES_BASIS


# ---- refusing, and picking the hits ----------------------------------------------------------------------

def blind_reason(table: HitTable) -> str | None:
    """Why this table can't be explored, or None. A blind or trial table never can."""
    if is_blind_table(table) or role_of(table.session) == "trial":
        return (f"session {table.session} is being run blind (a trial session, trial blocks T01 to T99 in its "
                "table, or GHOST_BLIND set), so the what-if slider is off: nothing is explored while the trials "
                "run. The coach's own pick and its logged prediction are not touched.")
    return None


def pick_rows(table: HitTable, hit_ids: list[str] | None = None,
              block: str | None = None) -> tuple[list[dict[str, Any]], str | None]:
    """(the hits, their block or None): the ids given, else one block's hits, else the last block's. At most
    MAX_HITS_PER_CALL, the coach's own limit; of a longer block the last ones are kept."""
    if hit_ids:
        ids = list(dict.fromkeys(str(h) for h in hit_ids))
        if len(ids) > MAX_HITS_PER_CALL:
            raise WhatIfRefused(f"at most {MAX_HITS_PER_CALL} hits at a time, and {len(ids)} were given", "hits")
        try:
            rows = [table.row(h) for h in ids]
        except HitTableError as exc:
            raise WhatIfRefused(str(exc), "hits") from None
        name = None
    else:
        if not table.rows:
            raise WhatIfRefused(f"session {table.session} has no hits", "hits")
        name = str(table.rows[-1].get("block")) if block is None else str(block)
        rows = [r for r in table.rows if str(r.get("block")) == name][-MAX_HITS_PER_CALL:]
        if not rows:
            known = ", ".join(dict.fromkeys(str(r.get("block")) for r in table.rows))
            raise WhatIfRefused(f"no block {name!r} in session {table.session}; its blocks are {known}", "hits")
    xs = [x for x in (finite(r.get("wall_x_m")) for r in rows) if x is not None]
    if xs and statistics.median(xs) > STRAIGHT_MAX_WALL_X_M:
        raise WhatIfRefused(
            f"not straight drives: these hits' median struck the front wall past its middle, more than "
            f"{STRAIGHT_MAX_WALL_X_M:g} m from the forehand side wall. Only forehand straight drives are predicted.",
            "hits")
    return rows, name


# ---- the set-up, kept between slider moves -----------------------------------------------------------------

_lock = threading.RLock()  # one what-if at a time: a dragged slider never piles work up
_setups: "OrderedDict[tuple, Setup]" = OrderedDict()


def _stamp(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _key(table: HitTable, rows: list[dict[str, Any]], block: str | None, models_dir: Path | None,
         baselines_dir: Path) -> tuple | None:
    """Changes whenever the hit table, the stored model or the baseline is written again. None for a table
    that is not a file on disk (made up in memory): such a set-up is never kept."""
    src = Path(table.source)
    stamp = _stamp(src if src.is_absolute() else REPO_ROOT / src)
    if stamp is None:
        return None
    try:
        others = (_stamp(model_path(table.player, models_dir)), _stamp(baseline_path(table.player, baselines_dir)))
    except ValueError:  # a player id that can't be a file name: no stored model, no saved baseline
        others = (None, None)
    return (table.source, stamp, table.session, table.player, table.mock, len(table.rows), block,
            tuple(str(r["hit_id"]) for r in rows), str(models_dir), str(baselines_dir), *others)


def setup(table: HitTable, hit_ids: list[str] | None = None, block: str | None = None, *,
          models_dir: Path | None = None, baselines_dir: Path = BASELINES_DIR, cache: bool = True) -> Setup:
    """The hits and the finder for one slider. Raises WhatIfRefused for a blind or trial table (before
    anything else is read), for hits that can't be used, or for a baseline file that can't be read."""
    why = blind_reason(table)
    if why:
        raise WhatIfRefused(why, "blind")
    rows, name = pick_rows(table, hit_ids, block)
    key = _key(table, rows, name, models_dir, baselines_dir) if cache else None
    with _lock:
        if key is not None and key in _setups:
            _setups.move_to_end(key)
            return _setups[key]
        try:
            baseline = baseline_for_table(table, baselines_dir)
        except BaselineError as exc:
            raise WhatIfRefused(f"the player's baseline can't be read: {exc}", "data") from None
        try:
            finder = learned_finder(table, blind=False, models_dir=models_dir)  # the coach's own decision
        except ModelStoreError as exc:  # learned_finder already falls back to RULES; kept for a bad player id
            raise WhatIfRefused(f"the stored model can't be read: {exc}", "data") from None
        hits = fixes.Hits(finder.model, table, rows, finder.sessions_dir) if finder else None
        s = Setup(table=table, rows=rows, block=name, baseline=baseline, noise=noise_for(baseline), finder=finder,
                  hits=hits)
        if key is not None:
            _setups[key] = s
            while len(_setups) > MAX_SETUPS:
                _setups.popitem(last=False)
        return s


def clear_cache() -> None:
    with _lock:
        _setups.clear()


# ---- the room: the finder's own limits ---------------------------------------------------------------------

def limits(s: Setup, fix: str) -> dict[str, Any]:
    """One fix on these hits: its column, the hits' median now, the player's own range and the room left
    that way ("available": True), or why it can't be explored ("available": False, "why")."""
    if fix not in FIX_COLUMNS:
        raise WhatIfRefused(f"unknown fix {fix!r}; known fixes: {sorted(FIX_COLUMNS)}", "fix")
    column, sign = FIX_COLUMNS[fix]
    out: dict[str, Any] = {"fix": fix, "column": column, "unit": unit_of(column) if column else None,
                           "sign": sign, "available": False}
    edit = FIXES[fix][0]

    def no(why: str, **extra: Any) -> dict[str, Any]:
        return {**out, **extra, "why": why}

    if s.hits is not None:  # learned: the search's own sizes
        if not s.hits.rows:
            return no(f"no hit can be predicted ({'; '.join(sorted({w for _, w in s.hits.left_out})) or 'no hits'})")
        sizes, own, why = fixes.sizes_for(s.hits, fix)
        if why:
            return no(why, own_range=None if own is None else [own[0], own[1]])
        room = sizes[-1] / fixes.SIZE_STEPS[-1]
        now = statistics.median(float(r[column]) for r in s.hits.rows)
    else:  # RULES: the same cap smallest_fix puts on every candidate
        if column is None:
            return no(f"{fix} changes nothing the hit table measures, so it cannot be simulated")
        if rules_fix.ball_model(column) is None:
            return no(rules_fix.hit_prediction(s.table, s.rows[0], rules_fix.Change(fix, column, sign, 1.0))["why"])
        room, _, own = rules_fix.capped_size(s.table, s.rows, column, sign, EDITS[edit]["max_abs"], fix, s.baseline)
        vals = [v for v in (finite(r.get(column)) for r in s.rows) if v is not None]
        if not vals:
            return no(f"none of these hits has a measured {column}")
        if own is None:
            return no(f"no own range for {column} yet (it needs a frozen baseline, or 10 clean hits today), so "
                      "there is no edge for a size to stay inside")
        now = statistics.median(vals)
        if room < rules_fix.MIN_RULE_CHANGE.get(EDITS[edit]["unit"], 0.0):
            return no("no room: the hits are already at the edge of the player's own range that way",
                      own_range=[own[0], own[1]], now=now)
    return {**out, "available": True, "now": now, "own_range": [own[0], own[1]], "room": room,
            "edit_limit": EDITS[edit]["max_abs"]}


def options(s: Setup) -> dict[str, Any]:
    """What the slider can ask for these hits: every fix with its room, or why it can't be explored."""
    counts: "OrderedDict[str, int]" = OrderedDict()
    for r in s.table.rows:
        counts[str(r.get("block"))] = counts.get(str(r.get("block")), 0) + 1
    return {
        **_head(s),
        "blocks": [{"block": b, "hits": n} for b, n in counts.items()],
        "fixes": [limits(s, f) for f in FIXES],
        "size_steps": list(fixes.SIZE_STEPS),
        "max_hits": MAX_HITS_PER_CALL,
    }


def _head(s: Setup) -> dict[str, Any]:
    t = s.table
    geo = t.geometry
    head: dict[str, Any] = {
        "session": t.session, "mock": t.mock, "label": LABEL, "data_label": t.data_label,
        "basis": s.basis, "learned": s.finder is not None, "hand": geo.hand,
        "block": s.block, "hit_ids": [str(r["hit_id"]) for r in s.rows],
        "target": {"wall_x_m": float(geo.forehand_x(float(geo.target[0]))), "wall_y_m": float(geo.target[1]),
                   "label": t.geometry_label},
    }
    if t.mock:
        head["warning"] = MOCK_WARNING
    return head


# ---- one fix at one size ------------------------------------------------------------------------------------

def _size(lim: dict[str, Any], share: float | None, size: float | None) -> tuple[float, float]:
    """(size, share), checked against the room. Raises WhatIfRefused("range") beyond it."""
    if (share is None) == (size is None):
        raise WhatIfRefused("give share (a share of the room left in the player's own range) or size (the "
                            "column change), not both", "range")
    room, unit = lim["room"], lim["unit"] or ""
    lo, hi = lim["own_range"]
    inside = (f"at most {room:.3g} {unit} is left before {lim['column']} leaves the player's own range "
              f"({lo:.3g} to {hi:.3g} {unit}, the 10th to 90th percentile), and nothing is extrapolated")
    if share is not None:
        share = float(share)
        if not (math.isfinite(share) and 0.0 < share <= 1.0):
            raise WhatIfRefused(f"a share must be above 0 and at most 1, got {share:g}: {inside}", "range")
        return room * share, share
    size = float(size if size is not None else math.nan)
    if not (math.isfinite(size) and size > 0.0):
        raise WhatIfRefused(f"a size must be above 0, got {size:g}", "range")
    if size > room * (1.0 + 1e-9):
        raise WhatIfRefused(f"a change of {size:.3g} {unit} is outside the player's own range: {inside}", "range")
    return size, min(1.0, size / room)


def _pcts(values: Any) -> dict[str, float]:
    return {f"p{p:g}": float(np.percentile(np.asarray(values, float), p)) for p in PCTS}


def _learned(s: Setup, lim: dict[str, Any], fix: str, size: float) -> dict[str, Any]:
    """model/fix.py evaluate_change, one step at a time so each hit is edited once: edit_hit for every hit,
    then predict_gain, the search's own gain. The range of the point comes from the draws predict_gain made."""
    hits = s.hits
    assert hits is not None
    feats, methods = [], set()
    for r in hits.rows:
        f, how = fixes.edit_hit(hits, r, fix, size)
        if f is None:
            raise WhatIfRefused(f"no PREDICTED ball for {fix} on these hits: {how}", "fix")
        feats.append(f)
        methods.add(how)
    column, own = lim["column"], lim["own_range"]
    after = statistics.median(f[column] for f in feats)
    if not (own[0] - 1e-9 <= after <= own[1] + 1e-9):  # the search drops such a size
        raise WhatIfRefused(f"the changed {column} would leave the player's own range", "range")
    g = fixes.predict_gain(hits, feats)
    changes = {c: statistics.median(f[c] - float(r[c]) for f, r in zip(feats, hits.rows)) for c in hits.model.features}
    wx = np.array([float(r["wall_x_m"]) for r in hits.rows])
    wy = np.array([float(r["wall_y_m"]) for r in hits.rows])
    # The same draws predict_gain made for the gain's range: its seed, wall height first, then sideways.
    rng = np.random.default_rng(0)
    X0, X1 = hits.X(), hits.X(feats)
    _, dy = fixes._draw_changes(hits.model, X0, X1, "wall_y_m", fixes.DRAWS, rng)
    _, dx = fixes._draw_changes(hits.model, X0, X1, "wall_x_m", fixes.DRAWS, rng)
    method = " and ".join(sorted(methods))
    return {
        "gain": g, "used": hits.rows, "left_out": list(hits.left_out),
        "measured": (float(wx.mean()), float(wy.mean())),
        "predicted": (float(wx.mean() + g["wall_x_change_m"]), float(wy.mean() + g["wall_y_change_m"])),
        "range_x": _pcts((wx[None, :] + dx).mean(axis=1)), "range_y": _pcts((wy[None, :] + dy).mean(axis=1)),
        "range_basis": LEARNED_RANGE.format(draws=fixes.DRAWS),
        "miss_now_m": g["miss_now_m"], "miss_after_m": g["miss_after_m"],
        "after": after, "method": method, "changes": {c: v for c, v in changes.items() if abs(v) > 1e-9},
        "model": f"{s.basis} ({method})", "speed_change_mps": g.get("speed_change_mps"),
        "detectable_cm": s.noise.detectable_cm(g["hits"], RETEST_BALLS),
    }


def _rules(s: Setup, lim: dict[str, Any], fix: str, size: float) -> dict[str, Any]:
    t = s.table
    try:
        change = rules_fix.change_for(fix, size)
    except FixError as exc:
        raise WhatIfRefused(str(exc), "fix") from None
    j = rules_fix.judge(t, s.rows, change, baseline=s.baseline, noise=s.noise)  # what predict_change wraps
    if j["gain"] is None:
        raise WhatIfRefused(f"no PREDICTED ball for {fix} on these hits: {j['why_no_gain']}", "fix")
    pairs = [(r, p) for r, p in zip(s.rows, j["preds"]) if p.get("available")]
    wx = [float(r["wall_x_m"]) for r, _ in pairs]
    wy = [float(r["wall_y_m"]) for r, _ in pairs]
    ks = ("low_k", "mid_k", "high_k")
    dx = {k: [float(t.geometry.forehand_x(float(p[k]["wall"][0]))) - x for (_, p), x in zip(pairs, wx)] for k in ks}
    dy = {k: [float(p[k]["wall"][1]) - y for (_, p), y in zip(pairs, wy)] for k in ks}
    mx, my = statistics.mean(wx), statistics.mean(wy)

    def spread(d: dict[str, list[float]], at: float) -> dict[str, float]:
        every = sorted(v for k in ks for v in d[k])
        if len(pairs) == 1:  # one hit: the ratio sweep itself, as gain_summary takes the gain's range
            lo, mid, hi = every[0], d["mid_k"][0], every[-1]
        else:
            lo, mid, hi = (percentile(every, p) for p in PCTS)
        return {"p10": at + lo, "p50": at + mid, "p90": at + hi}

    return {
        "gain": j["gain"], "used": [r for r, _ in pairs],
        "left_out": [(str(r["hit_id"]), p["why"]) for r, p in zip(s.rows, j["preds"]) if not p.get("available")],
        "measured": (mx, my),
        "predicted": (mx + statistics.mean(dx["mid_k"]), my + statistics.mean(dy["mid_k"])),
        "range_x": spread(dx, mx), "range_y": spread(dy, my),
        "range_basis": RULES_RANGE_ONE if len(pairs) == 1 else RULES_RANGE,
        "miss_now_m": statistics.mean(p["miss_now_m"] for _, p in pairs),
        "miss_after_m": statistics.mean(p["mid_k"]["miss_m"] for _, p in pairs),
        "after": lim["now"] + change.delta, "method": "column shifted directly (one change to one column)",
        "changes": {change.column: change.delta}, "model": j["basis"], "speed_change_mps": None,
        "detectable_cm": j["detectable_cm"],
    }


def explore(s: Setup, fix: str, *, share: float | None = None, size: float | None = None) -> dict[str, Any]:
    """One fix at one size on the set-up's hits: the MEASURED wall point, the PREDICTED one with its range,
    and the gain in cm (see the module docstring). Raises WhatIfRefused with the reason when it won't answer."""
    with _lock:
        lim = limits(s, fix)
        if not lim["available"]:
            raise WhatIfRefused(f"{fix} can't be explored on these hits: {lim['why']}", "fix")
        size, share = _size(lim, share, size)
        key = (fix, round(size, 9))
        if key in s.results:
            s.results.move_to_end(key)
            return copy.deepcopy(s.results[key])
        r = _learned(s, lim, fix, size) if s.hits is not None else _rules(s, lim, fix, size)
        g, unit = r["gain"], lim["unit"] or ""
        out = {
            **_head(s), "available": True, "fix": fix, "model": r["model"],
            "hits_used": [str(h["hit_id"]) for h in r["used"]],
            "left_out": [{"hit_id": h, "why": w} for h, w in r["left_out"]],
            "change": {"column": lim["column"], "unit": unit, "sign": lim["sign"], "size": size, "share": share,
                       "delta": lim["sign"] * size, "room": lim["room"], "now": lim["now"], "after": r["after"],
                       "own_range": lim["own_range"], "method": r["method"],
                       "also_changes": {c: v for c, v in r["changes"].items() if c != lim["column"]},
                       "label": LABEL},
            "measured": {"wall_x_m": r["measured"][0], "wall_y_m": r["measured"][1],
                         "miss_cm": 100.0 * r["miss_now_m"], "label": s.table.data_label, "hits": len(r["used"]),
                         "note": "the mean of these hits' own wall points"},
            "predicted": {"wall_x_m": r["predicted"][0], "wall_y_m": r["predicted"][1],
                          "miss_cm": 100.0 * r["miss_after_m"], "label": LABEL,
                          "range": {"wall_x_m": r["range_x"], "wall_y_m": r["range_y"], "basis": r["range_basis"]},
                          "note": "the measured point plus the PREDICTED change"},
            "gain_cm": {"low": g["low"], "middle": g["mid"], "high": g["high"], "hits": g["hits"], "label": LABEL,
                        "meaning": "how much closer to the target the ball lands (negative = further away)"},
            "retest": {"detectable_cm": r["detectable_cm"], "balls_before": g["hits"], "balls_after": RETEST_BALLS,
                       "beats_noise": bool(g["low"] > r["detectable_cm"]), "noise_label": s.noise.label,
                       "note": "the smallest gain a retest of that many balls can tell from the noise of the balls"},
            "speed_change_mps": r["speed_change_mps"],
        }
        s.results[key] = out
        while len(s.results) > MAX_RESULTS:
            s.results.popitem(last=False)
        return copy.deepcopy(out)


__all__ = ["LABEL", "Setup", "WhatIfRefused", "blind_reason", "clear_cache", "explore", "limits", "options",
           "pick_rows", "setup"]
