"""The nine tools the Claude coach agent calls. Owner: aryan.

Code measures, Claude decides and explains. Every tool returns plain JSON in which every
number is an object {"value", "unit", "label"}, with "unc" when there is an uncertainty.
Labels: MEASURED (the measuring code produced it for that hit), PREDICTED (simulated, or a
change the code proposes), MOCK (from the made-up fixture), ASSUMED (a standard or an
assumption, never measured). Results from the fixture also say "mock": true at the top.

    get_session()                        who, where, and which measurements to trust today
    get_swing(hit_id)                    one row of the hit table
    get_history(n)                       the last n hits, simple trends, the player's notebook
    find_smallest_fix(hit_ids)           single changes, the backed ones first (a change from Normal first)
    simulate(hit_id, change, size)       the PREDICTED ball for one change
    show(view, hit_id, caption, ...)     put the ghost, the wall panel and a caption on screen
    log_prediction(hit_ids, fix, ...)    write the prediction down, chained (coach/trial_log.py)
    compare_retest(prediction_id, ...)   the measured change against the logged prediction
    remember(note)                       one line in data/processed/players/<player>.json

Text Claude passes in (a caption, a hypothesis, a note) goes through the number checker
first: it may only hold numbers a tool returned in this turn.

The player's frozen baseline (coach/baseline.py) sets the own range, the Normal block a change is
measured from, and one ball's miss spread. A change is backed only when the low end of its
PREDICTED gain beats what a 5-ball retest can detect, near swings the player has played.

This module has no Anthropic SDK code. coach/session_agent.py wraps these methods as tools.
"""

from __future__ import annotations

import json
import math
import statistics
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from acoustic.geometry import SERVICE_LINE_M
from physics.ball import COURT_WIDTH_M, FRONT_OUT_M, TIN_M

from coach import trial_log
from coach.baseline import BASELINES_DIR, NEAR_K, Z80, Baseline, Noise, noise_for
from coach.baseline import for_table as baseline_for_table
from coach.hit_table import BALL, BODY, FEATURE_COLUMNS, TIMING, WATCH, unit_of
from coach.hits import REPO_ROOT, HitTable, HitTableError, finite, load_table
from coach.numbers import AllowedNumbers
from coach.rules_fix import (
    FIX_COLUMNS, RULES_BASIS, FixError, change_for, hit_prediction, own_range, predict_change, smallest_fix,
)
from coach.trial_design import RETEST_BALLS

TRIALS_DIR = REPO_ROOT / "data" / "processed" / "trials"
PLAYERS_DIR = REPO_ROOT / "data" / "processed" / "players"
MOCK_DIR = REPO_ROOT / "data" / "processed" / "mock"  # practice on the MOCK table never touches the real logs
PREDICTIONS_FILE = "predictions.jsonl"

DECIMALS = {"m": 2, "cm": 0, "m/s": 1, "km/h": 0, "deg": 1, "deg/s": 0, "s": 3, "ms": 1, "%": 0}
MAX_NOTE_CHARS = 200
MAX_CAPTION_CHARS = 160
MAX_HITS_PER_CALL = 30
VIEWS = ("ghost", "wall", "both")
AUTO = "auto"  # ToolContext.baseline: find it (the MOCK table's own, or the player's saved one)

TOOL_NAMES = ("get_session", "get_swing", "get_history", "find_smallest_fix", "simulate", "show",
              "log_prediction", "compare_retest", "remember")


class ToolInputError(ValueError):
    """Claude asked for something the tool cannot do. The message goes back to Claude."""


def _round(v: float, nd: int) -> float | int:
    r = round(v, nd)
    return int(r) if nd == 0 else r


def q(value: Any, unit: str, label: str, unc: Any = None, **extra: Any) -> dict[str, Any] | None:
    """A number the way the tools return it, or None when it was not measured."""
    v = finite(value)
    if v is None:
        return None
    nd = DECIMALS.get(unit, 2)
    out: dict[str, Any] = {"value": _round(v, nd), "unit": unit, "label": label}
    u = finite(unc)
    if u is not None:
        out["unc"] = _round(u, nd)
    out.update(extra)
    return out


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ToolContext:
    """What the tools share during one agent session."""

    table: HitTable
    trials_dir: Path = TRIALS_DIR
    players_dir: Path = PLAYERS_DIR
    allowed: AllowedNumbers = field(default_factory=AllowedNumbers)  # numbers the tools returned this turn
    clock: Callable[[], datetime] = _utc_now
    logged_this_turn: list[str] = field(default_factory=list)  # prediction ids written this turn
    fix_search_this_turn: dict[str, Any] | None = None  # the last find_smallest_fix result this turn
    baselines_dir: Path = BASELINES_DIR
    baseline: Baseline | None | str = AUTO  # AUTO finds it; None means no baseline

    def __post_init__(self) -> None:
        if self.baseline == AUTO:
            self.baseline = baseline_for_table(self.table, self.baselines_dir)

    @classmethod
    def for_table(cls, table: HitTable, **kwargs: Any) -> "ToolContext":
        """A context whose trial log and notebook match the table: the real ones, or MOCK copies."""
        if table.mock:
            kwargs.setdefault("trials_dir", MOCK_DIR / "trials")
            kwargs.setdefault("players_dir", MOCK_DIR / "players")
        return cls(table=table, **kwargs)

    @classmethod
    def from_files(cls, **kwargs: Any) -> "ToolContext":
        return cls.for_table(load_table(), **kwargs)

    def new_turn(self) -> None:
        self.allowed.clear()
        self.logged_this_turn = []
        self.fix_search_this_turn = None


class CoachTools:
    """The tool functions. Each returns a JSON-able dict. Bad input raises ToolInputError."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    # ---- helpers ---------------------------------------------------------------------

    @property
    def t(self) -> HitTable:
        return self.ctx.table

    @property
    def label(self) -> str:
        """The label of every number read from the hit table."""
        return self.t.data_label

    @property
    def b(self) -> Baseline | None:
        return self.ctx.baseline if isinstance(self.ctx.baseline, Baseline) else None

    @property
    def noise(self) -> Noise:
        return noise_for(self.b)

    def _baseline_info(self) -> dict[str, Any]:
        b = self.b
        if b is None:
            return {"frozen": False, "note": "no baseline built yet: own ranges come from today's session, there is "
                                             "no Normal block to compare with, and the miss spread is ASSUMED"}
        return {"frozen": not b.mock, "label": b.label, "sessions": list(b.sessions), "clean_drives": b.drives,
                "note": "built from the MOCK table itself" if b.mock else
                        "frozen from the training sessions: own ranges, the Normal block and the miss spread"}

    def _noise_info(self) -> dict[str, Any]:
        n = self.noise
        return {"miss_spread": q(100 * n.sd_m, "cm", n.label, note=n.source), "retest_balls": RETEST_BALLS}

    def _head(self) -> dict[str, Any]:
        head: dict[str, Any] = {"session": self.t.session, "mock": self.t.mock}
        if self.t.mock:
            head["warning"] = "MOCK data: made-up hits for building the agent, not measurements"
        return head

    def _row(self, hit_id: str) -> dict[str, Any]:
        try:
            return self.t.row(hit_id)
        except HitTableError as exc:
            raise ToolInputError(str(exc)) from None

    def _rows(self, hit_ids: list[str]) -> list[dict[str, Any]]:
        if not hit_ids:
            raise ToolInputError("give at least one hit_id")
        ids = list(dict.fromkeys(str(h) for h in hit_ids))
        if len(ids) > MAX_HITS_PER_CALL:
            raise ToolInputError(f"at most {MAX_HITS_PER_CALL} hits per call")
        return [self._row(h) for h in ids]

    def _check_text(self, text: str, what: str, limit: int) -> str:
        text = " ".join(str(text).split())  # one line
        if not text:
            raise ToolInputError(f"the {what} is empty")
        if len(text) > limit:
            raise ToolInputError(f"the {what} has {len(text)} characters; the limit is {limit}")
        bad = self.ctx.allowed.unsourced(text)
        if bad:
            raise ToolInputError(
                f"the {what} uses numbers that no tool returned in this turn: {', '.join(bad)}. "
                "Use only numbers from this turn's tool results, or none.")
        return text

    def _value(self, row: dict[str, Any], col: str, **extra: Any) -> dict[str, Any] | None:
        """One hit-table cell as a labelled number with its unit and uncertainty."""
        unc = None
        if col == "speed_launch_mps":
            unc = row.get("speed_launch_unc_mps")
        elif col in ("wall_x_m", "wall_y_m", "miss_m"):
            unc = row.get("wall_unc_m")
        if col == "flight_time_s":
            v = finite(row.get(col))
            return q(None if v is None else 1000.0 * v, "ms", self.label, **extra)
        return q(row.get(col), unit_of(col) or "", self.label, unc, **extra)

    def _fh(self, court_x: float) -> float:
        """Court x as the distance from the forehand side wall (the hit table's wall_x_m)."""
        return self.t.geometry.forehand_x(court_x)

    def _gain(self, mid: float, low: float, high: float, **extra: Any) -> dict[str, Any]:
        return {"middle": q(mid, "cm", "PREDICTED"), "low": q(low, "cm", "PREDICTED"),
                "high": q(high, "cm", "PREDICTED"), "clears_zero": low > 0,
                "meaning": "how much closer to the target the ball lands (negative = further away)", **extra}

    # ---- 1. get_session ----------------------------------------------------------------

    def get_session(self) -> dict[str, Any]:
        t, geo, pos = self.t, self.t.geometry, self.t.geometry_label
        rows = t.rows

        def trust(col: str) -> dict[str, Any]:
            counts = {k: sum(r.get(col) == k for r in rows) for k in ("auto", "hand", "failed")}
            share = (counts["auto"] + counts["hand"]) / max(1, len(rows))
            return {**counts, "usable": q(100 * share, "%", self.label),
                    "verdict": "trust" if share >= 0.8 else "check first: many failed"}

        speed_unc = [100 * u / s for u, s in ((finite(r.get("speed_launch_unc_mps")), finite(r.get("speed_launch_mps")))
                                              for r in rows) if u is not None and s]
        sync_unc = [v for v in (finite(r.get("sync_unc_ms")) for r in rows) if v is not None]
        blocks: list[dict[str, Any]] = []
        for r in rows:
            if not blocks or blocks[-1]["block"] != r.get("block"):
                blocks.append({"block": r.get("block"), "hits": 0, "first_hit_id": r["hit_id"]})
            blocks[-1]["hits"] += 1
            blocks[-1]["last_hit_id"] = r["hit_id"]
        return {
            **self._head(),
            "player": t.player,
            "hand": geo.hand,
            "stroke": "forehand straight drive",
            "hit_table": t.source,
            "court": {"width": q(COURT_WIDTH_M, "m", "ASSUMED", note="standard court"),
                      "tin_top": q(TIN_M, "m", "ASSUMED"),
                      "service_line": q(SERVICE_LINE_M, "m", "ASSUMED"),
                      "front_out_line": q(FRONT_OUT_M, "m", "ASSUMED")},
            "positions_label": pos,
            "phone": {"from_front_wall": q(geo.phone[2], "m", pos),
                      "from_forehand_wall": q(self._fh(geo.phone[0]), "m", pos),
                      "height": q(geo.phone[1], "m", pos)},
            "hitting_spot": {"from_front_wall": q(geo.contact[2], "m", pos),
                             "from_forehand_wall": q(self._fh(geo.contact[0]), "m", pos)},
            "target": {"from_forehand_wall": q(self._fh(geo.target[0]), "m", pos),
                       "height": q(geo.target[1], "m", pos), "note": "on the front wall"},
            "hits": len(rows),
            "clean_hits": sum(bool(r.get("clean")) for r in rows),
            "blocks": blocks,
            "trust": {
                "contact_time": trust("src_contact"),
                "wall_time": trust("src_wall_time"),
                "wall_point": trust("src_wall_point"),
                "speed_uncertainty_median": q(statistics.median(speed_unc) if speed_unc else None, "%", self.label),
                "watch_sync_uncertainty_median": q(statistics.median(sync_unc) if sync_unc else None, "ms",
                                                   self.label),
            },
            "fix_finder": RULES_BASIS,
            "baseline": self._baseline_info(),
            "retest_noise": self._noise_info(),
        }

    # ---- 2. get_swing ------------------------------------------------------------------

    def get_swing(self, hit_id: str) -> dict[str, Any]:
        r = self._row(hit_id)
        speed, unc = finite(r.get("speed_launch_mps")), finite(r.get("speed_launch_unc_mps"))
        miss = finite(r.get("miss_m"))
        ball = {c: self._value(r, c) for c in ("speed_launch_mps", "speed_wall_mps", "wall_x_m", "wall_y_m",
                                                 "miss_m", "launch_elev_deg", "launch_dir_deg")}
        if ball["wall_x_m"]:
            ball["wall_x_m"]["note"] = "from the forehand side wall"
        if ball["launch_dir_deg"]:
            ball["launch_dir_deg"]["note"] = "+ = towards the right wall"
        ball["speed_launch_kmh"] = q(None if speed is None else 3.6 * speed, "km/h", self.label,
                                     None if unc is None else 3.6 * unc)
        ball["speed_launch_unc_pct"] = q(100 * unc / speed if speed and unc is not None else None, "%", self.label)
        ball["miss_cm"] = q(None if miss is None else 100 * miss, "cm", self.label,
                            note="distance from the target on the front wall")
        body = {c: self._value(r, c) for c in BODY}
        if body.get("elbow_deg"):
            body["elbow_deg"]["note"] = "180 = straight arm"
        if body.get("shoulder_turn_deg"):
            body["shoulder_turn_deg"]["note"] = "turn held at contact"
        return {
            **self._head(),
            "hit_id": r["hit_id"], "block": r.get("block"), "hit_no": r.get("hit_no"),
            "clip": r.get("clip"), "contact_frame": r.get("contact_frame"),
            "timing": {"t_contact": self._value(r, "t_contact_s"), "t_wall": self._value(r, "t_wall_s"),
                       "flight_time": self._value(r, "flight_time_s")},
            "ball": ball,
            "body_at_contact": body,
            "watch_at_contact": {c: self._value(r, c) for c in WATCH},
            "quality": {k: r.get(k) for k in ("src_contact", "src_wall_time", "src_wall_point", "clean")},
            "not_measured": [c for c in (*TIMING, *BALL, *BODY, *WATCH) if finite(r.get(c)) is None],
        }

    # ---- 3. get_history ----------------------------------------------------------------

    def get_history(self, n: int = 8) -> dict[str, Any]:
        n = int(n)
        if not 1 <= n <= 200:
            raise ToolInputError("n must be between 1 and 200")
        rows = self.t.last(n)
        hits = [{"hit_id": r["hit_id"], "block": r.get("block"), "clean": r.get("clean"),
                 "speed_launch_mps": self._value(r, "speed_launch_mps"),
                 "wall_x_m": self._value(r, "wall_x_m"), "wall_y_m": self._value(r, "wall_y_m"),
                 "miss_m": self._value(r, "miss_m"),
                 "shoulder_turn_deg": self._value(r, "shoulder_turn_deg"),
                 "launch_dir_deg": self._value(r, "launch_dir_deg")} for r in rows]
        trends: dict[str, Any] = {}
        for col in ("speed_launch_mps", "wall_x_m", "wall_y_m", "miss_m", "launch_dir_deg", *FEATURE_COLUMNS):
            vals = [v for v in (finite(r.get(col)) for r in rows) if v is not None]
            if len(vals) < 4:
                continue
            half = len(vals) // 2
            first, second = statistics.mean(vals[:half]), statistics.mean(vals[half:])
            unit = unit_of(col) or ""
            trends[col] = {"mean": q(statistics.mean(vals), unit, self.label),
                           "sd": q(statistics.stdev(vals), unit, self.label),
                           "first_half_mean": q(first, unit, self.label),
                           "second_half_mean": q(second, unit, self.label),
                           "change": q(second - first, unit, self.label), "hits": len(vals)}
        return {**self._head(), "hits_returned": len(rows), "hits": hits, "trends": trends,
                "notebook": self._notebook()["notes"][-10:]}

    # ---- 4. find_smallest_fix ----------------------------------------------------------

    def find_smallest_fix(self, hit_ids: list[str]) -> dict[str, Any]:
        rows = self._rows(hit_ids)
        found = smallest_fix(self.t, rows, baseline=self.b, noise=self.noise)
        noise: Noise = found["noise"]
        cands = []
        for i, c in enumerate(found["candidates"], start=1):
            unit = unit_of(c["column"]) or ""
            item: dict[str, Any] = {
                "rank": i, "fix": c["fix"], "changes": c["column"], "why_suggested": c["source"],
                "size": q(c["size"], unit, "PREDICTED", note="the change to make, kept inside the player's own range"),
                "fires_on": c["fires_on"],
                "capped_by_own_range": c["capped_by_own_range"],
                "own_range": None if c["own_range"] is None else {
                    "p10": q(c["own_range"][0], unit, self.label), "p90": q(c["own_range"][1], unit, self.label)},
            }
            if c.get("aim_error_deg") is not None:
                item["aim_error"] = q(c["aim_error_deg"], "deg", self.label,
                                      note="median launch direction minus the line to the target")
            if c.get("height_error_deg") is not None:
                item["height_error"] = q(c["height_error_deg"], "deg", self.label,
                                         note="median launch angle minus the angle that reaches the target's height")
            if c.get("rule"):
                item["rule"] = {"threshold": q(c["rule"]["threshold"], "deg", "ASSUMED"),
                                "target": q(c["rule"]["target"], "deg", "ASSUMED")}
            if c.get("deviation"):
                d, bl = c["deviation"], self.b.label if self.b else self.label
                item["change_from_normal"] = {
                    "now": q(d["now"], unit, self.label, note="median of these hits"),
                    "normal": q(d["normal"], unit, bl, note="median of the player's Normal block"),
                    "spreads_from_normal": q(d["z"], "sd", bl, note="(now - Normal median) / the Normal block's spread"),
                }
            if c["gain"]:
                g = c["gain"]
                item["gain"] = self._gain(g["mid"], g["low"], g["high"], hits_used=g["hits"])
                item["model"] = c["basis"]
                lo, hi = c["measured_range"]
                item["retest"] = {
                    "detectable": q(c["detectable_cm"], "cm", noise.label,
                                    note="the smallest gain a retest can tell from the noise of the balls"),
                    "beats_noise": c["beats_noise"],
                    "measured_range": {"low": q(lo, "cm", "PREDICTED"), "high": q(hi, "cm", "PREDICTED"),
                                       "note": "80% range of the gain the retest should measure, the noise of "
                                               "the balls included"},
                    "balls_before": c["balls_before"], "balls_after": c["balls_after"],
                }
            else:
                item["gain"] = None
                item["why_no_gain"] = c.get("why_no_gain")
            item["near_swings"] = None if c["near_hits"] is None else {
                "training_drives_near": c["near_hits"], "needed": NEAR_K,
                "note": "training drives near the changed swing; with fewer, the changed swing is one the player "
                        "never played"}
            item["clears_zero"] = c["clears_zero"]
            item["backed"] = c["backed"]
            cands.append(item)
        rec = next((c for c in cands if c["backed"]), None)
        result = {
            **self._head(), "basis": RULES_BASIS, "label": "PREDICTED", "hit_ids": [r["hit_id"] for r in rows],
            "baseline": self._baseline_info(), "retest_noise": self._noise_info(),
            "candidates": cands,
            "recommended": None if rec is None else {"fix": rec["fix"], "size": rec["size"], "rank": rec["rank"]},
            "decline": None if rec is not None else (
                "No change is backed: none has a PREDICTED gain whose low end beats what a retest can detect, on a "
                "swing near ones the player has played. Say there is no fix you can back, and give no fix and no cue."),
            "not_checked": found["not_checked"],
        }
        self.ctx.fix_search_this_turn = result
        return result

    # ---- 5. simulate -------------------------------------------------------------------

    def simulate(self, hit_id: str, change: str, size: float) -> dict[str, Any]:
        row = self._row(hit_id)
        try:
            ch = change_for(change, size)
        except FixError as exc:
            raise ToolInputError(str(exc)) from None
        unit = unit_of(ch.column) or ""
        now = finite(row.get(ch.column))
        after = None if now is None else now + ch.delta
        own = own_range(self.t, ch.column, self.b)
        result: dict[str, Any] = {
            **self._head(), "basis": RULES_BASIS, "hit_id": row["hit_id"],
            "change": {"fix": ch.fix, "column": ch.column, "size": q(ch.size, unit, "PREDICTED"),
                       "from": q(now, unit, self.label), "to": q(after, unit, "PREDICTED"),
                       "inside_own_range": None if (own is None or after is None) else own[0] <= after <= own[1],
                       "own_range": None if own is None else {"p10": q(own[0], unit, self.label),
                                                              "p90": q(own[1], unit, self.label)}},
        }
        pred = hit_prediction(self.t, row, ch)
        if not pred["available"]:
            result.update(available=False, why=pred["why"])
            return result
        lo, mid, hi = pred["low_k"], pred["mid_k"], pred["high_k"]
        gains = sorted(p["gain_cm"] for p in (lo, mid, hi))
        xs = sorted(round(self._fh(p["wall"][0]), 2) for p in (lo, hi))
        result.update(
            available=True, label="PREDICTED", model=pred["basis"],
            ball_now={"wall_x_m": self._value(row, "wall_x_m"), "wall_y_m": self._value(row, "wall_y_m"),
                      "miss": q(pred["miss_now_m"], "m", self.label),
                      "launch_dir_deg": self._value(row, "launch_dir_deg")},
            ball_after={"wall_x_m": q(self._fh(mid["wall"][0]), "m", "PREDICTED", range=xs),
                        "wall_y_m": q(mid["wall"][1], "m", "PREDICTED"),
                        "miss": q(mid["miss_m"], "m", "PREDICTED"),
                        "launch_dir_deg": q(mid["launch_dir_deg"], "deg", "PREDICTED")},
            gain=self._gain(mid["gain_cm"], gains[0], gains[-1]),
        )
        return result

    # ---- 6. show -----------------------------------------------------------------------

    def show(self, view: str, hit_id: str, caption: str, fix: str | None = None,
             size: float | None = None) -> dict[str, Any]:
        if view not in VIEWS:
            raise ToolInputError(f"view must be one of {list(VIEWS)}")
        row = self._row(hit_id)
        caption = self._check_text(caption, "caption", MAX_CAPTION_CHARS)
        display: dict[str, Any] = {"view": view, "hit_id": row["hit_id"], "caption": caption,
                                   "hand": self.t.geometry.hand, "mock": self.t.mock, "fix": None}
        predicted = None
        if fix is not None or size is not None:
            if fix is None or size is None:
                raise ToolInputError("give both fix and size, or neither")
            try:
                ch = change_for(fix, size)
            except FixError as exc:
                raise ToolInputError(str(exc)) from None
            display["fix"] = {"fix": ch.fix, "column": ch.column,
                              "size": q(ch.size, unit_of(ch.column) or "", "PREDICTED")}
            pred = hit_prediction(self.t, row, ch)
            if pred["available"]:
                m, lo, hi = pred["mid_k"], pred["low_k"], pred["high_k"]
                predicted = {"wall_x_m": round(self._fh(m["wall"][0]), 3), "wall_y_m": round(float(m["wall"][1]), 3),
                             "range_wall_x_m": sorted(round(self._fh(p["wall"][0]), 3) for p in (lo, hi)),
                             "label": "PREDICTED"}
        if view in ("wall", "both"):
            target = self.t.geometry.target
            display["wall"] = {
                "width_m": COURT_WIDTH_M, "tin_m": TIN_M, "service_line_m": SERVICE_LINE_M, "out_line_m": FRONT_OUT_M,
                "x_from": "forehand side wall",
                "target": {"wall_x_m": round(self._fh(target[0]), 3), "wall_y_m": round(float(target[1]), 3),
                           "label": self.t.geometry_label},
                "this_hit": {"wall_x_m": finite(row.get("wall_x_m")), "wall_y_m": finite(row.get("wall_y_m")),
                             "label": self.label},
                "same_block": [{"hit_id": r["hit_id"], "wall_x_m": finite(r.get("wall_x_m")),
                                "wall_y_m": finite(r.get("wall_y_m"))}
                               for r in self.t.rows if r.get("block") == row.get("block") and r is not row
                               and finite(r.get("wall_x_m")) is not None and finite(r.get("wall_y_m")) is not None],
                "predicted": predicted,
            }
        if view in ("ghost", "both"):
            display["ghost"] = {"clip": row.get("clip"), "contact_frame": row.get("contact_frame"),
                                "note": "the 3D ghost replays this clip's skeleton with the fix applied"}
        return {**self._head(), "shown": True, "display": display}

    # ---- 7. log_prediction -------------------------------------------------------------

    def log_prediction(self, hit_ids: list[str], fix: str, size: float, hypothesis: str) -> dict[str, Any]:
        if self.ctx.logged_this_turn:
            raise ToolInputError(f"one prediction per turn: {self.ctx.logged_this_turn[-1]} is already logged")
        rows = self._rows(hit_ids)
        hypothesis = self._check_text(hypothesis, "hypothesis", MAX_NOTE_CHARS)
        try:
            ch = change_for(fix, size)
            pred = predict_change(self.t, rows, ch, baseline=self.b, noise=self.noise)
        except FixError as exc:
            raise ToolInputError(str(exc)) from None
        g = pred["gain"]
        if g["low"] <= 0:
            raise ToolInputError(
                f"not logged: the PREDICTED gain for {ch.fix} on these hits has a low end of {g['low']:.0f} cm, "
                "so it could make things worse. Pick a change whose low end is above zero, or decline.")
        if not pred["beats_noise"]:
            raise ToolInputError(
                f"not logged: the PREDICTED gain for {ch.fix} has a low end of {g['low']:.0f} cm, and a retest of "
                f"{pred['balls_after']} balls can only tell {pred['detectable_cm']:.0f} cm from noise. Pick a backed "
                "change, or decline.")
        if pred["off_manifold"]:
            raise ToolInputError(
                f"not logged: only {pred['near_hits']} of the player's training drives are near the changed swing "
                f"(at least {NEAR_K} needed), so it is a swing they have never played. Pick another change, or decline.")
        unit = unit_of(ch.column) or ""
        noise: Noise = pred["noise"]
        lo, hi = pred["measured_range"]
        pid = f"pred-{uuid.uuid4().hex[:10]}"
        entry = {
            "kind": "prediction", "id": pid, "time": self.ctx.clock().isoformat(timespec="seconds"),
            "session": self.t.session, "player": self.t.player, "mock": self.t.mock, "basis": RULES_BASIS,
            "hit_ids": [r["hit_id"] for r in rows], "fix": ch.fix, "column": ch.column,
            "size": round(ch.size, 2), "size_unit": unit,
            "column_before": None if pred["column_now"] is None else round(pred["column_now"], 2),
            "miss_before_m": round(pred["miss_now_m"], 3), "miss_after_m": round(pred["miss_after_m"], 3),
            "gain_cm": {"middle": round(g["mid"], 1), "low": round(g["low"], 1), "high": round(g["high"], 1)},
            "retest_gain_cm": {"low": round(lo, 1), "high": round(hi, 1)},
            "noise": {"miss_sd_m": round(noise.sd_m, 3), "label": noise.label, "source": noise.source,
                      "balls_before": pred["balls_before"], "balls_after": pred["balls_after"],
                      "se_cm": round(pred["se_cm"], 1), "detectable_cm": round(pred["detectable_cm"], 1)},
            "near_hits": pred["near_hits"],
            "baseline": None if self.b is None else {"sessions": list(self.b.sessions), "built": self.b.built,
                                                     "mock": self.b.mock},
            "speed_change_mps": None,
            "speed_note": "the RULES model changes aim or launch angle only; it predicts no change in speed",
            "hypothesis": hypothesis, "model": pred["basis"],
        }
        try:
            written = trial_log.append(self.ctx.trials_dir / PREDICTIONS_FILE, entry)
        except trial_log.TrialLogError as exc:
            raise ToolInputError(f"the trial log is broken, so nothing was written: {exc}") from None
        self.ctx.logged_this_turn.append(pid)
        return {
            **self._head(), "logged": True, "prediction_id": pid, "time": written["time"],
            "hash": written["hash"][:12], "basis": RULES_BASIS,
            "fix": ch.fix, "size": q(ch.size, unit, "PREDICTED"),
            "predicted_gain": self._gain(g["mid"], g["low"], g["high"], hits_used=g["hits"]),
            "retest_range": {"low": q(lo, "cm", "PREDICTED"), "high": q(hi, "cm", "PREDICTED"),
                             "note": "80% range of the gain the retest should measure, the noise of the balls included"},
            "detectable": q(pred["detectable_cm"], "cm", noise.label),
            "miss_before": q(pred["miss_now_m"], "m", self.label),
            "miss_after": q(pred["miss_after_m"], "m", "PREDICTED"),
            "note": "locked: every later line chains to this line's hash, so it cannot be edited",
        }

    # ---- 8. compare_retest -------------------------------------------------------------

    def compare_retest(self, prediction_id: str, hit_ids: list[str]) -> dict[str, Any]:
        path = self.ctx.trials_dir / PREDICTIONS_FILE
        try:
            pred = trial_log.find(path, prediction_id)
        except trial_log.TrialLogError as exc:
            raise ToolInputError(str(exc)) from None
        if pred["session"] != self.t.session:
            raise ToolInputError(f"{prediction_id} was logged for session {pred['session']}, not {self.t.session}")
        after = self._rows(hit_ids)
        before = self._rows(pred["hit_ids"])
        overlap = sorted(set(pred["hit_ids"]) & {r["hit_id"] for r in after})
        if overlap:
            raise ToolInputError(f"retest hits must be new hits; these were in the prediction: {overlap}")

        def misses(rows: list[dict[str, Any]]) -> list[float]:
            return [v for v in (finite(r.get("miss_m")) for r in rows) if v is not None]

        mb, ma = misses(before), misses(after)
        if not mb or not ma:
            raise ToolInputError("the retest needs hits with a measured wall point, before and after")
        gain = 100 * (statistics.mean(mb) - statistics.mean(ma))
        se = 100 * math.sqrt((statistics.variance(mb) / len(mb) if len(mb) > 1 else 0.0)
                             + (statistics.variance(ma) / len(ma) if len(ma) > 1 else 0.0))
        col = pred["column"]
        cb = [v for v in (finite(r.get(col)) for r in before) if v is not None]
        ca = [v for v in (finite(r.get(col)) for r in after) if v is not None]
        made = statistics.mean(ca) - statistics.mean(cb) if (ca and cb) else None
        asked = FIX_COLUMNS[pred["fix"]][1] * pred["size"]
        g = pred["gain_cm"]
        rg = pred.get("retest_gain_cm") or {"low": g["low"], "high": g["high"]}  # older lines: the model's range
        verdict = {
            "direction_correct": (gain > 0) == (g["middle"] > 0),
            "inside_predicted_range": rg["low"] <= gain <= rg["high"],
            "inside_model_range": g["low"] <= gain <= g["high"],
            "change_made_share": None if made is None or asked == 0 else round(made / asked, 2),
        }
        unit = pred["size_unit"]
        result = {
            **self._head(), "prediction_id": prediction_id, "basis": pred["basis"],
            "logged": {"fix": pred["fix"], "size": q(pred["size"], unit, "PREDICTED"),
                       "gain": {"middle": q(g["middle"], "cm", "PREDICTED"), "low": q(g["low"], "cm", "PREDICTED"),
                                "high": q(g["high"], "cm", "PREDICTED")},
                       "retest_range": {"low": q(rg["low"], "cm", "PREDICTED"), "high": q(rg["high"], "cm", "PREDICTED")},
                       "time": pred["time"]},
            "measured": {
                "gain": q(gain, "cm", self.label, unc=Z80 * se, note="80% range is value plus or minus unc"),
                "miss_before": q(statistics.mean(mb), "m", self.label),
                "miss_after": q(statistics.mean(ma), "m", self.label),
                "hits_before": len(mb), "hits_after": len(ma),
                "change_made": q(made, unit, self.label),
                "change_asked": q(asked, unit, "PREDICTED"),
            },
            "verdict": verdict,
        }
        try:
            trial_log.append(path, {"kind": "retest", "id": f"retest-{uuid.uuid4().hex[:10]}",
                                    "prediction_id": prediction_id,
                                    "time": self.ctx.clock().isoformat(timespec="seconds"),
                                    "session": self.t.session, "mock": self.t.mock,
                                    "retest_hit_ids": [r["hit_id"] for r in after],
                                    "measured_gain_cm": round(gain, 1), "measured_gain_se_cm": round(se, 1),
                                    "change_made": None if made is None else round(made, 2), **verdict})
        except trial_log.TrialLogError as exc:
            raise ToolInputError(f"the trial log is broken, so the retest was not written: {exc}") from None
        return result

    # ---- 9. remember -------------------------------------------------------------------

    def remember(self, note: str) -> dict[str, Any]:
        note = self._check_text(note, "note", MAX_NOTE_CHARS)
        book = self._notebook()
        book["notes"].append({"time": self.ctx.clock().isoformat(timespec="seconds"), "session": self.t.session,
                              "mock": self.t.mock, "note": note})
        path = self._notebook_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return {**self._head(), "saved": True, "player": self.t.player, "notes_in_notebook": len(book["notes"])}

    # ---- the notebook ------------------------------------------------------------------

    def _notebook_path(self) -> Path:
        safe = "".join(ch for ch in self.t.player if ch.isalnum() or ch in "-_") or "player"
        return self.ctx.players_dir / f"{safe}.json"

    def _notebook(self) -> dict[str, Any]:
        path = self._notebook_path()
        if path.is_file():
            try:
                book = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(book, dict) and isinstance(book.get("notes"), list):
                    return book
            except json.JSONDecodeError:
                pass
        return {"player": self.t.player, "notes": []}


__all__ = ["CoachTools", "PREDICTIONS_FILE", "TOOL_NAMES", "ToolContext", "ToolInputError", "VIEWS", "q"]
