"""The scout board: every counted run pooled per drill, scored with intervals, ranked only where it is fair.
Owner: aryan.

For each drill (and each set of split_by conditions, so a sidearm feed is never ranked against a machine), the
board takes every run that passed its check and whose player may be shown (consent.py), then per measure:

    score        the player's counted reps from all their runs pooled (stats.summarise), with a 95% interval.
                 Every counted run is used, not the best one.
    repeatable?  from players with two runs: ICC(A,1) between run 1 and run 2, its interval, the SEM and the
                 smallest change bigger than noise (MDC95). A measure is scout grade at ICC >= 0.75, with the
                 interval's low end at 0.5 or more, and at least 20 players retested. Below 20 it is untested;
                 otherwise it is not repeatable enough to rank.
    ranked       only scout-grade measures (an untested one too with allow_untested, and the board then says so;
                 one shown not repeatable never). Numbers typed in from a device rank only with include_entered.
    tiers        players whose intervals overlap the tier leader's share a tier (stats.tiers)
    percentiles  only with at least 30 players in the pool; below that the board says how many more it needs

The coachability score (EXPERIMENTAL) is the change in the main measure from the counted reps to the reps after
one cue, with a bootstrap interval, called beyond noise only when the interval leaves zero and the change is at
least the MDC95. It is never used to rank, and nothing yet shows it predicts how a player develops.

MEASURED and MOCK runs never share a board. Players appear by code only.
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from combine import consent as cs
from combine import stats
from combine.drills import Drill, Measure
from combine.runs import RunCheck, check_run, entered

SCHEMA = "combine-board-v1"
MIN_RETEST = 20  # players with two runs before a measure's repeatability is known
ICC_SCOUT = 0.75  # "good" repeatability (Koo and Li 2016): below this a measure is not ranked
ICC_FLOOR = 0.5  # and the interval's low end must clear "poor" (Koo and Li judge on the interval, not the point)
MIN_POOL = 30  # players before percentiles are shown
SCOUT, UNTESTED, NOT_REPEATABLE = "scout_grade", "untested", "not_repeatable"
EXPERIMENTAL = "EXPERIMENTAL: nothing yet shows this predicts how a player develops"
HONESTY = (
    "Ghost measures what a player did in these runs. It does not say what they will do later.",
    "Every number has a 95% interval. Players whose intervals overlap the tier leader's share a tier.",
    "A measure ranks players only once a retest shows it gives the same answer twice (ICC 0.75 or more, its "
    f"interval's low end 0.5 or more, at least {MIN_RETEST} players retested).",
    "Every counted run is used, not a player's best one. Only the first reps of a run count, in the order played.",
    "Numbers typed in from a radar, launch monitor or bat sensor were not measured by Ghost.",
    "Players appear by code only. A scout who wants to reach a player asks Ghost, and the player decides.",
)


class BoardError(ValueError):
    """Runs that can't make one honest board."""


def _seed(*parts: Any) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def score(values: list[float], m: Measure, seed: int) -> stats.Summary | None:
    """The measure over these values, or None below its minimum reps."""
    if len(values) < m.min_reps:
        return None
    return stats.summarise(values, m.kind, m.better, seed=seed)


def _change(before: list[float], after: list[float], m: Measure, seed: int, boot: int = stats.BOOT
            ) -> tuple[float, float, float]:
    """after minus before of the measure's statistic, with a percentile bootstrap 95% interval."""
    b, a = np.asarray(before, float), np.asarray(after, float)

    def stat(x: np.ndarray) -> np.ndarray:
        if m.kind == "rate":
            return x.mean(axis=-1)
        if m.kind == "median":
            return np.median(x, axis=-1)
        if m.kind == "spread":
            return np.std(x, axis=-1, ddof=1)
        s = np.sort(x, axis=-1)
        return (s[..., -3:] if m.better == "higher" else s[..., :3]).mean(axis=-1)

    rng = np.random.default_rng(seed)
    db = stat(b[rng.integers(0, b.size, size=(boot, b.size))])
    da = stat(a[rng.integers(0, a.size, size=(boot, a.size))])
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(stat(a[None])[0] - stat(b[None])[0]), float(lo), float(hi)


@dataclass
class _Player:
    code: str
    checks: list[RunCheck]


def _reliability(players: list[_Player], m: Measure, seed: int, reps: int) -> dict[str, Any]:
    rows = []
    for p in players:
        per_run = []
        for c in sorted(p.checks, key=lambda c: c.key[2]):
            s = score(c.values(m.id), m, _seed(seed, p.code, m.id, c.key[2]))
            if s is not None:
                per_run.append(s.value)
        if len(per_run) >= 2:
            rows.append(per_run[:2])
    out: dict[str, Any] = {"players_retested": len(rows), "needs": MIN_RETEST, "icc": None, "icc_lo": None,
                           "icc_hi": None, "sem": None, "mdc95": None}
    if len(rows) < 3:
        out["status"] = UNTESTED
        return out
    y = np.asarray(rows, float)
    if np.ptp(y) == 0:
        out["status"] = UNTESTED if len(rows) < MIN_RETEST else NOT_REPEATABLE
        return out
    icc, lo, hi = stats.icc_interval(y, seed=_seed(seed, "icc", m.id))
    sem, mdc = stats.sem_mdc(y, icc)
    out.update(icc=round(icc, 3), icc_lo=None if np.isnan(lo) else round(lo, 3),
               icc_hi=None if np.isnan(hi) else round(hi, 3),
               sem=None if np.isnan(sem) else round(sem, 4), mdc95=None if np.isnan(mdc) else round(mdc, 4))
    if len(rows) < MIN_RETEST:
        out["status"] = UNTESTED
    elif not icc >= ICC_SCOUT or not (out["icc_lo"] is not None and out["icc_lo"] >= ICC_FLOOR):
        out["status"] = NOT_REPEATABLE
    else:
        out["status"] = SCOUT
    if 0 < icc < ICC_SCOUT:
        # Spearman-Brown: how many reps a run would need for ICC_SCOUT, if rep noise is what holds it back
        k = ICC_SCOUT * (1 - icc) / (icc * (1 - ICC_SCOUT))
        out["reps_for_scout_grade"] = int(math.ceil(k * reps))
        out["reps_note"] = ("ASSUMED: Spearman-Brown from this pool, true only if rep-to-rep noise is what holds "
                            "it back, not day-to-day changes")
    return out


def _why_not(rel: dict[str, Any], m: Measure, allow_untested: bool, include_entered: bool) -> str:
    if entered(m) and not include_entered:
        return "typed in from a device, not measured by Ghost (rank with include_entered)"
    if rel["status"] == NOT_REPEATABLE:
        if rel["icc"] is not None and rel["icc"] >= ICC_SCOUT:
            return (f"not repeatable enough to rank yet (ICC {rel['icc']}, but its interval reaches down to "
                    f"{rel['icc_lo']}; needs {ICC_FLOOR} or more, so retest more players)")
        return f"not repeatable enough to rank (ICC {rel['icc']}, needs {ICC_SCOUT})"
    if rel["status"] == UNTESTED and not allow_untested:
        return (f"repeatability not yet known: {rel['players_retested']} of {MIN_RETEST} players have run it "
                "twice")
    return ""


def _coachability(p: _Player, drill: Drill, mdc: float | None, seed: int) -> dict[str, Any] | None:
    m = drill.main
    for c in sorted(p.checks, key=lambda c: c.key[2]):
        if not c.after:
            continue
        before, after = c.values(m.id), c.values(m.id, c.after)
        if len(before) < m.min_reps or len(after) < min(m.min_reps, len(c.after)) or len(after) < 2:
            return {"run": c.key[2], "status": "not enough reps", "label": EXPERIMENTAL}
        ch, lo, hi = _change(before, after, m, _seed(seed, p.code, "learn", c.key[2]))
        sign = 1 if m.better == "higher" else -1
        clear = (lo > 0 or hi < 0) and (mdc is not None and abs(ch) >= mdc)
        verdict = ("better beyond noise" if sign * ch > 0 else "worse beyond noise") if clear else "within noise"
        return {"run": c.key[2], "cue": (c.run.get("cue") or {}).get("text"), "measure": m.id,
                "change": round(ch, 4), "lo": round(lo, 4), "hi": round(hi, 4), "mdc95": mdc, "verdict": verdict,
                "label": EXPERIMENTAL}
    return None


def checked(runs: list[dict[str, Any]], drills: dict[str, Drill]) -> list[RunCheck]:
    """Every run checked, then the checks that need more than one run: repeated run numbers and the day's cap."""
    checks = [check_run(r, drills) for r in runs]
    seen: set[tuple[str, str, int]] = set()
    for c in checks:
        if c.ok and c.key in seen:
            c.problems.append(f"run {c.key[2]} of {c.key[1]} for {c.key[0]} is given twice")
        seen.add(c.key)
    day: dict[tuple[Any, ...], int] = defaultdict(int)
    for c in sorted((c for c in checks if c.ok), key=lambda c: (c.key, c.run["date"])):
        d = c.drill
        assert d is not None
        k = (c.key[0], d.sport, d.load_unit, c.run["date"])
        day[k] += len(c.counted) + len(c.after)
        if day[k] > d.max_reps_per_day:
            c.problems.append(f"over the combine's day cap: {day[k]} {d.load_unit} on {c.run['date']} "
                              f"(cap {d.max_reps_per_day})")
    return checks


def _label(checks: list[RunCheck]) -> str:
    labels = {c.run.get("label") for c in checks if c.ok}
    if len(labels) > 1:
        raise BoardError("MEASURED and MOCK runs can't share a board: make one board from each")
    return labels.pop() if labels else "MOCK"


def build(runs: list[dict[str, Any]], drills: dict[str, Drill], records: dict[str, dict[str, Any]] | None = None,
          owners: set[str] | None = None, drill_ids: list[str] | None = None, allow_untested: bool = False,
          include_entered: bool = False, seed: int = 0, made: str | None = None) -> dict[str, Any]:
    """The board for these runs (see the module doc)."""
    records = records or {}
    owners = {cs.DEFAULT_OWNER} if owners is None else owners
    checks = checked(runs, drills)
    label = _label(checks)
    left_out = [{"player": c.key[0], "drill": c.key[1], "run": c.key[2], "reasons": c.problems}
                for c in checks if not c.ok]
    not_shown: dict[str, str] = {}
    by_drill: dict[str, dict[tuple[tuple[str, str], ...], dict[str, _Player]]] = defaultdict(dict)
    for c in checks:
        if not c.ok:
            continue
        ok, why = cs.allows(c.key[0], cs.BOARD_TIER, records, owners)
        if not ok:
            not_shown[c.key[0]] = why
            continue
        d = c.drill
        assert d is not None
        cond = tuple((k, str(c.run["capture"]["conditions"][k]).strip().lower()) for k in d.split_by)
        group = by_drill[d.id].setdefault(cond, {})
        group.setdefault(c.key[0], _Player(c.key[0], [])).checks.append(c)
    wanted = drill_ids or list(drills)
    out_drills = []
    for did in wanted:
        d = drills[did]
        groups = []
        for cond, players in sorted(by_drill.get(did, {}).items()):
            groups.append(_group(d, dict(cond), list(players.values()), allow_untested, include_entered, seed))
        out_drills.append({"id": d.id, "sport": d.sport, "title": d.title, "status": d.status,
                           "producer": d.producer, "load_unit": d.load_unit, "groups": groups})
    return {"schema": SCHEMA, "label": label, "report_only": True, "made": made or date.today().isoformat(),
            "allow_untested": allow_untested, "include_entered": include_entered,
            "rules": {"min_retest": MIN_RETEST, "icc_scout": ICC_SCOUT, "icc_floor": ICC_FLOOR, "min_pool": MIN_POOL,
                      "interval": "95%",
                      "tiers": "a new tier only where a player's interval clears the tier leader's"},
            "honesty": list(HONESTY) + (["UNTESTED measures are ranked on this board: their repeatability is not "
                                         "known yet."] if allow_untested else [])
            + (["Numbers typed in from devices are ranked on this board."] if include_entered else []),
            "drills": out_drills, "left_out": left_out,
            "not_shown": [{"player": k, "why": v} for k, v in sorted(not_shown.items())]}


def _group(d: Drill, cond: dict[str, str], players: list[_Player], allow_untested: bool, include_entered: bool,
           seed: int) -> dict[str, Any]:
    measures, rows = [], {p.code: {"player": p.code, "runs": sorted(c.key[2] for c in p.checks), "notes": [],
                                    "measures": {}, "coachability": None} for p in players}
    for p in players:
        nums = rows[p.code]["runs"]
        if nums != list(range(1, len(nums) + 1)):
            rows[p.code]["notes"].append("run numbers have gaps: every run filmed should be uploaded")
        rows[p.code]["notes"] += list(dict.fromkeys(n for c in p.checks for n in c.notes))
    main_rel: dict[str, Any] = {}
    for m in d.measures:
        rel = _reliability(players, m, seed, d.reps)
        why = _why_not(rel, m, allow_untested, include_entered)
        items = []
        for p in players:
            vals = [v for c in p.checks for v in c.values(m.id)]
            s = score(vals, m, _seed(seed, p.code, m.id, "pooled"))
            cell: dict[str, Any] = {"not_measured": "not enough reps"} if s is None else s.as_dict()
            reasons = {c.not_measured.get(m.id) for c in p.checks} - {None}
            if s is None and reasons:
                cell = {"not_measured": "; ".join(sorted(str(r) for r in reasons))}
            rows[p.code]["measures"][m.id] = cell
            if s is not None:
                items.append((p.code, s.value, s.lo, s.hi))
        ranked = not why and len(items) >= 2
        pct = ranked and len(items) >= MIN_POOL
        if ranked:
            for code, tier in stats.tiers(items, m.better).items():
                rows[code]["measures"][m.id]["tier"] = tier
        if pct:
            pool = [it[1] for it in items]
            for code, v, lo, hi in items:
                a, b = stats.percentile(lo, pool, m.better), stats.percentile(hi, pool, m.better)
                rows[code]["measures"][m.id].update(percentile=round(stats.percentile(v, pool, m.better), 1),
                                                    pct_lo=round(min(a, b), 1), pct_hi=round(max(a, b), 1))
        if not why and len(items) < 2:
            why = "fewer than 2 players scored"
        measures.append({"id": m.id, "name": m.name, "unit": m.unit, "kind": m.kind, "better": m.better,
                         "main": m.main, "entered": entered(m), "ranked": ranked, "why_not_ranked": why,
                         "percentiles": pct, "pool": len(items),
                         "percentiles_need": None if pct or not ranked else MIN_POOL - len(items),
                         "reliability": rel})
        if m.main:
            main_rel = rel
    if d.coachability:
        for p in players:
            rows[p.code]["coachability"] = _coachability(p, d, main_rel.get("mdc95"), seed)
    # order by the main measure when it is ranked, else by the first ranked measure, else by code
    by = next((x for x in measures if x["main"] and x["ranked"]), None) or next(
        (x for x in measures if x["ranked"]), None)

    def order(r: dict[str, Any]) -> tuple[Any, ...]:
        if by is None:
            return (0, 0.0, r["player"])
        cell = r["measures"].get(by["id"], {})
        sign = -1.0 if by["better"] == "higher" else 1.0
        return (cell.get("tier", 10 ** 6), sign * cell["value"] if "value" in cell else float("inf"), r["player"])

    return {"conditions": cond, "ordered_by": None if by is None else by["id"],
            "players": sorted(rows.values(), key=order), "measures": measures}


def place(player: str, checks: list[RunCheck], board: dict[str, Any], drills: dict[str, Drill], seed: int = 0
          ) -> list[dict[str, Any]]:
    """A player's own scores per drill, and where they would sit on the board's ranked measures (for their card;
    they are compared with the board's players, not added to the board)."""
    mine: dict[tuple[str, tuple[tuple[str, str], ...]], list[RunCheck]] = defaultdict(list)
    for c in checks:
        if c.ok and c.key[0] == player and c.drill is not None:
            d = c.drill
            cond = tuple((k, str(c.run["capture"]["conditions"][k]).strip().lower()) for k in d.split_by)
            mine[(d.id, cond)].append(c)
    out = []
    for (did, cond), cks in sorted(mine.items()):
        d = drills[did]
        group = next((g for b in board["drills"] if b["id"] == did for g in b["groups"]
                      if g["conditions"] == dict(cond)), None)
        cells = {}
        for m in d.measures:
            vals = [v for c in cks for v in c.values(m.id)]
            s = score(vals, m, _seed(seed, player, m.id, "pooled"))
            cell: dict[str, Any] = {"not_measured": "not enough reps"} if s is None else s.as_dict()
            bm = None if group is None else next(x for x in group["measures"] if x["id"] == m.id)
            if s is not None and bm is not None and bm["ranked"]:
                others = [r for r in group["players"] if r["player"] != player and "value" in r["measures"][m.id]]
                items = [(r["player"], r["measures"][m.id]["value"], r["measures"][m.id]["lo"],
                          r["measures"][m.id]["hi"]) for r in others] + [(player, s.value, s.lo, s.hi)]
                cell["tier"] = stats.tiers(items, m.better)[player]
                if len(others) >= MIN_POOL:
                    pool = [it[1] for it in items[:-1]]
                    cell["percentile"] = round(stats.percentile(s.value, pool, m.better), 1)
            cell["name"], cell["unit"] = m.name, m.unit
            cell["ranked_on_board"] = bool(bm and bm["ranked"])
            cell["why_not_ranked"] = "" if bm is None else bm["why_not_ranked"]
            cells[m.id] = cell
        p = _Player(player, cks)
        rel = None if group is None else next(x for x in group["measures"] if x["main"])["reliability"]
        out.append({"drill": did, "title": d.title, "sport": d.sport, "conditions": dict(cond),
                    "runs": sorted(c.key[2] for c in cks), "measures": cells,
                    "notes": list(dict.fromkeys(n for c in cks for n in c.notes)),
                    "coachability": _coachability(p, d, None if rel is None else rel.get("mdc95"), seed)
                    if d.coachability else None})
    return out


def card(player: str, runs: list[dict[str, Any]], drills: dict[str, Drill], board: dict[str, Any],
         records: dict[str, dict[str, Any]] | None = None, owners: set[str] | None = None, seed: int = 0
         ) -> dict[str, Any]:
    """A player's own card (they need the report tier, as a session report does)."""
    owners = {cs.DEFAULT_OWNER} if owners is None else owners
    ok, why = cs.allows(player, cs.CARD_TIER, records or {}, owners)
    if not ok:
        raise cs.ConsentError(f"no card for {player}: {why}")
    checks = checked(runs, drills)
    mine = [c for c in checks if c.key[0] == player]
    if not mine:
        raise BoardError(f"no runs for {player}")
    labels = {c.run.get("label") for c in mine if c.ok}
    if len(labels) > 1:
        raise BoardError("MEASURED and MOCK runs can't share a card")
    label = labels.pop() if labels else board["label"]
    if label != board["label"]:
        raise BoardError(f"the player's runs are {label} but the board is {board['label']}")
    return {"schema": "combine-card-v1", "player": player, "label": label, "report_only": True,
            "made": board["made"], "honesty": board["honesty"], "drills": place(player, checks, board, drills, seed),
            "left_out": [{"drill": c.key[1], "run": c.key[2], "reasons": c.problems} for c in mine if not c.ok]}


__all__ = ["BoardError", "EXPERIMENTAL", "HONESTY", "ICC_FLOOR", "ICC_SCOUT", "MIN_POOL", "MIN_RETEST",
           "NOT_REPEATABLE", "SCHEMA", "SCOUT", "UNTESTED", "build", "card", "checked", "place", "score"]
