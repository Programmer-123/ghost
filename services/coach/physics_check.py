"""Assumed against measured: was the hackathon's physics right? Owner: aryan.

Two numbers from the hackathon are still assumptions in the code:

1. physics/compare.py DEFAULT_ELEVATION_DEG["forehand"]: a forehand leaves the racket 12 degrees up.
2. coach/rules_fix.py ELEV_MODELS["forearm_roll_deg"]: each degree the forearm rolls over at contact
   lowers the launch 0.3 degrees (-ROLL_CLOSES x FACE_PER_ROLL_DEG), varied by AIM_K_SPREAD for its range.

The showcase hit table measures both on every drive (launch_elev_deg with the wall point, forearm_roll_deg
from the watch), so this module sets the measurements beside the assumptions. scripts/physics_check.py runs
it and writes `physics_check` into docs/showcase/results.json, never from MOCK.

The method, fixed on 3 Dec 2026 before any counted data
---------------------------------------------------------
Rows. Real hit tables, each read through coach.hits.load_table (one player's rows, never a reference
player's). A row is used when it is a drive (`event`), `clean`, and not in a REF block. A block is one
(session, block) pair.

(a) Launch angle. Over the used rows with a launch_elev_deg: n, the median, the 10th to 90th percentile,
    and an 80% interval of the median, set beside the ASSUMED 12 degrees. Reported with MIN_LAUNCH_HITS
    hits in MIN_BLOCKS blocks, or more. The Normal blocks' own median is given beside it (the usual swing,
    with no instruction to change anything), with no interval: there are only a few such blocks. It is
    reported only: it changes no prediction, because the showcase coach flies every hit from its own
    MEASURED launch angle (ASSUMED_LAUNCH_USED_BY).

(b) The slope of launch_elev_deg on forearm_roll_deg, within blocks. Each block's mean is taken off both
    numbers (block fixed effects), so a difference between blocks, which is what a block is for, can't
    fake a slope. The slope is sum(x*y) / sum(x*x) over the centred hits. A block counts with
    MIN_BLOCK_HITS hits that have both numbers, and some spread in roll. Reported with MIN_SLOPE_HITS such
    hits in MIN_BLOCKS blocks, or more. Its 80% interval is set beside the ASSUMED -0.3.

Both intervals are a block bootstrap: whole blocks are drawn with replacement, as many as there are,
DRAWS times with the fixed SEED, and the interval is the 10th to 90th percentile of the draws. Hits in one
block share that block's instruction, so the block is what is resampled, not the hit.

Reported only (docs/showcase/CLAIMS.md C2)
--------------------------------------------
Both checks are set beside the assumptions and change no prediction. The RULES height model keeps the
ASSUMED -0.3, varied by AIM_K_SPREAD either way, through the data days and the blind trials whatever the
fit says. `verdict` names where the slope's 80% interval lies against -0.3 (CASES) and never switches
anything. There is no lock: this module writes `physics_check` in results.json and nothing else, and
nothing in the coach reads that entry.

Changed later on 3 Dec 2026, before any counted data. A rule fixed earlier that day let the fitted slope
replace -0.3 at Sunday's lock when its interval excluded -0.3. It was dropped for three reasons:

1. Noise in the watch's forearm roll pulls a within-block slope towards zero, by an amount this data can't
   measure. So "the interval excludes -0.3" can come from the watch alone.
2. The within-block slope is how launch and roll move together from one hit to the next. The coach
   predicts what a deliberate change in roll does, which is not the same thing.
3. A fitted slope would have reached the blind trials with no held-out test. Measured data can replace
   RULES only through the model gate (claim C4), which has one.

What the slope is not: a cause. It is how launch angle goes with forearm roll inside a block, and noise in
the watch's roll pulls it towards zero.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from coach.baseline import MIN_NORMAL_HITS, is_normal_block
from coach.hits import REPO_ROOT, HitTable, finite, is_reference_block, percentile
from coach.rules_fix import AIM_K_SPREAD, ELEV_MODELS
from measure.session_name import SessionNameError, parse
from physics.compare import DEFAULT_ELEVATION_DEG

KEY = "physics_check"
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"
SCRIPT = "scripts/physics_check.py"
CODE = (SCRIPT, "services/coach/physics_check.py")  # the files behind every number, hashed into code_sha12

LAUNCH = "launch_elev_deg"
ROLL = "forearm_roll_deg"
ASSUMED_LAUNCH_DEG = DEFAULT_ELEVATION_DEG["forehand"]  # 12
ASSUMED_SLOPE = ELEV_MODELS[ROLL][0]  # -0.3 degrees of launch per degree of roll
ASSUMED_LAUNCH_SOURCE = 'services/physics/compare.py DEFAULT_ELEVATION_DEG["forehand"]'
ASSUMED_SLOPE_SOURCE = ('services/coach/rules_fix.py ELEV_MODELS["forearm_roll_deg"] '
                        "(-ROLL_CLOSES x FACE_PER_ROLL_DEG), varied by AIM_K_SPREAD for its range")
# Where the 12 degrees is still used, checked on 3 Dec 2026 by reading every caller of compare().
ASSUMED_LAUNCH_USED_BY = (
    "physics.compare.compare() when no launch angle is passed: the /ghost page's ghost and both PREDICTED ball "
    "paths (pipeline/server.py /compare and pipeline/live.py), the saved demo swings (physics/demo_files.py), "
    "and the model report's hackathon-physics row (model/learners.py AssumedPhysics, claim C4's comparator). "
    "The showcase coach never uses it: RULES and the learned model start from each hit's own MEASURED "
    "launch_elev_deg (coach/rules_fix.py hit_prediction)"
)

MIN_LAUNCH_HITS = 20
MIN_SLOPE_HITS = 60
MIN_BLOCKS = 6  # for either interval: a block bootstrap over fewer blocks is not worth quoting
MIN_BLOCK_HITS = 3  # hits a block needs, with both numbers, to count towards the slope
DRAWS = 10_000
SEED = 20261206  # fixed, so the same rows always give the same interval
INTERVAL_PCT = (10.0, 90.0)  # the 80% interval
CLAIM_FROM = date(2026, 12, 5)  # counted data starts with Sat 5 Dec's data session (TRIAL_RULES.md)
DEG_DECIMALS = 2
SLOPE_DECIMALS = 3

assert ASSUMED_SLOPE < 0, "the case names (steeper, shallower, other_sign) are for an ASSUMED slope below zero"
# The ASSUMED slope varied by AIM_K_SPREAD either way, the lower number first: -0.45 to -0.15.
ASSUMED_RANGE = tuple(round(v, SLOPE_DECIMALS)
                      for v in sorted(ASSUMED_SLOPE * s for s in (1 - AIM_K_SPREAD, 1 + AIM_K_SPREAD)))
RULE = (f"docs/showcase/CLAIMS.md (C2): reported only. The RULES height model keeps the ASSUMED {ASSUMED_SLOPE:g}, "
        f"with its range {ASSUMED_RANGE[0]:g} to {ASSUMED_RANGE[1]:g}, through the data days and the blind trials "
        f"whatever the fit says. Nothing reads the fit back into the coach. Changed later on 3 Dec 2026, before any "
        f"counted data: a rule fixed earlier that day let the fitted slope replace {ASSUMED_SLOPE:g} at Sunday's "
        f"lock, and it is dropped. Why: noise in the watch's roll pulls a fitted slope towards zero by an amount "
        f"this data can't measure; the fit is how launch and roll move together from one hit to the next, which is "
        f"not what a deliberate change in roll does; and measured data can replace RULES only through the model "
        f"gate (C4), which has a held-out test. The launch-angle check is reported only too.")


class PhysicsCheckError(ValueError):
    """The check can't be run or written."""


# ---- which rows ------------------------------------------------------------------------------------

def block_key(row: dict[str, Any]) -> str:
    return f"{row.get('session')}/{row.get('block')}"


def usable(tables: Iterable[HitTable]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(clean drives outside REF blocks, counts with why the others were dropped)."""
    why: Counter = Counter()
    kept: list[dict[str, Any]] = []
    rows = drives = 0
    for t in tables:
        for r in t.rows:
            rows += 1
            if is_reference_block(r.get("block")):
                why["reference block"] += 1
                continue
            if r.get("event", "drive") != "drive":
                why["not a drive"] += 1
                continue
            drives += 1
            if r.get("clean") is not True:
                why["not clean"] += 1
                continue
            kept.append(r)
    return kept, {"rows": rows, "drives": drives, "clean_drives": len(kept), "dropped": dict(why.most_common())}


# ---- the block bootstrap -----------------------------------------------------------------------------

def block_bootstrap(n_blocks: int, statistic: Callable[[list[int]], float | None], *, draws: int = DRAWS,
                    seed: int = SEED) -> list[float]:
    """The statistic on `draws` resamples of whole blocks (indices drawn with replacement, n_blocks at a
    time), sorted. Python's own random.Random(seed), so the same seed gives the same draws on any machine."""
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        v = statistic([rng.randrange(n_blocks) for _ in range(n_blocks)])
        if v is not None:
            out.append(v)
    return sorted(out)


def interval80(sorted_draws: list[float], decimals: int) -> list[float] | None:
    if not sorted_draws:
        return None
    return [round(percentile(sorted_draws, INTERVAL_PCT[0]), decimals),
            round(percentile(sorted_draws, INTERVAL_PCT[1]), decimals)]


# ---- (a) the launch angle ---------------------------------------------------------------------------

def launch_check(rows: list[dict[str, Any]], label: str, *, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """The measured launch angles beside the ASSUMED 12 degrees. `rows` are usable() rows."""
    blocks: dict[str, list[float]] = {}
    normal: dict[str, list[float]] = {}
    for r in rows:
        v = finite(r.get(LAUNCH))
        if v is not None:
            blocks.setdefault(block_key(r), []).append(v)
            if is_normal_block(r.get("block")):
                normal.setdefault(block_key(r), []).append(v)
    values = [v for vals in blocks.values() for v in vals]
    out: dict[str, Any] = {
        "column": LAUNCH, "assumed_deg": ASSUMED_LAUNCH_DEG, "assumed_label": "ASSUMED",
        "assumed_source": ASSUMED_LAUNCH_SOURCE, "assumed_used_by": ASSUMED_LAUNCH_USED_BY, "reported_only": True,
        "label": label, "n_hits": len(values), "n_blocks": len(blocks),
        "needs": {"hits": MIN_LAUNCH_HITS, "blocks": MIN_BLOCKS},
    }
    if len(values) < MIN_LAUNCH_HITS or len(blocks) < MIN_BLOCKS:
        out.update(reported=False, why=f"{len(values)} clean drives with a launch angle in {len(blocks)} blocks; "
                                       f"it needs {MIN_LAUNCH_HITS} in {MIN_BLOCKS} blocks")
        return out
    per_block = list(blocks.values())
    boots = block_bootstrap(len(per_block), lambda idx: statistics.median([v for i in idx for v in per_block[i]]),
                            draws=draws, seed=seed)
    ordered = sorted(values)
    median = round(statistics.median(ordered), DEG_DECIMALS)
    iv = interval80(boots, DEG_DECIMALS)
    out.update(
        reported=True, why=None, median_deg=median,
        p10_deg=round(percentile(ordered, 10.0), DEG_DECIMALS), p90_deg=round(percentile(ordered, 90.0), DEG_DECIMALS),
        median_interval80_deg=iv, median_minus_assumed_deg=round(median - ASSUMED_LAUNCH_DEG, DEG_DECIMALS),
        assumed_inside_interval=iv[0] <= ASSUMED_LAUNCH_DEG <= iv[1],
        normal_blocks=_normal_blocks(normal),
        values_deg=[round(v, DEG_DECIMALS) for v in values],
    )
    return out


def _normal_blocks(normal: dict[str, list[float]]) -> dict[str, Any] | None:
    """The Normal blocks' own launch angles (coach.baseline.is_normal_block), or None with too few."""
    vals = sorted(v for block in normal.values() for v in block)
    if len(vals) < MIN_NORMAL_HITS:
        return None
    return {"n_hits": len(vals), "n_blocks": len(normal), "median_deg": round(statistics.median(vals), DEG_DECIMALS),
            "p10_deg": round(percentile(vals, 10.0), DEG_DECIMALS), "p90_deg": round(percentile(vals, 90.0), DEG_DECIMALS)}


# ---- (b) the slope within blocks ---------------------------------------------------------------------

def centred_blocks(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(blocks that count towards the slope, {block: why it was left out}). Each counted block has its hits
    centred on its own means: sxx and sxy are its sums of x*x and x*y, and points its (x, y) pairs."""
    pairs: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        x, y = finite(r.get(ROLL)), finite(r.get(LAUNCH))
        if x is not None and y is not None:
            pairs.setdefault(block_key(r), []).append((x, y))
    used, left_out = [], {}
    for key, pts in pairs.items():
        if len(pts) < MIN_BLOCK_HITS:
            left_out[key] = f"{len(pts)} hits with both numbers (a block needs {MIN_BLOCK_HITS})"
            continue
        mx, my = statistics.fmean(p[0] for p in pts), statistics.fmean(p[1] for p in pts)
        centred = [(x - mx, y - my) for x, y in pts]
        sxx = sum(x * x for x, _ in centred)
        if sxx <= 0:
            left_out[key] = "the forearm roll is the same on every hit"
            continue
        used.append({"block": key, "hits": len(pts), "sxx": sxx, "sxy": sum(x * y for x, y in centred),
                     "points": centred})
    return used, left_out


def within_block_slope(blocks: list[dict[str, Any]]) -> float | None:
    """sum(x*y) / sum(x*x) over every counted block's centred hits: the fixed-effects slope."""
    sxx = sum(b["sxx"] for b in blocks)
    return sum(b["sxy"] for b in blocks) / sxx if sxx > 0 else None


def slope_check(rows: list[dict[str, Any]], label: str, *, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """The fitted slope of launch angle on forearm roll, within blocks, beside the ASSUMED one."""
    blocks, left_out = centred_blocks(rows)
    hits = sum(b["hits"] for b in blocks)
    out: dict[str, Any] = {
        "x": ROLL, "y": LAUNCH, "unit": "degrees of launch per degree of forearm roll, + = higher",
        "assumed": ASSUMED_SLOPE, "assumed_label": "ASSUMED", "assumed_source": ASSUMED_SLOPE_SOURCE,
        "assumed_range": list(ASSUMED_RANGE), "reported_only": True, "label": label,
        "n_hits": hits, "n_blocks": len(blocks), "blocks_left_out": left_out,
        "needs": {"hits": MIN_SLOPE_HITS, "blocks": MIN_BLOCKS, "hits_per_block": MIN_BLOCK_HITS},
    }
    if hits < MIN_SLOPE_HITS or len(blocks) < MIN_BLOCKS:
        out.update(reported=False, why=f"{hits} clean drives with a forearm roll and a launch angle in {len(blocks)} "
                                       f"blocks; it needs {MIN_SLOPE_HITS} in {MIN_BLOCKS} blocks")
        return out
    sxx, sxy = [b["sxx"] for b in blocks], [b["sxy"] for b in blocks]
    boots = block_bootstrap(len(blocks), lambda idx: sum(sxy[i] for i in idx) / sum(sxx[i] for i in idx),
                            draws=draws, seed=seed)
    slope = round(within_block_slope(blocks), SLOPE_DECIMALS)
    iv = interval80(boots, SLOPE_DECIMALS)
    out.update(
        reported=True, why=None, fitted_label="FITTED", slope=slope, interval80=iv,
        excludes_assumed=not iv[0] <= ASSUMED_SLOPE <= iv[1],
        interval_includes_zero=iv[0] <= 0.0 <= iv[1], same_sign_as_assumed=(slope < 0) == (ASSUMED_SLOPE < 0),
        points=[[round(x, DEG_DECIMALS), round(y, DEG_DECIMALS)] for b in blocks for x, y in b["points"]],
    )
    return out


# ---- where the fit lies against the assumed slope: reported only -------------------------------------

CASES = ("steeper", "includes", "shallower", "reaches_zero", "other_sign", "no_slope")


def interval_case(lo: float, hi: float) -> str:
    """Where a fitted slope's 80% interval [lo, hi] lies against the ASSUMED slope, which is below zero.

    includes       the ASSUMED slope is inside the interval (an end exactly on it counts as inside)
    steeper        the whole interval is below the ASSUMED slope: more launch lost per degree of roll
    shallower      the whole interval is between the ASSUMED slope and zero, and touches neither
    reaches_zero   the whole interval is above the ASSUMED slope, and zero is inside it
    other_sign     the whole interval is above zero: more roll went with a higher launch, not a lower one
    """
    if lo <= ASSUMED_SLOPE <= hi:
        return "includes"
    if hi < ASSUMED_SLOPE:
        return "steeper"
    if hi < 0:
        return "shallower"
    return "other_sign" if lo > 0 else "reaches_zero"


def verdict(slope: dict[str, Any]) -> dict[str, Any]:
    """Where the fitted slope lies against the ASSUMED one: a case name (CASES) and the same in words.

    Reported only. `switch` is False in every case, because nothing can switch: the coach keeps the ASSUMED
    slope whatever the fit says, and nothing reads this back into the coach."""
    assumed = f"the ASSUMED {ASSUMED_SLOPE:g}"

    def out(case: str, found: str) -> dict[str, Any]:
        return {"switch": False, "case": case, "words": f"reported only: {found}; the coach keeps {assumed}"}

    if not slope.get("reported"):
        return out("no_slope", f"no fitted slope to set beside {assumed} ({slope['why']})")
    lo, hi = slope["interval80"]
    case = interval_case(lo, hi)
    part = f"the fitted slope's 80% interval ({lo:g} to {hi:g})"
    whole = f"the fitted slope's whole 80% interval ({lo:g} to {hi:g})"
    found = {
        "includes": f"{part} includes {assumed}" + (", and zero as well" if lo <= 0 <= hi else ""),
        "steeper": f"{whole} is steeper than {assumed}",
        "shallower": f"{whole} is shallower than {assumed} and below zero",
        "reaches_zero": f"{part} is above {assumed} and reaches zero, so these drives can't rule out that forearm "
                        f"roll does nothing to the launch",
        "other_sign": f"{whole} is above zero, the other sign to {assumed}: on these drives more forearm roll went "
                      f"with a higher launch",
    }[case]
    return out(case, found)


# ---- the entry -------------------------------------------------------------------------------------

def code_sha12(root: Path = REPO_ROOT) -> str | None:
    """The first 12 characters of the SHA-256 of the files that computed the numbers (CODE), in that order."""
    h = hashlib.sha256()
    try:
        for rel in CODE:
            h.update((root / rel).read_bytes())
    except OSError:
        return None
    return h.hexdigest()[:12]


def label_for(tables: list[HitTable]) -> str:
    """MEASURED only for real tables of data sessions dated on or after the first data day; MOCK for a made-up
    table; DRY RUN for anything else real (the pilot, a rehearsal)."""
    if any(t.mock for t in tables):
        return "MOCK"
    for t in tables:
        try:
            if parse(t.session, role="data").date < CLAIM_FROM:
                return "DRY RUN"
        except SessionNameError:
            return "DRY RUN"
    return "MEASURED"


def result_line(label: str, launch: dict[str, Any], slope: dict[str, Any], verdict_: dict[str, Any]) -> str:
    """One sentence a reader can take away. A MOCK result starts "MOCK:", as scripts/vision_eval.py's does."""
    if not launch["reported"] and not slope["reported"]:
        line = f"not measured yet: {launch['why']}"
    else:
        bits = []
        if launch["reported"]:
            lo, hi = launch["median_interval80_deg"]
            bits.append(f"launch angle: median {launch['median_deg']:g} deg over {launch['n_hits']} drives (80% "
                        f"interval {lo:g} to {hi:g} deg), against the ASSUMED {launch['assumed_deg']:g} deg")
        else:
            bits.append(f"launch angle: not enough yet ({launch['why']})")
        if slope["reported"]:
            lo, hi = slope["interval80"]
            bits.append(f"launch per degree of forearm roll: FITTED {slope['slope']:g} over {slope['n_hits']} drives "
                        f"in {slope['n_blocks']} blocks (80% interval {lo:g} to {hi:g}), against the ASSUMED "
                        f"{slope['assumed']:g}")
            bits.append(verdict_["words"])
        else:
            bits.append(f"roll slope: not enough yet ({slope['why']})")
            bits.append(f"reported only: the coach keeps the ASSUMED {ASSUMED_SLOPE:g}")
        line = "; ".join(bits)
    return line if label == "MEASURED" else f"{label}: {line}"


def check(tables: list[HitTable], *, clock: Callable[[], datetime] | None = None, draws: int = DRAWS,
          seed: int = SEED) -> dict[str, Any]:
    """The `physics_check` entry for these hit tables (each from coach.hits.load_table). Reported only: it
    holds no lock, and writing it changes nothing the coach predicts."""
    if not tables:
        raise PhysicsCheckError("no hit tables")
    players = sorted({t.player for t in tables})
    if len(players) != 1:
        raise PhysicsCheckError(f"the sessions belong to different players ({', '.join(players)}); check one player")
    sessions = [t.session for t in tables]
    if len(set(sessions)) != len(sessions):
        raise PhysicsCheckError("a session is named twice, so its hits would count twice")
    label = label_for(tables)
    rows, counts = usable(tables)
    launch = launch_check(rows, label, draws=draws, seed=seed)
    slope = slope_check(rows, label, draws=draws, seed=seed)
    v = verdict(slope)
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    return {
        "claim": "Assumed against measured (beside C2)",
        "about": "Two numbers the hackathon assumed, set beside what the showcase hit table measured: a forehand's "
                 "launch angle, and how much the launch drops for each degree the forearm rolls over.",
        "result": result_line(label, launch, slope, v),
        "label": label, "script": SCRIPT, "scored_at": now.isoformat(timespec="seconds"), "rule": RULE,
        "inputs": {"player": players[0], "sessions": sessions, **counts,
                   "blocks": dict(Counter(block_key(r) for r in rows)),
                   "code": list(CODE), "code_sha12": code_sha12()},
        "method": {
            "rows": "clean drives (`clean` true, `event` drive) outside REF blocks, read through coach.hits.load_table",
            "block": "one (session, block) pair",
            "slope": "launch_elev_deg on forearm_roll_deg with each block's mean taken off both (block fixed "
                     "effects): sum(x*y) / sum(x*x) over the centred hits",
            "interval": "80%: the 10th to 90th percentile of a block bootstrap (whole blocks drawn with replacement)",
            "draws": draws, "seed": seed,
        },
        "launch": launch, "slope": slope, "verdict": v,
    }


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results[KEY], keeping every other entry as it is. Refuses to put anything but MEASURED into the real
    results.json."""
    if path.resolve() == RESULTS.resolve() and entry.get("label") != "MEASURED":
        raise PhysicsCheckError(f"a {entry.get('label')} entry is never written to the real results.json")
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise PhysicsCheckError(f"{path} is not a JSON object: fix it by hand, nothing was written to it")
    except FileNotFoundError:
        results = {}
    results[KEY] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


__all__ = [
    "ASSUMED_LAUNCH_DEG", "ASSUMED_RANGE", "ASSUMED_SLOPE", "CASES", "CLAIM_FROM", "DRAWS", "KEY", "MIN_BLOCKS",
    "MIN_BLOCK_HITS", "MIN_LAUNCH_HITS", "MIN_SLOPE_HITS", "PhysicsCheckError", "RESULTS", "RULE", "SEED",
    "block_bootstrap", "centred_blocks", "check", "code_sha12", "interval_case", "label_for", "launch_check",
    "slope_check", "usable", "verdict", "within_block_slope", "write_results",
]
