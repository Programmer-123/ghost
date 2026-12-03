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

The switch rule (docs/showcase/CLAIMS.md C2; coach/height_lock.py): at Sunday's lock, the RULES height model
switches to the fitted slope and its interval only if the slope's whole 80% interval is steeper than -0.3
(its upper end below -0.3). Otherwise it keeps -0.3: when the interval includes -0.3, when the fit is
shallower than -0.3 (down to zero or the other sign), and with no slope to report. `verdict` says which
case today's rows are; only `--lock` makes it so.

Why one-sided: noise in the watch's roll can only pull a fitted slope towards zero. A fit shallower than
-0.3 can't be told apart from that noise, so it is no reason to weaken the model. A fit steeper than -0.3
is steeper in spite of the noise.

What the slope is not: a cause. It is how launch angle goes with forearm roll inside a block.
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
from coach.height_lock import DEADLINE, DEADLINE_WORDS, LOCK_OPENS, HeightLock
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

assert ASSUMED_SLOPE < 0, "the switch rule's 'steeper' means further below zero than the ASSUMED slope"
RULE = (f"docs/showcase/CLAIMS.md (C2), fixed 3 Dec 2026 before any counted data: at Sunday's lock "
        f"({DEADLINE_WORDS}), the RULES height model switches to the fitted slope only if the slope's whole 80% "
        f"interval is steeper than the ASSUMED {ASSUMED_SLOPE:g} (both ends below it). It then uses the fitted "
        f"slope, with the slope's own interval as its range in place of AIM_K_SPREAD. Otherwise it keeps "
        f"{ASSUMED_SLOPE:g}: when the interval includes {ASSUMED_SLOPE:g}, when the fit is shallower (noise in the "
        f"watch's roll can only pull a fitted slope towards zero, so a shallower fit can't be told apart from that "
        f"noise), and with too little data. The slope comes from the data days only, never trial data. The "
        f"launch-angle check is reported only.")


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
    spread = sorted(ASSUMED_SLOPE * s for s in (1 - AIM_K_SPREAD, 1 + AIM_K_SPREAD))
    out: dict[str, Any] = {
        "x": ROLL, "y": LAUNCH, "unit": "degrees of launch per degree of forearm roll, + = higher",
        "assumed": ASSUMED_SLOPE, "assumed_label": "ASSUMED", "assumed_source": ASSUMED_SLOPE_SOURCE,
        "assumed_range": [round(v, SLOPE_DECIMALS) for v in spread], "label": label,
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
        steeper_than_assumed=iv[1] < ASSUMED_SLOPE,  # the whole interval: its end nearer zero is below the ASSUMED slope
        interval_includes_zero=iv[0] <= 0.0 <= iv[1], same_sign_as_assumed=(slope < 0) == (ASSUMED_SLOPE < 0),
        points=[[round(x, DEG_DECIMALS), round(y, DEG_DECIMALS)] for b in blocks for x, y in b["points"]],
    )
    return out


# ---- the verdict and the lock -----------------------------------------------------------------------

def verdict(slope: dict[str, Any]) -> dict[str, Any]:
    """Which way the switch rule points on these rows, and which case it is. It takes effect only through a
    lock. Switch only when the whole 80% interval is steeper than the ASSUMED slope; every other case keeps it.

    case: "steeper" (switch); "includes" (the interval includes the ASSUMED slope); "shallower" (the whole
    interval is nearer zero than the ASSUMED slope, reaches zero, or has the other sign); "no_slope" (too
    little data to report one). No word here may name a blind trial's condition (coach/tools.py
    CONDITION_WORDS): the words are kept in the lock file."""
    applies = (f"this is the verdict on these rows; it takes effect only when `{SCRIPT} --lock` writes it, on "
               f"Sunday by {DEADLINE_WORDS}")
    keep = f"keep the ASSUMED {ASSUMED_SLOPE:g}"

    def out(switch: bool, case: str, words: str) -> dict[str, Any]:
        return {"switch": switch, "case": case, "words": words, "applies": applies}

    if not slope.get("reported"):
        return out(False, "no_slope", f"{keep}: no fitted slope to compare ({slope['why']})")
    lo, hi = slope["interval80"]
    if slope["steeper_than_assumed"]:
        return out(True, "steeper", f"switch to the FITTED slope {slope['slope']:g}: its whole 80% interval ({lo:g} to "
                                    f"{hi:g}) is steeper than the ASSUMED {ASSUMED_SLOPE:g}")
    if not slope["excludes_assumed"]:
        return out(False, "includes", f"{keep}: the fitted slope's 80% interval ({lo:g} to {hi:g}) includes it")
    words = (f"{keep}: the fitted slope {slope['slope']:g} (80% interval {lo:g} to {hi:g}) is shallower than it, and "
             "noise in the watch's roll can only pull a fitted slope towards zero, so a shallower fit can't be told "
             "apart from that noise")
    if slope["interval_includes_zero"]:
        words += "; the interval reaches zero"
    elif lo > 0:
        words += ("; the whole interval has the other sign, which that noise alone would not do, and the rule "
                  "still keeps the assumed slope")
    return out(False, "shallower", words)


def lock_from(entry: dict[str, Any], *, clock: Callable[[], datetime] | None = None) -> HeightLock:
    """The lock a `--lock` run writes: the entry's verdict, with the numbers it rests on."""
    slope, inputs = entry["slope"], entry["inputs"]
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    reported = bool(slope.get("reported"))
    return HeightLock(
        player=inputs["player"], sessions=tuple(inputs["sessions"]), locked_at=now.isoformat(timespec="seconds"),
        switched=bool(entry["verdict"]["switch"]), why=entry["verdict"]["words"], assumed_slope=ASSUMED_SLOPE,
        slope=slope["slope"] if reported else None,
        interval80=(slope["interval80"][0], slope["interval80"][1]) if reported else None,
        hits=slope["n_hits"], blocks=slope["n_blocks"], draws=entry["method"]["draws"], seed=entry["method"]["seed"],
        code_sha12=inputs.get("code_sha12"),
    )


def lock_entry(lock: HeightLock | None, path: Path | None = None) -> dict[str, Any]:
    """The entry's `lock` block: what the coach's RULES height model uses now."""
    if lock is None:
        return {"locked": False, "deadline": DEADLINE.isoformat(timespec="seconds"),
                "in_use": f"the ASSUMED slope {ASSUMED_SLOPE:g}: no lock has been written"}
    out = {
        "locked": True, "locked_at": lock.locked_at, "deadline": DEADLINE.isoformat(timespec="seconds"),
        "switched": lock.switched, "why": lock.why, "sessions": list(lock.sessions), "assumed_slope": lock.assumed_slope,
        "slope": lock.slope, "interval80": None if lock.interval80 is None else list(lock.interval80),
        "n_hits": lock.hits, "n_blocks": lock.blocks, "code_sha12": lock.code_sha12,
        "in_use": (f"the FITTED slope {lock.slope:g}, with its 80% interval as the range" if lock.switched
                   else f"the ASSUMED slope {lock.assumed_slope:g}"),
    }
    if path is not None:
        out["file"] = str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name
    return out


def lock_refusal(tables: list[HitTable], label: str, *, now: datetime, existing: HeightLock | None) -> str | None:
    """Why a lock can't be written now, or None. The rule: real clean drives from the data days only, on the
    Sunday, by the deadline, once."""
    if existing is not None:
        return f"a lock already exists ({existing.describe()}), and a lock is written once"
    for t in tables:
        if t.mock:
            continue  # refused as MOCK below
        try:
            name = parse(t.session, role="data")
        except SessionNameError as exc:
            return f"the slope comes from the data days only, never trial data: {exc}"
        if not CLAIM_FROM <= name.date <= DEADLINE.date():
            return (f"session {t.session} is not one of the data days ({CLAIM_FROM.isoformat()} to "
                    f"{DEADLINE.date().isoformat()})")
    if label != "MEASURED":
        return f"the rows are {label}, and only MEASURED drives from the data days are locked"
    if now < LOCK_OPENS:
        return (f"the lock is written on Sunday, at the lock ({DEADLINE_WORDS}); before then, run without --lock "
                "and look")
    if now > DEADLINE:
        return (f"the lock time has passed ({DEADLINE_WORDS}). By the rule the RULES height model keeps the "
                f"ASSUMED {ASSUMED_SLOPE:g}")
    return None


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
        else:
            bits.append(f"roll slope: not enough yet ({slope['why']})")
        line = "; ".join(bits) + f"; switch rule: {verdict_['words']}"
    return line if label == "MEASURED" else f"{label}: {line}"


def check(tables: list[HitTable], *, lock: HeightLock | None = None, lock_file: Path | None = None,
          clock: Callable[[], datetime] | None = None, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """The `physics_check` entry for these hit tables (each from coach.hits.load_table)."""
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
        "launch": launch, "slope": slope, "verdict": v, "lock": lock_entry(lock, lock_file),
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
    "ASSUMED_LAUNCH_DEG", "ASSUMED_SLOPE", "CLAIM_FROM", "DRAWS", "KEY", "MIN_BLOCKS", "MIN_BLOCK_HITS",
    "MIN_LAUNCH_HITS", "MIN_SLOPE_HITS", "PhysicsCheckError", "RESULTS", "SEED", "block_bootstrap", "centred_blocks",
    "check", "code_sha12", "label_for", "launch_check", "lock_entry", "lock_from", "lock_refusal", "slope_check",
    "usable", "verdict", "within_block_slope", "write_results",
]
