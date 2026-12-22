"""Put the radar's speeds and the phone's landings on one row per shot, by the rhythm of the hits. Owner: aryan.

The box and the phone have separate clocks, and either can miss a hit or hear one the other did not. What they share
is the pattern of gaps between hits. `match` slides one list over the other, takes the shift that lines up the most
hits, lets one clock run slightly fast, and pairs hits that then fall within 60 ms, or within about half a second
when one list only has whole seconds, as a ready-made radar's spreadsheet does. It refuses when a second shift fits
nearly as well, which is what a ball machine firing every three seconds gives: then it needs both clocks set (the box
takes the time from the coach's phone) or one deliberate uneven gap.

The phone's rows come from `python -m rallytrack run <session> --json <file>` with the phone behind the end where the
balls land, so the hits are at the far end of its picture. This package reads that file and does not import rallytrack.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import core
from .store import load

NEAR_S = 0.060  # a pair's clocks agree within this after the shift
SLOPE_MAX = 2e-4  # one clock may gain at most 0.2 ms a second on the other
LEAD = 3  # the best shift must line up at least this many hits more than any other ...
LEAD_SHARE = 0.15  # ... and this share of the hits it lines up
MIN_PAIRS = 5
WHOLE_S = 0.55  # when one side's times are whole seconds, as a ready-made radar's spreadsheet may give them


@dataclass
class Match:
    pairs: list[tuple[int, int]]  # (radar hit, phone hit)
    shift_s: float  # phone time = shift + (1 + slope) x radar time
    slope: float
    second: int  # hits the runner-up shift lined up
    why: str = ""  # empty when the match can be used
    left: list[int] = field(default_factory=list)  # radar hits with no phone hit

    @property
    def ok(self) -> bool:
        return not self.why


def _pairs(a: np.ndarray, b: np.ndarray, shift: float, slope: float, near: float) -> list[tuple[int, int]]:
    """One to one, nearest first."""
    want = shift + (1.0 + slope) * a
    j = np.clip(np.searchsorted(b, want), 1, max(len(b) - 1, 1))
    up = np.minimum(j, len(b) - 1)
    j = np.where(np.abs(b[up] - want) < np.abs(b[j - 1] - want), up, j - 1)
    gap = np.abs(b[j] - want)
    out, used = [], set()
    for i in np.argsort(gap):
        if gap[i] > near:
            break
        if int(j[i]) not in used:
            used.add(int(j[i]))
            out.append((int(i), int(j[i])))
    return sorted(out)


def match(radar_s: list[float], phone_s: list[float], clocks_within_s: float | None = None) -> Match:
    """Pair two lists of hit times (seconds, each on its own clock, any order). `clocks_within_s`: give this when both
    clocks were set, and only shifts up to this size are tried."""
    a0, b0 = np.asarray(radar_s, float), np.asarray(phone_s, float)
    if len(a0) < MIN_PAIRS or len(b0) < MIN_PAIRS:
        return Match([], 0.0, 0.0, 0, f"fewer than {MIN_PAIRS} hits on one side")
    ia, ib = np.argsort(a0), np.argsort(b0)
    base_a, base_b = float(a0[ia[0]]), float(b0[ib[0]])
    a, b = a0[ia] - base_a, b0[ib] - base_b
    if a[-1] > 6 * 3600 or b[-1] > 6 * 3600:
        return Match([], 0.0, 0.0, 0, "a session longer than six hours: split it")
    diff = (b[None, :] - a[:, None]).ravel()
    if clocks_within_s is not None:
        diff = diff[np.abs(diff + base_b - base_a) <= clocks_within_s]
        if not len(diff):
            return Match([], 0.0, 0.0, 0, "the two clocks do not agree: match by rhythm instead")
    fine = WHOLE_S if any(np.all(x == np.round(x)) for x in (a0, b0)) else NEAR_S
    loose = fine + SLOPE_MAX * max(a[-1], b[-1]) / 2.0
    cand = np.unique(np.round(diff / 0.02) * 0.02)
    order = np.sort(diff)
    votes = np.searchsorted(order, cand + loose, "right") - np.searchsorted(order, cand - loose, "left")
    tried: list[tuple[int, float, float, float, list[tuple[int, int]]]] = []
    for k in np.argsort(-votes, kind="stable")[:400]:
        shift, slope = float(cand[k]), 0.0
        if any(abs(shift - t[1]) < 0.5 * loose for t in tried):
            continue
        near, pr = loose, []
        for near in (loose, max(fine, loose / 3.0), fine, fine):
            pr = _pairs(a, b, shift, slope, near)
            if len(pr) < 3:
                break
            x, y = a[[p[0] for p in pr]], b[[p[1] for p in pr]]
            spread = float(np.ptp(x))
            slope = float(np.clip(np.polyfit(x, y, 1)[0] - 1.0, -SLOPE_MAX, SLOPE_MAX)) if spread > 60.0 else 0.0
            shift = float(np.median(y - (1.0 + slope) * x))
        miss = float(np.std([b[j] - shift - (1 + slope) * a[i] for i, j in pr])) if pr else 9.0
        tried.append((len(pr), shift, slope, miss, pr))
        if len(tried) >= 40:
            break
    tried.sort(key=lambda t: (-t[0], t[3]))
    n, shift, slope, _, pr = tried[0]
    second = max((t[0] for t in tried[1:] if abs(t[1] - shift) > 2 * fine), default=0)
    why = ""
    if n < MIN_PAIRS:
        why = "the two lists of hits do not line up anywhere"
    elif n - second < max(LEAD, LEAD_SHARE * n):
        why = "the hits line up in more than one way (an even rhythm): set both clocks, or leave one odd gap"
    pairs = [(int(ia[i]), int(ib[j])) for i, j in pr] if not why else []
    got = {i for i, _ in pairs}
    return Match(pairs, shift + base_b - (1.0 + slope) * base_a, slope, second, why,
                 [i for i in range(len(a0)) if i not in got])


# ---- the two files ------------------------------------------------------------------------------------------------

def phone_rows(path: str | Path, end: str = "far") -> list[dict[str, Any]]:
    """The shots hit at `end` of the picture, from rallytrack's JSON."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = d["rows"]
        keep = [r for r in rows if r.get("t_hit_s") is not None and r.get("hit_end") == end]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise core.KitError(f"{path} is not a rallytrack run file: make one with python -m rallytrack run <session> "
                            "--json <file>") from exc
    if not keep:
        raise core.KitError(f"{path} has no hits at the {end} end: was the phone behind the end where the balls land?")
    return keep


def _when(text: str) -> float:
    """Seconds. Only the gaps between hits are used, so a day and month the wrong way round do no harm."""
    try:
        return float(text)
    except ValueError:
        pass
    for shape in ("%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y", "%d/%m/%y", ""):
        for clock in ("%H:%M:%S", "%I:%M:%S %p"):
            try:
                return datetime.strptime(" ".join(text.replace(",", " ").split()), f"{shape} {clock}".strip()) \
                    .replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
    try:
        return datetime.fromisoformat(text.strip()).timestamp()
    except ValueError as exc:
        raise core.KitError(f"{text!r} is not a time: use seconds, 2027-01-09T10:15:30.5 or 9/1/2027 10:15:30") from exc


def radar_rows(path: str | Path, time_col: str | None = None, speed_col: str | None = None,
               units: str | None = None, label: str = core.MEASURED) -> list[dict[str, Any]]:
    """The box's shots.jsonl, or a spreadsheet saved from a ready-made radar (name its time and speed columns)."""
    path = Path(path)
    if path.suffix == ".jsonl":
        return load(path)
    per = {"mph": core.MPH, "kmh": 1.0 / 3.6, "mps": 1.0}
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            got = list(csv.DictReader(fh))
    except OSError as exc:
        raise core.KitError(f"cannot read {path}: {exc.strerror}") from exc
    if not got:
        raise core.KitError(f"{path} has no rows")
    cols = [c for c in got[0] if c]
    if time_col not in cols or speed_col not in cols or units not in per:
        raise core.KitError(f"{path} has the columns {cols}: name one with --time-col and one with --speed-col, and "
                            "give --units mph, kmh or mps")
    out = []
    for k, r in enumerate(got):
        raw = (r[speed_col] or "").strip()
        try:
            v = float(raw) * per[units] if raw else None
        except ValueError as exc:
            raise core.KitError(f"{path} row {k + 2}: {raw!r} is not a speed") from exc
        out.append({"shot": k + 1, "set": (r.get("set") or "other"), "player": r.get("player") or "",
                    "t_unix_s": _when(r[time_col] or ""), "speed_mps": v, "sd_mps": None,
                    "why": "" if v is not None else "no speed in the file", "label": label})
    return out


def joined(radar: list[dict[str, Any]], phone: list[dict[str, Any]],
           clocks_within_s: float | None = None, phone_start_unix: float | None = None) -> tuple[Match,
                                                                                                 list[dict[str, Any]]]:
    """One row per radar hit, with the landing where the phone saw one. `phone_start_unix`: when the clip began."""
    a = [float(r["t_unix_s"]) for r in radar]
    b = [float(r["t_hit_s"]) + (phone_start_unix or 0.0) for r in phone]
    if clocks_within_s is not None and phone_start_unix is None:
        raise core.KitError("to use the clocks, say when the clip began")
    m = match(a, b, clocks_within_s)
    to = dict(m.pairs)
    rows = []
    for i, r in enumerate(radar):
        p = phone[to[i]] if i in to else None
        landed = p is not None and p.get("landing_x_m") is not None
        labels = {r["label"], p["label"]} if landed else {r["label"]}
        label = core.MOCK if core.MOCK in labels else core.PREDICTED if core.PREDICTED in labels else core.MEASURED
        unc = p.get("landing_unc_m") if landed else None
        rows.append({"shot": r["shot"], "set": r["set"], "player": r["player"], "speed_mps": r["speed_mps"],
                     "sd_mps": r["sd_mps"], "mark": r.get("mark", ""),
                     "landing_x_m": p["landing_x_m"] if landed else None,
                     "landing_y_m": p["landing_y_m"] if landed else None,
                     "landing_unc_m": float(unc) if unc is not None and math.isfinite(float(unc)) else None,
                     "landing_why": "" if landed else ("the phone did not see it land" if p is not None else
                                                       "no matching hit in the film"),
                     "phone_shot": p.get("shot_id") if p is not None else None, "label": label,
                     "speed_label": r["label"], "landing_label": p["label"] if landed else None})
    return m, rows
