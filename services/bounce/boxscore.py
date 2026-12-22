"""The REAL bars R1 to R4 from box counts and their blind reviews (BOXCOUNT_BARS.md, worded as there). Owner: aryan.

    python -m bounce.box score --count <folder> --review review.json [--count ... --review ...] [--hand N ...]

One --count and one --review per set, in the same order; --hand (optional, one per set) is the live hand count of IN
from the coach or target page, for R4 only. A review must name its count (count_sha256: the count.json it was made
on). MOCK counts and reviews are refused: the R bars are for real sessions only. A count is MEASURED only when its
box was hand-clicked by a named person; a PREDICTED count is scored but said so.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from bounce import io as bio

R1 = "R1 calls right: on balls both Ghost and the review decided, at least 95% agree, on at least 80 balls."
R2 = "R2 decided: Ghost decides (IN or OUT) at least 80% of balls."
R3 = ("R3 count: in every 40-ball set, the review's IN count is inside Ghost's RANGE, and the RANGE is at most 6 "
      "wide.")
R4 = "R4 (REPORT): Ghost's count and the review's count against the live hand count."
SWITCH = ("Switch rule: the coach page may offer the automatic count as its default only after R1, R2 and R3 pass on "
          "two separate sessions. Until then hand counting stays the default and any automatic count is shown "
          "beside it as a check.")


class ScoreError(ValueError):
    """Inputs the scorer refuses, with the reason."""


def load(count_dir: str | Path, review: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    d = bio.check_read(Path(count_dir))
    raw = (d / "count.json").read_bytes()
    count = json.loads(raw)
    rev = json.loads(bio.check_read(Path(review)).read_text(encoding="utf-8"))
    if str(count.get("label")).upper() == "MOCK" or (d / "truth.json").exists() or "mock_world" in count:
        raise ScoreError(f"{d}: a MOCK count: the R bars are for real sessions only")
    if str(rev.get("label")).upper() == "MOCK":
        raise ScoreError(f"{review}: a review of a MOCK count: the R bars are for real sessions only")
    if rev.get("count_sha256") != hashlib.sha256(raw).hexdigest():
        raise ScoreError(f"{review} was not made on {d / 'count.json'} (its count_sha256 differs)")
    if count.get("report_only") is not True:
        raise ScoreError(f"{d}: count.json is not report_only")
    return count, rev


def score(counts: list[str], reviews: list[str], hands: list[int] | None = None) -> dict[str, Any]:
    if len(counts) != len(reviews):
        raise ScoreError("give one --review per --count, in the same order")
    if hands and len(hands) != len(counts):
        raise ScoreError("give one --hand per --count (or none)")
    both = agree = balls = decided = 0
    sets = []
    for i, (c, r) in enumerate(zip(counts, reviews)):
        count, rev = load(c, r)
        taps = {int(t["ball"]): str(t["review"]) for t in rev.get("taps", [])}
        rows = count["balls"]
        missing = [b["ball"] for b in rows if int(b["ball"]) not in taps]
        if missing:
            raise ScoreError(f"{r}: no review of ball {missing[0]} ({len(missing)} missing)")
        for b in rows:
            g, t = b["call"], taps[int(b["ball"])]
            balls += 1
            decided += g in ("IN", "OUT")
            if g in ("IN", "OUT") and t in ("IN", "OUT"):
                both += 1
                agree += g == t
        line = count["set"]
        review_in = sum(1 for b in rows if taps[int(b["ball"])] == "IN")
        lo, hi = line["range"]
        sets.append({"count": str(c), "label": count.get("label"), "balls": line["balls"], "line": line["words"],
                     "range": [lo, hi], "review_in": review_in, "inside": lo <= review_in <= hi,
                     "width_ok": hi - lo <= 6, "hand": hands[i] if hands else None,
                     "review_cant_tell": sum(1 for b in rows if taps[int(b["ball"])] == "CANT_TELL")})
    r1 = both >= 80 and agree >= 0.95 * both
    r2 = balls > 0 and decided >= 0.80 * balls
    r3 = bool(sets) and all(s["inside"] and s["width_ok"] for s in sets)
    return {"both": both, "agree": agree, "balls": balls, "decided": decided, "sets": sets,
            "R1": r1, "R2": r2, "R3": r3}


def _p(a: int, b: int) -> str:
    return "n/a" if not b else f"{100.0 * a / b:.1f}%"


def score_text(counts: list[str], reviews: list[str], hands: list[int] | None = None) -> str:
    s = score(counts, reviews, hands)
    labels = sorted({str(x["label"]) for x in s["sets"]})
    out = [f"bounce box score (REPORT only; counts labelled {', '.join(labels)})",
           f"{R1}\n  {s['agree']} of {s['both']} agree ({_p(s['agree'], s['both'])}): {'PASS' if s['R1'] else 'FAIL'}",
           f"{R2}\n  {s['decided']} of {s['balls']} ({_p(s['decided'], s['balls'])}): {'PASS' if s['R2'] else 'FAIL'}",
           R3]
    for x in s["sets"]:
        out.append(f"  {x['count']}: {x['line']}; RANGE {x['range']} ({x['range'][1] - x['range'][0]} wide); review IN "
                   f"{x['review_in']} ({x['review_cant_tell']} can't tell): "
                   f"{'inside' if x['inside'] else 'OUTSIDE'}, {'width ok' if x['width_ok'] else 'TOO WIDE'}"
                   + ("" if x["balls"] == 40 else f" (a {x['balls']}-ball set)"))
    out.append(f"  {'PASS' if s['R3'] else 'FAIL'}")
    out.append(R4)
    for x in s["sets"]:
        hand = "no live hand count given" if x["hand"] is None else f"live hand count IN {x['hand']}"
        out.append(f"  {x['count']}: Ghost IN {x['range'][0]} (RANGE {x['range']}), review IN {x['review_in']}, {hand}")
    if any(lb != "MEASURED" for lb in labels):
        out.append("Note: a count not labelled MEASURED (its box was not hand-clicked by a named person) does not "
                   "count towards the switch rule.")
    out.append(SWITCH)
    return "\n".join(out) + "\n"
