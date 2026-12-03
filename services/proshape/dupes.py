"""A stroke found twice: its follow-through counted as a swing of its own. Marked, never deleted, and OFF until it
is measured on aryan's labels.

    python -m proshape.dupes --eval                   # before/after on your label-page labels (on the Mac's data)
    python -m proshape.run --skip-fetch --dedupe      # mark them in swings.json, template and label page (off by default)

NOT MEASURED YET. Every constant below is a guess, and nothing here changes a run unless you pass --dedupe.

Why. On aryan's label-page labels (3 Dec 2026, PR #38), 25 swings had the contact far from the marked time: 16 earlier,
6 later, 3 unclear. 9 of the 12 "earlier" ones had a candidate by the same player 0.5 to 0.93 s before them. The swing
finder (pipeline.segment.find_swings with the speed fallback) takes any racket-hand speed peak at least 0.5 s from a
faster one, so it found the stroke, then found its follow-through and recovery again as a second candidate. That
second candidate does harm three ways:
- the label page and the template see a "stroke" whose real contact was 0.5 to 1 s earlier;
- in match footage it is a second hit by the same player, so the rally chain breaks and the real stroke before it
  gets no shot type ("next swing by the same player"), which keeps it out of the template;
- the next-ball rule can read it as the next hit.
Keeping only the likelier of a player's two swings within 0.7 s (by the hit check's P(shot)) fixed 2 timing-far
swings but dropped 3 clean ones (#38). So this rule asks for more evidence, and it never marks the earlier swing.

The rule (find). A swing B is the follow-through of an earlier swing A when all five hold:
1. Same player: same clip, same player slot (a solo clip has one player), same racket hand.
2. Close in time: B's contact is at most MAX_GAP_S real seconds after A's (clip seconds / slowdown).
3. A is a stroke by its own phase marks: marks in order (top, forward, contact, finish), a backswing of at least
   swings.MIN_BACKSWING_S, and no "tracking jumped between people" in its quality check.
4. The speed curve: B is a smaller bump after A's peak. B's peak racket-hand speed (marks.peak_speed, at its contact)
   is at most MAX_SPEED_SHARE of A's. A stroke is the fastest the hand moves; its follow-through and recovery are
   slower. This also protects a stroke whose take-back was found as a candidate just before it: the take-back is the
   slower and the earlier one, so neither is marked.
5. B started inside A's follow-through: B's top of backswing (contact minus top_to_contact_s) comes no later than
   OVERLAP_S after A's finish (contact plus swing_s minus top_to_contact_s). A real second stroke needs a backswing of
   its own after the first one's follow-through, even in a fast volley drill. A follow-through found again has none:
   the farthest point before it is the end of A's follow-through.
   Why B's start and not "B's peak inside A's follow-through window": the finder keeps one player's candidates at
   least 0.5 s apart, A's window ends 0.5 s after its contact (swings.POST_S) and its finish comes within 0.4 s
   (phases.LOOK_AHEAD_S), so B's peak is never inside A's window. Where they overlap is B's start.
When several A qualify, B is marked against the fastest. A follow-through of a follow-through points at the first
stroke.

Marks (mark), following rally.mark_hits ("hit": False with "not_hit_why") and hits.mark ("real_shot": False with
"not_real_why"): a marked swing gets "dup_of" (the id of the stroke) and "dup_why" (the evidence). Nothing is deleted.
match.wanted (the template) and labelpage.candidates (the label page) leave marked swings out. Unmarked swings get no
new field, so with the feature off swings.json is exactly as before.

Order in a match clip (match.analyse_match): this rule runs first, then rally.mark_hits (who hit it) on the swings
it did not mark, then rally.label_rally (the next-ball chain). With chain=True a marked swing gets "hit": False with a
"not_hit_why" that starts with HIT_WHY. So the chain skips it, and the stroke before it can be followed by the
opponent's real next hit. It also stays out of mark_hits: a follow-through 0.5 to 0.9 s after a stroke often comes
within rally.SAME_HIT_S of the opponent's real hit, and the player who just hit usually stands farther from the T, so
it would win mark_hits' choice between close swings and the real hit would be dropped. A solo clip has no chain:
run.process marks it right after swings.analyse. The hit check (hits.mark) runs later and does not read these marks,
and this rule does not read real_shot or hit, so the two are independent.

Constants (all GUESS until --eval has been run on the labels):
- MAX_GAP_S 1.0: from #38's measurement (9 of 12 "earlier" timing-far swings had the same player's candidate 0.5 to
  0.93 s before) and from geometry: check 5 can only hold within phases.LOOK_AHEAD_S + LOOK_BACK_S (0.4 + 0.6 s).
- MAX_SPEED_SHARE 0.9: the margin leaves two near-equal swings alone, because marks.peak_speed is noisy.
- OVERLAP_S 0.10: the 0.05 s smoothing of the hand path (phases.SMOOTH_S) plus a frame or two of broadcast video.

--eval reads data/processed/pro_shape/swings.json and stroke_labels.jsonl (the latest word per swing, as the label
page keeps it) and changes neither. It finds each label's swing as the label page does (same clip and player slot,
contact within strokes.MATCH_S) and sorts each label into the classes PR #38 used, from the stroke key and aryan's
free-text comment (label_class: not a shot, incl. a skip with no comment; wrong player; timing far, with its
direction; clean). It applies the rule as the run would: in match clips the marked swings leave mark_hits, whose
choice between close swings is redone from the stored hit_score (regroup; a swing's score does not depend on the
other swings, so no player floors are needed). It prints:
- the before/after table ("kept" = not dropped by mark_hits, the hit check or this rule; class columns count kept
  labels), random picks apart from the rest;
- the clean labels the rule would wrongly mark, each with its evidence;
- every label whose comment talks about timing, with the nearest earlier swing by the same player and the checks it
  fails, so a miss can be read;
- the labels no swing matches any more (after a pose rerun some contacts move): counted per class and listed, never
  dropped;
- the same table with one check left out at a time (for understanding, not tuning: the labels are the test set);
- the template, shot types and straight drives before and after, approximately (the rally chain is re-run without
  camera cuts or labels.csv, the same way before and after);
- how the comments were read, so the reading can be checked by eye.
Run it on a swings.json written without --dedupe; marks already there are stripped first, with a warning.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from proshape.swings import MIN_BACKSWING_S

MAX_GAP_S = 1.0          # GUESS: see the module notes
MAX_SPEED_SHARE = 0.9    # GUESS: B's peak racket-hand speed at most this share of A's
OVERLAP_S = 0.10         # GUESS: B's top of backswing at most this long after A's finish
HIT_WHY = "the follow-through of"   # start of "not_hit_why" when this rule takes a swing out of the rally chain
JUMP = "tracking jumped between people"


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def _t_real(s: dict) -> float:
    return _num(s.get("t_clip")) / (_num(s.get("slowdown")) if _num(s.get("slowdown")) > 0 else 1.0)


def _player(s: dict) -> tuple:
    return s.get("clip"), s.get("slot"), s.get("hand")


def evidence(a: dict, b: dict) -> dict:
    """The five checks for "b is the follow-through of a" (a earlier). Values are NaN when not measurable; a check
    that cannot be measured fails."""
    ma, mb = a.get("marks") or {}, b.get("marks") or {}
    gap = _t_real(b) - _t_real(a)
    finish_a = _t_real(a) + _num(ma.get("swing_s")) - _num(ma.get("top_to_contact_s"))
    top_b = _t_real(b) - _num(mb.get("top_to_contact_s"))
    pa, pb = _num(ma.get("peak_speed")), _num(mb.get("peak_speed"))
    reasons = (a.get("quality") or {}).get("reasons") or []
    return {"gap_s": gap,
            "speed_share": pb / pa if pa > 0 else float("nan"),
            "overlap_s": top_b - finish_a,
            "stroke": bool(ma.get("ordered")) and _num(ma.get("top_to_contact_s")) >= MIN_BACKSWING_S
            and not any(JUMP in r for r in reasons)}


def failed(ev: dict, max_gap_s: float | None = MAX_GAP_S, speed_share: float | None = MAX_SPEED_SHARE,
           overlap_s: float | None = OVERLAP_S, need_stroke: bool = True) -> list[str]:
    """Which checks fail (empty: b is a follow-through). A check passed as None is left out."""
    out = []
    if not (ev["gap_s"] > 0 and (max_gap_s is None or ev["gap_s"] <= max_gap_s)):
        out.append("gap")
    if need_stroke and not ev["stroke"]:
        out.append("stroke")
    if speed_share is not None and not ev["speed_share"] <= speed_share:
        out.append("speed")
    if overlap_s is not None and not ev["overlap_s"] <= overlap_s:
        out.append("overlap")
    return out


def find(swings: list[dict], max_gap_s: float | None = MAX_GAP_S, speed_share: float | None = MAX_SPEED_SHARE,
         overlap_s: float | None = OVERLAP_S, need_stroke: bool = True) -> dict[str, dict]:
    """Swing id -> {"of": the stroke's id, "a": the swing it follows, and the evidence} for every follow-through
    counted as a swing (module notes). Reads only fields swings.json keeps; changes nothing. A check passed as None
    is left out (for --eval's comparison only; without a gap check, MAX_GAP_S still bounds the search)."""
    window = MAX_GAP_S if max_gap_s is None else max_gap_s
    ordered = sorted((s for s in swings if np.isfinite(_t_real(s))), key=_t_real)
    out: dict[str, dict] = {}
    for j, b in enumerate(ordered):
        best = None
        for a in reversed(ordered[:j]):
            if _t_real(b) - _t_real(a) > window:
                break
            if _player(a) != _player(b):
                continue
            ev = evidence(a, b)
            if failed(ev, max_gap_s, speed_share, overlap_s, need_stroke):
                continue
            pa = _num((a.get("marks") or {}).get("peak_speed"))
            if best is None or pa > best[0]:
                best = (pa, a, ev)
        if best is not None:
            _, a, ev = best
            out[b["id"]] = dict(ev, of=out.get(a["id"], {}).get("of", a["id"]), a=a["id"])
    return out


def unmark(swings: list[dict]) -> None:
    """Remove this rule's marks in place (and give back "hit" where only this rule took it)."""
    for s in swings:
        if s.pop("dup_of", None) is not None and str(s.get("not_hit_why", "")).startswith(HIT_WHY):
            s["hit"] = True
            s.pop("not_hit_why", None)
        s.pop("dup_why", None)


def mark(swings: list[dict], chain: bool = False, **rule) -> int:
    """Mark every follow-through counted as a swing, in place: "dup_of" and "dup_why" (module notes). chain=True (match
    clips, between rally.mark_hits and rally.label_rally): a marked swing that was a hit becomes "hit": False with
    "not_hit_why", so the rally chain skips it. Returns how many were marked."""
    unmark(swings)
    found = find(swings, **rule)
    for s in swings:
        f = found.get(s.get("id"))
        if f is None:
            continue
        s["dup_of"] = f["of"]
        s["dup_why"] = (f"{HIT_WHY} {f['a']} found again: {f['gap_s']:.2f} s after it, {f['speed_share']:.0%} of its "
                        f"racket-hand speed, its backswing starting {f['overlap_s']:+.2f} s from that swing's finish")
        if chain and s.get("hit", True) is not False:
            s["hit"], s["not_hit_why"] = False, s["dup_why"]
    return len(found)


def report_line(summaries: list[dict]) -> str | None:
    """One line for report.md saying whether the rule ran and what it marked (run.process sets "dedupe")."""
    ran = [s for s in summaries if "dedupe" in s]
    if not ran:
        return None
    if not any(s["dedupe"] for s in ran):
        return ("Strokes found twice (dupes.py): not checked, off until measured (python -m proshape.dupes --eval, "
                "then python -m proshape.run --skip-fetch --dedupe).")
    n = sum(1 for s in ran for w in s.get("swings", []) if w.get("dup_of"))
    total = sum(len(s.get("swings", [])) for s in ran)
    return (f"Strokes found twice (dupes.py, --dedupe, not measured yet): {n} of {total} swings are the follow-through "
            "of an earlier swing by the same player. They stay in swings.json with dup_of and the reason, leave the "
            "rally chain, and are left out of the template and the label page.")


# --- the eval on aryan's labels ----------------------------------------------------------------------------------

NOT_SHOT, WRONG, TIMING, CLEAN = "not a shot", "wrong player", "timing far", "clean"
CLASSES = (NOT_SHOT, WRONG, TIMING, CLEAN)
_NOT_SHOT = re.compile(r"\b(no|not|not an?|isn'?t an?|wasn'?t an?)\s+(real\s+)?(shot|swing|stroke|hit)s?\b"
                       r"|\breplay|\bcoach|\bgestur|\bwaiting\b|\bglitch|\bshadow|\bpractice swing|\bno ball\b"
                       r"|\bnot (playing|hitting)\b|\bjust (moving|walking|standing|running)\b"
                       r"|\bstart of (a |the )?swing only\b|\bonly the start\b")
_WRONG = re.compile(r"\bwrong\s+(player|person|guy|man|woman|one|people|tracked|tracking|box)"
                    r"|\bother (player|person|guy|man|woman|one)\b|\bopponent|\btrack(ed|ing|s)? the other\b"
                    r"|\bboxed the (other|wrong)\b")
_TIMING = re.compile(r"\bearl(y|ier)\b|\blater?\b|\btiming\b|\btoo (soon|late|early)\b|\bdelay|\bway (before|after|off)\b"
                     r"|\bhappens (before|after)\b|\bfollow[- ]?through\b|\balready\b|\bcontact (is |was )?(off|wrong|far)"
                     r"|\bstart of (a |the )?swing\b")
_EARLIER = re.compile(r"\bearl(y|ier)\b|\btoo soon\b|\bbefore\b|\balready\b|\bfollow[- ]?through\b")
_LATER = re.compile(r"\blater?\b|\bafter\b|\bdelay|\bstart of\b")


def label_class(rec: dict) -> tuple[str, str | None]:
    """(class, timing direction) of one label-page label, from its stroke key and free-text comment. Classes in PR #38's
    order of precedence: not a shot (incl. a skip with no comment), wrong player, timing far, clean. A skip whose
    comment names none of them counts as not a shot. Timing is earlier, later or unclear whenever the comment talks
    about it, else None."""
    c = " ".join(str(rec.get("comment") or "").lower().split())
    timing = None
    if _TIMING.search(c):
        e, la = bool(_EARLIER.search(c)), bool(_LATER.search(c))
        timing = "earlier" if e and not la else "later" if la and not e else "unclear"
    skip = rec.get("stroke") not in ("forehand", "backhand")
    if _NOT_SHOT.search(c) or (skip and not c):
        return NOT_SHOT, timing
    if _WRONG.search(c):
        return WRONG, timing
    if timing:
        return TIMING, timing
    return (NOT_SHOT if skip else CLEAN), None


def _copy(summaries: list[dict]) -> list[dict]:
    """Copies deep enough for this rule, the rally chain and the template filter: each only sets top-level fields of
    a swing."""
    return [dict(c, swings=[dict(w) for w in c.get("swings", [])]) for c in summaries]


def regroup(swings: list[dict]) -> bool:
    """rally.mark_hits' choice between close swings again, from the stored hit_score, leaving out the swings this rule
    marked: what the run does with --dedupe (mark_hits on the unmarked swings only). The eval has no player floors to
    score swings afresh, but a swing's score does not depend on the other swings. Returns False (and changes nothing)
    when a swing has no stored hit_score (a swings.json from before the hit score)."""
    from proshape.rally import SAME_HIT_S

    live = [s for s in swings if not s.get("dup_of")]
    if any(s.get("hit_score") is None for s in live):
        return False
    kept: list[dict] = []
    for s in sorted((s for s in live if s["hit_score"] > 0), key=lambda s: (-s["hit_score"], s["t_clip"])):
        best = next((k for k in kept if abs(s["t_clip"] - k["t_clip"]) < SAME_HIT_S), None)
        if best is None:
            kept.append(s)
            s["hit"] = True
            s.pop("not_hit_why", None)
        else:
            s["hit"] = False
            s["not_hit_why"] = (f"another swing {abs(s['t_clip'] - best['t_clip']):.2f} s away is the likelier hit "
                                "(farther from the middle line, or with the other player nearer the T)")
    return True


def _marked(before: list[dict], rule: dict) -> tuple[list[dict], int]:
    """A copy with this rule applied as the run applies it (match clips: chain, then mark_hits' choice again).
    Returns it and the number of match clips where that choice could not be redone."""
    out, stale = _copy(before), 0
    for c in out:
        sw = c.get("swings", [])
        mark(sw, chain=_is_match(c), **rule)
        if _is_match(c) and any(w.get("dup_of") for w in sw) and not regroup(sw):
            stale += 1
    return out, stale


def _is_match(summary: dict) -> bool:
    return any("slot" in w for w in summary.get("swings", []))


def _kept(s: dict) -> bool:
    """Kept as a candidate: not dropped by rally.mark_hits, the hit check or this rule (PR #38's "kept")."""
    return s.get("hit", True) is not False and s.get("real_shot", True) is not False and not s.get("dup_of")


def _rechain(summaries: list[dict]) -> tuple[int, int, int]:
    """Template swings, shot types named and straight drives after re-running the rally chain without camera cuts and
    labels.csv (approximate; the same approximation before and after)."""
    from proshape.match import set_intent, wanted
    from proshape.rally import DRIVE, label_rally

    template = named = drives = 0
    for c in summaries:
        sw = c.get("swings", [])
        if _is_match(c):
            label_rally(sw)
            named += sum(1 for s in sw if s.get("hit", True) and (s.get("outcome") or {}).get("label") != "unknown")
            drives += sum(1 for s in sw if (s.get("outcome") or {}).get("label") == DRIVE)
        for s in sw:
            set_intent(s, c.get("shots") or "")
            template += wanted(s)[0]
    return template, named, drives


def _variants() -> list[tuple[str, dict]]:
    return [("this rule", {}), ("without the speed check", {"speed_share": None}),
            ("without the overlap check", {"overlap_s": None}),
            ("gap only (the later of two)", {"speed_share": None, "overlap_s": None, "need_stroke": False})]


def evaluate(summaries: list[dict], records: list[dict], **rule) -> dict:
    """Before/after on the labels. summaries: swings.json; records: stroke_labels.jsonl lines. Returns rows per label
    and counts; eval_text prints them."""
    from proshape.labelpage import find_swing, index_swings, latest

    before = _copy(summaries)
    already = sum(1 for c in before for w in c.get("swings", []) if w.get("dup_of"))
    for c in before:
        for w in c.get("swings", []):
            w.setdefault("clip", c["clip"])
        unmark(c.get("swings", []))
    after, stale = _marked(before, rule)
    variants = {}
    for name, kw in _variants():
        v, _ = _marked(before, dict(rule, **kw))
        variants[name] = {(c["clip"], w.get("id")): w for c in v for w in c.get("swings", [])}
    by_slot = index_swings(before)
    after_by = {(c["clip"], w.get("id")): w for c in after for w in c.get("swings", [])}
    before_by = {(c["clip"], w.get("id")): w for c in before for w in c.get("swings", [])}
    rows = []
    for r in latest(records).values():
        if "clip" not in r or r.get("t_clip") is None:
            continue
        cls, timing = label_class(r)
        row = {"clip": r["clip"], "slot": r.get("slot"), "t_clip": float(r["t_clip"]), "pick": r.get("pick", "random"),
               "match": r.get("slot") is not None, "cls": cls, "timing": timing,
               "comment": str(r.get("comment") or ""), "stroke": r.get("stroke")}
        w = find_swing(by_slot, r["clip"], r.get("slot"), float(r["t_clip"]))
        if w is None:
            row["matched"] = False
            row["near"] = find_swing(by_slot, r["clip"], r.get("slot"), float(r["t_clip"]), tol=0.5) is not None
            rows.append(row)
            continue
        key = (r["clip"], w.get("id"))
        b, a = before_by[key], after_by[key]
        row.update(matched=True, id=w.get("id"), kept_before=_kept(b), kept_after=_kept(a),
                   flagged=bool(a.get("dup_of")), dup_of=a.get("dup_of"), dup_why=a.get("dup_why"),
                   variants={n: _kept(v[key]) for n, v in variants.items()},
                   variants_flagged={n: bool(v[key].get("dup_of")) for n, v in variants.items()})
        # The nearest earlier swing by the same player, and which checks it fails (for every label, flagged or not).
        mates = [x for x in before_by.values() if x.get("clip") == b.get("clip") and x.get("slot") == b.get("slot")
                 and x.get("hand") == b.get("hand") and 0 < _t_real(b) - _t_real(x) <= 2.0]
        if mates:
            prev = max(mates, key=_t_real)
            ev = evidence(prev, b)
            row["prev"] = dict(ev, id=prev.get("id"), fails=failed(ev, **_rule_kw(rule)))
        rows.append(row)
    n_sw = {k: sum(len(c.get("swings", [])) for c in before if _is_match(c) == k) for k in (False, True)}
    n_fl = {k: sum(1 for c in after if _is_match(c) == k for w in c.get("swings", []) if w.get("dup_of"))
            for k in (False, True)}
    acc = [(c["clip"], w.get("id")) for c in before for w in c.get("swings", []) if w.get("accepted")]
    t_before, t_after = _rechain(_copy(before)), _rechain(_copy(after))
    return {"rows": rows, "rule": _rule_kw(rule), "clips": len(before), "swings": n_sw, "flagged": n_fl,
            "already": already, "stale": stale,
            "accepted": len(acc), "accepted_flagged": sum(1 for k in acc if after_by[k].get("dup_of")),
            "template": (t_before[0], t_after[0]), "named": (t_before[1], t_after[1]),
            "drives": (t_before[2], t_after[2])}


def _rule_kw(rule: dict) -> dict:
    return {"max_gap_s": rule.get("max_gap_s", MAX_GAP_S), "speed_share": rule.get("speed_share", MAX_SPEED_SHARE),
            "overlap_s": rule.get("overlap_s", OVERLAP_S), "need_stroke": rule.get("need_stroke", True)}


def _counts(rows: list[dict], kept_key) -> dict:
    m = [r for r in rows if r["matched"]]
    kept = [r for r in m if kept_key(r)]
    clean = [r for r in m if r["cls"] == CLEAN]
    out = {"labels": len(rows), "unmatched": len(rows) - len(m), "kept": len(kept),
           "clean_kept": sum(r["cls"] == CLEAN for r in kept), "clean": len(clean),
           "earlier": sum(r["cls"] == TIMING and r["timing"] == "earlier" for r in kept)}
    for cls in CLASSES:
        out[cls] = sum(r["cls"] == cls for r in kept)
    out["precision"] = out["clean_kept"] / len(kept) if kept else None
    return out


def _subsets(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    rnd = [r for r in rows if r["pick"] == "random"]
    return [("random, solo", [r for r in rnd if not r["match"]]), ("random, match", [r for r in rnd if r["match"]]),
            ("random, all", rnd), ("uncertain and template picks", [r for r in rows if r["pick"] != "random"]),
            ("all labels", rows)]


def _row_md(name: str, c: dict) -> str:
    prec = "n/a" if c["precision"] is None else f"{c['precision']:.2f}"
    return (f"| {name} | {c['labels']} | {c['unmatched']} | {c['kept']} | {c[NOT_SHOT]} | {c[WRONG]} | "
            f"{c[TIMING]} ({c['earlier']}) | {c['clean_kept']}/{c['clean']} | {prec} |")


def _f(x: float, nd: int = 2) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


def _slot(r: dict) -> str:
    return "-" if r["slot"] is None else str(r["slot"])


def eval_text(res: dict) -> str:
    rows, rule = res["rows"], res["rule"]
    out = ["# Strokes found twice (dupes.py): before and after, on your label-page labels", "",
           "Not measured until now: this table is the measurement. Rule: B is the follow-through of A when the same player's A is "
           f"at most {rule['max_gap_s']:g} s before it, A is a stroke by its phase marks, B's peak hand speed is at "
           f"most {rule['speed_share']:.0%} of A's, and B's backswing starts at most {rule['overlap_s']:.2f} s after "
           "A's finish (all guesses).", "",
           f"Marked: {res['flagged'][False]} of {res['swings'][False]} solo swings and {res['flagged'][True]} of "
           f"{res['swings'][True]} match swings in {res['clips']} clips; {res['accepted_flagged']} of the "
           f"{res['accepted']} swings this swings.json accepted for the template.", "",
           *([f"WARNING: this swings.json already has {res['already']} marks (a --dedupe run). They were stripped, "
              "but mark_hits' choices in it were made without them, so 'before' is approximate. Run "
              "python -m proshape.run --skip-fetch --no-template without --dedupe, then this again.", ""]
             if res["already"] else []),
           *([f"WARNING: {res['stale']} match clips have no stored hit_score, so mark_hits' choice between close "
              "swings was not redone there ('after' keeps the old choice).", ""] if res["stale"] else []),
           "Kept = not dropped by mark_hits, the hit check or (after) this rule. The class columns count kept labels; "
           "unmatched labels (no swing of the same clip and slot within 0.15 s) are counted, never dropped.", "",
           "| subset | labels | unmatched | kept | not a shot | wrong player | timing far (earlier) | clean kept | "
           "clean precision |", "|---|---|---|---|---|---|---|---|---|"]
    for name, sub in _subsets(rows):
        out.append(_row_md(f"{name}: before", _counts(sub, lambda r: r["kept_before"])))
        out.append(_row_md(f"{name}: + dedupe", _counts(sub, lambda r: r["kept_after"])))
    m = [r for r in rows if r["matched"]]
    wrong = [r for r in m if r["cls"] == CLEAN and r["flagged"]]
    out += ["", f"Clean labels the rule would wrongly mark: {len(wrong)} of {sum(r['cls'] == CLEAN for r in m)} "
            f"(random picks: {sum(r['pick'] == 'random' for r in wrong)}); kept before and lost: "
            f"{sum(r['kept_before'] for r in wrong)}."]
    out += [f"- {r['clip']} slot {_slot(r)} at {r['t_clip']:.2f} s ({r['pick']}): {r['dup_why']}" for r in wrong]
    tf = [r for r in m if r["cls"] == TIMING or r["timing"]]
    out += ["", "Every label whose comment talks about timing (fails: gap, stroke, speed, overlap; '-' = no earlier "
            "swing by the same player within 2 s):", "",
            "| clip | slot | t (s) | pick | class | timing | marked | earlier swing | gap (s) | speed share | "
            "overlap (s) | fails |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(tf, key=lambda r: (r["clip"], r["t_clip"])):
        p = r.get("prev")
        ev = (f"{p['id']} | {_f(p['gap_s'])} | {_f(p['speed_share'])} | {_f(p['overlap_s'])} | "
              f"{', '.join(p['fails']) or 'none'}") if p else "- | | | | "
        out.append(f"| {r['clip']} | {_slot(r)} | {r['t_clip']:.2f} | {r['pick']} | {r['cls']} | {r['timing']} | "
                   f"{'yes' if r['flagged'] else 'no'} | {ev} |")
    un = [r for r in rows if not r["matched"]]
    by = {cls: sum(r["cls"] == cls for r in un) for cls in CLASSES}
    out += ["", f"Unmatched labels: {len(un)} of {len(rows)} (" + ", ".join(f"{k} {v}" for k, v in by.items())
            + f"); {sum(r['near'] for r in un)} of them have a swing within 0.5 s (the contact moved)."]
    out += [f"- {r['clip']} slot {_slot(r)} at {r['t_clip']:.2f} s ({r['pick']}, {r['cls']})"
            + (", a swing within 0.5 s" if r["near"] else "") for r in sorted(un, key=lambda r: (r["clip"], r["t_clip"]))]
    out += ["", "Each check left out in turn, all labels (for understanding only: the labels are the test set, so do "
            "not tune the guesses on this table):", "",
            "| rule | kept | not a shot | wrong player | timing far (earlier) | clean kept | clean marked | "
            "clean precision |", "|---|---|---|---|---|---|---|---|"]
    for name, _ in _variants():
        c = _counts(rows, lambda r, n=name: r["variants"][n])
        prec = "n/a" if c["precision"] is None else f"{c['precision']:.2f}"
        cm = sum(r["cls"] == CLEAN and r["variants_flagged"][name] for r in m)
        out.append(f"| {name} | {c['kept']} | {c[NOT_SHOT]} | {c[WRONG]} | {c[TIMING]} ({c['earlier']}) | "
                   f"{c['clean_kept']}/{c['clean']} | {cm} | {prec} |")
    tb, ta = res["template"]
    out += ["", f"Template, approximate (rally chain re-run without camera cuts or labels.csv, same before and after): "
            f"{tb} -> {ta} swings (this swings.json accepted {res['accepted']}). Match swings with a shot type: "
            f"{res['named'][0]} -> {res['named'][1]}; straight drives {res['drives'][0]} -> {res['drives'][1]}.",
            "", "How the comments were read (check by eye):", "", "| class | timing | stroke | comment | labels |",
            "|---|---|---|---|---|"]
    seen: dict[tuple, int] = {}
    for r in rows:
        k = (r["cls"], r["timing"] or "", r["stroke"] if r["stroke"] == "skip" else "f/b", r["comment"].strip()[:70])
        seen[k] = seen.get(k, 0) + 1
    out += [f"| {k[0]} | {k[1]} | {k[2]} | {k[3] or '(none)'} | {v} |"
            for k, v in sorted(seen.items(), key=lambda kv: (CLASSES.index(kv[0][0]), -kv[1]))]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    from proshape.extract import OUT_DIR
    from proshape.labelpage import labels_path, read_records

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", action="store_true", help="before/after on your label-page labels")
    ap.add_argument("--swings", default=str(OUT_DIR / "swings.json"))
    ap.add_argument("--labels", default=str(labels_path(OUT_DIR)))
    a = ap.parse_args(argv)
    if not a.eval:
        ap.print_help()
        return
    swings_file, labels_file = Path(a.swings), Path(a.labels)
    if not swings_file.exists():
        raise SystemExit(f"No {swings_file}: python -m proshape.run --skip-fetch --no-template first")
    records = read_records(labels_file)
    if not records:
        raise SystemExit(f"No labels in {labels_file}: python -m proshape.labelpage first")
    print(eval_text(evaluate(json.loads(swings_file.read_text()), records)), end="")


if __name__ == "__main__":
    main()
