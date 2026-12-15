"""Target practice with shot types: each block's shot, its target parts, what came of them. Owner: aryan.

Only when session.yaml's targets: has a shot entry (targetmode/targets.py: a shot, and a front-wall box, a floor
landing zone or both). report/practice.py runs shotq per block as it always does (the block's front-wall box, or a
stand-in target when it has none, and bounces.json when a block has a floor zone) and hands the labels here:

1. coverage: the session's camera_spot: (targetmode/coverage.py, placement's model run as a command) says which
   parts of each block's target are in view. A part out of view is never scored, and the page says why.
2. targetmode.zone.judge_shots judges each shot part by part (in, miss and which way, too close to call, not
   measured) and as a whole: in needs every part in; a shot with a part not measured is never counted.
3. targetmode.stats compares each block's in-zone shots with its misses (at least MIN_PER_GROUP in each group),
   and the most reliable shot across blocks is tested with Fisher's exact test, as for the old blocks.

Every number goes into the ledger with its label: the target's numbers ASSUMED (set by the player or a preset),
the counts COUNTs with the label of what they count (MEASURED, PREDICTED or MOCK; the coverage counts PREDICTED),
the body numbers MEASURED or MOCK. The sentences that read the numbers are Ghost's coaching text, tagged so. The
squash spec's rules for each shot are listed on page 2 (targetmode/shots.py), never as advice.
"""

from __future__ import annotations

import html
import math
from typing import Any

from targetmode import coverage as cv
from targetmode import stats, zone
from targetmode.shots import SHOTS
from targetmode.targets import (FLOOR, FROM_SESSION, OUT_LINE_M, PART_WORDS, SERVICE_LINE_M, TIN_M, WALL,
                                WALL_WIDTH_M, ShotTarget)

from report.ledger import Ledger, finite
from report.outcome import worst

BEST_MIN = 5  # report.practice.BEST_MIN: judged shots a block needs before it can be named the most reliable
COACH_TAG = "Ghost's coaching text"
YOU, GHOST = "#FF8A3D", "#5BE7F0"
COURT_L_M = 9.75
SHORT_LINE_M = 5.465  # the short line's middle (bounce.court SHORT_Z, copied)
BOX_M = 1.60
NO_BOUNCES = "no bounce tracking was run for this session (python -m bounce writes bounces.json)"
HOW_IT_COUNTS = ("In the zone needs every part the block's target sets: on the front-wall box shotq's height and "
                 "aim both pass, and the first bounce is inside the floor zone across and along. A shot with a part "
                 "not measured (no front-wall point, or no bounce found) is never counted, in or out, even when its "
                 "other part missed: counting only those would make the zone look harder to hit than it is. Too "
                 "close to call (it could flip within its own uncertainty) is never counted in. A part the camera "
                 "can't see from its spot is never scored.")
e = html.escape


def shown_name(block: str) -> str:
    return block if any(c.isalpha() for c in block) else f"block-{block}"


def _body(rows: list[dict[str, Any]], hit_id: str) -> dict[str, float | None]:
    r = next((x for x in rows if str(x.get("hit_id")) == hit_id), {})
    return {m: finite(r.get(m)) for m in stats.MEASURES if m in r}


def _target_numbers(L: Ledger, p: str, st: ShotTarget, label: str) -> None:
    src = f"session.yaml targets: {st.block}" if st.source != FROM_SESSION else "session.yaml target"
    if st.wall is not None:
        w = st.wall
        for k, v, what in (("x", w.x_m, "wall from_forehand_wall_m"), ("y", w.y_m, "wall height_m"),
                           ("hw", w.half_width_m, "wall half_width_m"), ("hh", w.half_height_m, "wall half_height_m")):
            L.add(f"{p}.{k}", v, "m", label, f"{src}: {what}")
    if st.floor is not None:
        f = st.floor
        for k, v, what in (("fx", f.x_m, "floor from_forehand_wall_m"), ("fz", f.z_m, "floor from_front_wall_m"),
                           ("fw", f.half_width_m, "floor half_width_m"), ("fl", f.half_length_m,
                                                                         "floor half_length_m")):
            L.add(f"{p}.{k}", v, "m", label, f"{src}: {what}")


def add(L: Ledger, runs: list[Any], rows: list[dict[str, Any]], mock: bool, cov: cv.Coverage | None,
        bounces_given: bool, seed: int = 0) -> dict[str, Any]:
    """Every shot block's numbers into the ledger (tp.*) and what the page needs to say them (module doc)."""
    tl = "ASSUMED (MOCK)" if mock else "ASSUMED"
    pl, dl = L.pred_label(), L.data_label()
    blocks: list[dict[str, Any]] = []
    judged_all: dict[str, list[zone.ShotJudged]] = {}
    L.count("tp.min", stats.MIN_PER_GROUP, "shots in the zone and misses each, with the measure, before the test "
            "runs (shotq contrast's MIN_PER_GROUP, copied in targetmode.stats)", unit="n")
    for k, run in enumerate(runs, start=1):
        p = f"tp.{k}"
        st: ShotTarget | None = run.shot
        b: dict[str, Any] = {"key": p, "block": run.block, "name": shown_name(run.block), "drives": len(run.hit_ids),
                             "shot": None if st is None else st.shot,
                             "shot_words": "no target" if st is None else st.shot_words,
                             "plural": SHOTS[st.shot].plural if st is not None and st.shot else "shots"}
        blocks.append(b)
        judged_all[run.block] = []
        L.count(f"{p}.drives", len(run.hit_ids), f"shots in block {run.block}", unit="n")
        if st is None:
            b["why"] = run.why
            continue
        _target_numbers(L, p, st, tl)
        b.update(target=st, parts=st.parts, side_wall=st.side_wall)
        not_scored: dict[str, str] = {}
        b["cover"] = {}
        if cov is not None and cov.checked and cov.spot is not None:
            for part in st.parts:
                pc = cov.get(run.block, part)
                if pc is None:
                    continue
                spot = cov.spot.words
                L.add(f"{p}.cov.{part}.in", pc.n_in, "n", "COUNT", f"points of block {run.block}'s "
                      f"{PART_WORDS[part]} in view at {spot} (placement's model)", of_label=pl)
                L.add(f"{p}.cov.{part}.n", pc.n, "n", "COUNT", f"points on block {run.block}'s {PART_WORDS[part]} "
                      "grid", of_label=pl)
                b["cover"][part] = {"scored": pc.scored, "why": pc.why(cov.spot), "hidden": pc.hidden}
                b["cover_spot"] = spot
            not_scored = cov.not_scored(run.block, st.parts)
        if FLOOR in st.parts and FLOOR not in not_scored and (run.floor_why or not bounces_given):
            not_scored[FLOOR] = run.floor_why or NO_BOUNCES
        b["not_scored"] = not_scored
        if run.labels is None:
            b["why"] = run.why
            continue
        js = zone.judge_shots(run.labels, st, run.hit_ids, not_scored)
        judged_all[run.block] = js
        n = zone.tally_shots(js)
        counted = [j for j in js if j.zone in (zone.IN, zone.MISS, zone.UNSURE)]
        lab = "MOCK" if mock else worst(j.label for j in counted)
        how = f"shotq labels (rule {(run.labels.get('rule') or {}).get('rule_id')}) judged by targetmode.zone"
        b.update(tally=n, label=lab, points=_points(js), whole=not not_scored)
        scored = [part for part in st.parts if part not in not_scored]
        for part in scored:
            pt = n["parts"][part]
            plab = "MOCK" if mock else worst(j.parts[part].label for j in js if j.parts[part].verdict in
                                             (zone.IN, zone.MISS, zone.UNSURE))
            for key, v, what in (("in", pt["in"], "in it"), ("of", pt["with"], "with it measured")):
                L.add(f"{p}.part.{part}.{key}", v, "n", "COUNT", f"block {run.block} shots {what}: "
                      f"{PART_WORDS[part]} alone ({how})", of_label=plab)
        if not_scored:
            b["ok"] = False
            b["alone"] = scored
            continue
        for key, v, what in (("in", n["in"], "in the zone (every part in)"), ("of", n["with_all"], "counted"),
                             ("unsure", n["unsure"], "too close to call"), ("miss", n["miss"], "misses"),
                             ("nm", n["not_measured"], "with a part not measured"),
                             ("nm_missed", n["nm_missed"], "not measured that missed on the part measured")):
            L.add(f"{p}.{key}", v, "n", "COUNT", f"block {run.block} shots {what} ({how})", of_label=lab)
        for way, v in n["ways"].items():
            L.add(f"{p}.way.{way}", v, "n", "COUNT", f"block {run.block} misses {zone.SHOT_WAYS[way]}", of_label=lab)
        b["ok"] = n["with_all"] > 0
        if not b["ok"]:
            whys = [j.why for j in js if j.why]
            b["why"] = "no shot in this block had every part measured" + (f" ({whys[0]})" if whys else "")
            continue
        drv = [stats.Drive(j.hit_id, j.zone == zone.IN, _body(rows, j.hit_id)) for j in js
               if j.zone in (zone.IN, zone.MISS)]
        res = stats.contrast(drv, seed=seed)
        b["test"] = res
        L.add(f"{p}.test_in", res["n_in"], "n", "COUNT", f"block {run.block}: in-zone shots in the test")
        L.add(f"{p}.test_miss", res["n_miss"], "n", "COUNT", f"block {run.block}: missed shots in the test")
        L.add(f"{p}.tested", res["measures_tested"], "n", "COUNT", f"block {run.block}: body measures tested")
        b["separates"] = [_measure(L, f"{p}.sep", r, dl, run.block, "mean", "tested: separates")
                          for r in stats.separating(res)[:2]]
        b["leads"] = [_measure(L, f"{p}.lead", r, dl, run.block, "median", "untested gap")
                      for r in stats.leads(res, k=1)]
    out: dict[str, Any] = {"blocks": blocks, "best": _best(L, blocks), "judged": judged_all, "shots": True,
                           "straight_blocks": [b["block"] for b in blocks if b.get("shot") in ("straight-drive", None)
                                               and "target" in b],
                           "coverage": None if cov is None else cov.record(), "how_it_counts": HOW_IT_COUNTS}
    out["labels"] = merged_labels(runs, judged_all)
    return out


def _points(js: list[zone.ShotJudged]) -> dict[str, list[tuple[float, float, str]]]:
    out: dict[str, list[tuple[float, float, str]]] = {WALL: [], FLOOR: []}
    for j in js:
        for part, pj in j.parts.items():
            if pj.verdict in (zone.IN, zone.MISS, zone.UNSURE) and pj.x_m is not None and pj.y_m is not None:
                out[part].append((pj.x_m, pj.y_m, pj.verdict))
    return out


def _measure(L: Ledger, p: str, r: dict[str, Any], dl: str, block: str, kind: str, what: str) -> dict[str, Any]:
    m = r["measure"]
    words, unit, factor = stats.WORDS.get(m, (m.replace("_", " "), "", 1.0))
    a, b = (r["mean_in"], r["mean_miss"]) if kind == "mean" else (r["median_in"], r["median_miss"])
    L.add(f"{p}.{m}.in", a * factor, unit or "n", dl, f"block {block}: {kind} of {m} over in-zone shots ({what})")
    L.add(f"{p}.{m}.miss", b * factor, unit or "n", dl, f"block {block}: {kind} of {m} over misses ({what})")
    L.add(f"{p}.{m}.n_in", r["n_in"], "n", "COUNT", f"block {block}: in-zone shots with {m}")
    L.add(f"{p}.{m}.n_miss", r["n_miss"], "n", "COUNT", f"block {block}: misses with {m}")
    return {"measure": m, "words": words, "key": f"{p}.{m}", "higher": a > b}


def _best(L: Ledger, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """The shot hit most reliably: the highest share in the zone among blocks judged as a whole with BEST_MIN
    counted shots, and whether its gap to the next is bigger than chance (Fisher's exact test, two-sided)."""
    ok = [b for b in blocks if b.get("ok") and b["tally"]["with_all"] >= BEST_MIN]
    if len(blocks) < 2:
        return {"why": "one block"}
    if len(ok) < 2:
        L.count("tp.best_min", BEST_MIN, "counted shots a block needs to be compared", unit="n")
        return {"why": "fewer than two blocks have enough counted shots to compare"}
    rate = lambda b: b["tally"]["in"] / b["tally"]["with_all"]  # noqa: E731
    order = sorted(ok, key=lambda b: (-rate(b), b["block"]))
    top, nxt = order[0], order[1]
    if rate(top) == rate(nxt):
        return {"tie": [top["key"], nxt["key"]], "names": [_who(top), _who(nxt)]}
    from scipy.stats import fisher_exact

    t, s = top["tally"], nxt["tally"]
    p = float(fisher_exact([[t["in"], t["with_all"] - t["in"]], [s["in"], s["with_all"] - s["in"]]])[1])
    return {"top": top["key"], "next": nxt["key"], "top_name": _who(top), "next_name": _who(nxt),
            "beats_chance": p < stats.ALPHA, "p_fisher": p, "same_shot": top.get("shot") == nxt.get("shot")}


def _who(b: dict[str, Any]) -> str:
    return f"{b['shot_words']} (block {b['name']})"


def merged_labels(runs: list[Any], judged: dict[str, list[zone.ShotJudged]]) -> dict[str, Any] | None:
    """One labels.json-shaped record for the session, each shot labelled by its block's combined verdict, so the
    best and worst shots agree with the blocks. Components are the front-wall box's, when the block has one."""
    have = [r for r in runs if r.labels is not None and r.shot is not None]
    if not have:
        return None
    first = have[0].labels or {}
    word = {zone.IN: "good", zone.MISS: "bad", zone.UNSURE: "uncertain", zone.NOT_MEASURED: "unlabelled",
            zone.NOT_SCORED: "unlabelled"}
    shots, counts = [], {"good": 0, "bad": 0, "uncertain": 0, "unlabelled": 0}
    for r in have:
        by_id = {j.hit_id: j for j in judged[r.block]}
        rule = (r.labels or {}).get("rule") or {}
        for s in (r.labels or {}).get("shots") or []:
            j = by_id.get(str(s.get("hit_id")))
            if j is None:
                continue
            wall_ok = r.shot.wall is not None and WALL in j.parts and j.parts[WALL].verdict != zone.NOT_SCORED
            comps = zone.components(s, r.shot.wall, rule) if wall_ok else {}
            score = j.score if j.zone in (zone.IN, zone.MISS, zone.UNSURE) else None
            shots.append(dict(s, components=[dict(v, name=k) for k, v in comps.items()], label=word[j.zone],
                              score=score))
            counts[word[j.zone]] += 1
    rule = dict(first.get("rule") or {})
    rule["rule_id"] = f"{rule.get('rule_id')}+shot-targets-per-block"
    return {"session": first.get("session"), "mock": first.get("mock"), "label": first.get("label"), "rule": rule,
            "target": None, "labels_how": first.get("labels_how"), "counts": counts, "shots": shots,
            "merged_from_blocks": [r.block for r in have]}


def session_outcome(L: Ledger, tp: dict[str, Any], mock: bool) -> dict[str, Any]:
    """The session's count for page 1's key improvement: shots in their block's target, over the blocks judged as
    a whole; length is not judged across the session (the straight drive's rule would call a good drop short)."""
    ok = [b for b in tp["blocks"] if b.get("ok")]
    length = {"ok": False, "why": "with shot types, each block’s floor zone is judged in Target practice instead "
                                  "(the straight drive’s length rule would call a good drop short)"}
    if not ok:
        return {"zone": {"ok": False, "why": "no block was judged as a whole"}, "length": length}
    lab = "MOCK" if mock else worst(b["label"] for b in ok)
    tot = {k: sum(b["tally"][k] for b in ok) for k in ("in", "with_all", "unsure", "miss")}
    src = "Target practice: shots with every part of their block's target in, over the blocks judged as a whole"
    L.add("outcome.zone_n", tot["in"], "n", "COUNT", src, of_label=lab)
    L.add("outcome.zone_of", tot["with_all"], "n", "COUNT", "shots counted in those blocks (every part measured)",
          of_label=lab)
    L.add("outcome.unsure_n", tot["unsure"], "n", "COUNT", "shots too close to call", of_label=lab)
    L.add("outcome.miss_n", tot["miss"], "n", "COUNT", "shots missing a part of their target", of_label=lab)
    return {"zone": {"ok": True, "n": tot["with_all"], "in_zone": tot["in"], "unsure": tot["unsure"],
                     "misses": tot["miss"], "label": lab, "shots": True, "blocks": len(ok)}, "length": length}


# ---- the page -----------------------------------------------------------------------------------------------

def _num(N: dict[str, dict[str, Any]], key: str) -> str:
    return f'<span class="num">{e(N[key]["shown"])}</span>' if key in N else '<span class="soft">not measured</span>'


def _tag(label: str) -> str:
    cls = "t-" + label.replace(" (", "-").replace(")", "")
    return f'<span class="tag {cls}">[ {e(label)} ]</span>'


def _coach() -> str:
    return f'<span class="tag">[ {e(COACH_TAG)} ]</span>'


def _list(parts: list[str]) -> str:
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else (parts[0] if parts else "")


def target_words(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    p, st = b["key"], b["target"]
    bits = []
    if st.wall is not None:
        bits.append(f"front-wall box {_num(N, p + '.x')} from the side wall, {_num(N, p + '.y')} high")
    if st.floor is not None:
        bits.append(f"floor zone {_num(N, p + '.fx')} from the side wall, {_num(N, p + '.fz')} from the front wall")
    lab = N[p + (".x" if st.wall is not None else ".fx")]["label"]
    own = "the session&rsquo;s target, " if st.source == FROM_SESSION else ""
    return f"{own}{'; '.join(bits)} {_tag(lab)}"


def _ways(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    ways = b["tally"]["ways"]
    parts = [f"{_num(N, b['key'] + '.way.' + w)} {e(zone.SHOT_WAYS[w])}" for w in ways]
    both = " (a shot that missed two ways counts in both)" if sum(ways.values()) > b["tally"]["miss"] else ""
    return ("Misses went " + _list(parts) + both + ".") if parts else ""


def _cover_words(b: dict[str, Any], part: str, N: dict[str, dict[str, Any]]) -> str:
    k = f"{b['key']}.cov.{part}"
    if f"{k}.in" not in N:
        return ""
    return (f"{_num(N, k + '.in')} of {_num(N, k + '.n')} of its points in view "
            f"{_tag(N[k + '.in'].get('of_label') or 'PREDICTED')}")


def insight(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """One sentence on what the in-zone shots did differently (Ghost's coaching text, from the numbers)."""
    p, noun = b["key"], e(b["plural"])
    res = b.get("test") or {}
    if b.get("separates"):
        s = b["separates"][0]
        more = "more" if s["higher"] else "less"
        return (f"Your in-zone {noun} had {more} {e(s['words'])}: {_num(N, s['key'] + '.in')} against "
                f"{_num(N, s['key'] + '.miss')} on your misses {_tag(N[s['key'] + '.in']['label'])}. The test says "
                "this is more than chance in this block: a lead to try, not a proven cause.")
    if res.get("status") == "ok":
        return (f"No body measure clearly separates your in-zone {noun} from your misses here "
                f"({_num(N, p + '.tested')} tested on {_num(N, p + '.test_in')} and {_num(N, p + '.test_miss')}): "
                "the difference is small, or in something Ghost doesn&rsquo;t measure yet.")
    return (f"Too few to tell what your in-zone {noun} did differently: the test needs "
            f"{_num(N, 'tp.min')} in the zone and {_num(N, 'tp.min')} misses, and had "
            f"{_num(N, p + '.test_in')} and {_num(N, p + '.test_miss')}.")


def _part_counts(b: dict[str, Any], N: dict[str, dict[str, Any]], alone: bool = False) -> str:
    out = []
    for part in b.get("parts") or []:
        k = f"{b['key']}.part.{part}"
        if f"{k}.in" in N:
            word = PART_WORDS[part][0].upper() + PART_WORDS[part][1:]
            out.append(f"{word}{' alone' if alone else ''}: {_num(N, k + '.in')} of {_num(N, k + '.of')} in it.")
    return " ".join(out)


def not_scored_words(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """Why the block's parts are not scored, short: the coverage counts when the camera is the reason."""
    seen, other = [], []
    for part, why in b["not_scored"].items():
        k = f"{b['key']}.cov.{part}"
        if f"{k}.in" in N and not ((b.get("cover") or {}).get(part) or {}).get("scored", True):
            pts = " points" if not seen else ""
            seen.append(f"{_num(N, k + '.in')} of {_num(N, k + '.n')}{pts} of the {e(PART_WORDS[part])}")
            lab = N[k + ".in"].get("of_label") or "PREDICTED"
        else:
            other.append(f"the {e(PART_WORDS[part])}: {e(why)}")
    out = []
    if seen:
        what = "front-wall point or first bounce" if len(seen) > 1 else (
            "front-wall point" if WALL in b["not_scored"] and len(b["not_scored"]) == 1 else "first bounce")
        out.append(f"from {e(b.get('cover_spot') or 'its spot')} the camera sees {_list(seen)} {_tag(lab)}; a "
                   f"{what} out of view is never found, so the count would lean (why, overleaf)")
    out.extend(other)
    return "; ".join(out) + "."


def page1_block(b: dict[str, Any], N: dict[str, dict[str, Any]], hand: str) -> str:
    p = b["key"]
    out = ['<div class="tpb tps">']
    if "target" in b:
        out.append(f"<figure>{figure(b, hand)}</figure>")
    tw = f' <span class="soft">&middot; target {target_words(b, N)}</span>' if "target" in b else ""
    out.append(f'<div><h3>Block {e(b["name"])} &middot; {e(b["shot_words"])}{tw}</h3>')
    side = (' <span class="soft">The side-wall hit is not measured: Ghost maps the front wall and the floor '
            "only.</span>" if b.get("side_wall") else "")
    if b.get("not_scored"):
        whole = " as a whole" if len(b["not_scored"]) < len(b["parts"]) else ""
        out.append(f"<p>Not scored{whole}: {not_scored_words(b, N)}{side}</p>")
        alone = _part_counts(b, N, alone=True)
        if alone:
            out.append(f"<p>{alone} <span class=\"soft\">That part on its own, not the block&rsquo;s whole "
                       "target.</span></p>")
        out.append("</div></div>")
        return "\n".join(out)
    if not b.get("ok"):
        out.append(f"<p>Not judged: {e(b.get('why', ''))}.</p></div></div>")
        return "\n".join(out)
    both = " (both parts in)" if len(b["parts"]) == 2 else ""
    out.append(f'<p class="tpbig"><span class="num">{N[p + ".in"]["shown"]}</span> of {_num(N, p + ".of")} in '
               f'the zone{both} {_tag(b["label"])}</p>')
    extra = [_ways(b, N)]
    if b["tally"]["unsure"]:
        extra.append(f"{_num(N, p + '.unsure')} too close to call.")
    if b["tally"]["not_measured"]:
        extra.append(f"{_num(N, p + '.nm')} with a part not measured, never counted.")
    out.append(f"<p>{' '.join(x for x in extra if x)}{side}</p>")
    out.append(f'<p class="tpins">{insight(b, N)} {_coach()}</p>')
    out.append("</div></div>")
    return "\n".join(out)


def page1(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tp = rep["practice"]
    hand = rep.get("hand") or "right"
    spot = ((tp.get("coverage") or {}).get("spot") or {}).get("words")
    out = ['<section class="tp"><h2>Target practice <span class="tpkey"><span class="k-zone">cyan: your target '
           'zone</span> <span class="k-dot">dot: a shot</span> <span class="k-hollow">hollow: too close to call'
           '</span></span></h2>']
    if spot:
        out.append(f'<p class="soft tpcam">Camera: {e(spot)} (camera_spot: in session.yaml). Which parts it sees is '
                   "placement&rsquo;s prediction, not measured.</p>")
    else:
        why = (tp.get("coverage") or {}).get("why") or "session.yaml has no camera_spot:"
        out.append(f'<p class="soft tpcam">Ghost did not check which target parts the camera sees: {e(why)}.</p>')
    for b in tp["blocks"]:
        out.append(page1_block(b, N, hand))
    best = tp.get("best") or {}
    if best.get("top"):
        t, n = best["top"], best["next"]
        chance = ("bigger than chance would usually make (Fisher&rsquo;s exact test)" if best["beats_chance"] else
                  "small enough to be chance with this many shots (Fisher&rsquo;s exact test)")
        targets = ("" if best.get("same_shot") else " Each shot has its own target, so this compares the shots and "
                   "their targets together, not your skill at each alone.")
        out.append(f'<p class="tpbest"><strong>Most reliable: {e(best["top_name"])}</strong>, '
                   f'{_num(N, t + ".in")} of {_num(N, t + ".of")}, against {_num(N, n + ".in")} of '
                   f'{_num(N, n + ".of")} for {e(best["next_name"])}. The gap is {chance}.{targets} {_coach()}</p>')
    elif best.get("tie"):
        out.append(f'<p class="tpbest">You hit {e(best["names"][0])} and {e(best["names"][1])} equally often.</p>')
    elif best.get("why") and best["why"] != "one block":
        out.append(f'<p class="tpbest soft">No most reliable shot yet: {e(best["why"])} (at least '
                   f'{_num(N, "tp.best_min")} each).</p>')
    out.append("</section>")
    return "\n".join(out)


def page2(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tp = rep["practice"]
    out = ['<section class="tp2"><h2>Target practice: the detail</h2><ul class="rows">']
    for b in tp["blocks"]:
        p = b["key"]
        head = f"<strong>{e(b['name'])}</strong>, {e(b['shot_words'])} ({_num(N, p + '.drives')} shots)"
        if "target" not in b:
            out.append(f"<li>{head}: {e(b.get('why', ''))}.</li>")
            continue
        st: ShotTarget = b["target"]
        sizes = []
        if st.wall is not None:
            sizes.append(f"front-wall box {_num(N, p + '.hw')} either side, {_num(N, p + '.hh')} above and below")
        if st.floor is not None:
            sizes.append(f"floor zone {_num(N, p + '.fw')} either side, {_num(N, p + '.fl')} nearer and deeper")
        line = f"<li>{head}: {'; '.join(sizes)}."
        if b.get("ok") and len(st.parts) == 2:
            alone = [f"{e(PART_WORDS[part])} {_num(N, f'{p}.part.{part}.in')} of {_num(N, f'{p}.part.{part}.of')}"
                     for part in st.parts if f"{p}.part.{part}.in" in N]
            line += f" Each part alone: {_list(alone)} in it."
        if b.get("ok") and b["tally"]["nm_missed"]:
            line += (f" Of the {_num(N, p + '.nm')} with a part not measured, {_num(N, p + '.nm_missed')} missed on "
                     "the part that was: not counted either way.")
        cover = b.get("cover") or {}
        for part in st.parts:
            if part in cover:
                c = cover[part]
                line += (f" {e(PART_WORDS[part][0].upper() + PART_WORDS[part][1:])}: {_cover_words(b, part, N)}, "
                         + ("scored." if c["scored"] else f"not scored ({e(c['why'])})."))
        if b.get("test"):
            line += (f" In the test: {_num(N, p + '.test_in')} in the zone against {_num(N, p + '.test_miss')} "
                     f"misses, {_num(N, p + '.tested')} measures tested.")
        for ld in b.get("leads") or []:
            k = ld["key"]
            line += (f" Untested gap: {e(ld['words'])} {_num(N, k + '.in')} in the zone "
                     f"<span class=\"n\">({_num(N, k + '.n_in')})</span> against {_num(N, k + '.miss')} on misses "
                     f"<span class=\"n\">({_num(N, k + '.n_miss')})</span>, medians; could be chance.")
        rules = SHOTS[st.shot].rules_words() if st.shot else "no shot named, so no shot-specific rules"
        line += f" Rules for this shot: {e(rules)}."
        out.append(line + "</li>")
    out.append(f'</ul><p class="soft">{e(tp["how_it_counts"])} The test is shotq contrast&rsquo;s, on each '
               "block&rsquo;s in-zone shots against its misses. The rules listed are the squash spec&rsquo;s, never "
               "advice.</p></section>")
    return "\n".join(out)


# ---- the maps ---------------------------------------------------------------------------------------------------

def figure(b: dict[str, Any], hand: str) -> str:
    st: ShotTarget = b["target"]
    out = []
    if st.wall is not None:
        out.append(wall_svg(b, hand))
    if st.floor is not None:
        out.append(floor_svg(b, hand))
    return "".join(out)


def _dot(x: float, y: float, z: str) -> str:
    fill = "none" if z == zone.UNSURE else YOU
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="{fill}" stroke="{YOU}" stroke-width="0.8"/>'


def _zone_rect(x0: float, y0: float, w: float, h: float, scored: bool) -> str:
    if scored:
        return (f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{GHOST}" fill-opacity="0.12" '
                f'stroke="{GHOST}" stroke-width="1"/>')
    return (f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="#777" '
            'stroke-width="1" stroke-dasharray="3 2"/>')


def wall_svg(b: dict[str, Any], hand: str = "right") -> str:
    """The whole front wall as the player faces it: the box in cyan (dashed grey when not scored), a dot per shot
    at its wall point (orange; hollow when too close to call)."""
    st: ShotTarget = b["target"]
    t = st.wall
    assert t is not None
    s = 10.0
    W, H = WALL_WIDTH_M * s, OUT_LINE_M * s
    right = hand != "left"
    X = (lambda x: W - x * s) if right else (lambda x: x * s)
    Y = lambda y: H - y * s  # noqa: E731
    lo, hi = max(t.x_m - t.half_width_m, 0.0), min(t.x_m + t.half_width_m, WALL_WIDTH_M)
    scored = WALL not in (b.get("not_scored") or {})
    out = [f'<svg class="tpwall2" viewBox="-1 -1 {W + 2:.1f} {H + 2:.1f}" role="img" aria-label="Front wall: the '
           f'target box and where each shot hit it">',
           f'<rect x="0" y="0" width="{W:.1f}" height="{H:.1f}" fill="none" stroke="#3a3a3a" stroke-width="0.8"/>',
           f'<rect x="0" y="{Y(TIN_M):.1f}" width="{W:.1f}" height="{TIN_M * s:.1f}" fill="#1c1c1c"/>',
           f'<line x1="0" x2="{W:.1f}" y1="{Y(SERVICE_LINE_M):.1f}" y2="{Y(SERVICE_LINE_M):.1f}" stroke="#555" '
           'stroke-width="0.6"/>',
           _zone_rect(min(X(lo), X(hi)), Y(t.top_m), abs(X(hi) - X(lo)), (t.top_m - t.bottom_m) * s, scored)]
    if scored:
        for x, y, z in (b.get("points") or {}).get(WALL, []):
            out.append(_dot(X(min(max(x, 0.0), WALL_WIDTH_M)), Y(min(y, OUT_LINE_M)), z))
    out.append("</svg>")
    return "".join(out)


def floor_svg(b: dict[str, Any], hand: str = "right") -> str:
    """The floor from above, front wall at the top, the forehand side wall on the same side as on the wall map:
    the zone in cyan (dashed grey when not scored), a dot per shot at its first bounce."""
    st: ShotTarget = b["target"]
    f = st.floor
    assert f is not None
    s = 10.0
    W, H = WALL_WIDTH_M * s, COURT_L_M * s
    right = hand != "left"
    X = (lambda x: W - x * s) if right else (lambda x: x * s)
    Y = lambda z: z * s  # noqa: E731
    scored = FLOOR not in (b.get("not_scored") or {})
    half = WALL_WIDTH_M / 2
    out = [f'<svg class="tpfloor" viewBox="-1 -1 {W + 2:.1f} {H + 2:.1f}" role="img" aria-label="The floor from '
           f'above: the landing zone and where each shot first bounced">',
           f'<rect x="0" y="0" width="{W:.1f}" height="{H:.1f}" fill="none" stroke="#3a3a3a" stroke-width="0.8"/>',
           f'<line x1="0" x2="{W:.1f}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#888" stroke-width="1.6"/>',
           f'<g stroke="#555" stroke-width="0.6"><line x1="0" x2="{W:.1f}" y1="{Y(SHORT_LINE_M):.1f}" '
           f'y2="{Y(SHORT_LINE_M):.1f}"/><line x1="{X(half):.1f}" x2="{X(half):.1f}" y1="{Y(SHORT_LINE_M):.1f}" '
           f'y2="{H:.1f}"/>'
           f'<rect x="{min(X(0), X(BOX_M)):.1f}" y="{Y(SHORT_LINE_M):.1f}" width="{BOX_M * s:.1f}" '
           f'height="{BOX_M * s:.1f}" fill="none"/>'
           f'<rect x="{min(X(WALL_WIDTH_M - BOX_M), X(WALL_WIDTH_M)):.1f}" y="{Y(SHORT_LINE_M):.1f}" '
           f'width="{BOX_M * s:.1f}" height="{BOX_M * s:.1f}" fill="none"/></g>',
           _zone_rect(min(X(f.x_lo), X(f.x_hi)), Y(f.z_lo), abs(X(f.x_hi) - X(f.x_lo)), (f.z_hi - f.z_lo) * s,
                      scored)]
    if scored:
        for x, z, v in (b.get("points") or {}).get(FLOOR, []):
            out.append(_dot(X(min(max(x, 0.0), WALL_WIDTH_M)), Y(min(max(z, 0.0), COURT_L_M)), v))
    out.append("</svg>")
    return "".join(out)


CSS = """
.tp .tps{grid-template-columns:40mm 1fr}.tp .tps figure{display:flex;gap:2mm;align-items:flex-start}
.tp .tpwall2{width:24mm;height:auto;background:#000}.tp .tpfloor{width:13mm;height:auto;background:#000}
.tp .tpcam{font-size:8pt;margin:0 0 1mm}
.p1 .head .meta .lab{white-space:normal;text-align:right}
"""


def json_ready(tp: dict[str, Any]) -> dict[str, Any]:
    """report.json's practice section: targets as session.yaml holds them, tuples as lists."""
    def conv(v: Any) -> Any:
        if isinstance(v, ShotTarget):
            return dict(v.as_yaml(), source=v.source)
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    return conv(tp)


__all__ = ["CSS", "HOW_IT_COUNTS", "add", "floor_svg", "json_ready", "merged_labels", "page1", "page2",
           "session_outcome", "wall_svg"]
