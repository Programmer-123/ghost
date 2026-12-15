"""Target practice for the serve: each block's zone, how many serves landed in it, where the rest went, what
differed. Owner: aryan.

Only for a serve table built with target zones (python -m serve table --targets FILE; serve/targets.py). For each
block (the serves called for one target, in the order first served):

1. zone.py judges every serve against the block's zone from the table's landing and its own uncertainty: in the
   zone, a miss (and which way), too close to call (never counted in), or no bounce marked.
2. The in-zone serves are compared with the misses on the six swing measures (swing.MEASURES) with target mode's
   statistics, imported from targetmode.stats (shotq contrast's, pre-registered 13 Dec 2026): Cohen's d, a
   within-block permutation p, Bonferroni over the measures with enough values, a held-out check in serve order,
   and at least MIN_PER_GROUP (8) values in each group. Below that the page says there aren't enough serves and
   gives the minimum; page 2 shows the largest other gap, said to be untested or tested and not clear.
3. The most reliable target: the highest share in the zone among blocks with at least BEST_MIN judged serves, and
   whether its gap to the next is bigger than chance (Fisher's exact test, two-sided), as report/practice.py does
   for squash.

Every number goes into a report.ledger.Ledger with its label: the zone's numbers ASSUMED (set by the player; ASSUMED
(MOCK) on a MOCK table), the counts COUNTs with the label of what they count (MEASURED or MOCK), the swing numbers
the table's label. The page (html_page) is checked with report.check before it is written: every numeral on it is a
ledger number. The sentences that read the numbers for the player are Ghost's coaching text, tagged so. Report
only: nothing here feeds the coach, the trials or the model.
"""

from __future__ import annotations

import html
import math
from typing import Any

import numpy as np

from serve import court as ct
from serve import labels as lb
from serve import swing as sw
from serve import targets as tg
from serve import zone as zn

MIN_PER_GROUP = 8  # targetmode.stats.MIN_PER_GROUP; tests/test_practice.py checks they agree
BEST_MIN = 5  # report.practice.BEST_MIN: judged serves a block needs before it can be named the most reliable
COACH_TAG = "Ghost's coaching text"
YOU, GHOST = "#FF8A3D", "#5BE7F0"
# Each swing measure in plain words: (what, shown unit, factor from the table's unit, word for more, for less).
WORDS = {"toss_side_m": ("toss offset towards your hitting arm", "cm", 100.0, "a bigger", "a smaller"),
         "toss_height_m": ("toss", "m", 1.0, "a higher", "a lower"),
         "contact_height_m": ("contact point (the hitting wrist)", "m", 1.0, "a higher", "a lower"),
         "peak_arm_speed_dps": ("peak arm speed (watch)", "deg/s", 1.0, "a faster", "a slower"),
         "toss_to_impact_s": ("time from the toss to the hit", "s", 1.0, "a longer", "a shorter"),
         "shock_g": ("shock at contact (watch)", "g", 1.0, "a bigger", "a smaller")}
e = html.escape


def blocks_in(rows: list[dict[str, Any]], zones: dict[str, tg.Zone]) -> list[str]:
    """The blocks in the order first served, then any zone no serve was called for."""
    seen = list(dict.fromkeys(str(r["target"]) for r in rows if r.get("target")))
    return seen + [b for b in zones if b not in seen]


def _stats() -> Any:
    from targetmode import stats

    return stats


def add(L: Any, table: dict[str, Any], P: str, seed: int = 0) -> dict[str, Any]:
    """One session's Target practice into the ledger (keys P.*), and what the page needs to say it."""
    stats = _stats()
    zones = tg.from_table(table)
    rows = table["rows"]
    label = table.get("label") or lb.MEASURED
    tl = "ASSUMED (MOCK)" if label == lb.MOCK else "ASSUMED"
    if L.get("tp.min") is None:
        L.count("tp.min", stats.MIN_PER_GROUP, "serves in the zone and misses each, with the measure, before the test "
                "runs (targetmode.stats MIN_PER_GROUP)", unit="n")
        L.add("tp.k", zn.CLOSE_K, "sd", "ASSUMED", "zone.CLOSE_K: a landing nearer an edge of the zone than this "
              "many of its own SDs is too close to call (the table's close-call width)")
    L.count(f"{P}.serves", len(rows), "serves in the table", unit="n")
    no_call = sum(1 for r in rows if not r.get("target"))
    if no_call:
        L.count(f"{P}.no_call", no_call, "serves with no target called (not judged)", unit="n")
    blocks: list[dict[str, Any]] = []
    for k, name in enumerate(blocks_in(rows, zones), start=1):
        p = f"{P}.{k}"
        mine = [r for r in rows if r.get("target") == name]
        b: dict[str, Any] = {"key": p, "block": name, "serves": len(mine)}
        blocks.append(b)
        L.count(f"{p}.serves", len(mine), f"serves called {name}", unit="n")
        types = {t: sum(1 for r in mine if r.get("type") == t) for t in ct.SERVE_TYPES}
        b["types"] = [t for t, n in types.items() if n]
        for t in b["types"]:
            L.count(f"{p}.type.{t}", types[t], f"serves called {name} of type {t}", unit="n")
        z = zones.get(name)
        if z is None:
            b["why"] = f"no zone for {name} in the targets file the table was built with"
            continue
        src = f"targets: {name} (the table's assumed.target_zones)"
        L.add(f"{p}.x", z.from_centre_m, "m", tl, src + ": from_centre_m")
        L.add(f"{p}.y", z.from_net_m, "m", tl, src + ": from_net_m")
        L.add(f"{p}.short", ct.SERVICE_FROM_NET_M - z.from_net_m, "m", tl, src + ": 6.40 m less from_net_m")
        L.add(f"{p}.hw", z.half_width_m, "m", tl, src + ": half_width_m (default 0.50)")
        L.add(f"{p}.hd", z.half_depth_m, "m", tl, src + ": half_depth_m (default 0.75)")
        b.update(zone=z)
        if not mine:
            b["why"] = f"no serve in this session is called {name}"
            continue
        js = zn.judge_rows(mine, z)
        n = zn.tally(js)
        how = "judged by serve.zone against the block's zone"
        for key, v, what in (("in", n["in"], "in the zone"), ("of", n["judged"], "judged (a landing, or a net)"),
                             ("miss", n["miss"], "missed the zone"), ("unsure", n["unsure"], "too close to call"),
                             ("no_bounce", n["no_bounce"], "with no bounce marked"),
                             ("miss_in_box", n["miss_in_box"], "missed the zone but landed in the service box")):
            L.add(f"{p}.{key}", v, "n", "COUNT", f"block {name}: serves {what} ({how})", of_label=label)
        for way, v in n["ways"].items():
            L.add(f"{p}.way.{way}", v, "n", "COUNT", f"block {name}: misses {zn.DIRECTION_WORDS[way]}", of_label=label)
        for axis, col, what in (("sd_x", "landing_sd_x_m", "across"), ("sd_y", "landing_sd_y_m", "in depth")):
            v = [x for x in (_num(r.get(col)) for r in mine) if x is not None]
            if v:
                L.add(f"{p}.{axis}", float(np.median(v)), "m", label, f"block {name}: median one-SD landing "
                      f"uncertainty {what} ({col}, the table's)")
        b.update(ok=n["judged"] > 0, tally=n, label=label,
                 points=[(j.side_m, j.depth_m, j.zone) for j in js
                         if j.side_m is not None and j.depth_m is not None and "net" not in j.directions])
        if not n["judged"]:
            b["why"] = "no serve in this block has a bounce marked or a net call"
            continue
        drives = [stats.Drive(j.serve_id, j.zone == zn.IN, {m: _num(r.get(m)) for m in sw.MEASURES})
                  for j, r in zip(js, mine) if j.zone in (zn.IN, zn.MISS)]
        res = stats.contrast(drives, seed=seed, measures=sw.MEASURES)
        b["test"] = res
        L.count(f"{p}.test_in", res["n_in"], f"block {name}: in-zone serves in the test", unit="n")
        L.count(f"{p}.test_miss", res["n_miss"], f"block {name}: missed serves in the test", unit="n")
        L.count(f"{p}.tested", res["measures_tested"], f"block {name}: swing measures tested", unit="n")
        b["separates"] = [_measure(L, f"{p}.sep", r, label, name, "mean", "tested: separates")
                          for r in stats.separating(res)[:2]]
        b["leads"] = [dict(_measure(L, f"{p}.lead", r, label, name, "median", "largest gap that is not a finding"),
                           tested=r.get("verdict") == stats.NO_CLEAR)
                      for r in stats.leads(res, k=1)]
    return {"session": table.get("session"), "side": table.get("side"), "hand": table.get("hand"), "label": label,
            "key": P, "blocks": blocks, "no_call": no_call, "best": best(L, P, blocks)}


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _measure(L: Any, p: str, r: dict[str, Any], label: str, block: str, kind: str, what: str) -> dict[str, Any]:
    m = r["measure"]
    words, unit, factor, more, less = WORDS[m]
    a, b = (r["mean_in"], r["mean_miss"]) if kind == "mean" else (r["median_in"], r["median_miss"])
    L.add(f"{p}.{m}.in", a * factor, unit, label, f"block {block}: {kind} of {m} over in-zone serves ({what})")
    L.add(f"{p}.{m}.miss", b * factor, unit, label, f"block {block}: {kind} of {m} over misses ({what})")
    L.count(f"{p}.{m}.n_in", r["n_in"], f"block {block}: in-zone serves with {m}", unit="n")
    L.count(f"{p}.{m}.n_miss", r["n_miss"], f"block {block}: misses with {m}", unit="n")
    return {"measure": m, "words": words, "key": f"{p}.{m}", "higher": a > b, "comparative": more if a > b else less}


def best(L: Any, P: str, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """The target hit most reliably: the highest share in the zone among blocks with BEST_MIN judged serves; and
    whether the gap to the next is bigger than chance (Fisher's exact test, two-sided, as report/practice.py)."""
    stats = _stats()
    ok = [b for b in blocks if b.get("ok") and b["tally"]["judged"] >= BEST_MIN]
    if len(blocks) < 2:
        return {"why": "one block"}
    if len(ok) < 2:
        L.count(f"{P}.best_min", BEST_MIN, "judged serves a block needs to be compared", unit="n")
        return {"why": "fewer than two blocks have enough judged serves to compare"}
    rate = lambda b: b["tally"]["in"] / b["tally"]["judged"]  # noqa: E731
    order = sorted(ok, key=lambda b: (-rate(b), b["block"]))
    top, nxt = order[0], order[1]
    if rate(top) == rate(nxt):
        return {"tie": [top["key"], nxt["key"]], "names": [top["block"], nxt["block"]]}
    from scipy.stats import fisher_exact

    t, s = top["tally"], nxt["tally"]
    p = float(fisher_exact([[t["in"], t["judged"] - t["in"]], [s["in"], s["judged"] - s["in"]]])[1])
    return {"top": top["key"], "next": nxt["key"], "top_name": top["block"], "next_name": nxt["block"],
            "beats_chance": p < stats.ALPHA, "zones_differ": not math.isclose(top["zone"].area_m2,
                                                                             nxt["zone"].area_m2),
            "p_fisher": p, "test": "Fisher's exact test, two-sided"}


# ---- the words (the same sentences for the page and for reports.md) --------------------------------------------

class Say:
    """Numbers and tags for one output: html (spans, escaped) or markdown (plain, labels in brackets)."""

    def __init__(self, N: dict[str, dict[str, Any]], as_html: bool):
        self.N, self.html = N, as_html

    def num(self, key: str) -> str:
        if key not in self.N:
            return '<span class="soft">not measured</span>' if self.html else "not measured"
        s = self.N[key]["shown"]
        return f'<span class="num">{e(s)}</span>' if self.html else s

    def tag(self, label: str) -> str:
        if not self.html:
            return f"[{label}]"
        cls = "t-" + label.replace(" (", "-").replace(")", "")
        return f'<span class="tag {cls}">[ {e(label)} ]</span>'

    def t(self, text: str) -> str:
        return e(text) if self.html else text

    def coach(self) -> str:
        return f'<span class="tag">[ {e(COACH_TAG)} ]</span>' if self.html else f"[{COACH_TAG}]"


def target_words(b: dict[str, Any], s: Say) -> str:
    p, z = b["key"], b["zone"]
    across = "on the centre line" if abs(z.from_centre_m) < 0.005 else f"{s.num(p + '.x')} from the centre line"
    line = ("on the service line" if abs(ct.SERVICE_FROM_NET_M - z.from_net_m) < 0.005 else
            f"{s.num(p + '.short')} short of the service line")
    return f"{across}, {s.num(p + '.y')} beyond the net ({line}) {s.tag(s.N[p + '.x']['label'])}"


def ways(b: dict[str, Any], s: Say) -> str:
    """How many missed the zone and which way. A serve both long and wide counts once each way, and the sentence
    says so when that happened."""
    n = b["tally"]
    if not n["miss"]:
        return "No serve missed the zone."
    parts = [f"{s.num(b['key'] + '.way.' + w)} {s.t(zn.DIRECTION_WORDS[w])}" for w in n["ways"]]
    out = f"{s.num(b['key'] + '.miss')} missed the zone"
    if not parts:
        return out + "."
    out += ": " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."
    if sum(n["ways"].values()) > n["miss"]:
        out += " Some missed two ways at once, so these add up to more than the misses."
    return out


def extras(b: dict[str, Any], s: Say) -> str:
    p, n = b["key"], b["tally"]
    out = []
    if n["miss"] and n["miss_in_box"]:
        out.append(f"{s.num(p + '.miss_in_box')} of the misses still landed in the service box.")
    if n["unsure"]:
        out.append(f"{s.num(p + '.unsure')} too close to call.")
    if n["no_bounce"]:
        out.append(f"{s.num(p + '.no_bounce')} with no bounce marked.")
    return " ".join(out)


def insight(b: dict[str, Any], s: Say) -> str:
    """One sentence on what the in-zone serves did differently (Ghost's coaching text, from the numbers)."""
    p, res = b["key"], b.get("test") or {}
    if b.get("separates"):
        m = b["separates"][0]
        return (f"Your in-zone serves had {s.t(m['comparative'])} {s.t(m['words'])}: {s.num(m['key'] + '.in')} "
                f"against {s.num(m['key'] + '.miss')} on your misses {s.tag(s.N[m['key'] + '.in']['label'])}. The "
                "test says this is more than chance in this block: a lead to try, not a proven cause.")
    if res.get("status") == "ok":
        dont = s.t("Ghost doesn't")
        return (f"No swing measure clearly separates your in-zone serves from your misses here "
                f"({s.num(p + '.tested')} tested on {s.num(p + '.test_in')} and {s.num(p + '.test_miss')}): the "
                f"difference is small, or in something {dont} measure yet.")
    if res.get("n_in", 0) >= MIN_PER_GROUP and res.get("n_miss", 0) >= MIN_PER_GROUP:
        return (f"Not enough serves with swing numbers to tell what your in-zone serves did differently: each "
                f"measure needs at least {s.num('tp.min')} in the zone and {s.num('tp.min')} misses with it (the "
                "pose and the watch give them).")
    return (f"Not enough serves to tell what your in-zone serves did differently: the test needs at least "
            f"{s.num('tp.min')} in the zone and {s.num('tp.min')} misses; this block had "
            f"{s.num(p + '.test_in')} and {s.num(p + '.test_miss')}.")


def best_words(tp: dict[str, Any], s: Say) -> str:
    bst = tp.get("best") or {}
    if bst.get("top"):
        t, n = bst["top"], bst["next"]
        chance = ("bigger than chance would usually make" if bst["beats_chance"] else
                  "small enough to be chance with this many serves")
        zones = " The zones differ in size, so this compares the targets as much as you." if bst["zones_differ"] \
            else ""
        return (f"Most reliable: {s.t(bst['top_name'])}, {s.num(t + '.in')} of {s.num(t + '.of')}, against "
                f"{s.num(n + '.in')} of {s.num(n + '.of')} for {s.t(bst['next_name'])}. The gap is {chance} "
                f"({s.t(bst['test'])}).{zones} {s.coach()}")
    if bst.get("tie"):
        return f"You landed {s.t(bst['names'][0])} and {s.t(bst['names'][1])} in their zones equally often."
    if bst.get("why") and bst["why"] != "one block":
        return f"No most reliable target yet: {s.t(bst['why'])} (at least {s.num(tp['key'] + '.best_min')} each)."
    return ""


def markdown(tp: dict[str, Any], N: dict[str, dict[str, Any]]) -> list[str]:
    s = Say(N, False)
    lines = [f"## Target practice ({tp['label']}, report only)", "",
             f"Session {tp['session']}, {tp['side']} side. In the zone: the bounce is inside the zone by more than "
             f"{s.num('tp.k')} of its own landing uncertainty along both axes; too close to call is never counted "
             "in.", ""]
    for b in tp["blocks"]:
        head = f"**Block {b['block']}**" + (f", target {target_words(b, s)}" if "zone" in b else "")
        if not b.get("ok"):
            lines += [f"- {head}: not judged: {b.get('why', '')}."]
            continue
        lines += [f"- {head}: {s.num(b['key'] + '.in')} of {s.num(b['key'] + '.of')} in the zone {s.tag(b['label'])}. "
                  + " ".join(x for x in (ways(b, s), extras(b, s)) if x)
                  + f" {insight(b, s)} {s.coach()}"]
    bw = best_words(tp, s)
    return lines + ([""] + [bw] if bw else []) + [""]


# ---- the page ---------------------------------------------------------------------------------------------------

def box_svg(b: dict[str, Any], side: str) -> str:
    """A small top-down far service box, as seen from behind the server (the net at the bottom): the zone in cyan,
    a dot per serve at its bounce (orange; hollow when too close to call). Serves into the net have no dot."""
    z: tg.Zone = b["zone"]
    w = ct.wide_sign(side)
    x0, x1, _, _ = ct.box(side)
    lo, hi = min(x0, x1) - 0.9, max(x0, x1) + 0.9
    d_lo, d_hi = -0.4, ct.SERVICE_FROM_NET_M + 1.6
    s = 10.0  # viewBox units per metre
    W, H = (hi - lo) * s, (d_hi - d_lo) * s
    X = lambda side_m: (w * side_m - lo) * s  # noqa: E731
    Y = lambda depth_m: (d_hi - depth_m) * s  # noqa: E731
    line = 'stroke="#8a8a8a" stroke-width="0.6"'
    other = 'stroke="#3a3a3a" stroke-width="0.6"'
    out = [f'<svg class="tpbox" viewBox="-1 -1 {W + 2:.1f} {H + 2:.1f}" role="img" aria-label="The far {side} '
           'service box from behind the server: the target zone and where each serve bounced">',
           f'<rect x="0" y="0" width="{W:.1f}" height="{H:.1f}" fill="#000" stroke="#1f1f1f" stroke-width="0.6"/>',
           # the other box (dim), then this box: sideline, centre line, service line, net
           f'<line x1="{X(-ct.BOX_WIDTH_M):.1f}" x2="{X(-ct.BOX_WIDTH_M):.1f}" y1="{Y(0):.1f}" '
           f'y2="{Y(ct.SERVICE_FROM_NET_M):.1f}" {other}/>',
           f'<line x1="{X(-ct.BOX_WIDTH_M):.1f}" x2="{X(0):.1f}" y1="{Y(ct.SERVICE_FROM_NET_M):.1f}" '
           f'y2="{Y(ct.SERVICE_FROM_NET_M):.1f}" {other}/>',
           f'<line x1="{X(ct.BOX_WIDTH_M):.1f}" x2="{X(ct.BOX_WIDTH_M):.1f}" y1="{Y(0):.1f}" '
           f'y2="{Y(ct.SERVICE_FROM_NET_M):.1f}" {line}/>',
           f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{Y(0):.1f}" y2="{Y(ct.SERVICE_FROM_NET_M):.1f}" {line}/>',
           f'<line x1="{X(0):.1f}" x2="{X(ct.BOX_WIDTH_M):.1f}" y1="{Y(ct.SERVICE_FROM_NET_M):.1f}" '
           f'y2="{Y(ct.SERVICE_FROM_NET_M):.1f}" {line}/>',
           f'<line x1="0" x2="{W:.1f}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#b9b9b9" stroke-width="1.2"/>']
    zx = sorted((X(z.side_lo), X(z.side_hi)))
    out.append(f'<rect x="{zx[0]:.1f}" y="{Y(z.depth_hi):.1f}" width="{zx[1] - zx[0]:.1f}" '
               f'height="{(z.depth_hi - z.depth_lo) * s:.1f}" fill="{GHOST}" fill-opacity="0.14" stroke="{GHOST}" '
               'stroke-width="1"/>')
    cx, cy = X(z.from_centre_m), Y(z.from_net_m)
    out.append(f'<g stroke="#fff" stroke-width="0.6"><line x1="{cx - 3:.1f}" x2="{cx + 3:.1f}" y1="{cy:.1f}" '
               f'y2="{cy:.1f}"/><line x1="{cx:.1f}" x2="{cx:.1f}" y1="{cy - 3:.1f}" y2="{cy + 3:.1f}"/></g>')
    for side_m, depth_m, verdict in b.get("points") or []:
        px = min(max(X(side_m), 1.5), W - 1.5)
        py = min(max(Y(depth_m), 1.5), H - 1.5)
        fill = "none" if verdict == zn.UNSURE else YOU
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.5" fill="{fill}" stroke="{YOU}" stroke-width="0.7"/>')
    out.append("</svg>")
    return "".join(out)


def section(tp: dict[str, Any], N: dict[str, dict[str, Any]], heading: str = "Target practice") -> str:
    s = Say(N, True)
    out = [f'<section class="tp tps"><h2>{e(heading)} <span class="tpkey"><span class="k-zone">cyan box: your '
           'target zone</span> <span class="k-dot">dot: where a serve bounced</span> <span class="k-hollow">hollow: '
           'too close to call</span> <span>net at the bottom</span></span></h2>']
    for b in tp["blocks"]:
        p = b["key"]
        out.append('<div class="tpb">')
        if b.get("ok"):
            out.append(f"<figure>{box_svg(b, tp['side'])}</figure>")
        tw = f' <span class="soft">&middot; target {target_words(b, s)}</span>' if "zone" in b else ""
        out.append(f"<div><h3>Block {e(b['block'])}{tw}</h3>")
        if not b.get("ok"):
            out.append(f"<p>Not judged: {e(b.get('why', ''))}.</p></div></div>")
            continue
        out.append(f'<p class="tpbig"><span class="num">{e(N[p + ".in"]["shown"])}</span> of {s.num(p + ".of")} '
                   f"in the zone {s.tag(b['label'])}</p>")
        out.append(f"<p>{ways(b, s)} {extras(b, s)}</p>")
        out.append(f'<p class="tpins">{insight(b, s)} {s.coach()}</p>')
        out.append("</div></div>")
    bw = best_words(tp, s)
    if bw:
        out.append(f'<p class="tpbest{" soft" if not (tp.get("best") or {}).get("top") else ""}">{bw}</p>')
    out.append("</section>")
    return "\n".join(out)


def detail(tp: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    s = Say(N, True)
    out = ['<section class="tp2"><h2>Target practice: the detail</h2><ul class="rows">']
    for b in tp["blocks"]:
        p = b["key"]
        kinds = ", ".join(f"{s.num(p + '.type.' + t)} {e(t)}" for t in b["types"])
        head = f"<strong>{e(b['block'])}</strong> ({s.num(p + '.serves')} serves" + (f": {kinds}" if kinds else "") \
            + ")"
        if "zone" not in b:
            out.append(f"<li>{head}: {e(b.get('why', ''))}.</li>")
            continue
        z: tg.Zone = b["zone"]
        cut = z.cut()
        size = (f"zone {s.num(p + '.hw')} either side, {s.num(p + '.hd')} nearer the net and deeper"
                + (" (Ghost&rsquo;s standard zone)" if z.standard else " (a zone of its own)")
                + (f", cut off at {e(' and '.join(cut))}" if cut else ""))
        if not b.get("ok"):
            out.append(f"<li>{head}: target {target_words(b, s)}, {size}. Not judged: {e(b.get('why', ''))}.</li>")
            continue
        line = (f"<li>{head}: {size}. In the test: {s.num(p + '.test_in')} in the zone against "
                f"{s.num(p + '.test_miss')} misses, {s.num(p + '.tested')} measures tested.")
        if p + ".sd_y" in N:
            line += (f" Landing uncertainty, median one SD: {s.num(p + '.sd_y')} in depth and {s.num(p + '.sd_x')} "
                     f"across {s.tag(N[p + '.sd_y']['label'])}.")
        if len(b["types"]) > 1:
            line += " The block mixes serve types, which can change the swing and the result together."
        for ld in b.get("leads") or []:
            k = ld["key"]
            what = "Largest gap, tested and not clear" if ld.get("tested") else "Untested gap"
            line += (f" {what}: {e(ld['words'])} {s.num(k + '.in')} in the zone "
                     f"<span class=\"n\">({s.num(k + '.n_in')})</span> against {s.num(k + '.miss')} on misses "
                     f"<span class=\"n\">({s.num(k + '.n_miss')})</span>, medians; could be chance.")
        out.append(line + "</li>")
    out.append("</ul>")
    if tp.get("no_call"):
        out.append(f"<p>{s.num(tp['key'] + '.no_call')} serves had no target called and are not judged.</p>")
    out.append('<p class="soft">In the zone: the bounce, mapped through the court homography, is inside the zone by '
               f"more than {s.num('tp.k')} of its own landing uncertainty along both axes (the homography&rsquo;s "
               "refits, the click, the frame timing). Too close to call could be either within that uncertainty and "
               "is never counted in. A serve called net is a miss. The uncertainty assumes a click where the ball "
               "meets the court: a click on the ball in the air puts the bounce long, which no uncertainty covers, so "
               "a steady run of long misses is worth a damp-ball check (python -m serve check) first. The test is "
               "target mode&rsquo;s (shotq contrast&rsquo;s statistics) on each block&rsquo;s in-zone serves against "
               "its misses.</p></section>")
    return "\n".join(out)


SERVE_CSS = """
.tps .tpb{grid-template-columns:30mm 1fr}.tps .tpbox{width:30mm;height:auto;background:#000}
.tps h2{margin-bottom:1mm}
"""


def html_page(tps: list[dict[str, Any]], N: dict[str, dict[str, Any]], label: str) -> str:
    """The serve report's Target practice page: page 1 the blocks, page 2 the detail (report/page.py's look)."""
    from report import page as rpage
    from report import practice as rprac

    s = Say(N, True)
    one = tps[0]
    title = "Target practice" if len(tps) == 1 else "Target practice, two sessions"
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>Ghost serve report: {e(title)}</title>",
           f"<style>{rpage._font_face()}\n{rpage.CSS}{rprac.CSS}{SERVE_CSS}</style></head><body><main>",
           '<div class="sheet p1" id="page1">', '<header class="head"><div>',
           f'<div class="lab">Ghost &middot; tennis serve &middot; {e(" and ".join(str(t["session"]) for t in tps))}'
           "</div>", f"<h1>{e(title)}</h1></div>",
           f'<div class="meta"><span class="lab">{e(str(one["side"]))} side &middot; {e(str(one["hand"]))}-handed'
           "</span>" + (f'<span class="lab">{s.num(one["key"] + ".serves")} serves</span>' if len(tps) == 1 else "")
           + f"{s.tag(label)}</div></header>"]
    if label == lb.MOCK:
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: no number here measures '
                   "a real serve. The clicks, the pose and the watch are a made-up session.</div>")
    for tp in tps:
        out.append(section(tp, N, "Target practice" if len(tps) == 1 else f"Target practice: {tp['session']}"))
    out.append(f'<p class="lab legend">{s.tag("MEASURED")} by code {s.tag("ASSUMED")} set by you {s.tag("MOCK")} '
               "made-up</p></div>")
    out.append('<div class="sheet p2" id="page2"><header><div class="lab">Ghost &middot; serve report &middot; the '
               'detail</div><h1>The detail <span class="soft">(for coaches and the curious)</span></h1></header>')
    for tp in tps:
        out.append(detail(tp, N))
    out.append("<footer><p><strong>How these numbers were made.</strong> Ghost&rsquo;s code measured every bounce "
               "from your clicks on the back-fence video, mapped onto the court through the homography solved from "
               "your clicked court corners, and the swing from the pose and the watch. The zones are yours. The "
               "sentences that read the numbers are Ghost&rsquo;s coaching text, not measured. No number here was "
               "written by hand or guessed by an AI; reports.json lists each with its source. The aim map, the effort "
               "ladder and the miss finder are in reports.md.</p>"
               f"<p>{s.tag('MEASURED')} measured by code. {s.tag('MOCK')} made-up demo data. {s.tag('ASSUMED')} a set "
               "value. Counts are tagged with the label of what they count. Orange is what you did; cyan your target "
               "zone.</p></footer></div></main></body></html>")
    return "\n".join(out) + "\n"


def build(tables: list[dict[str, Any]], seed: int = 0) -> tuple[list[dict[str, Any]], Any] | None:
    """Target practice for each table built with zones, and the ledger (None when no table has zones)."""
    from report.ledger import Ledger

    with_zones = [(i, t) for i, t in enumerate(tables, start=1) if tg.from_table(t)]
    if not with_zones:
        return None
    L = Ledger(mock=any(t.get("label") == lb.MOCK for _, t in with_zones))
    tps = [add(L, t, "tp" if len(tables) == 1 else f"tp{i}", seed) for i, t in with_zones]
    return tps, L


def check_page(text: str, N: dict[str, dict[str, Any]]) -> list[str]:
    """What is wrong with the page before it is written: numerals no ledger number shows, external requests."""
    from report import check

    bad = [f"the page shows numbers that are not in the ledger: {', '.join(n)}"
           for n in [check.unsourced(text, N)] if n]
    urls = check.external_urls(text)
    return bad + ([f"the page would make external requests: {urls[:3]}"] if urls else [])


def json_ready(tps: list[dict[str, Any]], L: Any) -> dict[str, Any]:
    """reports.json's target_practice: the blocks with their zones as the file writes them, and the ledger."""
    out = []
    for tp in tps:
        blocks = [{k: (dict(v.as_yaml(), block=v.block) if k == "zone" else v)
                   for k, v in b.items() if k not in ("points",)} for b in tp["blocks"]]
        out.append(dict(tp, blocks=blocks))
    return {"sessions": out, "numbers": L.as_json(), "close_k_sd": zn.CLOSE_K}


__all__ = ["BEST_MIN", "COACH_TAG", "MIN_PER_GROUP", "WORDS", "add", "best", "box_svg", "build", "check_page",
           "detail", "html_page", "json_ready", "markdown", "section"]
