"""Target practice for a bowler: each block's zone, how many deliveries hit it, where the rest went, what differed.
Owner: aryan.

From the delivery table (deliveries.py) and the session's plan (targets.py), for each block:

1. zone.py judges every delivery against the block's zone: in, a miss (too full, too short, wide of off, down leg),
   too close to call (never counted in), or no pitching point.
2. stats.py compares the in-zone deliveries with the misses on whichever body, watch and radar measures the session
   has, with targetmode's statistics and its minimum of 8 in each group. Below it the page says there are not
   enough deliveries to tell, and gives the minimum; page 2 shows the largest untested gap, said to be untested.
3. Across blocks: the target hit most reliably (the highest share in the zone among blocks with at least BEST_MIN
   judged deliveries, too close to call counted as not in) against the next, with Fisher's exact test (two-sided),
   said honestly: a gap that could be chance is called that.

Every number goes into the ledger (ledger.py) with its label: the target's numbers are ASSUMED (the player's
settings), counts are COUNTs, pitching-point uncertainties PREDICTED (the calibration's error model), measures and
radar pace MEASURED (MOCK for a mock session). Sentences that read the numbers for the bowler are Ghost's coaching
text, tagged so. The page is one self-contained HTML file in the Ghost report's look: no external requests.
"""

from __future__ import annotations

import base64
import html
import statistics
from typing import Any

from bowltarget import pitch as pt
from bowltarget import stats, zone
from bowltarget.io import REPO
from bowltarget.ledger import Ledger, finite
from bowltarget.targets import BlockTarget, Plan

BEST_MIN = 5  # judged deliveries a block needs before it can be named the most reliable
COACH_TAG = "Ghost's coaching text"
YOU, GHOST, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
X_STRETCH = 2.5  # the pitch maps are drawn this much wider than to scale, so the line can be seen
FONTS = REPO / "public" / "ghost" / "fonts"
e = html.escape


# ---- the numbers --------------------------------------------------------------------------------------------

def blocks_in(table: dict[str, Any], plan: Plan) -> list[str]:
    """The plan's blocks in its order, then any block a delivery names that has no target."""
    seen = list(dict.fromkeys(str(r["block"]) for r in table["rows"]))
    return [b for b in plan.targets if b in seen] + [b for b in seen if b not in plan.targets]


def _present(table: dict[str, Any]) -> list[str]:
    return [m for m in stats.MEASURES if any(finite(r.get(m)) is not None for r in table["rows"])]


def analyse(table: dict[str, Any], plan: Plan, seed: int = 0) -> dict[str, Any]:
    """Every block's numbers into the ledger and what the page needs to say them."""
    mock = table.get("label") == "MOCK"
    L = Ledger(mock)
    dl, tl, pl = L.data_label(), L.set_label(), L.pred_label()
    rows = table["rows"]
    present = _present(table)
    L.add("min", stats.MIN_PER_GROUP, "n", tl, "deliveries in the zone and misses each, with the measure, before "
          "the test runs (targetmode.stats MIN_PER_GROUP)")
    L.add("alpha", stats.ALPHA, "p", tl, "the tests' threshold before any correction (targetmode.stats ALPHA)")
    L.add("k_sd", zone.UNC_K_SD, "sd", tl, "a component is called only beyond this many SDs of its edge (zone.py)")
    cal = table.get("calibration")
    if cal:
        L.count("cal.n", cal["n_points"], "crease corners clicked for the pitch calibration")
        L.add("cal.rms", cal["rms_px"], "px", dl, "the calibration's reprojection error (RMS over the corners)")
        L.add("cal.sd", cal["click_sd_px"], "px", dl if cal["click_sd_basis"].startswith("MEASURED") else tl,
              f"the corner clicks' error: {cal['click_sd_basis']}")
    L.count("n.deliveries", len(rows), "deliveries labelled")
    blocks: list[dict[str, Any]] = []
    for k, name in enumerate(blocks_in(table, plan), start=1):
        p = f"b{k}"
        mine = [r for r in rows if r["block"] == name]
        b: dict[str, Any] = {"key": p, "block": name, "deliveries": len(mine)}
        blocks.append(b)
        L.count(f"{p}.n", len(mine), f"deliveries in block {name}")
        t = plan.for_block(name)
        if t is None:
            b["why"] = "it has no target under bowling: targets: in session.yaml, so there is nothing to judge it by"
            continue
        src = f"session.yaml bowling: targets: {name}"
        for key, v in (("lf", t.length_from_m), ("lt", t.length_to_m), ("nf", t.line_from_m), ("nt", t.line_to_m)):
            L.add(f"{p}.{key}", abs(v) if key in ("nf", "nt") else v, "m", tl,
                  f"{src}: {dict(lf='length_from_m', lt='length_to_m', nf='line_from_m', nt='line_to_m')[key]}")
        js = zone.judge_block(rows, t)
        n = zone.tally(js)
        b.update(target=t, judged=js, tally=n, ok=n["judged"] > 0,
                 points=[(j.x_m, j.length_m, j.zone) for j in js if j.zone != zone.NO_PITCH])
        for key, v, what in (("in", n["in"], "in the zone"), ("of", n["judged"], "with a pitching point"),
                             ("miss", n["miss"], "misses"), ("unsure", n["unsure"], "too close to call"),
                             ("none", n["no_pitch"], "with no pitching point")):
            L.count(f"{p}.{key}", v, f"block {name}: deliveries {what} (zone.py)", of_label=dl)
        for way, v in n["ways"].items():
            L.count(f"{p}.way.{way}", v, f"block {name}: misses {zone.DIRECTION_WORDS[way]}", of_label=dl)
        by_id = {r["delivery_id"]: r for r in mine}
        sy = [by_id[j.delivery_id]["sd_y_m"] for j in js if j.zone != zone.NO_PITCH]
        sx = [by_id[j.delivery_id]["sd_x_m"] for j in js if j.zone != zone.NO_PITCH]
        if sy:
            L.add(f"{p}.sd_len", statistics.median(sy), "m", pl, f"block {name}: median one-SD length uncertainty of "
                  "a pitching point (deliveries.py error model)")
            L.add(f"{p}.sd_line", statistics.median(sx), "m", pl, f"block {name}: median one-SD line uncertainty")
        paces = [finite(r.get("pace_kph")) for r in mine if finite(r.get("pace_kph")) is not None]
        if paces:
            L.add(f"{p}.pace", statistics.median(paces), "km/h", dl, f"block {name}: median radar pace")
            L.count(f"{p}.pace_n", len(paces), f"block {name}: deliveries with a radar reading")
        if not n["judged"]:
            whys = [j.why for j in js if j.why]
            b["why"] = "no delivery in this block has a pitching point" + (f" ({whys[0]})" if whys else "")
            continue
        drv = [stats.Delivery(j.delivery_id, j.zone == zone.IN, {m: finite(by_id[j.delivery_id].get(m))
                                                                 for m in present})
               for j in js if j.zone in (zone.IN, zone.MISS)]
        res = stats.contrast(drv, seed=seed)
        b["test"], b["present"] = res, present
        L.count(f"{p}.test_in", res["n_in"], f"block {name}: in-zone deliveries in the test")
        L.count(f"{p}.test_miss", res["n_miss"], f"block {name}: missed deliveries in the test")
        L.count(f"{p}.tested", res["measures_tested"], f"block {name}: measures tested")
        b["separates"] = [_add_measure(L, f"{p}.sep", r, dl, name, "mean", "tested: separates")
                          for r in stats.separating(res)[:2]]
        b["leads"] = [_add_measure(L, f"{p}.lead", r, dl, name, "median", "untested gap") for r in stats.leads(res, 1)]
    best = _best(L, blocks, dl)
    return {"session": table.get("session"), "mock": mock, "data_label": dl, "plan": plan, "blocks": blocks,
            "best": best, "numbers": L.as_json(), "present": present, "calibration": cal,
            "calibration_why": table.get("calibration_why") or ""}


def _add_measure(L: Ledger, p: str, r: dict[str, Any], dl: str, block: str, kind: str, what: str) -> dict[str, Any]:
    m = r["measure"]
    words, unit, factor = stats.WORDS[m]
    a, b = (r["mean_in"], r["mean_miss"]) if kind == "mean" else (r["median_in"], r["median_miss"])
    L.add(f"{p}.{m}.in", a * factor, unit, dl, f"block {block}: {kind} of {m} over in-zone deliveries ({what})")
    L.add(f"{p}.{m}.miss", b * factor, unit, dl, f"block {block}: {kind} of {m} over misses ({what})")
    L.count(f"{p}.{m}.n_in", r["n_in"], f"block {block}: in-zone deliveries with {m}")
    L.count(f"{p}.{m}.n_miss", r["n_miss"], f"block {block}: misses with {m}")
    if kind == "mean":
        L.add(f"{p}.{m}.p", r["p_perm"], "p", dl, f"block {block}: permutation p for {m}")
    return {"measure": m, "words": words, "key": f"{p}.{m}", "higher": a > b}


def _best(L: Ledger, blocks: list[dict[str, Any]], dl: str) -> dict[str, Any]:
    """The target hit most reliably, and whether the gap to the next is bigger than chance (Fisher, two-sided)."""
    judged = [b for b in blocks if b.get("ok")]
    if len(judged) < 2:
        return {"why": "one block" if len(judged) == 1 else "no block was judged"}
    ok = [b for b in judged if b["tally"]["judged"] >= BEST_MIN]
    if len(ok) < 2:
        L.add("best_min", BEST_MIN, "n", L.set_label(), "judged deliveries a block needs to be compared")
        return {"why": "fewer than two blocks have enough judged deliveries to compare"}

    def rate(b: dict[str, Any]) -> float:
        return b["tally"]["in"] / b["tally"]["judged"]
    order = sorted(ok, key=lambda b: (-rate(b), b["block"]))
    top, nxt = order[0], order[1]
    L.add("best_min", BEST_MIN, "n", L.set_label(), "judged deliveries a block needs to be compared")
    if rate(top) == rate(nxt):
        return {"tie": [top["key"], nxt["key"]], "names": [top["block"], nxt["block"]]}
    from scipy.stats import fisher_exact

    t, s = top["tally"], nxt["tally"]
    p = float(fisher_exact([[t["in"], t["judged"] - t["in"]], [s["in"], s["judged"] - s["in"]]])[1])
    L.add("best.p", p, "p", dl, f"Fisher's exact test, two-sided: in-zone share of block {top['block']} against "
          f"block {nxt['block']}")
    differ = abs(top["target"].area_m2 - nxt["target"].area_m2) > 1e-9
    return {"top": top["key"], "next": nxt["key"], "top_name": top["block"], "next_name": nxt["block"],
            "beats_chance": p < stats.ALPHA, "zones_differ": differ, "p_fisher": p}


# ---- the page -----------------------------------------------------------------------------------------------

def num(N: dict[str, dict[str, Any]], key: str, with_tag: bool = False) -> str:
    if key not in N:
        return '<span class="soft">not measured</span>'
    out = f'<span class="num">{e(N[key]["shown"])}</span>'
    return out + (" " + tag(N[key]["label"]) if with_tag else "")


def tag(label: str) -> str:
    cls = "t-" + label.replace(" (", "-").replace(")", "")
    return f'<span class="tag {cls}">[ {e(label)} ]</span>'


def coach() -> str:
    return f'<span class="tag t-coach">[ {e(COACH_TAG)} ]</span>'


def pitch_svg(t: BlockTarget, points: list[tuple[float | None, float | None, str]], big: bool = False) -> str:
    """A small top-down pitch, batter's stumps at the top, as the bowler sees it running in: the zone in cyan, a dot
    per delivery where it pitched (orange; hollow when too close to call). Drawn wider than to scale (X_STRETCH)."""
    ys = [y for _, y, _ in points if y is not None]
    y_min = -0.8
    y_max = min(pt.PITCH_LENGTH_M + 0.4, max([8.0, t.length_to_m + 2.0] + [y + 0.6 for y in ys]))
    half = 1.75
    s = 6.0 if not big else 14.0
    W, H = 2 * half * s * X_STRETCH, (y_max - y_min) * s

    def X(x: float) -> float:
        return (max(-half, min(half, x)) + half) * s * X_STRETCH

    def Y(y: float) -> float:
        return (max(y_min, min(y_max, y)) - y_min) * s

    off_left = pt.off_sign(t.batter) < 0
    x0, x1 = t.x_range()
    pl, pr = X(-pt.PITCH_HALF_WIDTH_M), X(pt.PITCH_HALF_WIDTH_M)
    fs = 5.0 if not big else 10.0
    top = fs + 3.0  # a band above the pitch for the OFF and LEG words
    o = [f'<svg class="pmap" viewBox="-1 {-top:.1f} {W + 2:.1f} {H + top + 1:.1f}" role="img" '
         'aria-label="The pitch from the bowler&rsquo;s end: the target zone and where each delivery pitched">',
         f'<rect x="{pl:.1f}" y="{Y(0):.1f}" width="{pr - pl:.1f}" height="{Y(y_max) - Y(0):.1f}" fill="#0c0c0c" '
         'stroke="#333" stroke-width="0.6"/>']
    for d in range(2, int(y_max) + 1, 2):
        o.append(f'<line x1="{pl:.1f}" x2="{pr:.1f}" y1="{Y(d):.1f}" y2="{Y(d):.1f}" stroke="#1d1d1d" '
                 'stroke-width="0.5"/>')
    for (ax, ay, bx, by) in pt.LINES:
        if min(ay, by) > y_max:
            continue
        o.append(f'<line x1="{X(ax):.1f}" y1="{Y(ay):.1f}" x2="{X(bx):.1f}" y2="{Y(by):.1f}" stroke="#6a6a6a" '
                 'stroke-width="0.7"/>')
    o.append(f'<rect x="{X(x0):.1f}" y="{Y(t.length_from_m):.1f}" width="{X(x1) - X(x0):.1f}" '
             f'height="{Y(t.length_to_m) - Y(t.length_from_m):.1f}" fill="{GHOST}" fill-opacity="0.16" '
             f'stroke="{GHOST}" stroke-width="1"/>')
    for sx in (-pt.STUMP_X_M, 0.0, pt.STUMP_X_M):
        o.append(f'<circle cx="{X(sx):.1f}" cy="{Y(0):.1f}" r="{0.9 if not big else 2:.1f}" fill="#f4f4f4"/>')
    r = 1.3 if not big else 3.0
    for x, y, z in points:
        if x is None or y is None:
            continue
        fill = "none" if z == zone.UNSURE else YOU
        o.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{r}" fill="{fill}" stroke="{YOU}" stroke-width="0.8"/>')
    for txt, left in (("OFF", off_left), ("LEG", not off_left)):
        o.append(f'<text x="{2 if left else W - 2:.1f}" y="-2.0" font-size="{fs}" fill="#8a8a8a" '
                 f'font-family="DM Mono, ui-monospace, monospace" text-anchor="{"start" if left else "end"}" '
                 f'letter-spacing="0.6">{txt}</text>')
    o.append("</svg>")
    return "".join(o)


def target_words(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    p, t = b["key"], b["target"]
    ln = {"yorker": "Yorker", "full": "Full", "good": "Good length", "short": "Short"}.get(t.length_name, "Length")
    li = {"off": "off-stump channel", "middle": "middle (at the stumps)", "leg": "leg stump"}.get(t.line_name, "line")
    side = lambda v, k: (num(N, k) + (" off side" if v > 0.005 else " leg side") if abs(v) >= 0.005  # noqa: E731
                         else "the middle-stump line")
    return (f"{ln} {num(N, p + '.lf')} to {num(N, p + '.lt')} from the batter&rsquo;s stumps, {li} from "
            f"{side(t.line_from_m, p + '.nf')} to {side(t.line_to_m, p + '.nt')} {tag(N[p + '.lf']['label'])}")


def ways(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    parts = [f"{num(N, b['key'] + '.way.' + w)} {e(zone.DIRECTION_WORDS[w])}" for w in b["tally"]["ways"]]
    if not parts:
        return "No misses."
    return ("Misses went " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + " "
            + tag("COUNT") + ".")


def insight(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """One sentence on what the in-zone deliveries did differently (Ghost's coaching text, from the numbers)."""
    p = b["key"]
    res = b.get("test") or {}
    if b.get("separates"):
        s = b["separates"][0]
        more = "more" if s["higher"] else "less"
        return (f"Your in-zone deliveries had {more} {e(s['words'])}: {num(N, s['key'] + '.in')} against "
                f"{num(N, s['key'] + '.miss')} on your misses {tag(N[s['key'] + '.in']['label'])}. The test says this "
                "is more than chance in this block: a lead to try, not a proven cause.")
    if not b.get("present"):
        return ("No body, watch or radar numbers came with this session, so Ghost can&rsquo;t say yet what your "
                "in-zone deliveries did differently.")
    if res.get("status") == "ok":
        return (f"No measure clearly separates your in-zone deliveries from your misses here ({num(N, p + '.tested')} "
                f"tested on {num(N, p + '.test_in')} and {num(N, p + '.test_miss')}): the difference is small, or in "
                "something Ghost doesn&rsquo;t measure yet.")
    return (f"Not enough deliveries to tell what your in-zone deliveries did differently: the test needs at least "
            f"{num(N, 'min', True)} in the zone and as many misses; this block had {num(N, p + '.test_in')} and "
            f"{num(N, p + '.test_miss')} {tag('COUNT')}.")


def block_html(b: dict[str, Any], N: dict[str, dict[str, Any]], plan: Plan) -> str:
    p = b["key"]
    out = ['<div class="blk">']
    if b.get("ok"):
        out.append(f"<figure>{pitch_svg(b['target'], b['points'])}</figure>")
    out.append("<div>")
    head = f"<h3>Block {e(b['block'])}</h3>"
    if "target" in b:
        t = b["target"]
        head += f'<p class="soft tw">Target: {target_words(b, N)}'
        if t.batter != plan.batter:
            head += f" &middot; to a {e(t.batter)}-hand batter"
        head += "</p>"
    out.append(head)
    if not b.get("ok"):
        out.append(f"<p>Not judged: {e(b.get('why', ''))}.</p></div></div>")
        return "".join(out)
    n = b["tally"]
    out.append(f'<p class="big"><span class="num">{e(N[p + ".in"]["shown"])}</span> of {num(N, p + ".of")} in '
               f'the zone {tag(N[p + ".in"]["of_label"])}</p>')
    extra = []
    if n["unsure"]:
        extra.append(f"{num(N, p + '.unsure')} too close to call, never counted in.")
    if n["no_pitch"]:
        extra.append(f"{num(N, p + '.none')} with no pitching point.")
    out.append(f"<p>{ways(b, N)} {' '.join(extra)}</p>")
    out.append(f'<p class="ins">{insight(b, N)} {coach()}</p>')
    out.append("</div></div>")
    return "".join(out)


def best_html(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    best = rep["best"]
    if best.get("top"):
        t, n = best["top"], best["next"]
        chance = ("bigger than chance would usually make" if best["beats_chance"] else
                  "small enough to be chance with this many deliveries")
        zones = (" The zones differ in size, so this compares the targets as much as your bowling."
                 if best["zones_differ"] else "")
        return (f'<section class="best"><h2>Most reliable target</h2><p><strong>{e(best["top_name"])}</strong>: '
                f'{num(N, t + ".in")} of {num(N, t + ".of")} in the zone, against {num(N, n + ".in")} of '
                f'{num(N, n + ".of")} for {e(best["next_name"])} {tag(N[t + ".in"]["of_label"])}. Fisher&rsquo;s exact '
                f'test (two-sided) gives p {num(N, "best.p", True)} against a threshold of {num(N, "alpha", True)}: '
                f"the gap is {chance}.{zones} {coach()}</p></section>")
    if best.get("tie"):
        a, b = best["tie"]
        return (f'<section class="best"><h2>Most reliable target</h2><p>{e(best["names"][0])} and '
                f'{e(best["names"][1])} were hit equally often ({num(N, a + ".in")} of {num(N, a + ".of")} and '
                f'{num(N, b + ".in")} of {num(N, b + ".of")}).</p></section>')
    if best.get("why") in ("one block", "no block was judged"):
        return ""
    return (f'<section class="best"><h2>Most reliable target</h2><p class="soft">None yet: {e(best["why"])} (at least '
            f'{num(N, "best_min", True)} each).</p></section>')


def detail_html(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    out = ['<section class="detail"><h2>The detail</h2><ul class="rows">']
    for b in rep["blocks"]:
        p = b["key"]
        head = f"<strong>{e(b['block'])}</strong> ({num(N, p + '.n')} deliveries)"
        if "target" not in b or not b.get("ok"):
            out.append(f"<li>{head}: not judged, {e(b.get('why', ''))}.</li>")
            continue
        line = head + "."
        if p + ".sd_len" in N:
            line += (f" A pitching point&rsquo;s uncertainty, median of one SD: {num(N, p + '.sd_len')} in length and "
                     f"{num(N, p + '.sd_line')} in line {tag(N[p + '.sd_len']['label'])}.")
        if p + ".pace" in N:
            line += (f" Median pace {num(N, p + '.pace', True)} over {num(N, p + '.pace_n')} deliveries with a radar "
                     "reading.")
        if "test" in b:
            line += (f" In the test: {num(N, p + '.test_in')} in the zone against {num(N, p + '.test_miss')} misses, "
                     f"{num(N, p + '.tested')} measures tested {tag('COUNT')}.")
            for s in b.get("separates") or []:
                k = s["key"]
                line += (f" Separates: {e(s['words'])}, mean {num(N, k + '.in')} in the zone against "
                         f"{num(N, k + '.miss')} on misses, permutation p {num(N, k + '.p')} "
                         f"{tag(N[k + '.in']['label'])}.")
            for ld in b.get("leads") or []:
                k = ld["key"]
                line += (f" Untested gap: {e(ld['words'])} {num(N, k + '.in')} in the zone "
                         f"({num(N, k + '.n_in')}) against {num(N, k + '.miss')} on misses ({num(N, k + '.n_miss')}), "
                         f"medians {tag(N[k + '.in']['label'])}; could be chance.")
        out.append(f"<li>{line}</li>")
    out.append("</ul>")
    cal = rep.get("calibration")
    if cal:
        basis = ("measured from the fit&rsquo;s own residuals" if cal["click_sd_basis"].startswith("MEASURED") else
                 "ASSUMED, too few corners to measure it")
        out.append(f"<p>Pitch calibration: {num(N, 'cal.n')} crease corners, reprojection error "
                   f"{num(N, 'cal.rms', True)}, click error {num(N, 'cal.sd', True)} ({basis}).</p>")
    elif rep.get("calibration_why"):
        out.append(f"<p>No pitch calibration: {e(rep['calibration_why'])}.</p>")
    missing = [stats.WORDS[m][0] for m in stats.MEASURES if m not in rep["present"]]
    if missing:
        out.append(f'<p class="soft">Not given for this session: {e(", ".join(missing))}.</p>')
    out.append(f'<p class="soft">In the zone: the length and the line both pass by more than {num(N, "k_sd", True)} '
               "of the pitching point&rsquo;s uncertainty. Too close to call (it could flip within that "
               "uncertainty) is never counted in, and neither is a full toss or a delivery not seen. The test is "
               "targetmode&rsquo;s, on each block&rsquo;s in-zone deliveries against its misses. A pitching point "
               "clicked on the ball in the air, not where it meets the pitch, maps further from the camera than it "
               "was; the uncertainty does not cover that.</p></section>")
    return "\n".join(out)


def _font_face() -> str:
    faces = [("Sora", "sora-latin.woff2", "normal", "200 400"), ("DM Mono", "dm-mono-latin-400.woff2", "normal", "400")]
    out = []
    for fam, name, style, weight in faces:
        p = FONTS / name
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            out.append(f"@font-face{{font-family:'{fam}';src:url(data:font/woff2;base64,{b64}) format('woff2');"
                       f"font-style:{style};font-weight:{weight};}}")
    return "\n".join(out)


CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
html,body{margin:0;background:#000;color:#f4f4f4;-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{font-family:'Sora',system-ui,-apple-system,'Segoe UI',sans-serif;font-weight:300;font-size:9.4pt;line-height:1.42}
main{max-width:186mm;margin:0 auto;padding:6mm 0}
.lab{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-size:7.4pt;letter-spacing:.14em;
  text-transform:uppercase;color:#b9b9b9}
.num{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;color:#fff;
  white-space:nowrap}
.tag{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-size:6.8pt;letter-spacing:.1em;
  white-space:nowrap;color:#9a9a9a}
.t-MEASURED{color:#FF8A3D}.t-PREDICTED{color:#5BE7F0}.t-MOCK,.t-PREDICTED-MOCK,.t-ASSUMED-MOCK{color:#E8B84A}
.t-ASSUMED{color:#b9b9b9}.t-COUNT{color:#8a8a8a}.t-coach{color:#9a9a9a}
section{border-top:1px solid #2c2c2c;padding:3mm 0 2.4mm;break-inside:avoid}
h1{font-weight:200;font-size:19pt;margin:1mm 0 1mm;letter-spacing:.01em}
h2{font-family:'DM Mono',ui-monospace,Menlo,monospace;font-weight:400;font-size:8pt;letter-spacing:.16em;
  text-transform:uppercase;margin:0 0 2mm;color:#fff}
h2 .key{font-family:'Sora',system-ui,sans-serif;text-transform:none;letter-spacing:0;font-size:7pt;margin-left:4mm}
h2 .key span{margin-right:3mm}.k-zone{color:#5BE7F0}.k-dot{color:#FF8A3D}
h3{font-weight:300;font-size:11pt;margin:0;color:#fff}
.mock{border:1px dashed #E8B84A;color:#E8B84A;padding:2mm 3mm;margin:2mm 0 1mm;font-size:8.4pt}
.head{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,74mm);gap:1mm 6mm;align-items:end}
.meta{display:flex;flex-direction:column;align-items:flex-end;gap:.6mm;text-align:right}
.blk{display:grid;grid-template-columns:34mm 1fr;gap:5mm;align-items:start;border-top:1px solid #1f1f1f;
  padding:2mm 0}
.blk:first-of-type{border-top:0}.blk > div{min-width:0}.blk > div:only-child{grid-column:1 / -1}
.blk figure{margin:0}.pmap{display:block;width:34mm;height:auto;background:#000}
.blk p{margin:.6mm 0}.tw{font-size:8.2pt}
.big{font-weight:200;font-size:13pt;line-height:1.3}.big .num{color:#FF8A3D;font-size:17pt}
.ins{font-size:8.8pt}
.best p{margin:0}
.rows{list-style:none;margin:0;padding:0}.rows li{border-top:1px solid #1f1f1f;padding:1.1mm 0}
.rows li:last-child{border-bottom:1px solid #1f1f1f}
.detail{font-size:8.4pt;line-height:1.34}.detail p{margin:1.4mm 0}
.soft{color:#a8a8a8}
footer{border-top:1px solid #2c2c2c;padding-top:2.5mm;font-size:7.6pt;color:#a8a8a8}footer p{margin:0 0 1.2mm}
@media screen{main{padding:10mm 6mm}}
@media print{main{max-width:none;padding:10mm 12mm}}
"""


def render(rep: dict[str, Any]) -> str:
    N, plan = rep["numbers"], rep["plan"]
    parts: list[str] = []
    w = parts.append
    w("<!DOCTYPE html>")
    w('<html lang="en-GB"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width, initial-scale=1">')
    w(f"<title>Ghost bowling target practice: {e(str(rep['session'] or 'session'))}</title>")
    w(f"<style>{_font_face()}\n{CSS}</style></head><body><main>")
    w('<header class="head"><div>')
    w('<div class="lab">Ghost &middot; cricket nets &middot; bowling target practice</div>')
    w(f"<h1>{e(str(rep['session'] or 'Your session'))}</h1></div>")
    w(f'<div class="meta"><span class="lab">{e(plan.bowler_words())}</span>'
      f'<span class="lab">{num(N, "n.deliveries")} deliveries labelled {tag(rep["data_label"])}</span></div>'
      "</header>")
    if rep["mock"]:
        w('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: no number here measures a real '
          "bowler. The deliveries, their pitching points, the radar pace and the body and watch measures were all "
          "drawn by bowltarget/mock.py.</div>")
    w('<section class="tp"><h2>Target practice <span class="key"><span class="k-zone">cyan box: your target '
      'zone</span><span class="k-dot">dot: where a delivery pitched</span><span class="k-dot">hollow: too close to '
      "call</span><span>the pitch is drawn wider than to scale</span></span></h2>")
    for b in rep["blocks"]:
        w(block_html(b, N, plan))
    w("</section>")
    w(best_html(rep, N))
    w(detail_html(rep, N))
    w(f'<footer><p>{tag("MEASURED")} worked out by code from your clicks and files {tag("PREDICTED")} from the '
      f'calibration&rsquo;s error model {tag("ASSUMED")} a setting: your target, or a rule written down before any '
      f'session {tag("COUNT")} a count of deliveries {tag("MOCK")} made up.</p><p>Report only: nothing in the coach, '
      "the trials or the model reads this page. Sentences tagged as Ghost&rsquo;s coaching text read the numbers "
      "beside them for you; every number comes from the code.</p></footer>")
    w("</main></body></html>")
    return "\n".join(parts)


def as_json(rep: dict[str, Any]) -> dict[str, Any]:
    """The report's numbers and verdicts for report json (no objects)."""
    blocks = []
    for b in rep["blocks"]:
        x = {k: v for k, v in b.items() if k not in ("target", "judged", "points", "test")}
        if "target" in b:
            x["target"] = b["target"].as_yaml()
            x["judged"] = [{"delivery_id": j.delivery_id, "zone": j.zone, "directions": j.directions,
                            "margins": j.margins, "why": j.why} for j in b["judged"]]
        if "test" in b:
            x["test"] = b["test"]
        blocks.append(x)
    return {"kind": "bowl_target_practice", "session": rep["session"], "mock": rep["mock"],
            "bowler": rep["plan"].bowler_words(), "blocks": blocks, "best": rep["best"], "numbers": rep["numbers"],
            "present_measures": rep["present"]}


__all__ = ["BEST_MIN", "COACH_TAG", "analyse", "as_json", "pitch_svg", "render"]
