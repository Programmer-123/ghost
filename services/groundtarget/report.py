"""Groundstroke target practice: each block's zone, how many shots hit it, where they landed, what differed.
Owner: aryan.

From rallytrack's rows (shots.py) and the session's plan (targets.py), for each block:

1. zone.py judges each of the wearer's shots against the block's zone: in, a miss (long, short, wide, inside, into
   the net), too close to call (never counted in), or no bounce. The measured pool and the predicted pool
   (shots.py) are judged and counted apart; only the measured pool makes the block's share.
2. The share in the zone with Wilson's 95% interval (gate.py), every judged shot in the denominator (too close to
   call counts as not in).
3. A depth and side scatter in the hitter's frame with the zone drawn: orange for the player's shots, cyan for the
   target.
4. What the in-zone shots did differently from the misses, on rallytrack's own fields (shots.py MEASURES), each
   behind fixpolicy's shot gate (gate.py): a gap is said only when both groups reach ceil(15.7 / d^2) shots.
5. A plain verdict sentence, from the share and its interval.

Every number goes into the ledger (ledger.py) with its label: the zones and the rules' constants are ASSUMED (the
player's settings or written down before any session), counts are COUNTs, shares and measures from the measured
pool MEASURED, the predicted pool's PREDICTED, all of them MOCK on a made-up session. Sentences that read the numbers
for the player are tagged as Ghost's coaching text. Before anything is written, `page` runs report.check's number
check: a numeral on the page with no ledger entry refuses the page (PageError). The page is one self-contained HTML
file in the Ghost report's look (pure black, report.page's CSS and fonts inlined, inline SVG, no external request).
"""

from __future__ import annotations

import html
import statistics
from typing import Any

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from groundtarget import court as ct
from groundtarget import gate, zone
from groundtarget.ledger import Ledger
from groundtarget.shots import MEASURED, MEASURES, PREDICTED, WORDS, Shot
from groundtarget.targets import Plan, Zone

YOU, TARGET, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
COACH_TAG = "Ghost's coaching text"
EVEN = 50  # the verdict's line: more often than not (ASSUMED wording rule, not a measurement)
e = html.escape
N_ = dict[str, dict[str, Any]]


class PageError(ValueError):
    """A page with a numeral the ledger does not hold (never written)."""


# ---- the numbers --------------------------------------------------------------------------------------------

def _pool_numbers(L: Ledger, p: str, name: str, js: list[zone.Judged], label: str, what: str) -> dict[str, Any]:
    n = zone.tally(js)
    for key, v, words in (("in", n["in"], "in the zone"), ("of", n["judged"], "judged (in, a miss or too close)"),
                          ("miss", n["miss"], "misses"), ("unsure", n["unsure"], "too close to call"),
                          ("none", n["no_bounce"], "with no bounce to judge"), ("out", n["out"], "misses called out")):
        L.n(f"{p}.{key}", v, f"block {name}, {what}: shots {words} (zone.py)")
    for way, v in n["ways"].items():
        L.n(f"{p}.way.{way}", v, f"block {name}, {what}: misses {zone.DIRECTION_WORDS[way]}")
    if n["judged"]:
        lo, hi = gate.wilson(n["in"], n["judged"])
        L.add(f"{p}.rate", 100.0 * n["in"] / n["judged"], "%", label, f"block {name}, {what}: share in the zone")
        L.add(f"{p}.lo", 100.0 * lo, "%", label, f"block {name}, {what}: Wilson 95% interval, low end")
        L.add(f"{p}.hi", 100.0 * hi, "%", label, f"block {name}, {what}: Wilson 95% interval, high end")
        n["lo"], n["hi"], n["rate"] = lo, hi, n["in"] / n["judged"]
    return n


def _zone_numbers(L: Ledger, p: str, z: Zone) -> None:
    src = f"session.yaml groundstrokes: blocks: {z.block}"
    L.setting(f"{p}.s0", abs(z.side_lo), "m", f"{src}: the zone's left edge, from the centre line")
    L.setting(f"{p}.s1", abs(z.side_hi), "m", f"{src}: the zone's right edge, from the centre line")
    L.setting(f"{p}.d0", z.depth_lo, "m", f"{src}: the zone's near edge, beyond the net")
    L.setting(f"{p}.d1", z.depth_hi, "m", f"{src}: the zone's far edge, beyond the net")


def _contrast(L: Ledger, p: str, name: str, shots: list[Shot], js: list[zone.Judged], label: str) -> dict[str, Any]:
    """Each measure on the measured pool's in-zone shots against its misses, behind the shot gate."""
    by_id = {s.shot_id: s for s in shots}
    ins = [by_id[j.shot_id] for j in js if j.zone == zone.IN]
    outs = [by_id[j.shot_id] for j in js if j.zone == zone.MISS]
    L.n(f"{p}.c.n_in", len(ins), f"block {name}: in-zone shots in the measured pool")
    L.n(f"{p}.c.n_miss", len(outs), f"block {name}: misses in the measured pool")
    rows = []
    for m in MEASURES:
        r = gate.compare([s.measures.get(m) for s in ins], [s.measures.get(m) for s in outs])
        r["measure"] = m
        k = f"{p}.c.{m}"
        unit = WORDS[m][1]
        L.add(f"{k}.in", r["mean_in"], unit, label, f"block {name}: mean {m} over in-zone shots")
        L.add(f"{k}.miss", r["mean_miss"], unit, label, f"block {name}: mean {m} over misses")
        L.n(f"{k}.n_in", r["n_in"], f"block {name}: in-zone shots with {m}")
        L.n(f"{k}.n_miss", r["n_miss"], f"block {name}: misses with {m}")
        if r["d"] is not None:
            L.add(f"{k}.d", r["d"], "d", label, f"block {name}: Cohen's d of {m}, in-zone minus misses")
            if r["need"] < gate.MAX_NEEDED:
                L.add(f"{k}.need", r["need"], "n", label, f"block {name}: shots per group the gate needs for this d "
                      "(at least the minimum)")
        rows.append(r)
    called = sorted((r for r in rows if r["called"]), key=lambda r: -abs(r["d"]))
    tested = [r for r in rows if r["d"] is not None]
    top = max(tested, key=lambda r: abs(r["d"])) if tested else None
    return {"rows": rows, "called": called, "top": top, "n_in": len(ins), "n_miss": len(outs)}


def analyse(data: dict[str, Any], plan: Plan, picked: dict[str, Any], mock: bool) -> dict[str, Any]:
    """Every block's numbers into the ledger, and what the page needs to say them."""
    L = Ledger(mock)
    dl, pl = L.data_label(), L.pred_label()
    L.setting("k_sd", zone.CLOSE_K, "sd", "a shot is called in or out only beyond this many SDs of an edge (zone.py, "
              "serve's rule)")
    L.setting("gate.k", gate.GATE_K, "k", "the shot gate: shots per group = 15.7 / d squared (fixpolicy)")
    L.setting("gate.min", gate.MIN_PER_GROUP, "n", "the fewest shots in each group before any gap is said")
    L.setting("ci", 95, "%", "the hit rate's interval (Wilson)")
    L.setting("even", EVEN, "%", "the verdict's line: more often than not")
    c = picked["counts"]
    for key, what in (("rows", "rallytrack rows read"), ("wearer", "shots rallytrack gave to the wearer"),
                      ("other", "shots by the other player"), ("unknown", "shots rallytrack could give to nobody"),
                      ("no_block", "wearer shots in a clip no block names")):
        L.n(f"n.{key}", c[key], what)
    blocks: list[dict[str, Any]] = []
    for i, (name, z) in enumerate(plan.zones.items(), start=1):
        p = f"b{i}"
        shots = picked["blocks"][name]
        b: dict[str, Any] = {"key": p, "block": name, "zone": z, "shots": shots}
        blocks.append(b)
        _zone_numbers(L, p, z)
        L.n(f"{p}.n", len(shots), f"block {name}: the wearer's shots")
        js = {s.shot_id: zone.judge(s.row, z) for s in shots}
        b["judged"] = js
        meas = [js[s.shot_id] for s in shots if s.pool == MEASURED]
        pred = [js[s.shot_id] for s in shots if s.pool == PREDICTED]
        L.n(f"{p}.m.n", len(meas), f"block {name}: shots in the measured pool")
        L.n(f"{p}.p.n", len(pred), f"block {name}: shots in the predicted pool")
        b["m"] = _pool_numbers(L, f"{p}.m", name, meas, dl, "measured pool")
        b["p"] = _pool_numbers(L, f"{p}.p", name, pred, pl, "predicted pool")
        sds = [(s.row["landing_sd_x_m"], s.row["landing_sd_y_m"]) for s in shots
               if s.pool == MEASURED and js[s.shot_id].zone != zone.NO_BOUNCE]
        if sds:
            L.add(f"{p}.sd_side", statistics.median(x for x, _ in sds), "m", dl,
                  f"block {name}: median one-SD landing uncertainty across (rallytrack landing_sd_x_m)")
            L.add(f"{p}.sd_depth", statistics.median(y for _, y in sds), "m", dl,
                  f"block {name}: median one-SD landing uncertainty along (rallytrack landing_sd_y_m)")
        b["c"] = _contrast(L, p, name, [s for s in shots if s.pool == MEASURED], meas, dl)
    return {"mock": mock, "data_label": dl, "pred_label": pl, "plan": plan, "blocks": blocks, "numbers": L.as_json(),
            "no_block_clips": picked["no_block_clips"], "source": data.get("provenance") or {},
            "session": data.get("session_name") or "", "label": "MOCK" if mock else "MEASURED and PREDICTED"}


# ---- the words ----------------------------------------------------------------------------------------------

def n(N: N_, key: str, with_tag: bool = False) -> str:
    ent = N[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


def ctag() -> str:
    return f'<span class="tag">[ {e(COACH_TAG)} ]</span>'


def _side_edge(N: N_, key: str, v: float) -> str:
    if abs(v) < 0.005:
        return "the centre line"
    way = "right" if v > 0 else "left"
    if abs(v) >= ct.BOX_WIDTH_M - 0.005:
        return f"the {way} sideline"
    return f"{n(N, key)} {way} of the centre line"


def _depth_edge(N: N_, key: str, v: float) -> str:
    for at, words in ((0.0, "the net"), (ct.SERVICE_FROM_NET_M, "the service line"), (ct.HALF_DEPTH_M, "the baseline")):
        if abs(v - at) < 0.005:
            return words
    return f"{n(N, key)} beyond the net"


def zone_html(b: dict[str, Any], N: N_) -> str:
    z, p = b["zone"], b["key"]
    return (f"{e(z.kind_words())}: from {_side_edge(N, p + '.s0', z.side_lo)} to "
            f"{_side_edge(N, p + '.s1', z.side_hi)}, "
            f"and from {_depth_edge(N, p + '.d0', z.depth_lo)} to {_depth_edge(N, p + '.d1', z.depth_hi)} "
            f"{tag(N[p + '.s0']['label'])}")


def _ways(N: N_, p: str, t: dict[str, Any]) -> str:
    parts = [f"{n(N, f'{p}.way.{w}')} {e(zone.DIRECTION_WORDS[w])}" for w in t["ways"]]
    if not parts:
        return "No misses."
    said = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    out = f"Misses went {said}."
    if t["out"]:
        out += f" {n(N, p + '.out')} of the misses were out (rallytrack&rsquo;s call)."
    return out


def _shots_words(z: Zone) -> str:
    if z.length == "short":
        return f"{z.stroke} short angles" if z.aim == "cross" else f"short {z.stroke}s down the line"
    if z.aim:
        return f"{z.stroke}s {'cross-court' if z.aim == 'cross' else 'down the line'}"
    return f"{z.stroke}s"


def verdict_html(b: dict[str, Any], N: N_) -> str:
    """The plain verdict (Ghost's coaching text): the share with its interval, and what that says."""
    p, t = b["key"], b["m"]
    what = _shots_words(b["zone"])
    if not t["judged"]:
        return (f"No measured shot in this block to judge, so no verdict yet. {ctag()}" if not b["p"]["judged"] else
                f"No measured shot in this block to judge: every one was PREDICTED, so no verdict yet. {ctag()}")
    s = (f"{n(N, p + '.m.in')} of your {n(N, p + '.m.of')} measured {e(what)} landed in the zone: "
         f"{n(N, p + '.m.rate')} ({n(N, 'ci')} interval {n(N, p + '.m.lo')} to {n(N, p + '.m.hi')}) "
         f"{tag(N[p + '.m.rate']['label'])}.")
    even = EVEN / 100.0
    if t["lo"] > even:
        s += " You hit this target more often than not."
    elif t["hi"] < even:
        s += " You missed this target more often than you hit it."
    else:
        s += (f" Too few shots yet to say whether you hit it more often than not (the interval spans "
              f"{n(N, 'even')}).")
    if t["ways"]:
        w = max(t["ways"], key=lambda k: t["ways"][k])
        s += f" Most misses went {e(zone.DIRECTION_WORDS[w])}."
    return f"{s} {ctag()}"


def differently_html(b: dict[str, Any], N: N_) -> str:
    """What the in-zone shots did differently (Ghost's coaching text), behind the gate."""
    p, c = b["key"], b["c"]
    if c["called"]:
        r = c["called"][0]
        k = f"{p}.c.{r['measure']}"
        more = "more" if r["d"] > 0 else "less"
        s = (f"Your in-zone shots had {more} {e(WORDS[r['measure']][0])}: {n(N, k + '.in')} against "
             f"{n(N, k + '.miss')} on your misses (d {n(N, k + '.d')}; the gate needs {n(N, k + '.need')} each, "
             f"this block had {n(N, k + '.n_in')} and {n(N, k + '.n_miss')}) {tag(N[k + '.in']['label'])}. A lead to "
             "try, not a proven cause: rallytrack sees the ball, not your swing.")
        if len(c["called"]) > 1:
            s += " Other measures pass the gate too: see the table."
        return f"{s} {ctag()}"
    if min(c["n_in"], c["n_miss"]) < gate.MIN_PER_GROUP:
        return (f"Not enough shots to tell what your in-zone shots did differently: the gate needs at least "
                f"{n(N, 'gate.min')} in the zone and as many misses, and this block had {n(N, p + '.c.n_in')} and "
                f"{n(N, p + '.c.n_miss')} measured. {ctag()}")
    top = c["top"]
    if top is None:
        return f"None of rallytrack&rsquo;s measures had values in both groups, so nothing to compare. {ctag()}"
    k = f"{p}.c.{top['measure']}"
    need = f"needs {n(N, k + '.need')} in-zone shots and as many misses" if k + ".need" in N else "needs far more shots"
    return (f"No gap passes the shot gate yet. The biggest, {e(WORDS[top['measure']][0])} (d {n(N, k + '.d')}), "
            f"{need}; this block had {n(N, k + '.n_in')} and {n(N, k + '.n_miss')}. {ctag()}")


def contrast_table(b: dict[str, Any], N: N_) -> str:
    p = b["key"]
    rows = []
    for r in b["c"]["rows"]:
        k = f"{p}.c.{r['measure']}"
        cell = lambda key: n(N, key) if key in N else '<span class="soft">none</span>'  # noqa: E731
        verdict = ("passes the gate" if r["called"] else "below the gate" if r["d"] is not None else "not defined")
        need = cell(k + ".need") if r["d"] is not None else '<span class="soft">none</span>'
        rows.append(f"<tr><td>{e(WORDS[r['measure']][0])}</td><td class=\"r\">{cell(k + '.in')} "
                    f"<span class=\"soft\">({n(N, k + '.n_in')})</span></td><td class=\"r\">{cell(k + '.miss')} "
                    f"<span class=\"soft\">({n(N, k + '.n_miss')})</span></td><td class=\"r\">{cell(k + '.d')}</td>"
                    f"<td class=\"r\">{need}</td><td>{verdict}</td></tr>")
    return ('<div class="wrap"><table class="ct"><thead><tr><th class="lab">rallytrack&rsquo;s measure</th>'
            '<th class="lab r">in zone, mean (shots)</th><th class="lab r">misses, mean (shots)</th>'
            '<th class="lab r">d</th><th class="lab r">gate needs</th><th class="lab"></th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


# ---- the scatter --------------------------------------------------------------------------------------------

def scatter_svg(b: dict[str, Any]) -> str:
    """The half court beyond the net in the hitter's frame (net at the bottom, as you look over it), the zone in cyan
    and a mark per landing in orange: filled in or a miss, hollow too close to call, an open diamond for a
    PREDICTED landing. Drawn to scale."""
    z: Zone = b["zone"]
    S = 24.0  # px per metre
    xd = ct.DOUBLES_WIDTH_M / 2.0
    x0, x1 = -xd - 0.8, xd + 0.8
    y0, y1 = -0.3, ct.HALF_DEPTH_M + 2.2
    W, H = (x1 - x0) * S, (y1 - y0) * S

    def X(v: float) -> float:
        return (min(max(v, x0), x1) - x0) * S

    def Y(v: float) -> float:
        return (y1 - min(max(v, y0), y1)) * S

    o = [f'<svg class="sc" viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="Where each shot landed in the half '
         'court beyond the net, net at the bottom, with the target zone">',
         f'<rect x="{X(-xd):.1f}" y="{Y(ct.HALF_DEPTH_M):.1f}" width="{X(xd) - X(-xd):.1f}" '
         f'height="{Y(0) - Y(ct.HALF_DEPTH_M):.1f}" fill="#0b0b0b"/>']
    line = 'stroke="#6a6a6a" stroke-width="1.2"'
    xs = ct.BOX_WIDTH_M
    for a, bb, c, d in ((-xd, ct.HALF_DEPTH_M, xd, ct.HALF_DEPTH_M), (-xd, 0, -xd, ct.HALF_DEPTH_M),
                        (xd, 0, xd, ct.HALF_DEPTH_M), (-xs, 0, -xs, ct.HALF_DEPTH_M), (xs, 0, xs, ct.HALF_DEPTH_M),
                        (-xs, ct.SERVICE_FROM_NET_M, xs, ct.SERVICE_FROM_NET_M), (0, 0, 0, ct.SERVICE_FROM_NET_M)):
        o.append(f'<line x1="{X(a):.1f}" y1="{Y(bb):.1f}" x2="{X(c):.1f}" y2="{Y(d):.1f}" {line}/>')
    o.append(f'<line x1="{X(-xd - 0.6):.1f}" y1="{Y(0):.1f}" x2="{X(xd + 0.6):.1f}" y2="{Y(0):.1f}" stroke="#f4f4f4" '
             'stroke-width="2.4"/>')
    o.append(f'<rect x="{X(z.side_lo):.1f}" y="{Y(z.depth_hi):.1f}" width="{X(z.side_hi) - X(z.side_lo):.1f}" '
             f'height="{Y(z.depth_lo) - Y(z.depth_hi):.1f}" fill="{TARGET}" fill-opacity="0.16" stroke="{TARGET}" '
             'stroke-width="1.6"/>')
    font = 'font-family="DM Mono, ui-monospace, monospace" font-size="9" letter-spacing="1" fill="#8a8a8a"'
    o.append(f'<text x="{X(0):.1f}" y="{Y(0) - 4:.1f}" text-anchor="middle" {font}>NET</text>')
    o.append(f'<text x="{X(0):.1f}" y="{Y(ct.HALF_DEPTH_M) - 5:.1f}" text-anchor="middle" {font}>BASELINE</text>')
    o.append(f'<text x="{X(-xs) + 3:.1f}" y="{Y(ct.SERVICE_FROM_NET_M) - 4:.1f}" {font}>SERVICE LINE</text>')
    o.append(f'<text x="{X(x0) + 3:.1f}" y="{Y(0) - 4:.1f}" {font}>LEFT</text>')
    o.append(f'<text x="{X(x1) - 3:.1f}" y="{Y(0) - 4:.1f}" text-anchor="end" {font}>RIGHT</text>')
    js = b["judged"]
    for s in sorted(b["shots"], key=lambda s: s.pool != PREDICTED):
        j = js[s.shot_id]
        if j.side_m is None or j.depth_m is None:
            continue
        cx, cy = X(j.side_m), Y(j.depth_m)
        if s.pool == PREDICTED:
            r = 4.2
            o.append(f'<path d="M{cx:.1f} {cy - r:.1f}L{cx + r:.1f} {cy:.1f}L{cx:.1f} {cy + r:.1f}L{cx - r:.1f} '
                     f'{cy:.1f}Z" fill="none" stroke="{YOU}" stroke-width="1.1" stroke-opacity="0.8"/>')
        else:
            fill = "none" if j.zone == zone.UNSURE else YOU
            o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{fill}" fill-opacity="0.9" stroke="{YOU}" '
                     'stroke-width="1.1"/>')
    o.append("</svg>")
    return "".join(o)


# ---- the page -----------------------------------------------------------------------------------------------

CSS = """
.blk{display:grid;grid-template-columns:62mm 1fr;gap:6mm;align-items:start;border-top:1px solid #1f1f1f;padding:3mm 0}
.blk:first-of-type{border-top:0}.blk > div{min-width:0}
.blk h3{font-weight:300;font-size:12pt;margin:0 0 1mm;color:#fff}.blk p{margin:1mm 0}
.sc{display:block;width:100%;height:auto;background:#000}
.tw{font-size:8.4pt}.ins{font-size:9pt}.pred{border-left:1px dashed #5a5a5a;padding-left:2.5mm}
.big{margin:1mm 0 1.5mm}
.wrap{overflow-x:auto}.ct{font-size:8pt;margin-top:2mm}.ct td,.ct th{padding-right:3mm}
.ct td:last-child{white-space:nowrap}
.key{font-size:7.4pt}.k-pred{color:#FF8A3D;opacity:.8}.k-pred::before{border-top-style:dashed!important}
@media screen and (max-width:720px){main{padding:6mm 4mm}.blk{grid-template-columns:1fr}.blk figure{max-width:300px}
  .head{grid-template-columns:1fr}h1{font-size:18pt}}
"""


def _pred_html(b: dict[str, Any], N: N_) -> str:
    p, t = b["key"], b["p"]
    if not N[p + ".p.n"]["value"]:
        return ""
    s = (f"Counted apart, never in the share above: {n(N, p + '.p.n')} shots whose bounce rallytrack placed by sound "
         f"or its flight model, or whose rows are not MEASURED for another reason {tag(N[p + '.p.n']['label'])}.")
    if t["judged"]:
        s += (f" {n(N, p + '.p.in')} of the {n(N, p + '.p.of')} judged landed in the zone: {n(N, p + '.p.rate')} "
              f"{tag(N[p + '.p.rate']['label'])}.")
        if t["ways"]:
            s += " " + _ways(N, p + ".p", t)
    if t["no_bounce"]:
        s += f" {n(N, p + '.p.none')} had no bounce to judge."
    return f'<p class="pred soft">{s}</p>'


def block_html(b: dict[str, Any], N: N_) -> str:
    p, t = b["key"], b["m"]
    out = ['<div class="blk">', f"<figure>{scatter_svg(b)}</figure>", "<div>", f"<h3>Block {e(b['block'])}</h3>",
           f'<p class="soft tw">Target: {zone_html(b, N)}. Clips: {e(", ".join(b["zone"].clips))}.</p>']
    if not N[p + ".n"]["value"]:
        out.append(f"<p>None of your shots came from this block&rsquo;s clips, so there is nothing to judge "
                   f"{tag('COUNT')}.</p></div></div>")
        return "".join(out)
    if t["judged"]:
        out.append(f'<p class="big"><span class="num">{e(N[p + ".m.in"]["shown"])}</span> of '
                   f'{n(N, p + ".m.of")} in the zone {tag(N[p + ".m.rate"]["label"])}</p>')
        extra = []
        if t["unsure"]:
            extra.append(f"{n(N, p + '.m.unsure')} too close to call, never counted in.")
        if t["no_bounce"]:
            extra.append(f"{n(N, p + '.m.none')} with no bounce to judge.")
        out.append(f"<p>{_ways(N, p + '.m', t)} {' '.join(extra)}</p>")
    out.append(f'<p class="ins">{verdict_html(b, N)}</p>')
    out.append(_pred_html(b, N))
    out.append('<h4 class="lab">What your in-zone shots did differently</h4>'
               f'<p class="ins">{differently_html(b, N)}</p>')
    if t["judged"]:
        out.append(contrast_table(b, N))
    if p + ".sd_depth" in N:
        out.append(f'<p class="soft tw">A landing&rsquo;s uncertainty here, median of one SD: {n(N, p + ".sd_side")} '
                   f'across and {n(N, p + ".sd_depth")} along {tag(N[p + ".sd_depth"]["label"])}. In or out of the '
                   f'zone is called only beyond {n(N, "k_sd")} SDs of an edge.</p>')
    out.append("</div></div>")
    return "".join(out)


def _head(rep: dict[str, Any], N: N_) -> list[str]:
    plan: Plan = rep["plan"]
    title = rep["session"] or "Groundstroke target practice"
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>Ghost tennis groundstrokes: {e(title)}</title>",
           f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>",
           '<header class="head"><div>',
           '<div class="lab">Ghost &middot; tennis &middot; groundstroke target practice &middot; report</div>',
           f"<h1>{e(title)}</h1></div>",
           f'<div class="meta"><span class="lab">{e(plan.hand)}-handed</span>'
           f'<span class="lab">{n(N, "n.wearer")} of your shots {tag("COUNT")}</span>{tag(rep["data_label"])}</div>'
           "</header>"]
    if rep["mock"]:
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: no number here '
                   "measures a real player. The shots, their landings and their uncertainties were drawn by "
                   "groundtarget/mock.py in rallytrack&rsquo;s row format, and the difference between in-zone shots "
                   "and misses was planted.</div>")
    return out


def _session_html(rep: dict[str, Any], N: N_) -> str:
    s = (f"rallytrack gave {n(N, 'n.rows')} shots: {n(N, 'n.wearer')} yours (the watch felt the hit), "
         f"{n(N, 'n.other')} the other player&rsquo;s and {n(N, 'n.unknown')} it could give to nobody "
         f"{tag('COUNT')}. Only yours are judged.")
    if N["n.no_block"]["value"]:
        s += (f" {n(N, 'n.no_block')} of yours came from clips no block names ({e(', '.join(rep['no_block_clips']))})"
              " and are left out.")
    return f'<section><h2>The session</h2><p>{s}</p></section>'


def _foot(rep: dict[str, Any], N: N_) -> list[str]:
    return ['<section class="soft tw"><h2>How it is judged</h2><p>Each shot&rsquo;s landing comes from '
            "rallytrack&rsquo;s JSON, turned to face you (side from the centre line, depth beyond the net). It is in "
            f"the zone when it is more than {n(N, 'k_sd')} of its own SDs inside every edge, a miss when it is that "
            "far outside one, and otherwise too close to call, which is never counted in. Rows rallytrack labels "
            "PREDICTED are judged the same way and counted apart. The share&rsquo;s interval is Wilson&rsquo;s. "
            "What the in-zone shots did differently uses rallytrack&rsquo;s fields only (times of the hit and the "
            "bounce, and where the incoming ball bounced), and a gap is said only when both groups reach the shot "
            f"gate: {n(N, 'gate.k')} over d squared shots each, and at least {n(N, 'gate.min')}. Measures are not "
            "corrected for being several, so a gap is a lead, not a cause. The stroke is what you said you would "
            "hit in the block; rallytrack does not see forehand or backhand.</p></section>",
            "<footer>",
            f'<p class="lab legend">{tag("MEASURED")} by rallytrack&rsquo;s code {tag("PREDICTED")} placed by sound '
            f'or a flight model {tag("ASSUMED")} a setting, never measured {tag("MOCK")} made-up {tag("COUNT")} a '
            "count</p>",
            "<p>Report only: nothing here changes Ghost&rsquo;s coaching. Sentences tagged as Ghost&rsquo;s coaching "
            "text read the numbers beside them for you; every number comes from the code.</p></footer>",
            "</main></body></html>"]


def page(rep: dict[str, Any]) -> str:
    """The whole page; PageError when any numeral on it has no ledger entry (nothing is written then)."""
    N = rep["numbers"]
    parts = _head(rep, N)
    parts.append(_session_html(rep, N))
    parts.append('<section><h2>Target practice <span class="key"><span class="k-ghost">cyan: your target zone</span>'
                 '<span class="k-you">dot: where a shot landed (hollow: too close to call)</span>'
                 '<span class="k-pred">diamond: PREDICTED, counted apart</span></span></h2>')
    parts += [block_html(b, N) for b in rep["blocks"]]
    parts.append("</section>")
    parts += _foot(rep, N)
    text = "\n".join(parts)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    return text


def as_json(rep: dict[str, Any]) -> dict[str, Any]:
    """The report's numbers and verdicts (no objects), stamped report only."""
    blocks = []
    for b in rep["blocks"]:
        js = b["judged"]
        blocks.append({"key": b["key"], "block": b["block"], "target": b["zone"].as_yaml(),
                       "measured": {k: v for k, v in b["m"].items()}, "predicted": {k: v for k, v in b["p"].items()},
                       "contrast": b["c"]["rows"],
                       "shots": [{"shot_id": s.shot_id, "pool": s.pool, "zone": js[s.shot_id].zone,
                                  "directions": js[s.shot_id].directions, "side_m": js[s.shot_id].side_m,
                                  "depth_m": js[s.shot_id].depth_m, "label": s.row.get("label"),
                                  "why_predicted": s.row.get("why_predicted") or "", "measures": s.measures}
                                 for s in b["shots"]]})
    return {"kind": "ground_target_practice", "report_only": True, "label": rep["label"], "mock": rep["mock"],
            "hand": rep["plan"].hand, "blocks": blocks, "numbers": rep["numbers"], "source": rep["source"]}


__all__ = ["COACH_TAG", "PageError", "analyse", "as_json", "page", "scatter_svg"]
