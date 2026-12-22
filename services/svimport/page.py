"""The insights as one self-contained HTML page, in the equipment lab's look. Owner: aryan.

report.page's CSS and fonts inlined, inline SVG, no external request. Pure black; orange #FF8A3D is what the
player did (one dot per shot), cyan #5BE7F0 the target: the court area a shot had to land in, and the in shots'
mean speed (the speed the shots that went in were hit at). Every number on the page is a ledger entry's shown text
with its label beside it, and report.check's number check runs on the page before anything is written (page()
raises when a numeral has no ledger entry). The numbers are SwingVision's (IMPORTED), never Ghost's measurement.
"""

from __future__ import annotations

import html
import math
from typing import Any

import numpy as np

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from svimport import court

YOU, GHOST = "#FF8A3D", "#5BE7F0"
COACH_TAG = "Ghost's coaching text"
e = html.escape
SOURCES = {"RALLY": "rally-ai, a public reader of real exports", "SIGHT": "SwingVisionSight, a public reader of a "
           "real export", "ASSUMED": "ASSUMED, seen in no public source"}


class PageError(ValueError):
    """A page with a number the ledger does not hold (never written)."""


def n(N: dict[str, dict[str, Any]], key: str, with_tag: bool = False) -> str:
    if key not in N:
        return '<span class="soft">none</span>'
    ent = N[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


def ctag() -> str:
    return f'<span class="tag">[ {e(COACH_TAG)} ]</span>'


def _court_svg(rows: list[dict[str, Any]], serve: bool, label: str) -> str:
    """The far half of the court, top view from the hitter's end, a dot per landing (hitter frame)."""
    x0, x1 = -court.DOUBLES_WIDTH_M / 2 - 0.6, court.DOUBLES_WIDTH_M / 2 + 0.6
    y0, y1 = court.NET_Y_M - 0.4, court.LENGTH_M + 2.2
    W = 250.0
    s = W / (x1 - x0)
    H = (y1 - y0) * s

    def P(x: float, y: float) -> tuple[float, float]:
        return (x - x0) * s, (y1 - min(max(y, y0), y1)) * s

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{e(label)}">']
    xs, xd = court.SINGLES_WIDTH_M / 2, court.DOUBLES_WIDTH_M / 2
    ys = court.NET_Y_M + court.SERVICE_FROM_NET_M
    lines = [(-xd, court.NET_Y_M, xd, court.NET_Y_M), (-xd, court.LENGTH_M, xd, court.LENGTH_M),
             (-xd, court.NET_Y_M, -xd, court.LENGTH_M), (xd, court.NET_Y_M, xd, court.LENGTH_M),
             (-xs, court.NET_Y_M, -xs, court.LENGTH_M), (xs, court.NET_Y_M, xs, court.LENGTH_M),
             (-xs, ys, xs, ys), (0, court.NET_Y_M, 0, ys)]
    for a, b, c, d in lines:
        (p, q), (r, t) = P(a, b), P(c, d)
        out.append(f'<line x1="{p:.1f}" y1="{q:.1f}" x2="{r:.1f}" y2="{t:.1f}" stroke="#4a4a4a" stroke-width="0.8"/>')
    if serve:
        (p, q), (r, t) = P(-xs, ys), P(xs, court.NET_Y_M)
    else:
        (p, q), (r, t) = P(-xs, court.LENGTH_M), P(xs, court.NET_Y_M)
    out.append(f'<rect x="{p:.1f}" y="{q:.1f}" width="{r - p:.1f}" height="{t - q:.1f}" fill="{GHOST}" '
               f'fill-opacity="0.05" stroke="{GHOST}" stroke-width="1" stroke-dasharray="3 2"/>')
    nx, ny = P(0, court.NET_Y_M)
    out.append(f'<text x="{W - 4:.0f}" y="{ny - 3:.1f}" fill="#9a9a9a" font-size="8" text-anchor="end" '
               'font-family="DM Mono, monospace">net</text>')
    for r_ in rows:
        x, y = r_.get("landing_x_m"), r_.get("landing_y_m")
        if x is None or y is None:
            continue
        p, q = P(float(x), float(y))
        if r_.get("in_out") == "in":
            out.append(f'<circle cx="{p:.1f}" cy="{q:.1f}" r="2" fill="{YOU}" fill-opacity="0.7"/>')
        else:
            out.append(f'<circle cx="{p:.1f}" cy="{q:.1f}" r="2.3" fill="none" stroke="{YOU}" stroke-width="0.9"/>')
    out.append("</svg>")
    return "".join(out)


def _strip_svg(g: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    key = g["key"]
    allv = g["in"] + g["out"]
    lo, hi = N[f"chart.{key}.lo"]["value"], N[f"chart.{key}.hi"]["value"]
    span = (hi - lo) or 1.0
    W, left, right, rh, top = 520.0, 96.0, 14.0, 24.0, 6.0
    H = top + 2 * rh + 22

    def X(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / span * (W - left - right)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{e(g["words"])}: speed of the shots in '
           'and of the misses">']
    rng = np.random.default_rng(len(allv))
    for r, (name, vals) in enumerate((("went in", g["in"]), ("missed", g["out"]))):
        y = top + rh * r + rh / 2
        out.append(f'<text x="6" y="{y + 3:.1f}" fill="#d8d8d8" font-size="9" font-family="DM Mono, monospace">'
                   f"{name}</text>")
        out.append(f'<line x1="{left:.0f}" x2="{W - right:.0f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#262626" '
                   'stroke-width="0.6"/>')
        for v in vals:
            jy = y + float(rng.uniform(-6.5, 6.5))
            if r == 0:
                out.append(f'<circle cx="{X(v):.1f}" cy="{jy:.1f}" r="1.8" fill="{YOU}" fill-opacity="0.55"/>')
            else:
                out.append(f'<circle cx="{X(v):.1f}" cy="{jy:.1f}" r="2" fill="none" stroke="{YOU}" '
                           'stroke-width="0.8"/>')
        if len(vals) >= 2:
            m = float(np.mean(vals))
            colour = GHOST if r == 0 else "#ffffff"
            out.append(f'<line x1="{X(m):.1f}" x2="{X(m):.1f}" y1="{y - 9:.1f}" y2="{y + 9:.1f}" stroke="{colour}" '
                       'stroke-width="2"/>')
    ya = top + 2 * rh + 4
    out.append(f'<line x1="{left:.0f}" x2="{W - right:.0f}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="#555" '
               'stroke-width="0.6"/>')
    out.append(f'<text x="{left:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" font-family="DM Mono, '
               f'monospace">{e(N[f"chart.{key}.lo"]["shown"])}</text>')
    out.append(f'<text x="{W - right:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" text-anchor="end" '
               f'font-family="DM Mono, monospace">{e(N[f"chart.{key}.hi"]["shown"])}</text>')
    out.append(f'<text x="{(left + W - right) / 2:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" '
               'text-anchor="middle" font-family="DM Mono, monospace">speed, as SwingVision measured it</text>')
    out.append("</svg>")
    return "".join(out)


def chart_axes(res: dict[str, Any]) -> None:
    """The strip charts' axis ends, from the speeds plotted, into the ledger."""
    L = res["ledger"]
    for g in res.get("in_vs_out") or []:
        allv = [v for v in g["in"] + g["out"] if math.isfinite(v)]
        if not allv:
            continue
        lo, hi = min(allv), max(allv)
        pad = 0.04 * (hi - lo or 1.0)
        L.add(f"chart.{g['key']}.lo", lo - pad, "m/s", L.data_label(), "the chart's left end, from the shots plotted")
        L.add(f"chart.{g['key']}.hi", hi + pad, "m/s", L.data_label(), "the chart's right end, from the shots plotted")


def _stroke_table(res: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    out = ['<section><h2>Your shots, stroke by stroke</h2><table class="eq"><thead><tr><th class="lab">Stroke</th>'
           '<th class="lab r">Shots</th><th class="lab r">In <span class="n">(' + n(N, "ci") + ')</span></th>'
           '<th class="lab r">Depth beyond the net</th><th class="lab r">Depth SD</th>'
           '<th class="lab r">Across SD</th><th class="lab r">Median speed</th></tr></thead><tbody>']
    for st in res["strokes"]:
        k = f"stroke.{st['stroke']}"
        rate = (f'{n(N, k + ".rate")}<span class="iv">{n(N, k + ".rate_lo")} to {n(N, k + ".rate_hi")}</span>'
                if k + ".rate" in N else '<span class="soft">no calls</span>')
        small = ' <span class="soft">too few to compare</span>' if st["small"] else ""
        out.append(f'<tr><td>{e(st["stroke"])}{small}</td><td class="r">{n(N, k + ".n")}</td><td class="r">{rate}</td>'
                   f'<td class="r">{n(N, k + ".depth_med")}</td><td class="r">{n(N, k + ".depth_sd")}</td>'
                   f'<td class="r">{n(N, k + ".side_sd")}</td><td class="r">{n(N, k + ".speed_med")}</td></tr>')
    out.append("</tbody></table>")
    out.append('<p class="soft">In: SwingVision&rsquo;s own call, in out of in, out and net, with its Wilson interval. '
               "Depth: where the bounce landed beyond the net, as if hit from your own baseline; across: from the "
               "middle (serves: from the centre line towards the sideline). All from SwingVision&rsquo;s numbers, "
               f"turned into Ghost&rsquo;s court frame. A stroke with fewer than {n(N, 'gate.small')} is described but "
               "never compared.</p></section>")
    return "\n".join(out)


def _points_section(res: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    P = res.get("points")
    if not P:
        return ('<section><h2>Points won and lost</h2><p class="soft">Not in this export: SwingVision fills its Points '
                "sheet only with Pro, so there are no point outcomes and no pressure points to read. Ghost does not "
                "guess who won a point from the shots.</p></section>")
    rows = [("All points", "pts.all"), ("On your serve", "pts.serve"), ("On return", "pts.return"),
            ("Your break points", "pts.bp_for"), ("Break points against you", "pts.bp_against"),
            ("Deuce points", "pts.deuce"), ("Your set points", "pts.sp_for"),
            ("Set points against you", "pts.sp_against"),
            ("Pressure points", "pts.pressure"), ("All other points", "pts.calm")]
    out = ['<section><h2>Points won and lost</h2><table class="eq"><thead><tr><th class="lab">Points</th>'
           '<th class="lab r">Played</th><th class="lab r">You won</th><th class="lab r">Share</th></tr></thead>'
           "<tbody>"]
    for name, k in rows:
        if k + ".n" not in N:
            out.append(f'<tr><td>{e(name)}</td><td colspan="3" class="soft">none in this match</td></tr>')
            continue
        out.append(f'<tr><td>{e(name)}</td><td class="r">{n(N, k + ".n")}</td><td class="r">{n(N, k + ".won")}</td>'
                   f'<td class="r">{n(N, k + ".rate")}</td></tr>')
    out.append("</tbody></table>")
    out.append('<p class="soft">The score before each point is rebuilt by code from the Points sheet&rsquo;s winners, '
               "in order (tiebreak at six games all). Pressure points: break points, deuce points and set points. "
               "SwingVision&rsquo;s point outcomes come from its own AI and can be wrong.</p></section>")
    return "\n".join(out)


def _provenance(meta: dict[str, Any]) -> str:
    items = []
    for table in ("shots", "points"):
        for f, v in (meta.get("columns") or {}).get(table, {}).items():
            srcs = [SOURCES.get(t, t) for t in str(v["source"]).split() if t in SOURCES] or [str(v["source"])]
            items.append(f"<li><strong>{e(v['header'])}</strong> <span class=\"soft\">({e(table)}: {e(f)})</span>: "
                         f"{e('; '.join(srcs))}</li>")
    ign = meta.get("ignored_columns") or []
    if ign:
        items.append(f"<li>Read past: {e(', '.join(ign))}</li>")
    return ('<section><h2>Where each column came from</h2><ul class="rows cols">' + "".join(items) + "</ul>"
            '<p class="soft">SwingVision does not publish its export&rsquo;s layout. The column names are those public '
            "readers of real exports use (docs/frontier/SVIMPORT.md has the links); the court frame is the one seen "
            "in one real export, so it is ASSUMED until a real file is checked against a measured court.</p></section>")


CSS = """
.t-IMPORTED{color:#FF8A3D}.t-IMPORTED-MOCK{color:#E8B84A}
table.eq{font-size:7.8pt}table.eq td{padding:.8mm 2mm .8mm 0}table.eq .iv{display:block;font-size:6.8pt;
  color:#8a8a8a}table.eq .iv .num{color:#a8a8a8}
.find li{padding:1.3mm 0}.find .k{font-family:'DM Mono',ui-monospace,monospace;font-size:6.8pt;letter-spacing:.1em;
  text-transform:uppercase;margin-right:2mm}.find .k-called{color:#5BE7F0}.find .k-not_yet{color:#b9b9b9}
.find .k-described,.find .k-small,.find .k-absent{color:#8a8a8a}
.courts{display:grid;grid-template-columns:1fr 1fr;gap:6mm}.courts figure{margin:0}
.courts figcaption{font-family:'DM Mono',ui-monospace,monospace;font-size:7.2pt;color:#b9b9b9;margin-top:1mm}
.ivo figure{margin:1mm 0 0}.cols{columns:2;column-gap:6mm;font-size:7.6pt}.cols li{break-inside:avoid}
.k-tick{color:#d8d8d8}.k-hollow::before{border-top-style:dotted!important}
@media (max-width:640px){.courts{grid-template-columns:1fr}.cols{columns:1}table.eq{font-size:7pt}
  .p1 .head{grid-template-columns:1fr}.p1 .head .lab{white-space:normal}.p1 .meta{justify-content:flex-start}}
"""


def page(res: dict[str, Any], meta: dict[str, Any], shots: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """(the page, its ledger as JSON); PageError when a numeral on the page has no ledger entry."""
    chart_axes(res)
    N = res["ledger"].as_json()
    dl = res["ledger"].data_label()
    mine = [s for s in shots if s.get("hitter") == "player"]
    out: list[str] = []
    w = out.append
    w("<!DOCTYPE html>")
    w('<html lang="en-GB"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width, initial-scale=1">')
    w("<title>Ghost on top of your SwingVision export</title>")
    w(f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>")
    w('<div class="sheet p1">')
    w('<header class="head"><div>')
    w('<div class="lab">Ghost &middot; tennis &middot; your SwingVision export</div>')
    w("<h1>What your own shot data says</h1></div>")
    w(f'<div class="meta"><span class="lab">{n(N, "mine.shots")} of yours, {n(N, "all.shots")} in all</span>'
      f"{tag(dl)}</div></header>")
    if meta.get("mock"):
        w('<div class="mock" role="note"><strong>[ MOCK ]</strong> A made-up export from python -m svimport mock: no '
          "number here is a real player, a real match or SwingVision&rsquo;s own data.</div>")
    w('<p class="soft">Every number below is SwingVision&rsquo;s, read from your export and only converted in unit or '
      f"court frame: {tag(dl)}, never Ghost&rsquo;s own measurement. Ghost adds the grouping, the comparisons and the "
      f"rule for when a gap is big enough to call: both groups need at least {n(N, 'gate.k')} / d&sup2; shots, for "
      "the gap d seen.</p>")
    w('<section><h2>What Ghost reads in it</h2><ul class="rows find">')
    words = {"called": "called", "not_yet": "not yet", "described": "described", "small": "too few",
             "absent": "not in the export"}
    for f in res["findings"]:
        w(f'<li><span class="k k-{e(f["kind"])}">{e(words[f["kind"]])}</span>{e(f["text"])} {ctag()}</li>')
    w("</ul></section>")
    serves = [s for s in mine if s.get("stroke") == "serve"]
    ground = [s for s in mine if s.get("stroke") in ("forehand", "backhand")]
    w('<section><h2>Where your shots landed</h2><div class="courts">')
    w(f'<figure>{_court_svg(serves, True, "your serves: a dot per bounce")}<figcaption>Serves, both boxes {tag(dl)}'
      "</figcaption></figure>")
    w(f'<figure>{_court_svg(ground, False, "your forehands and backhands: a dot per bounce")}<figcaption>Forehands '
      f"and backhands {tag(dl)}</figcaption></figure></div>")
    w('<p class="key"><span class="k-you">dot: one shot that went in</span><span class="k-you k-hollow">ring: one '
      'that SwingVision called out</span><span class="k-ghost">cyan: where it had to land</span></p>'
      '<p class="soft">Seen from your own baseline: a shot hit from the far end is turned round, so every bounce '
      "is on the far side of the net.</p></section>")
    for g in res.get("in_vs_out") or []:
        if f"chart.{g['key']}.lo" not in N:
            continue
        w(f'<section class="ivo"><h2>{e(g["words"])}: what your in shots did differently</h2>'
          f"<figure>{_strip_svg(g, N)}</figure>"
          '<p class="key"><span class="k-you">dot: one shot</span><span class="k-ghost">cyan tick: the mean '
          'speed of the ones that went in</span><span class="k-tick">white tick: the misses&rsquo; mean</span></p>'
          "</section>")
    w(_stroke_table(res, N))
    w(_points_section(res, N))
    w('<section><h2>What this does not say</h2><ul class="rows">'
      "<li><strong>Why</strong>: a finding says what went with what in this export, never what caused it.</li>"
      "<li><strong>Your swing</strong>: SwingVision&rsquo;s export has no body or racket motion. Ghost&rsquo;s own "
      "capture (the slow-motion phone and the watch) measures that, labelled MEASURED; this page never is.</li>"
      "<li><strong>SwingVision&rsquo;s accuracy</strong>: its speeds, spins, bounces, calls and labels are its own "
      "AI&rsquo;s. Ghost has not checked them against a measured ball.</li></ul></section>")
    w(_provenance(meta))
    w("<footer>")
    w(f"<p>Read from {e(str(meta.get('file', '')))}, SHA-256 {e(str(meta.get('sha256', ''))[:12])}, for "
      f"{e(str(meta.get('player_id', '')))}. The gate&rsquo;s constant {n(N, 'gate.k')} is the fix "
      f"policy&rsquo;s ({n(N, 'gate.power')} power at {n(N, 'gate.alpha')} two-sided); a group under "
      f"{n(N, 'gate.small')} is never compared, for the smallest gap worth calling, {n(N, 'gate.min_d', True)}.</p>")
    w(f'<p class="lab legend">{tag("IMPORTED")} SwingVision&rsquo;s number, from your export {tag("ASSUMED")} set, '
      f'never measured {tag("MOCK")} made-up {tag("COUNT")} a count</p>')
    w("<p>Report only: nothing here changes Ghost&rsquo;s coaching.</p></footer>")
    w("</div></main></body></html>")
    text = "\n".join(out)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    return text, N


__all__ = ["COACH_TAG", "PageError", "page"]
