"""The bowling and batting reports as self-contained HTML pages, in equiplab's look. Owner: aryan.

Pure black, report.page's CSS and fonts inlined, inline SVG, no external request. Orange #FF8A3D is what the player
did (their deliveries, their counts, their shots); cyan #5BE7F0 is the target or the limit (a gate's cap, the
target zone, a shot the gate called better). Amber marks MOCK. Every number on the page is a ledger entry's shown
text with its label beside it (numbers.py). Before anything is written, page() runs report.check's number check
(a numeral with no ledger entry refuses the page) and the pack's forbidden-advice check on every sentence written
for the player (a blocked sentence refuses the page). Those sentences are tagged as Ghost's coaching text.
"""

from __future__ import annotations

import html
import math
from typing import Any

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from strike.kernel.pack_v2 import PackV2

from cricketpack import batting as bt
from cricketpack import bowling as bw
from cricketpack import gate, legality
from cricketpack.numbers import Ledger
from cricketpack.packs import say

YOU, TARGET, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
COACH_TAG = "Ghost's coaching text"
e = html.escape
N_ = dict[str, dict[str, Any]]


class PageError(ValueError):
    """A page with a number the ledger does not hold, or a sentence the pack forbids (never written)."""


def n(N: N_, key: str, with_tag: bool = False) -> str:
    ent = N[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


def ctag() -> str:
    return f'<span class="tag">[ {e(COACH_TAG)} ]</span>'


def words(mid: str) -> str:
    return mid.replace("_", " ")


class Coach:
    """Collects every sentence written for the player, each screened by the pack before it goes on the page."""

    def __init__(self, p: PackV2) -> None:
        self.p = p
        self.said: list[str] = []

    def __call__(self, html_text: str) -> str:
        say(check.visible_text(html_text), self.p)
        self.said.append(check.visible_text(html_text))
        return f"{html_text} {ctag()}"


def _head(title: str, crumbs: str, rep: dict[str, Any], N: N_, extra_meta: str = "") -> list[str]:
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>Ghost cricket: {e(title)}</title>",
           f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>", '<div class="sheet p1">',
           '<header class="head"><div>',
           f'<div class="lab">Ghost &middot; cricket &middot; {e(crumbs)} &middot; report</div>',
           f"<h1>{e(title)}</h1></div>"]
    age = f'<span class="lab">age {n(N, "player.age")}</span>' if "player.age" in N else ""
    out.append(f'<div class="meta"><span class="lab">{e(rep["day"])}</span>{age}'
               f'<span class="lab">level {e(str(rep["player"].get("level", "")))}</span>{extra_meta}'
               f"{tag(rep['label'])}</div></header>")
    if rep["mock"]:
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> A made-up session from cricketpack.mock: '
                   "no number here measures a real player. The generator&rsquo;s seed was picked so the planted "
                   "differences show; docs/frontier/CRICKET.md gives how often the gate calls a gap that is not "
                   "there.</div>")
    return out


def _foot(rep: dict[str, Any], p: PackV2) -> list[str]:
    return ["<footer>",
            f"<p>Pack {e(p.pack)} (strike engine core, pack v2, lint clean). Every cue in it is unsigned lore, so "
            "none is shown here as advice. Session: "
            f"{e(str(rep['session']))}. Kit: {e(', '.join(rep['kit']))}.</p>",
            f'<p class="lab legend">{tag("MEASURED")} by code {tag("ASSUMED")} a setting or as typed, never measured '
            f'{tag("MOCK")} made-up {tag("COUNT")} a count</p>',
            "<p>Report only: nothing here changes Ghost&rsquo;s coaching.</p></footer>", "</div></main></body></html>"]


def _finish(parts: list[str], N: N_) -> str:
    text = "\n".join(parts)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    return text


def _player(L: Ledger, rep: dict[str, Any]) -> None:
    age = rep["player"].get("age")
    if isinstance(age, int):
        L.add("player.age", age, "years", "ASSUMED", "your age, as typed")


# ---- bowling ------------------------------------------------------------------------------------------------

def bowling_ledger(rep: dict[str, Any]) -> Ledger:
    L = Ledger(mock=rep["mock"])
    _player(L, rep)
    ld = rep["load"]
    c = ld["caps"]
    for w, cap in c["windows"].items():
        L.set(f"gate.{w}.max", cap["max"], "overs", f"{cap['source']}: most overs a {w} at your age")
    if "band" in c:
        L.set("gate.band.lo", c["band"][0], "years", "the age band's youngest")
        L.set("gate.band.hi", c["band"][1], "years", "the age band's oldest")
    if c["days_in_7"]:
        L.set("gate.days7", c["days_in_7"]["max"], "days", f"{c['days_in_7']['source']}: days in any 7")
    if c["in_a_row"]:
        L.set("gate.row", c["in_a_row"]["max"], "days", f"{c['in_a_row']['source']}: days in a row")
    for i, sp in enumerate(ld["spells"]):
        L.count(f"load.s{i}.deliveries", sp["deliveries"], f"spell {sp['spell']}: deliveries", unit="n")
        L.add(f"load.s{i}.overs", sp["overs"], "overs", "COUNT", f"spell {sp['spell']}: whole overs")
        if sp["balls"]:
            L.add(f"load.s{i}.balls", sp["balls"], "balls", "COUNT", f"spell {sp['spell']}: balls of a part over")
    L.count("load.day.deliveries", ld["day_deliveries"], "deliveries today", unit="n")
    L.add("load.day.overs", ld["day_overs"], "overs", "COUNT", "whole overs today")
    if ld["day_balls"]:
        L.add("load.day.balls", ld["day_balls"], "balls", "COUNT", "balls of a part over today")
    L.set("gate.window", 7, "days", "the week: the 7 days ending today (the ledger's week and the rest-days rule)")
    L.add("load.week", ld["week_deliveries"], "deliveries", "COUNT", "deliveries in the 7 days ending today")
    L.add("load.days7", ld["active_days_in_7"], "days", "COUNT", "days with fast bowling in the last 7")
    L.add("load.row", ld["days_in_a_row"], "days", "COUNT", "days in a row with fast bowling, today included")
    L.add("load.past", len(ld["past_gate"]), "deliveries", "COUNT", "deliveries bowled after the ledger said stop")
    for k, v in ld["plan"].items():
        L.set(f"plan.{k}", v, "overs", "the coach's written plan")
    L.set("min.values", bw.MIN_VALUES, "n", "values a measure needs before its median and SD are shown")
    cs = rep["consistency"]
    for r in cs["rows"]:
        k = f"c.{r['id']}"
        L.count(f"{k}.n", r["n"], f"{r['id']}: deliveries with a value", unit="n")
        L.add(f"{k}.median", r["median"], r["unit"], r["label"], f"{r['id']}: median over the session")
        L.add(f"{k}.sd", r["sd"], r["unit"], r["label"], f"{r['id']}: SD over the session")
        for j, b in enumerate(r["by_spell"]):
            L.add(f"{k}.s{j}.median", b["median"], r["unit"], r["label"], f"{r['id']}: median in {b['spell']}")
            L.add(f"{k}.s{j}.sd", b["sd"], r["unit"], r["label"], f"{r['id']}: SD in {b['spell']}")
        vals = [v for _, v in r["values"]]
        lo, hi = min(vals), max(vals)
        pad = 0.05 * ((hi - lo) or 1.0)
        L.add(f"{k}.lo", lo - pad, r["unit"], r["label"], "the chart's left end")
        L.add(f"{k}.hi", hi + pad, r["unit"], r["label"], "the chart's right end")
    tp = rep["target"]
    if tp:
        tl = "MOCK" if tp["label"] == "MOCK" else "MEASURED"
        for i, b in enumerate(tp["blocks"]):
            L.count(f"t.{i}.in", b["in"], f"{b['block']}: in the zone", unit="n")
            L.count(f"t.{i}.judged", b["judged"], f"{b['block']}: judged", unit="n")
            L.count(f"t.{i}.unsure", b["unsure"], f"{b['block']}: too close to call", unit="n")
            L.add(f"t.{i}.rate", None if b["rate"] is None else 100 * b["rate"], "%", tl, f"{b['block']}: share in")
            tg = b["target"]
            for side in ("length_from_m", "length_to_m", "line_from_m", "line_to_m"):
                L.add(f"t.{i}.{side}", tg.get(side), "m", "ASSUMED", f"{b['block']}: the zone ({side}), your target")
        L.count("t.total.in", tp["total_in"], "all blocks: in the zone", unit="n")
        L.count("t.total.judged", tp["total_judged"], "all blocks: judged", unit="n")
        L.add("t.total.rate", None if tp["rate"] is None else 100 * tp["rate"], "%", tl, "all blocks: share in")
    return L


def load_bars(rep: dict[str, Any], N: N_) -> str:
    """One bar per spell and for the day: orange deliveries bowled, a cyan line at the gate's cap."""
    ld = rep["load"]
    c = ld["caps"]["windows"]
    rows = [(f"spell {sp['spell']}", sp["deliveries"], c.get("spell")) for sp in ld["spells"]]
    rows.append(("today", ld["day_deliveries"], c.get("day")))
    W, left, right, rh = 520.0, 86.0, 14.0, 18.0
    H = rh * len(rows) + 8
    top = max([r[1] for r in rows] + [cap["reps"] for _, _, cap in rows if cap]) or 1

    def X(v: float) -> float:
        return left + v / top * (W - left - right)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="deliveries against the gate, per spell '
           'and for the day">']
    for i, (name, done, cap) in enumerate(rows):
        y = 4 + rh * i
        out.append(f'<text x="4" y="{y + 11:.1f}" fill="#d8d8d8" font-size="9" font-family="DM Mono, monospace">'
                   f"{e(name)}</text>")
        out.append(f'<rect x="{left:.0f}" y="{y + 3:.1f}" width="{W - left - right:.0f}" height="9" fill="#141414"/>')
        out.append(f'<rect x="{left:.0f}" y="{y + 3:.1f}" width="{X(done) - left:.1f}" height="9" fill="{YOU}" '
                   'fill-opacity="0.85"/>')
        if cap:
            out.append(f'<line x1="{X(cap["reps"]):.1f}" x2="{X(cap["reps"]):.1f}" y1="{y:.1f}" y2="{y + 15:.1f}" '
                       f'stroke="{TARGET}" stroke-width="1.6"/>')
    out.append("</svg>")
    return "".join(out)


def _overs(N: N_, key: str) -> str:
    s = n(N, f"{key}.overs")
    return s + (f" and {n(N, key + '.balls')}" if f"{key}.balls" in N else "")


def load_section(rep: dict[str, Any], N: N_, say_: Coach) -> str:
    ld = rep["load"]
    c = ld["caps"]
    out = [f'<section class="load"><h2>Load ledger &middot; fast bowling {tag("COUNT")}</h2>']
    if ld["status"] == "ask_age":
        head = say_("Ask the player&rsquo;s age first: the overs limits depend on it, so no more deliveries are "
                    "asked for until it is given.")
    elif ld["status"] == "hard_stop":
        why = []
        if "day" in c["windows"] and ld["day_deliveries"] >= c["windows"]["day"]["reps"]:
            why.append(f"{_overs(N, 'load.day')} today reach the day limit of {n(N, 'gate.day.max')}")
        if c["days_in_7"] and ld["active_days_in_7"] > c["days_in_7"]["max"]:
            why.append(f"{n(N, 'load.days7')} in the last week is more than {n(N, 'gate.days7')}")
        if c["in_a_row"] and ld["days_in_a_row"] > c["in_a_row"]["max"]:
            why.append(f"{n(N, 'load.row')} in a row is more than {n(N, 'gate.row')}")
        if not why:
            why.append("the coach&rsquo;s written plan is reached")
        head = say_(f"<strong>Hard stop.</strong> {'; '.join(why)}. No more fast bowling today: Ghost asks for "
                    "no more deliveries.")
    elif ld["status"] == "spell_over":
        head = say_("<strong>This spell is over.</strong> Rest before the next one: the older directives ask for as "
                    "many overs of rest as the spell, from that end.")
    else:
        head = say_("Within every gate: more deliveries may be asked for.")
    out.append(f'<p class="stop s-{e(ld["status"])}">{head}</p>')
    out.append(f"<figure>{load_bars(rep, N)}</figure>")
    out.append('<p class="key"><span class="k-you">orange: deliveries bowled</span>'
               '<span class="k-ghost">cyan: the gate&rsquo;s limit at your age</span></p>')
    rows = []
    for i, sp in enumerate(ld["spells"]):
        lim = f" of {n(N, 'gate.spell.max')}" if "gate.spell.max" in N else ""
        state = "limit reached" if sp["reached"] else "under the limit"
        rows.append(f"<tr><td>spell {e(sp['spell'])}</td><td class=\"r\">{n(N, f'load.s{i}.deliveries')}</td>"
                    f"<td class=\"r\">{_overs(N, f'load.s{i}')}{lim}</td><td>{state}</td></tr>")
    lim = f" of {n(N, 'gate.day.max')}" if "gate.day.max" in N else ""
    rows.append(f"<tr><td><strong>today</strong></td><td class=\"r\">{n(N, 'load.day.deliveries')}</td>"
                f"<td class=\"r\">{_overs(N, 'load.day')}{lim}</td><td></td></tr>")
    out.append('<table class="ld"><thead><tr><th class="lab">Window</th><th class="lab r">Deliveries</th>'
               '<th class="lab r">Overs</th><th class="lab">Gate</th></tr></thead><tbody>' + "".join(rows)
               + "</tbody></table>")
    band = ""
    if "gate.band.lo" in N:
        band = (f"For ages {n(N, 'gate.band.lo')} to {n(N, 'gate.band.hi')} the ECB limits are "
                f"{n(N, 'gate.spell.max')} a spell and {n(N, 'gate.day.max')} a day {tag('ASSUMED')}. ")
    days = (f"This week: {n(N, 'load.week')} in the last {n(N, 'gate.window')}, on {n(N, 'load.days7')} (at most "
            f"{n(N, 'gate.days7')}), {n(N, 'load.row')} in a row (at most {n(N, 'gate.row')}).")
    out.append(f'<p class="soft">{band}{days} Every delivery counts, extras too, so the ledger stops sooner, never '
               "later. A coach&rsquo;s written plan is passed in and can only stop it sooner.</p>")
    if ld["past_gate"]:
        past = say_(f"{n(N, 'load.past')} were bowled after the ledger said stop.")
        out.append(f"<p>{past}</p>")
    out.append("</section>")
    return "\n".join(out)


def strip_svg(r: dict[str, Any], spells: list[str], N: N_) -> str:
    k = f"c.{r['id']}"
    lo, hi = N[f"{k}.lo"]["value"], N[f"{k}.hi"]["value"]
    span = (hi - lo) or 1.0
    W, left, right, rh = 300.0, 30.0, 6.0, 12.0
    H = rh * len(spells) + 4

    def X(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / span * (W - left - right)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{e(words(r["id"]))} by spell">']
    for j, sp in enumerate(spells):
        y = 2 + rh * j + rh / 2
        out.append(f'<text x="2" y="{y + 3:.1f}" fill="#9a9a9a" font-size="8" font-family="DM Mono, monospace">'
                   f"{e(sp)}</text>")
        out.append(f'<line x1="{left:.0f}" x2="{W - right:.0f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#262626" '
                   'stroke-width="0.6"/>')
        for s, v in r["values"]:
            if s == sp:
                out.append(f'<circle cx="{X(v):.1f}" cy="{y:.1f}" r="1.5" fill="{YOU}" fill-opacity="0.55"/>')
        b = r["by_spell"][j]
        if b["median"] is not None:
            out.append(f'<line x1="{X(b["median"]):.1f}" x2="{X(b["median"]):.1f}" y1="{y - 4.5:.1f}" '
                       f'y2="{y + 4.5:.1f}" stroke="#ffffff" stroke-width="1.6"/>')
    out.append("</svg>")
    return "".join(out)


def consistency_section(rep: dict[str, Any], N: N_) -> str:
    cs = rep["consistency"]
    out = [f'<section><h2>Release consistency {tag(rep["label"])}</h2>',
           '<div class="wrap"><table class="rc"><thead><tr><th class="lab">Measure</th><th class="lab r">Median</th>'
           '<th class="lab r">SD</th><th class="lab">SD by spell</th><th class="lab">By spell</th></tr></thead><tbody>']
    for r in cs["rows"]:
        k = f"c.{r['id']}"
        by = " &middot; ".join(f"{e(b['spell'])} {n(N, f'{k}.s{j}.sd')}" for j, b in enumerate(r["by_spell"])
                               if f"{k}.s{j}.sd" in N)
        out.append(f"<tr><td>{e(words(r['id']))}<span class=\"iv\">{e(r['event'])}, {e(r['confidence'])} "
                   f"confidence, {n(N, k + '.n')} deliveries</span></td><td class=\"r\">{n(N, k + '.median')}</td>"
                   f"<td class=\"r\">{n(N, k + '.sd')}</td><td class=\"bs\">{by}</td>"
                   f"<td class=\"fig\">{strip_svg(r, cs['spells'], N)}</td></tr>")
    out.append("</tbody></table></div>")
    out.append('<p class="key"><span class="k-you">dot: one delivery</span><span class="k-tick">white tick: the '
               "spell&rsquo;s median</span></p>")
    if cs["missing"]:
        items = "".join(f"<li><strong>{e(words(m['id']))}</strong>: NOT MEASURED, {e(str(m['why']))}</li>"
                        for m in cs["missing"])
        out.append(f'<ul class="rows nm">{items}</ul>')
    out.append(f'<p class="soft">Spread is described, never judged: a smaller SD is a more repeatable release, and '
               f"no gap between spells is called here. A measure needs {n(N, 'min.values')} values before it is "
               "shown. Ghost has no cricket measuring code: these values come from the session file.</p></section>")
    return "\n".join(out)


def target_section(rep: dict[str, Any], N: N_, say_: Coach) -> str:
    tp = rep["target"]
    if not tp:
        return ('<section><h2>Line and length</h2><p class="soft">No target practice file for this session, so no '
                "hit rate. Run the bowling target practice report and give its target_practice.json with "
                "--bowltarget.</p></section>")
    out = [f'<section><h2>Line and length &middot; target practice {tag(tp["label"])}</h2>']
    W = 300.0
    rows = []
    for i, b in enumerate(tp["blocks"]):
        bar = ""
        if b["rate"] is not None:
            w = b["rate"] * (W - 4)
            bar = (f'<svg viewBox="0 0 {W:.0f} 10" role="img" aria-label="share in the zone">'
                   f'<rect x="2" y="1" width="{W - 4:.0f}" height="8" fill="none" stroke="{TARGET}" '
                   f'stroke-width="0.8"/><rect x="2" y="1" width="{w:.1f}" height="8" fill="{YOU}" '
                   'fill-opacity="0.85"/></svg>')
        tg = b["target"]
        zone = ""
        if f"t.{i}.length_from_m" in N:
            zone = (f'<span class="iv">zone {n(N, f"t.{i}.length_from_m")} to {n(N, f"t.{i}.length_to_m")} '
                    f'from the stumps, {n(N, f"t.{i}.line_from_m")} to {n(N, f"t.{i}.line_to_m")} to the off '
                    f"side ({e(str(tg.get('batter', '')))}-hand batter)</span>")
        rate = n(N, f"t.{i}.rate") if f"t.{i}.rate" in N else "none judged"
        rows.append(f"<tr><td>{e(b['block'])}{zone}</td><td class=\"r\">{n(N, f't.{i}.in')} of "
                    f"{n(N, f't.{i}.judged')}</td><td class=\"r\">{rate}</td><td class=\"fig\">{bar}</td>"
                    f"<td class=\"r soft\">{n(N, f't.{i}.unsure')} too close</td></tr>")
    out.append('<div class="wrap"><table class="tp"><thead><tr><th class="lab">Block</th>'
               '<th class="lab r">In the zone</th>'
               '<th class="lab r">Share</th><th class="lab"></th><th class="lab r"></th></tr></thead><tbody>'
               + "".join(rows) + "</tbody></table></div>")
    out.append('<p class="key"><span class="k-you">orange: your share in the zone</span><span class="k-ghost">cyan: '
               "the whole bar, every judged delivery</span></p>")
    if "t.total.rate" in N:
        out.append("<p>" + say_(f"Across the blocks, {n(N, 't.total.in')} of {n(N, 't.total.judged')} judged "
                                f"deliveries pitched in the zone you set ({n(N, 't.total.rate')}).") + "</p>")
    out.append('<p class="soft">From the target practice report&rsquo;s own file: a delivery too close to call is '
               "judged and never counted in. Its page has the pitch map, where the misses went and its own "
               "test of what the in-zone deliveries did differently.</p></section>")
    return "\n".join(out)


def bowling_page(rep: dict[str, Any], p: PackV2) -> tuple[str, N_]:
    """(the page, its ledger as JSON); PageError when a numeral has no entry or a sentence is forbidden."""
    L = bowling_ledger(rep)
    N = L.as_json()
    say_ = Coach(p)
    style = rep["player"].get("style") or {}
    meta = f'<span class="lab">{e(str(style.get("bowling_arm", "")))}-arm</span>' if style.get("bowling_arm") else ""
    parts = _head("Fast bowling session", "fast bowling", rep, N, meta)
    parts.append(load_section(rep, N, say_))
    parts.append(consistency_section(rep, N))
    parts.append(target_section(rep, N, say_))
    lg = rep["legality"]
    parts.append(f'<section class="nv"><h2>Bowling action &middot; {e(lg["status"])}</h2>'
                 f"<p>{e(say(lg['statement'], p))}</p>"
                 '<p class="soft">The coach-review note is off: Ghost has no elbow measure, so nothing can turn it on.'
                 "</p></section>")
    focus = e(rep.get("level_focus", ""))
    parts.append('<section><h2>What this does not measure</h2><ul class="rows">'
                 "<li><strong>Release speed</strong> needs a radar gun in the kit; without one it is NOT MEASURED, "
                 "even when a number is in the file.</li>"
                 "<li><strong>Alignment</strong> (hip and shoulder separation, counter-rotation) is a top-down angle: "
                 "one camera behind the arm estimates it poorly (low confidence).</li>"
                 "<li><strong>Swing, seam and the bounce</strong> are not modelled.</li>"
                 f"<li><strong>Your level&rsquo;s focus</strong>: {focus}. Faults and cues stay with your coach: every "
                 "cue in the pack is unsigned lore.</li></ul></section>")
    parts += _foot(rep, p)
    return _finish(parts, N), N


# ---- batting ------------------------------------------------------------------------------------------------

def _feed_words(feed: dict[str, Any], N: N_, i: int) -> str:
    kind = {"machine": "Bowling machine", "throw_down": "Throw-downs", "sidearm": "Sidearm", "bowler": "A bowler",
            "drop_feed": "Drop feeds"}.get(str(feed.get("type")), str(feed.get("type")))
    out = f"{e(kind)}, {e(str(feed.get('ball', '')))} ball"
    if f"f{i}.speed" in N:
        out += f", typed at {n(N, f'f{i}.speed', True)}"
    return out


def batting_ledger(rep: dict[str, Any]) -> Ledger:
    L = Ledger(mock=rep["mock"])
    dl = L.data_label()
    _player(L, rep)
    L.set("helmet.age", 18, "years", "ECB safety regulations: a helmet with a faceguard for under this age")
    L.set("gate.k", gate.GATE_K, "k", "the shot gate: deliveries per group = 15.7 / d squared (fixpolicy)")
    L.set("gate.min", gate.MIN_PER_GROUP, "deliveries", "the fewest deliveries in a group before any gap is called")
    L.set("gate.power", gate.GATE_POWER * 100, "%", "the gate's power")
    L.set("gate.alpha", gate.GATE_ALPHA * 100, "%", "the gate's two-sided level")
    L.set("gate.shot", bt.MIN_SHOT, "deliveries", "deliveries of one shot before good and other are compared")
    L.set("feed.tol", bt.FEED_SPEED_TOL_KPH, "km/h", "two typed feed speeds this close count as the same feed")
    for axis, bands in (("length", bt.LENGTHS), ("line", bt.LINES)):
        for name, lo, hi in bands:
            if math.isfinite(lo):
                L.set(f"z.{axis}.{name}.lo", lo, "m", f"the {name} band's near edge")
            if math.isfinite(hi):
                L.set(f"z.{axis}.{name}.hi", hi, "m", f"the {name} band's far edge")
    for i, g in enumerate(rep["groups"]):
        if g["feed"].get("speed_kph") is not None:
            L.add(f"f{i}.speed", g["feed"]["speed_kph"], "km/h", "ASSUMED", "the feed speed, as typed")
        L.add(f"f{i}.n", g["n"], "deliveries", "COUNT", "deliveries from this feed")
        L.count(f"f{i}.good", g["good"], "good outcomes: safe and scored", unit="n")
        L.count(f"f{i}.safe", g["safe"], "safe: no false shot, not out", unit="n")
        L.add(f"f{i}.runs", g["runs"], "runs", "COUNT", "runs off this feed")
        for axis in ("length", "line"):
            for row in g["selection"][axis]:
                base = f"f{i}.{axis}.{row['band']}"
                L.count(f"{base}.n", row["n"], f"{row['band']}: deliveries", unit="n")
                for sh, c in row["cells"].items():
                    k = f"{base}.{sh}"
                    L.count(f"{k}.balls", c["n"], f"{sh} on {row['band']}: deliveries", unit="balls")
                    for what in ("n", "scored", "safe", "good"):
                        L.count(f"{k}.{what}", c[what], f"{sh} on {row['band']}: {what}", unit="n")
                    L.add(f"{k}.rpb", c["runs"] / c["n"], "runs/ball", dl, f"{sh} on {row['band']}: runs a ball")
                b = row["best"]
                if b:
                    L.add(f"{base}.best.d", b["d"], "d", dl, "d, the top shot's good outcomes less the next's")
                    if b["d"] is not None:
                        L.add(f"{base}.best.need", b["need"], "deliveries", "COUNT", "the gate's count for that d")
        for x in g["differently"]:
            k = f"f{i}.diff.{x['shot']}"
            L.add(f"{k}.n", x["n"], "deliveries", "COUNT", f"{x['shot']}: deliveries")
            for m in x["measures"]:
                if not m["measured"]:
                    continue
                km = f"{k}.{m['id']}"
                L.add(f"{km}.good", m["median_good"], m["unit"], dl, "median on the good outcomes")
                L.add(f"{km}.other", m["median_other"], m["unit"], dl, "median on the rest")
                L.count(f"{km}.n_good", m["n_good"], "good outcomes with a value", unit="n")
                L.count(f"{km}.n_other", m["n_other"], "the rest with a value", unit="n")
                L.add(f"{km}.d", m["d"], "d", dl, "d, good less the rest, over the pooled SD")
                if m["d"] is not None:
                    L.add(f"{km}.need", m["need"], "deliveries", "COUNT", "the gate's count per group for that d")
    return L


def _bands_line(axis: str, N: N_) -> str:
    bands = bt.LENGTHS if axis == "length" else bt.LINES
    bits = []
    for name, lo, hi in bands:
        lo_k, hi_k = f"z.{axis}.{name}.lo", f"z.{axis}.{name}.hi"
        if lo_k in N and hi_k in N:
            bits.append(f"{e(name)} {n(N, lo_k)} to {n(N, hi_k)}")
        elif hi_k in N:
            bits.append(f"{e(name)} below {n(N, hi_k)}")
        else:
            bits.append(f"{e(name)} beyond {n(N, lo_k)}")
    what = "from the batter&rsquo;s stumps" if axis == "length" else "to the off side of the middle-stump line"
    return f"{'; '.join(bits)} ({what}) {tag('ASSUMED')}"


def selection_table(g: dict[str, Any], i: int, axis: str, N: N_) -> str:
    rows = [r for r in g["selection"][axis] if r["n"]]
    shots = list(dict.fromkeys(sh for r in rows for sh in r["cells"]))
    head = "".join(f'<th class="lab">{e(words(sh))}</th>' for sh in shots)
    out = [f'<table class="sel"><thead><tr><th class="lab">{e(axis)}</th>{head}</tr></thead><tbody>']
    for r in rows:
        base = f"f{i}.{axis}.{r['band']}"
        b = r["best"]
        cells = []
        for sh in shots:
            if sh not in r["cells"]:
                cells.append('<td class="soft">&middot;</td>')
                continue
            k = f"{base}.{sh}"
            called = bool(b and b["called"] and b["top"] == sh)
            cells.append(f'<td class="{"called" if called else ""}"><span class="you">{n(N, k + ".balls")}</span>'
                         f'<span class="iv">scored {n(N, k + ".scored")} &middot; safe {n(N, k + ".safe")}</span>'
                         f'<span class="iv">{n(N, k + ".rpb")}</span></td>')
        out.append(f"<tr><td><strong>{e(r['band'])}</strong><span class=\"iv\">{n(N, base + '.n')} "
                   f"deliveries</span></td>{''.join(cells)}</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def selection_words(g: dict[str, Any], i: int, N: N_, say_: Coach) -> str:
    out = []
    for r in g["selection"]["length"]:
        b = r["best"]
        if not b:
            continue
        base = f"f{i}.length.{r['band']}"
        t, x = f"{base}.{b['top']}", f"{base}.{b['next']}"
        said = (f"Against {e(r['band'])} balls your {e(words(b['top']))} was good (safe and scored) on "
                f"{n(N, t + '.good')} of {n(N, t + '.n')}, your {e(words(b['next']))} on {n(N, x + '.good')} of "
                f"{n(N, x + '.n')}.")
        if b["called"]:
            said += (f" That gap passes the shot gate (d {n(N, base + '.best.d')}, {n(N, base + '.best.need')} of "
                     "each needed): a lead to try, not a proven cause.")
        elif b["d"] is None:
            said += " Too few deliveries or no spread to compare, so no shot is called."
        else:
            said += (f" No shot is called: a gap this size (d {n(N, base + '.best.d')}) needs about "
                     f"{n(N, base + '.best.need')} of each.")
        out.append(f"<li>{say_(said)}</li>")
    return f'<ul class="rows">{"".join(out)}</ul>' if out else ""


def differently_html(g: dict[str, Any], i: int, N: N_, say_: Coach) -> str:
    items = []
    for x in g["differently"]:
        k = f"f{i}.diff.{x['shot']}"
        if not x["enough"]:
            continue
        for m in x["measures"]:
            km = f"{k}.{m['id']}"
            if not m["measured"]:
                continue
            base = (f"<strong>{e(words(x['shot']))}, {e(words(m['id']))}</strong>: {n(N, km + '.good')} on your "
                    f"{n(N, km + '.n_good')} good outcomes against {n(N, km + '.other')} on the other "
                    f"{n(N, km + '.n_other')}")
            if m["called"]:
                said = (f"{base}. This passes the shot gate (d {n(N, km + '.d')}, {n(N, km + '.need')} a group "
                        "needed): a difference to try in your next session, not a proven cause.")
                items.append(f'<li class="called">{say_(said)}</li>')
            elif m["d"] is None:
                items.append(f"<li>{base}. No spread, so no gap is called.</li>")
            else:
                items.append(f"<li>{base}. Not called: a gap this size (d {n(N, km + '.d')}) needs about "
                             f"{n(N, km + '.need')} in each group.</li>")
    few = [x for x in g["differently"] if not x["enough"]]
    if few:
        names = ", ".join(f"{e(words(x['shot']))} ({n(N, f'f{i}.diff.' + x['shot'] + '.n')})" for x in few)
        items.append(f'<li class="soft">Too few to compare (a shot needs {n(N, "gate.shot")}): {names}.</li>')
    return f'<ul class="rows">{"".join(items)}</ul>'


def batting_page(rep: dict[str, Any], p: PackV2) -> tuple[str, N_]:
    """(the page, its ledger as JSON); PageError when a numeral has no entry or a sentence is forbidden."""
    L = batting_ledger(rep)
    N = L.as_json()
    say_ = Coach(p)
    hand = (rep["player"].get("style") or {}).get("hand")
    meta = f'<span class="lab">{e(str(hand))}-hand bat</span>' if hand else ""
    parts = _head("Batting session: shot selection", "batting", rep, N, meta)
    if rep["hard_ball"]:
        who = (f"You are under {n(N, 'helmet.age')}: ECB rules require it, in practice too, and no parent&rsquo;s "
               "consent replaces it." if rep["under_18"] else
               f"ECB rules require it for every batter under {n(N, 'helmet.age')}, in practice too.")
        parts.append(f'<div class="safety" role="note"><strong>Helmet with a faceguard</strong> against a hard ball. '
                     f"{who}</div>")
    feeds = "".join(f"<li><strong>{_feed_words(g['feed'], N, i)}</strong>: blocks {e(', '.join(g['blocks']))}, "
                    f"{n(N, f'f{i}.n')}</li>" for i, g in enumerate(rep["groups"]))
    parts.append(f'<section><h2>Feed matching</h2><ul class="rows">{feeds}</ul><p class="soft">Each feed is '
                 "reported on its own and nothing is pooled across feeds: batters time a machine, a sidearm and a "
                 "bowler differently. A retest must use the same feed: the same type and ball, and a typed speed "
                 f"within {n(N, 'feed.tol')} {tag('ASSUMED')}.</p></section>")
    for i, g in enumerate(rep["groups"]):
        parts.append(f'<section class="feed"><h2>{_feed_words(g["feed"], N, i)} {tag(rep["label"])}</h2>')
        parts.append(f'<p class="sum"><span class="you">{n(N, f"f{i}.good")}</span> good outcomes (safe and scored), '
                     f'<span class="you">{n(N, f"f{i}.safe")}</span> safe, <span class="you">'
                     f'{n(N, f"f{i}.runs")}</span> off {n(N, f"f{i}.n")}.</p>')
        parts.append('<h3 class="lab">Shot by length</h3><div class="wrap">' + selection_table(g, i, "length", N)
                     + '</div><h3 class="lab">Shot by line</h3><div class="wrap">' + selection_table(g, i, "line", N)
                     + "</div>")
        parts.append(selection_words(g, i, N, say_))
        parts.append(f'<h3 class="lab">What your good outcomes did differently {tag(rep["label"])}</h3>')
        parts.append(differently_html(g, i, N, say_))
        parts.append("</section>")
    parts.append(f'<section><h2>The shot gate</h2><p class="soft">A gap is called only when each group has at least '
                 f"{n(N, 'gate.k')} / d squared deliveries, and never fewer than {n(N, 'gate.min')} "
                 f"({n(N, 'gate.power')} power at {n(N, 'gate.alpha')} two-sided for the d seen; fixpolicy&rsquo;s "
                 "rule). With the observed d this is also a strict significance bar, so a called gap is a lead to "
                 f"try, not a cause. Cyan outline: the shot the gate called better in that band.</p>"
                 f'<p class="soft">Zones: {_bands_line("length", N)}. Lines: {_bands_line("line", N)}.</p></section>')
    nm = "".join(f"<li><strong>{e(words(m['id']))}</strong>: NOT MEASURED, {e(m['why'])}</li>"
                 for m in rep["not_measured"])
    parts.append('<section><h2>What this does not measure</h2><ul class="rows">' + nm
                 + "<li><strong>Bat path and bat angle</strong>: no measure in the pack yet.</li>"
                 "<li><strong>Why a shot worked</strong>: outcomes are logged after each delivery, and a gap is a "
                 "lead to try, not a cause.</li>"
                 f"<li><strong>Your level&rsquo;s focus</strong>: {e(rep.get('level_focus', ''))}. Backlift is your "
                 "style and is never coached toward straight.</li></ul></section>")
    parts += _foot(rep, p)
    return _finish(parts, N), N


CSS = """
.stop{font-weight:200;font-size:13pt;line-height:1.3;margin:0 0 2mm;padding:2mm 3mm;border:1px solid #3a3a3a}
.stop.s-hard_stop,.stop.s-ask_age{border-color:#FF8A3D;color:#fff}.stop strong{color:#FF8A3D;font-weight:400}
.stop.s-ok{border-color:#5BE7F0}
table.ld,table.rc,table.tp,table.sel{font-size:7.8pt}table .iv{display:block;font-size:6.8pt;color:#8a8a8a}
table.rc td.fig,table.tp td.fig{width:42%}table.rc td.bs{font-size:6.8pt;color:#a8a8a8}
table.sel td.called{outline:1px solid #5BE7F0;outline-offset:-1px}.you,.you .num{color:#FF8A3D}
.safety{border:1px solid #5BE7F0;color:#f4f4f4;padding:2mm 3mm;margin:2mm 0 1mm;font-size:8.6pt}
.safety strong{color:#5BE7F0;font-weight:400}.sum{font-size:11pt;font-weight:200;margin:0 0 2mm}
h3.lab{margin:2.5mm 0 1mm;font-weight:400}.rows li.called{color:#fff}.rows li.called strong{color:#5BE7F0}
.nv p{margin:0 0 1mm}.wrap{overflow-x:auto}table.sel td,table.sel th{padding-right:3mm}
@media (max-width:640px){main{padding:6mm 4mm}table.rc,table.tp{min-width:150mm}
  .head{grid-template-columns:1fr}.meta{justify-content:flex-start}}
"""


__all__ = ["COACH_TAG", "CSS", "Coach", "PageError", "batting_ledger", "batting_page", "bowling_ledger",
           "bowling_page"]
