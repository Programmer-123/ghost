"""The packdemo reports as self-contained HTML pages, in equiplab's look. Owner: aryan.

Pure black, report.page's CSS and fonts inlined, inline SVG, no external request. Orange #FF8A3D is what the player
did (their strikes, their medians, their predicted clear); cyan #5BE7F0 is the target or the fix (the own-best
target, the own-best clear, a gap the gate called). Amber marks MOCK. Every number on the page is a ledger entry's
shown text with its label beside it (numbers.py). Before anything is written, the page runs report.check's number
check (a numeral with no ledger entry refuses the page) and the pack's forbidden-advice check on every sentence
written for the player (a blocked sentence refuses the page). Those sentences are tagged as Ghost's coaching text.
Every page ends with its number ledger (every entry, its label and, where it holds no other numeral, its source) and
states the shot gate. golf.py and boxing.py add their own sections.
"""

from __future__ import annotations

import html
import math
from typing import Any

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from strike.kernel.pack_v2 import PackV2

from packdemo import analysis, gate, packs, timing
from packdemo.numbers import Ledger, unit_of
from packdemo.packs import say

YOU, TARGET, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
COACH_TAG = "Ghost's coaching text"
TITLE = {packs.TENNIS: ("Tennis forehand session", "tennis", "forehand drive"),
         packs.BADMINTON: ("Badminton clear session", "badminton", "overhead clear"),
         packs.GOLF: ("Golf 7-iron session", "golf", "full 7-iron"),
         packs.BOXING: ("Boxing jab and cross session", "boxing", "jab and cross")}
LINE = {packs.TENNIS: "the far baseline", packs.BADMINTON: "the far back line"}
PLANTED = {packs.BOXING: "Two differences are planted, one per punch,"}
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


# ---- the ledger ---------------------------------------------------------------------------------------------

def outcome_ledger(L: Ledger, o: dict[str, Any], unit: str, prefix: str = "") -> None:
    dl = L.data_label()
    L.count(f"{prefix}o.landed", o["landed"], "strikes with an outcome value", unit="n")
    L.count(f"{prefix}o.good", o["good"], "good strikes (the good rule, written before any session)", unit="n")
    L.add(f"{prefix}o.median", o["median"], unit, dl, "median outcome over the strikes with one")


def rows_ledger(L: Ledger, rows: list[dict[str, Any]], prefix: str = "") -> None:
    """Each measured row's numbers; a launch-monitor or other kit tier rides along as the entry's tier."""
    dl = L.data_label()
    for r in rows:
        if not r["measured"]:
            continue
        k, u = f"{prefix}ob.{r['id']}", unit_of(r["unit"])
        tier = {"tier": r.get("kit", "")}
        L.count(f"{k}.n", r["n"], f"{r['id']}: strikes with a value", unit="n")
        L.add(f"{k}.median", r["median"], u, dl, f"{r['id']}: your median over the session", **tier)
        L.add(f"{k}.target", r["target"], u, dl, f"{r['id']}: {r['target_source']}", **tier)
        L.add(f"{k}.good", r["median_good"], u, dl, f"{r['id']}: median on the good strikes", **tier)
        L.add(f"{k}.other", r["median_other"], u, dl, f"{r['id']}: median on the rest", **tier)
        L.count(f"{k}.n_good", r["n_good"], f"{r['id']}: good strikes with a value", unit="n")
        L.count(f"{k}.n_other", r["n_other"], f"{r['id']}: the rest with a value", unit="n")
        L.add(f"{k}.d", r["d"], "d", dl, f"{r['id']}: d, good less the rest, over the pooled SD")
        if r["d"] is not None:
            L.add(f"{k}.need", r["need"], "strikes", "COUNT", f"{r['id']}: the gate's count per group for that d")
        vals = [v for v, _ in r["values"]]
        lo, hi = min(vals), max(vals)
        pad = 0.05 * ((hi - lo) or 1.0)
        L.add(f"{k}.lo", lo - pad, u, dl, "the chart's left end")
        L.add(f"{k}.hi", hi + pad, u, dl, "the chart's right end")


def ledger(rep: dict[str, Any], p: PackV2) -> Ledger:
    L = Ledger(mock=rep["mock"])
    count_unit = packs.COUNT[p.pack]
    L.count("n.strikes", rep["n"], f"{count_unit} in the session", unit=count_unit)
    L.count("n.blocks", len(rep["blocks"]), "blocks in the session", unit="n")
    if p.pack in LINE:
        o = rep["outcome"]
        L.count("o.landed", o["landed"], "strikes that landed in (an outcome value)", unit="n")
        L.count("o.good", o["good"], "good strikes: landed within the good distance of the line", unit="n")
        L.add("o.median", o["median"], "m", L.data_label(),
              "median distance short of the line, over the strikes that landed")
        L.set("good.m", rep["good_m"], "m", "a good strike lands within this of the line (written before any session)")
    L.set("best.share", analysis.BEST_SHARE * 100, "%", "own best: the best share of strikes by outcome")
    L.set("best.least", analysis.BEST_LEAST, "n", "own best: the fewest best strikes a target needs")
    L.set("gate.k", gate.GATE_K, "k", "the shot gate: strikes per group = 15.7 / d squared (fixpolicy)")
    L.set("gate.min", gate.MIN_PER_GROUP, "strikes", "the fewest strikes in a group before any gap is called")
    L.set("gate.power", gate.GATE_POWER * 100, "%", "the gate's power")
    L.set("gate.alpha", gate.GATE_ALPHA * 100, "%", "the gate's two-sided level")
    rows_ledger(L, rep["own_best"])
    for m in rep["not_measured"]:
        L.count(f"nm.{m['id']}.in_file", m["in_file"], f"{m['id']}: strikes with a number in the file", unit="n")
    L.add("load.count", rep["load"]["count"], count_unit, "COUNT", "the load ledger's count this session")
    for sk, c in rep["load"]["by_skill"].items():
        if len(rep["load"]["by_skill"]) > 1:
            L.add(f"load.{sk}", c, packs.SKILL_COUNT.get(sk, count_unit), "COUNT", f"the ledger's count of {sk}")
    if p.sport == "badminton":
        _badminton_ledger(L, rep, p)
    if p.pack == packs.GOLF:
        from packdemo import golf  # golf.py builds on this module
        golf.ledger(L, rep, p)
    if p.pack == packs.BOXING:
        from packdemo import boxing  # boxing.py builds on this module
        boxing.ledger(L, rep, p)
    return L


def _badminton_ledger(L: Ledger, rep: dict[str, Any], p: PackV2) -> None:
    dl, pl = L.data_label(), L.pred_label()
    tm = rep["timing"]
    L.set("tm.hz", timing.WATCH_HZ, "Hz", "the watch's motion rate (Series 4)")
    L.set("tm.tol", timing.TOL_S * 1000, "ms", "a source agrees within one watch sample of the chosen time")
    for s in timing.ORDER:
        L.count(f"tm.by.{s}", tm["by"][s], f"strikes timed by the {s}", unit="n")
        L.count(f"tm.dis.{s}", tm["disagree"][s], f"strikes where the {s} disagreed", unit="n")
    L.count("tm.untimed", tm["untimed"], "strikes no source timed", unit="n")
    L.count("tm.checked", tm["checked"], "strikes with more than one source", unit="n")
    L.count("tm.agree", tm["all_agree"], "strikes where every source agreed", unit="n")
    for mid in ("roll_rate_peak_time", "pronation_onset"):
        x = tm[mid]
        L.add(f"tm.{mid}", x["median"], "ms", dl, f"{mid}: median over the watch-timed strikes")
        L.count(f"tm.{mid}.n", x["n"], f"{mid}: watch-timed strikes with a value", unit="n")
    L.set("law.service", p.coefficient("service_height").pick(), "m", "BWF Laws, Law 9.1")
    fl = rep["flight"]
    if not fl:
        return
    L.add("fl.reach", fl["reach"], "m", "ASSUMED", "your standing reach, as typed")
    L.add("fl.height", fl["height"], "m", dl, "contact height: median contact height ratio times your reach")
    L.add("fl.speed", fl["speed"], "m/s", dl, "median launch speed (fitted after the flip)")
    L.add("fl.angle", fl["angle"], "deg", dl, "median launch angle")
    L.add("fl.best.speed", fl["best_speed"], "m/s", dl, "own-best launch speed: the best quarter by outcome")
    L.add("fl.best.angle", fl["best_angle"], "deg", dl, "own-best launch angle")
    for key, path in (("fl.y", fl["yours"]), ("fl.b", fl["best"])):
        if path is None:
            continue
        L.add(f"{key}.range", path.range_m, "m", pl, "predicted distance to the floor (strike solver)")
        L.add(f"{key}.apex", path.apex_m, "m", pl, "predicted highest point")
        L.add(f"{key}.time", path.time_s, "s", pl, "predicted time in the air")
        L.add(f"{key}.descent", path.descent_deg, "deg", pl, "predicted angle of fall at the floor")
        L.add(f"{key}.land", path.landing_speed, "m/s", pl, "predicted speed at the floor")
    L.add("fl.nodrag", fl["no_drag"], "m", pl, "the same launch with no drag (a parabola), for comparison")
    L.set("fl.L", fl["L"], "m", f"aerodynamic length, {fl['kind']} shuttle (Cohen et al.)")
    L.set("fl.g", fl["g"], "m/s^2", "standard gravity")
    L.set("fl.vt", fl["v_t"], "m/s", "terminal speed sqrt(g L), derived")
    L.set("fl.vt.pack", p.coefficient("terminal_speed").pick(), "m/s", "terminal speed as badminton.md lists it")
    L.set("fl.cd", fl["drag_cd"], "coef", "drag coefficient derived as 2 m / (rho A L)")
    L.set("fl.flip", fl["flip"], "s", "the flip: skirt first to cork first (Cohen et al.)")
    L.set("fl.settle", fl["settle"], "s", "the wobble settles; the launch fit starts here")


# ---- shared parts -------------------------------------------------------------------------------------------

def _head(rep: dict[str, Any], N: N_) -> list[str]:
    title, sport, skill = TITLE[rep["pack"]]
    style = " &middot; ".join(f"{e(words(k))} {e(words(v))}" for k, v in rep["style"].items())
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>Ghost {e(sport)}: {e(title)}</title>",
           f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>", '<div class="sheet p1">',
           '<header class="head"><div>',
           f'<div class="lab">Ghost &middot; {e(sport)} &middot; {e(skill)} &middot; report</div>',
           f"<h1>{e(title)}</h1></div>",
           f'<div class="meta"><span class="lab">{e(rep["day"])}</span>'
           f'<span class="lab">level {e(str(rep["player"].get("level", "")))}</span>'
           f'<span class="lab">{n(N, "n.strikes")}</span>{tag(rep["label"])}</div></header>',
           f'<p class="lab stylebar">style: {style}</p>']
    if rep["mock"]:
        planted = PLANTED.get(rep["pack"], "One difference is planted")
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> A made-up session from packdemo.mock: '
                   f"no number here measures a real player. {e(planted)} so the shot gate has something to find; "
                   f"docs/frontier/{e(packs.DOC[rep['pack']])} gives how often the gate calls a gap that is not "
                   "there.</div>")
    return out


def style_section(rep: dict[str, Any], say_: Coach) -> str:
    rows = []
    for r in rep["picked"]:
        when = "; ".join(f"{e(words(k))}: {e(', '.join(words(c) for c in v))}" for k, v in r["when"].items())
        state = '<span class="yes">picked</span>' if r["applies"] else '<span class="soft">not your style</span>'
        rows.append(f"<tr><td>{e(words(r['id']))}<span class=\"iv\">{e(r['direction'])}</span></td>"
                    f"<td>{when}</td><td>{state}</td></tr>")
    lead = say_("Your style picks which rules read your strikes. It never sets a target: every target below is "
                "your own best.")
    return (f'<section><h2>Style picks the rules</h2><p>{lead}</p><div class="wrap"><table class="st"><thead><tr>'
            '<th class="lab">Rule</th><th class="lab">For</th><th class="lab">You</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div></section>")


def strip_svg(r: dict[str, Any], N: N_, prefix: str = "") -> str:
    k = f"{prefix}ob.{r['id']}"
    lo, hi = N[f"{k}.lo"]["value"], N[f"{k}.hi"]["value"]
    span = (hi - lo) or 1.0
    W, H = 260.0, 22.0

    def X(v: float) -> float:
        return 4 + (min(max(v, lo), hi) - lo) / span * (W - 8)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{e(words(r["id"]))}: each strike, your '
           'median and your own best">',
           f'<line x1="4" x2="{W - 4:.0f}" y1="11" y2="11" stroke="#262626" stroke-width="0.6"/>']
    for v, good in r["values"]:
        out.append(f'<circle cx="{X(v):.1f}" cy="{7 if good else 15}" r="1.6" fill="{YOU}" '
                   f'fill-opacity="{0.95 if good else 0.4}"/>')
    if r["median"] is not None:
        out.append(f'<line x1="{X(r["median"]):.1f}" x2="{X(r["median"]):.1f}" y1="2" y2="20" stroke="#ffffff" '
                   'stroke-width="1.4"/>')
    if r["target"] is not None:
        out.append(f'<line x1="{X(r["target"]):.1f}" x2="{X(r["target"]):.1f}" y1="1" y2="21" stroke="{TARGET}" '
                   'stroke-width="2"/>')
    out.append("</svg>")
    return "".join(out)


TIER_TAG = {"launch_monitor": "LAUNCH MONITOR", "bag_sensor": "BAG SENSOR", "radar": "RADAR"}


def tier_tag(kit: str) -> str:
    """A kit tier's own tag, beside a number that only that kit makes (a launch monitor's face angle)."""
    return f' <span class="tag tier">[ {e(TIER_TAG[kit])} ]</span>' if kit in TIER_TAG else ""


def outcome_intro(rep: dict[str, Any], N: N_) -> str:
    line = LINE[rep["pack"]]
    return (f'<p class="soft">Outcome: how far short of {line} each strike landed ({n(N, "o.landed")} of '
            f'{n(N, "n.strikes")} landed in, median {n(N, "o.median")}). A good strike lands within '
            f'{n(N, "good.m")} {tag("ASSUMED")}: {n(N, "o.good")} did. Your own-best target is the median over your '
            f'best {n(N, "best.share")} by outcome, and has no value with fewer than {n(N, "best.least")}.</p>')


def own_best_section(rep: dict[str, Any], N: N_, say_: Coach, rows: list[dict[str, Any]] | None = None,
                     prefix: str = "", title: str = "Your own best", intro: str | None = None) -> str:
    rows = rep["own_best"] if rows is None else rows
    out = [f'<section><h2>{e(title)} {tag(rep["label"])}</h2>',
           outcome_intro(rep, N) if intro is None else intro,
           '<div class="wrap"><table class="ob"><thead><tr><th class="lab">Measure</th>'
           '<th class="lab r">Your median</th><th class="lab r">Own best</th><th class="lab">Each strike</th>'
           '<th class="lab">Good against the rest</th></tr></thead><tbody>']
    called = []
    for r in rows:
        if not r["measured"]:
            continue
        k = f"{prefix}ob.{r['id']}"
        tgt = n(N, f"{k}.target") if f"{k}.target" in N else '<span class="soft">too few</span>'
        if r["called"]:
            g = (f'<span class="called">called</span>: d {n(N, k + ".d")}, {n(N, k + ".need")} a group needed')
            called.append(r)
        elif r["d"] is None:
            g = '<span class="soft">no spread: not compared</span>'
        else:
            g = f'<span class="soft">not called: d {n(N, k + ".d")} needs {n(N, k + ".need")} a group</span>'
        rules = ", ".join(words(x) for x in r["rules"])
        tier = r.get("kit", "phone")
        out.append(f"<tr><td>{e(words(r['id']))}<span class=\"iv\">{e(rules)} &middot; {e(r['confidence'])} "
                   f"confidence &middot; {e(tier)} kit &middot; {n(N, k + '.n')} strikes</span></td>"
                   f'<td class="r you">{n(N, k + ".median")}{tier_tag(tier)}</td><td class="r tgt">{tgt}</td>'
                   f'<td class="fig">{strip_svg(r, N, prefix)}</td><td class="g">{g}</td></tr>')
    out.append("</tbody></table></div>")
    out.append('<p class="key"><span class="k-you">orange dot: one strike (upper row: good)</span>'
               '<span class="k-tick">white tick: your median</span><span class="k-ghost">cyan tick: your own best'
               "</span></p>")
    for r in called:
        k = f"{prefix}ob.{r['id']}"
        said = (f"<strong>{e(words(r['id']))}</strong>: {n(N, k + '.good')} on your {n(N, k + '.n_good')} good "
                f"strikes against {n(N, k + '.other')} on the other {n(N, k + '.n_other')}. This passes the shot "
                "gate: a difference to try next session, not a proven cause.")
        out.append(f'<p class="lead">{say_(said)}</p>')
    if not called:
        out.append("<p>" + say_("No gap passes the shot gate this session, so nothing is called.") + "</p>")
    out.append("</section>")
    return "\n".join(out)


def kit_section(rep: dict[str, Any], N: N_) -> str:
    items = []
    for m in rep["not_measured"]:
        file_note = (f" The file holds a number for {n(N, f'nm.{m['id']}.in_file')} strikes; it is not used."
                     if m["in_file"] else "")
        items.append(f"<li><strong>{e(words(m['id']))}</strong>: NOT MEASURED, {e(m['why'])}.{file_note}</li>")
    for r in rep["own_best"]:
        if not r["measured"] and "kit" not in r["why"]:
            items.append(f"<li><strong>{e(words(r['id']))}</strong>: NOT MEASURED, {e(r['why'])}.</li>")
    return (f'<section><h2>What your kit does not measure</h2><p class="soft">Kit: {e(", ".join(rep["kit"]))}. A '
            "measure your kit does not cover is never guessed and never filled in from another source.</p>"
            f'<ul class="rows nm">{"".join(items)}</ul></section>')


def rest_section(rep: dict[str, Any], N: N_, p: PackV2) -> str:
    ld = rep["load"]
    gates = "; ".join(dict.fromkeys(f"{e(g['note'])} ({e(g['source'])})" for g in ld["gates"]))
    per = [f"load.{sk}" for sk in ld["by_skill"] if f"load.{sk}" in N]
    count = n(N, "load.count") + (f" ({', '.join(n(N, k) for k in per)})" if per else "")
    cands = "".join(f"<li><strong>{e(words(c['id']))}</strong>: {e(c['direction'])} "
                    f'<span class="tag">[ {e(c["tag"])} ]</span> hypothesis {e(c["hypothesis"])}</li>'
                    for c in rep["candidates"])
    cand_html = (f'<h3 class="lab">Candidate rules: never advice</h3><ul class="rows">{cands}</ul>' if cands else
                 '<p class="soft">The spec lists no candidate rules for this skill.</p>')
    faults = ", ".join(f"{e(words(f['id']))}" for f in rep["faults"])
    return (f'<section><h2>Load, cues and candidates</h2><p>Load ledger {tag("COUNT")}: {count} this '
            f'session. {gates}: the ledger counts and nothing stops the session.</p>'
            f"<p class=\"soft\">Faults in the pack: {faults}. Every cue is unsigned lore, so none is shown here as "
            "advice. The pack's forbidden-advice list screens every sentence on this page.</p>"
            f"{cand_html}<p class=\"soft\">Your level&rsquo;s focus: {e(rep['level_focus'])}.</p></section>")


def gate_section(N: N_) -> str:
    return (f'<section><h2>The shot gate</h2><p class="soft">A gap between your good strikes and the rest is called '
            f"only when each group has at least {n(N, 'gate.k')} / d squared strikes, and never fewer than "
            f"{n(N, 'gate.min')} ({n(N, 'gate.power')} power at {n(N, 'gate.alpha')} two-sided for the d seen; "
            "fixpolicy&rsquo;s rule). With the observed d this is also a strict significance bar, so a called gap "
            "is a lead to try, not a cause.</p></section>")


def ledger_section(N: N_) -> str:
    """Every number on the page, in the order the ledger took it: its key, shown text, label, kit tier and source
    (a source that holds a numeral of its own stays in the report json)."""
    rows = []
    for key, ent in N.items():
        src = str(ent.get("source", ""))
        held = check.unsourced(src, N, is_html=False)
        src_html = e(src) if not held else '<span class="soft">in the report json</span>'
        tier = ent.get("tier") or ""
        rows.append(f"<tr><td>{e(key)}</td><td class=\"r\">{e(ent['shown'])}</td><td>{tag(ent['label'])}"
                    f"{tier_tag(tier)}</td><td>{src_html}</td></tr>")
    return ('<section class="ledger"><h2>The number ledger</h2><p class="soft">Every number on this page is one '
            "entry here, with its label; the page is not written if any numeral has no entry.</p>"
            '<div class="wrap"><table class="lg"><thead><tr><th class="lab">Entry</th><th class="lab r">Shown</th>'
            '<th class="lab">Label</th><th class="lab">Source</th></tr></thead><tbody>' + "".join(rows)
            + "</tbody></table></div></section>")


def _foot(rep: dict[str, Any], p: PackV2) -> list[str]:
    return ["<footer>",
            f"<p>Pack {e(p.pack)} (strike engine core, pack v2, lint clean). Session: {e(str(rep['session']))}.</p>",
            f'<p class="lab legend">{tag("MEASURED")} by code {tag("ASSUMED")} a setting or as typed, never measured '
            f'{tag("PREDICTED")} the solver&rsquo;s output {tag("MOCK")} made-up {tag("COUNT")} a count</p>',
            "<p>Report only: nothing here changes Ghost&rsquo;s coaching.</p></footer>", "</div></main></body></html>"]


def _finish(parts: list[str], N: N_) -> str:
    text = "\n".join(parts)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    return text


# ---- badminton only -----------------------------------------------------------------------------------------

def timing_section(rep: dict[str, Any], N: N_, say_: Coach) -> str:
    out = [f'<section><h2>Watch-first timing {tag(rep["label"])}</h2>',
           f"<p>The watch on your racket wrist times each contact first; sound and video only confirm it. "
           f"{n(N, 'tm.by.watch')} of {n(N, 'n.strikes')} were timed by the watch, {n(N, 'tm.by.sound')} fell back "
           f"to the sound and {n(N, 'tm.by.video')} to the video ({n(N, 'tm.untimed')} untimed). On "
           f"{n(N, 'tm.agree')} of {n(N, 'tm.checked')} every source agreed within {n(N, 'tm.tol')} (one watch "
           f"sample at {n(N, 'tm.hz')} {tag('ASSUMED')}); the video was late on {n(N, 'tm.dis.video')}.</p>"]
    rows = []
    for mid in ("roll_rate_peak_time", "pronation_onset"):
        k = f"tm.{mid}"
        if k in N:
            rows.append(f"<li><strong>{e(words(mid))}</strong>: median {n(N, k)} before contact over "
                        f"{n(N, k + '.n')} watch-timed strikes {tag(rep['label'])}</li>")
    out.append(f'<ul class="rows">{"".join(rows)}</ul>')
    out.append(f"<p class=\"soft\">These are timing, not peak rates: one watch sample is {n(N, 'tm.tol')}, so a "
               "rotation peak just before contact is one or two samples away. The watch can see the turn from "
               "supination to pronation; video can&rsquo;t see the forearm&rsquo;s long-axis turn.</p></section>")
    return "\n".join(out)


def flight_svg(rep: dict[str, Any]) -> str:
    fl = rep["flight"]
    paths = [(fl["yours"], YOU, "")]
    if fl["best"] is not None:
        paths.append((fl["best"], TARGET, ""))
    xmax = max(p.range_m for p, _, _ in paths) * 1.08
    zmax = max(p.apex_m for p, _, _ in paths) * 1.12
    W, H, padl, padb = 520.0, 210.0, 10.0, 14.0

    def P(x: float, z: float) -> tuple[float, float]:
        return padl + x / xmax * (W - padl - 6), H - padb - z / zmax * (H - padb - 8)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="predicted clears: yours and your own best, '
           'with the drag-free parabola for comparison">',
           f'<line x1="{padl}" x2="{W - 4}" y1="{H - padb}" y2="{H - padb}" stroke="#3a3a3a" stroke-width="1"/>']
    # the drag-free parabola from the same launch, clipped to the frame
    sp, ang, h0, g = fl["speed"], math.radians(fl["angle"]), fl["height"], fl["g"]
    pts = []
    for i in range(200):
        t = i * 0.02
        x, z = sp * math.cos(ang) * t, h0 + sp * math.sin(ang) * t - 0.5 * g * t * t
        if x > xmax or z > zmax or z < 0:
            break
        pts.append(P(x, z))
    if len(pts) > 1:
        out.append('<polyline fill="none" stroke="#6a6a6a" stroke-width="1" stroke-dasharray="3 3" points="'
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
    for path, colour, _ in paths:
        t = path.flight.t
        xz = path.points()
        settled = [(a, b) for (a, b), tt in zip(xz, t) if tt >= fl["settle"]]
        early = [(a, b) for (a, b), tt in zip(xz, t) if tt <= fl["settle"]]
        if early:
            out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="1.4" stroke-dasharray="1 2" '
                       'points="' + " ".join("%.1f,%.1f" % P(a, b) for a, b in early) + '"/>')
        out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="'
                   + " ".join("%.1f,%.1f" % P(a, b) for a, b in settled[::3] + settled[-1:]) + '"/>')
        lx, lz = P(path.range_m, 0)
        out.append(f'<circle cx="{lx:.1f}" cy="{lz:.1f}" r="3" fill="{colour}"/>')
    out.append("</svg>")
    return "".join(out)


def flight_section(rep: dict[str, Any], N: N_, say_: Coach) -> str:
    fl = rep["flight"]
    if not fl:
        return ('<section><h2>Shuttle flight</h2><p class="soft">No predicted flight: the session needs a launch '
                "speed, a launch angle, a contact height ratio and your typed reach.</p></section>")
    pl = "PREDICTED (MOCK)" if rep["mock"] else "PREDICTED"
    out = [f'<section><h2>Shuttle flight {tag(pl)}</h2>', f"<figure>{flight_svg(rep)}</figure>",
           '<p class="key"><span class="k-you">orange: your median clear</span><span class="k-ghost">cyan: your '
           'own-best launch</span><span class="k-tick">grey dashes: the same launch with no drag</span>'
           "<span>dotted: before the flip settles</span></p>"]
    rows = []
    for key, who in (("fl.y", "your median launch"), ("fl.b", "your own-best launch")):
        if f"{key}.range" not in N:
            continue
        sp, an = ("fl.speed", "fl.angle") if key == "fl.y" else ("fl.best.speed", "fl.best.angle")
        rows.append(f"<tr><td>{e(who)}<span class=\"iv\">{n(N, sp)} at {n(N, an)} from {n(N, 'fl.height')}"
                    f"</span></td><td class=\"r\">{n(N, key + '.range')}</td><td class=\"r\">{n(N, key + '.apex')}"
                    f"</td><td class=\"r\">{n(N, key + '.time')}</td><td class=\"r\">{n(N, key + '.descent')}</td>"
                    f"<td class=\"r\">{n(N, key + '.land')}</td></tr>")
    out.append('<div class="wrap"><table class="fl"><thead><tr><th class="lab">Clear</th><th class="lab r">Carry'
               '</th><th class="lab r">Highest</th><th class="lab r">In the air</th><th class="lab r">Falls at</th>'
               '<th class="lab r">Lands at</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")
    out.append("<p>" + say_(
        f"A shuttle is all drag: it climbs, stalls and falls steeply at {n(N, 'fl.y.descent')}, near its terminal "
        f"speed. With no drag the same launch would carry {n(N, 'fl.nodrag')}, not {n(N, 'fl.y.range')}.") + "</p>")
    out.append(f'<p class="soft">The strike solver with the pack&rsquo;s {e(fl["kind"])} shuttle: aerodynamic '
               f"length {n(N, 'fl.L', True)}, so the drag coefficient is {n(N, 'fl.cd')} and the terminal speed "
               f"sqrt(g L) is {n(N, 'fl.vt')} with g {n(N, 'fl.g')} (badminton.md lists {n(N, 'fl.vt.pack')}). "
               f"The shuttle leaves skirt first and flips in about {n(N, 'fl.flip')}; its launch is fitted only "
               f"after {n(N, 'fl.settle')}, when the wobble has settled. Contact height is your median contact "
               f"height ratio times your typed reach ({n(N, 'fl.reach')}). No spin, no wind, a hall at sea level."
               "</p></section>")
    return "\n".join(out)


# ---- the page -----------------------------------------------------------------------------------------------

def render(rep: dict[str, Any], p: PackV2) -> tuple[str, N_]:
    """(the page, its ledger as JSON); PageError when a numeral has no entry, AdviceBlocked for a forbidden
    sentence."""
    N = ledger(rep, p).as_json()
    say_ = Coach(p)
    parts = _head(rep, N)
    parts.append(style_section(rep, say_))
    if p.pack == packs.GOLF:
        from packdemo import golf  # golf.py builds on this module
        parts += golf.sections(rep, N, say_, p)
    elif p.pack == packs.BOXING:
        from packdemo import boxing  # boxing.py builds on this module
        parts += boxing.sections(rep, N, say_, p)
    else:
        parts.append(own_best_section(rep, N, say_))
    if p.sport == "badminton":
        parts.append(timing_section(rep, N, say_))
        parts.append(flight_section(rep, N, say_))
        parts.append(f'<section class="nv"><h2>Rule note</h2><p class="soft">Service: the whole shuttle below '
                     f"{n(N, 'law.service', True)} at contact (BWF Laws). A rule note only: this report checks no "
                     "serve.</p></section>")
    parts.append(kit_section(rep, N))
    parts.append(rest_section(rep, N, p))
    parts.append(gate_section(N))
    parts.append(ledger_section(N))
    parts += _foot(rep, p)
    return _finish(parts, N), N


CSS = """
table.st,table.ob,table.fl{font-size:7.8pt}table .iv{display:block;font-size:6.8pt;color:#8a8a8a}
table.ob td.fig{width:34%}table.ob td.g{font-size:7pt;color:#a8a8a8}.you,.you .num{color:#FF8A3D}
.tgt,.tgt .num{color:#5BE7F0}.called{color:#5BE7F0}.yes{color:#5BE7F0}.lead{font-size:10.5pt;font-weight:200}
.lead strong{color:#5BE7F0;font-weight:400}.stylebar{margin:0 0 2mm}h3.lab{margin:2.5mm 0 1mm;font-weight:400}
.wrap{overflow-x:auto}.nv p{margin:0 0 1mm}.tier{color:#d8d8d8}
table.lg{font-size:6.8pt}table.lg td{padding:0.4mm 1.5mm 0.4mm 0}.ledger h2{margin-top:2mm}
.safety li{margin:0 0 1mm}
@media (max-width:640px){main{padding:6mm 4mm}table.ob{min-width:150mm}
  .p1 .head{grid-template-columns:1fr}.meta{justify-content:flex-start;text-align:left}}
"""


__all__ = ["COACH_TAG", "CSS", "Coach", "PageError", "TIER_TAG", "ledger", "ledger_section", "outcome_ledger",
           "own_best_section", "render", "rows_ledger", "tier_tag"]
