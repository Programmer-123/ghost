"""The tactics report as one self-contained HTML page, in equiplab's and svimport's look. Owner: aryan.

report.page's CSS and fonts inlined, inline SVG, no external request. Pure black; orange #FF8A3D is the player
(their points, their patterns), cyan #5BE7F0 the best pattern: the one that won the largest share of points and
passes both the shot gate and the correction for many comparisons. Amber marks MOCK. Page 1 holds the two or three
biggest findings in plain words; page 2 the detail.

Every number on the page is a ledger entry's shown text with its label beside it (numbers.py). Before anything is
written, page() runs report.check's number check (a numeral with no ledger entry refuses the page) and screen() on
every finding: a finding must begin "In this set" (or "In these sets"), say what happened in so many points, and
hold no technique advice and no promise (a blocked finding refuses the page).
"""

from __future__ import annotations

import html
import re
from typing import Any

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from tactics import features as ft
from tactics import gate
from tactics.analysis import PRESSURE_WORDS, classes_used
from tactics.numbers import Ledger

YOU, BEST, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
e = html.escape
N_ = dict[str, dict[str, Any]]
# Words a finding may never hold: technique (Ghost does not push textbook technique) and promises.
TECHNIQUE = ("grip", "swing", "racket face", "elbow", "wrist", "shoulder", "knee", "hip", "stance", "footwork",
             "follow-through", "follow through", "backswing", "contact point", "technique", "pronation",
             "kinetic chain",
             "split step", "unit turn", "weight transfer")
PROMISE = ("will win", "you will", "guarantee", "always", "should", "must", "best way", "sure to", "certain to",
           "never miss")
OPENERS = ("In this set", "In these sets")
SOURCE_WORDS = {"rallytrack": "Your filmed rallies (rallytrack's shot table)",
                "svimport": "Your SwingVision import (IMPORTED, SwingVision's own numbers)"}
CLASS_WORDS = {"MEASURED": "MEASURED bounces: seen on both sides of the touch-down, on a person's court clicks",
               "PREDICTED": "PREDICTED bounces: placed by sound or the flight model (rallytrack's why_predicted)",
               "MOCK": "MOCK bounces that would count as seen on both sides",
               "PREDICTED (MOCK)": "MOCK bounces placed with one side seen: they would be PREDICTED",
               "COUNT": "typed by hand on the points sheet, or a count of rows",
               "IMPORTED": "SwingVision's own calls and bounces", "IMPORTED (MOCK)": "a made-up SwingVision import"}


class PageError(ValueError):
    """A page with a number the ledger does not hold, or a finding the screen blocks (never written)."""


def screen(text: str) -> str:
    """Refuse a finding that gives technique advice or a promise, or is not said of this set's points."""
    plain = check.visible_text(text).strip()
    low = plain.lower()
    for w in TECHNIQUE + PROMISE:
        if re.search(r"\b" + re.escape(w) + r"s?\b", low):
            raise PageError(f"a finding holds {w!r}: findings say what happened in this set, never how to hit "
                            f"or what will happen: {plain}")
    if not plain.startswith(OPENERS):
        raise PageError(f"a finding must begin {OPENERS[0]!r}: {plain}")
    if " of " not in plain:
        raise PageError(f"a finding must say how many points of how many: {plain}")
    return text


def n(N: N_, key: str, with_tag: bool = False) -> str:
    ent = N[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


# ---- the ledger -------------------------------------------------------------------------------------------------

def share_label(cls: str, mock: bool) -> str:
    if cls == "COUNT":
        return "MOCK" if mock else "COUNT"
    return cls


def _share(L: Ledger, key: str, s: dict[str, Any], label: str, what: str) -> None:
    L.count(f"{key}.k", s["k"], f"{what}: points won", unit="n")
    L.count(f"{key}.n", s["n"], f"{what}: points", unit="n")
    if s["n"]:
        L.add(f"{key}.share", 100 * s["share"], "%", label, f"{what}: share of points won")
        L.add(f"{key}.lo", 100 * s["lo"], "%", label, f"{what}: Wilson 95% interval, low end")
        L.add(f"{key}.hi", 100 * s["hi"], "%", label, f"{what}: Wilson 95% interval, high end")


def _cmp(L: Ledger, key: str, g: dict[str, Any], label: str, what: str) -> None:
    c = g["cmp"]
    L.add(f"{key}.h", c["h"], "h", label, f"{what}: Cohen's h against the rest")
    if c["need"] < gate.MAX_NEEDED:
        L.count(f"{key}.need", c["need"], f"{what}: points each group needs by the shot gate")
    L.add(f"{key}.q", g.get("q"), "p", label, f"{what}: Benjamini-Hochberg q")


def build_ledger(rep: dict[str, Any]) -> Ledger:
    mock = rep["mock"]
    L = Ledger(mock=mock)
    L.set("set.k", gate.GATE_K, "k", "the shot gate's constant, 2 (z_0.975 + z_0.80)^2, fixpolicy's")
    L.set("set.ci", 100 * gate.CI_LEVEL, "%", "the Wilson interval's level")
    L.set("set.fdr", 100 * gate.FDR, "%", "the Benjamini-Hochberg false discovery rate")
    L.set("set.min", gate.MIN_PER_GROUP, "points", "the fewest points a group is compared on")
    L.set("set.depth_mid", ft.DEPTH_MID_M, "m", "short: inside the service line, beyond the net")
    L.set("set.depth_deep", ft.DEPTH_DEEP_M, "m", "deep: beyond this, beyond the net")
    L.set("set.middle", ft.MIDDLE_M, "m", "the middle: within this of the centre line")
    L.set("set.box_t", ft.BOX_W_M / 3, "m", "a serve's T: within this of the centre line")
    L.set("set.box_w", 2 * ft.BOX_W_M / 3, "m", "a serve out wide: beyond this from the centre line")
    edges = sorted({v for lo, hi in ft.LENGTH_BANDS for v in (lo, hi) if v is not None})
    for v in edges:
        L.set(f"set.len{v}", v, "n", "a rally length band's edge, in shots")
    L.set("set.thirty", 30, "n", "the score 30-30")
    for v in (0, 50, 100):
        L.set(f"set.axis{v}", v, "%", "the chart's axis")
    res = rep["result"]
    for i, s in enumerate(res["set_scores"]):
        L.count(f"res.s{i}.w", s["wearer"], "games you won in this set", unit="n")
        L.count(f"res.s{i}.o", s["other"], "games the other player won in this set", unit="n")
    if not res["finished"] and (res["games_now"]["wearer"] or res["games_now"]["other"]):
        L.count("res.now.w", res["games_now"]["wearer"], "games you have in the unfinished set", unit="n")
        L.count("res.now.o", res["games_now"]["other"], "games the other player has in the unfinished set", unit="n")
    L.count("pts.n", rep["n_points"], "points on the sheet")
    L.count("tests.m", rep["m_tests"], "comparisons corrected together", unit="n")
    nt = rep["notes"]
    L.count("rt.rallies", nt["rallies_in_table"], "rallies in the shot table", unit="n")
    L.count("rt.used", nt["rallies_used"], "rallies matched to a point on the sheet", unit="n")
    L.count("rt.unused", len(nt["rallies_not_on_sheet"]), "rallies in the table with no point on the sheet", unit="n")
    L.count("rt.missing", len(nt["sheet_rallies_not_in_table"]), "points whose rally is not in the table", unit="n")
    L.count("rt.clash", nt["hitter_clash"], "rallies where the watch's hitter disagrees with the typed server",
            unit="n")
    L.count("rt.noserve", nt["no_patterns"] - nt["hitter_clash"], "rallies whose first shot is not a serve",
            unit="n")
    for s in rep["sources"]:
        src = s["name"]
        base = "MOCK" if mock else ("COUNT" if src == "rallytrack" else s["pressure"]["cls"])
        for part in ("all", "serve", "return"):
            _share(L, f"{src}.ov.{part}", s["overall"][part], base, f"{src}: points won ({part})")
        pw = s["pressure"]
        _share(L, f"{src}.pw", pw, base, f"{src}: pressure points won")
        _share(L, f"{src}.pw.rest", pw["rest"], base, f"{src}: other points won")
        _cmp(L, f"{src}.pw", pw, base, f"{src}: pressure against other points")
        for kd in pw["kinds"]:
            _share(L, f"{src}.pk.{kd['kind']}.{kd['side'] or 'all'}", kd, base, f"{src}: {kd['kind']} {kd['side']}")
        for g in s["groups"] + s["pp"]:
            lab = share_label(g["cls"], mock)
            _share(L, g["id"], g, lab, g["id"])
            _share(L, f"{g['id']}.rest", g["rest"], lab, f"{g['id']}: the rest")
            _cmp(L, g["id"], g, lab, g["id"])
    return L


# ---- words ------------------------------------------------------------------------------------------------------

def scope(rep: dict[str, Any]) -> str:
    played = len(rep["result"]["set_scores"]) + (0 if rep["result"]["finished"] else 1)
    return OPENERS[0] if played <= 1 else OPENERS[1]


def cat_words(N: N_, fam: str, cat: str) -> str:
    """A category in plain words; the length bands' numerals come from the ledger."""
    if fam == "length":
        lo, _, hi = cat.rstrip("+").partition("-")
        if hi:
            return f"rallies of {n(N, f'set.len{lo}')} to {n(N, f'set.len{hi}')} shots"
        return f"rallies of {n(N, f'set.len{lo}')} or more shots"
    return e(ft.say(fam, cat))


def subject(N: N_, g: dict[str, Any]) -> str:
    fam, cat = g["family"], g["cat"]
    w = cat_words(N, fam, cat)
    if fam == "serve_place":
        return f"your first serve went {w}"
    if fam == "serve_in":
        return f"you played the point {w}"
    if fam == "return_depth":
        return "your return missed" if cat == "missed" else f"your return landed {w}"
    if fam == "length":
        return f"the point was one of the {w}"
    if cat == "missed":
        return "your last shot missed (out or into the net)"
    if fam == "last_depth":
        return f"your last shot landed {w}"
    return f"your last shot went {w}"


def of(N: N_, key: str) -> str:
    return f"{n(N, key + '.k')} of {n(N, key + '.n')}"


def pct(N: N_, key: str) -> str:
    return n(N, key + ".share") if key + ".share" in N else ""


def verdict(N: N_, key: str, g: dict[str, Any]) -> str:
    c = g["cmp"]
    if g.get("called"):
        return (f"This passes the shot gate and the correction for {n(N, 'tests.m')} comparisons made at once "
                f"(q {n(N, key + '.q')}).")
    if c["passes_gate"]:
        return (f"It passes the shot gate but not the correction for {n(N, 'tests.m')} comparisons made at once "
                f"(q {n(N, key + '.q')}), so it is not called.")
    if key + ".need" in N:
        return f"Too few points to compare: the shot gate needs {n(N, key + '.need')} in each group."
    return "There is no gap here to compare."


def cell_verdict(N: N_, key: str, g: dict[str, Any]) -> str:
    c = g["cmp"]
    if g.get("called"):
        return f'<span class="called">called</span> <span class="n">q {n(N, key + ".q")}</span>'
    if c["passes_gate"]:
        return f'gate passed, not the correction <span class="n">q {n(N, key + ".q")}</span>'
    if key + ".need" in N:
        return f'<span class="soft">described: the gate needs {n(N, key + ".need")}</span>'
    return '<span class="soft">described</span>'


def _cls_note(g: dict[str, Any]) -> str:
    c = g["cls"]
    if c in ("PREDICTED", "PREDICTED (MOCK)"):
        return " These bounces are PREDICTED (MOCK when made up): placed, not seen on both sides."
    if g["source"] == "svimport":
        return " From your SwingVision import: SwingVision&rsquo;s own calls."
    return ""


def findings(rep: dict[str, Any], N: N_) -> list[str]:
    """Page 1's two or three findings, each screened."""
    sc = scope(rep)
    out = []
    if rep["best"]:
        g = rep["best"][0]
        k = g["id"]
        out.append(f"{sc}, when {subject(N, g)}, you won {of(N, k)} points ({pct(N, k)}). On the other points of "
                   f"this kind you won {of(N, k + '.rest')} points ({pct(N, k + '.rest')}). {verdict(N, k, g)}"
                   f"{_cls_note(g)}")
    elif rep["top_described"]:
        g = rep["top_described"][0]
        k = g["id"]
        out.append(f"{sc}, no pattern passes both the shot gate and the correction for {n(N, 'tests.m')} "
                   f"comparisons made at once. The highest share of points won with at least {n(N, 'set.min')}: "
                   f"when {subject(N, g)}, you won {of(N, k)} points ({pct(N, k)}). {verdict(N, k, g)}{_cls_note(g)}")
    s0 = rep["sources"][0]
    pw = s0["pressure"]
    if pw["n"] and pw["rest"]["n"]:
        k = "rallytrack.pw"
        out.append(f"{sc}, you won {of(N, k)} pressure points ({pct(N, k)}; pressure points are break points, deuce, "
                   f"set points and {n(N, 'set.thirty')}-{n(N, 'set.thirty')}) and {of(N, k + '.rest')} other points "
                   f"({pct(N, k + '.rest')}). {verdict(N, k, pw)}")
    g = (rep["pp_called"] or rep["pp_big"] or [None])[0]
    if g is not None:
        k = g["id"]
        out.append(f"{sc}, under pressure {subject(N, g)} on {of(N, k)} points ({pct(N, k)}); on other points on "
                   f"{of(N, k + '.rest')} ({pct(N, k + '.rest')}). {verdict(N, k, g)}{_cls_note(g)}")
    return [screen(t) for t in out]


# ---- the chart ----------------------------------------------------------------------------------------------------

def chart_groups(rep: dict[str, Any]) -> list[dict[str, Any]]:
    """The groups of the best pattern's family and class, or of the largest last-shot family."""
    s0 = rep["sources"][0]
    if rep["best"]:
        b = rep["best"][0]
        src = next(s for s in rep["sources"] if s["name"] == b["source"])
        return [g for g in src["groups"] if g["family"] == b["family"] and g["cls"] == b["cls"]]
    pool = [g for g in s0["groups"] if g["family"] == "last_combo"]
    if not pool:
        pool = s0["groups"]
    if not pool:
        return []
    cls = max({g["cls"] for g in pool}, key=lambda c: sum(g["n"] for g in pool if g["cls"] == c))
    fam = max({g["family"] for g in pool}, key=lambda f: sum(g["n"] for g in pool if g["family"] == f))
    return [g for g in pool if g["cls"] == cls and g["family"] == fam]


def chart(rep: dict[str, Any], N: N_) -> str:
    gs = chart_groups(rep)
    if not gs:
        return ""
    best_id = rep["best"][0]["id"] if rep["best"] else None
    W, left, right, rh = 540.0, 172.0, 70.0, 17.0
    H = rh * len(gs) + 26
    span = W - left - right

    def X(v: float) -> float:
        return left + v * span

    fam = gs[0]["family"]
    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="share of points won by '
           f'{e(ft.FAMILIES[fam][0])}, with 95% intervals">']
    for v in (0, 50, 100):
        x = X(v / 100)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="2" y2="{H - 14:.1f}" stroke="#2a2a2a" stroke-width="0.8"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 3:.1f}" fill="#8a8a8a" font-size="8" text-anchor="middle" '
                   f'font-family="DM Mono, monospace">{e(N[f"set.axis{v}"]["shown"])}</text>')
    for i, g in enumerate(gs):
        y = 4 + rh * i
        best = g["id"] == best_id
        col = BEST if best else YOU
        op = "0.9" if g["n"] >= gate.MIN_PER_GROUP else "0.35"
        label = check.visible_text(cat_words(N, g["family"], g["cat"]))
        out.append(f'<text x="4" y="{y + 10:.1f}" fill="{"#fff" if best else "#d8d8d8"}" font-size="8.6" '
                   f'font-family="DM Mono, monospace">{e(label[:36])}</text>')
        out.append(f'<rect x="{left:.0f}" y="{y + 3:.1f}" width="{span:.0f}" height="8" fill="#121212"/>')
        out.append(f'<rect x="{left:.0f}" y="{y + 3:.1f}" width="{g["share"] * span:.1f}" height="8" fill="{col}" '
                   f'fill-opacity="{op}"/>')
        out.append(f'<line x1="{X(g["lo"]):.1f}" x2="{X(g["hi"]):.1f}" y1="{y + 7:.1f}" y2="{y + 7:.1f}" '
                   f'stroke="#fff" stroke-opacity="0.7" stroke-width="1"/>')
        txt = f'{N[g["id"] + ".k"]["shown"]} of {N[g["id"] + ".n"]["shown"]}'
        out.append(f'<text x="{W - right + 6:.1f}" y="{y + 10:.1f}" fill="{col}" font-size="8.4" '
                   f'font-family="DM Mono, monospace">{e(txt)}</text>')
    out.append("</svg>")
    return "".join(out)


# ---- the page -----------------------------------------------------------------------------------------------------

def _score_line(rep: dict[str, Any], N: N_) -> str:
    res = rep["result"]
    sets = [f"{n(N, f'res.s{i}.w')}-{n(N, f'res.s{i}.o')}" for i in range(len(res["set_scores"]))]
    if "res.now.w" in N:
        sets.append(f"{n(N, 'res.now.w')}-{n(N, 'res.now.o')} (unfinished)")
    games = ", ".join(sets) if sets else "no set finished"
    return f'<span class="lab">you first: {games}</span>'


def _head(rep: dict[str, Any], N: N_) -> list[str]:
    title = "What won you points"
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>Ghost tactics: {e(title)}</title>",
           f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>", '<div class="sheet p1">',
           '<header class="head"><div>',
           '<div class="lab">Ghost &middot; tennis &middot; match and tactics &middot; report</div>',
           f"<h1>{e(title)}</h1></div>",
           f'<div class="meta">{_score_line(rep, N)}<span class="lab">{n(N, "pts.n")} on the sheet</span>'
           f'{tag("MOCK" if rep["mock"] else "COUNT")}</div></header>']
    if rep["mock"]:
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> A made-up practice match from python -m '
                   "tactics mock: no footage, no real player, no real score. Its generator plants a few patterns "
                   "and its seed was picked so they show; docs/frontier/TACTICS.md says which.</div>")
    return out


def _detail_table(rep: dict[str, Any], N: N_, s: dict[str, Any], fam: str, cls: str) -> str:
    gs = [g for g in s["groups"] if g["family"] == fam and g["cls"] == cls]
    if not gs:
        return ""
    best_id = rep["best"][0]["id"] if rep["best"] else None
    rows = []
    for g in gs:
        k = g["id"]
        mark = ' class="best"' if k == best_id else ""
        rows.append(f"<tr{mark}><td>{cat_words(N, fam, g['cat'])}</td><td class=\"r\">{of(N, k)}</td>"
                    f"<td class=\"r\">{pct(N, k)}<span class=\"iv\">{n(N, k + '.lo')} to {n(N, k + '.hi')}</span></td>"
                    f"<td class=\"r\">{pct(N, k + '.rest')}</td><td>{cell_verdict(N, k, g)}</td></tr>")
    return (f'<h3 class="lab">{e(ft.FAMILIES[fam][0])} {tag(share_label(cls, rep["mock"]))}</h3>'
            '<table class="ev"><thead><tr><th class="lab">Pattern</th><th class="lab r">Won</th>'
            '<th class="lab r">Share</th><th class="lab r">Rest</th><th class="lab">Verdict</th></tr></thead>'
            "<tbody>" + "".join(rows) + "</tbody></table>")


def _pressure_detail(rep: dict[str, Any], N: N_, s: dict[str, Any]) -> str:
    src = s["name"]
    pw = s["pressure"]
    rows = []
    for kd in pw["kinds"]:
        k = f"{src}.pk.{kd['kind']}.{kd['side'] or 'all'}"
        name = PRESSURE_WORDS[kd["kind"]]
        if kd["kind"] == "thirty_all":
            name = f"{n(N, 'set.thirty')}-{n(N, 'set.thirty')} points"
        side = {"for": " for you", "against": " against you"}.get(kd["side"], "")
        rows.append(f"<tr><td>{name}{side}</td><td class=\"r\">{of(N, k)}</td><td class=\"r\">{pct(N, k)}"
                    f"<span class=\"iv\">{n(N, k + '.lo')} to {n(N, k + '.hi')}</span></td></tr>")
    k = f"{src}.pw"
    rows.append(f"<tr><td><strong>all pressure points</strong></td><td class=\"r\">{of(N, k)}</td>"
                f"<td class=\"r\">{pct(N, k)}</td></tr>")
    rows.append(f"<tr><td>all other points</td><td class=\"r\">{of(N, k + '.rest')}</td>"
                f"<td class=\"r\">{pct(N, k + '.rest')}</td></tr>")
    out = ['<table class="pk"><thead><tr><th class="lab">Points won</th><th class="lab r">Won</th>'
           '<th class="lab r">Share</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>",
           f'<p class="soft">Pressure against other points: {cell_verdict(N, k, pw)}.</p>']
    big = [g for g in s["pp"] if min(g["n"], g["rest"]["n"]) >= gate.MIN_PER_GROUP]
    pp = sorted(big or s["pp"], key=lambda g: (not g.get("called"), -abs(g["cmp"]["h"] or 0)))
    if pp:
        prow = []
        for g in pp[:12]:
            k = g["id"]
            prow.append(f"<tr><td>{e(ft.FAMILIES[g['family']][0])}: {cat_words(N, g['family'], g['cat'])} "
                        f"{tag(share_label(g['cls'], rep['mock']))}</td><td class=\"r\">{of(N, k)} "
                        f"({pct(N, k)})</td><td class=\"r\">{of(N, k + '.rest')} ({pct(N, k + '.rest')})</td>"
                        f"<td>{cell_verdict(N, k, g)}</td></tr>")
        out.append(f'<h3 class="lab">Your patterns under pressure: the largest changes, with at least '
                   f'{n(N, "set.min")} points each side when there are any</h3>'
                   '<div class="wrap"><table class="pp"><thead><tr><th class="lab">Pattern</th>'
                   '<th class="lab r">Under pressure</th>'
                   '<th class="lab r">Other points</th><th class="lab">Verdict</th></tr></thead><tbody>'
                   + "".join(prow) + "</tbody></table></div>")
    return "\n".join(out)


def _source_section(rep: dict[str, Any], N: N_, s: dict[str, Any]) -> str:
    src = s["name"]
    ov = s["overall"]
    out = [f'<section class="src"><h2>{e(SOURCE_WORDS[src])}</h2>',
           f"<p>All points: won {of(N, f'{src}.ov.all')} ({pct(N, f'{src}.ov.all')}). On your serve "
           f"{of(N, f'{src}.ov.serve')} ({pct(N, f'{src}.ov.serve')}); returning {of(N, f'{src}.ov.return')} "
           f"({pct(N, f'{src}.ov.return')}).</p>"]
    for cls in classes_used(s):
        out.append(f'<p class="clsnote">{tag(share_label(cls, rep["mock"]))} {e(CLASS_WORDS.get(cls, cls))}. '
                   "Counted apart, never pooled with another class.</p>")
    out.append('<div class="cols2">')
    for fam in ft.FAMILIES:
        for cls in classes_used(s):
            t = _detail_table(rep, N, s, fam, cls)
            if t:
                out.append(f"<div>{t}</div>")
    out.append("</div>")
    out.append(f'<h3 class="lab">Pressure points</h3>{_pressure_detail(rep, N, s)}')
    out.append("</section>")
    return "\n".join(out)


def _method(rep: dict[str, Any], N: N_) -> str:
    return "\n".join([
        '<section class="how"><h2>How to read this</h2>',
        f"<p><strong>Expected value</strong> here is the share of points won. Each share has its Wilson "
        f"{n(N, 'set.ci')} interval. A pattern is compared with the rest of its kind only when both hold enough "
        f"points for the gap seen: the shot gate of the fix policy, ceil({n(N, 'set.k')} / h&sup2;) points each, "
        f"h Cohen&rsquo;s h, and never fewer than {n(N, 'set.min')}. Below the gate a pattern is described (its own "
        "points won) and not compared.</p>",
        f"<p><strong>Many patterns at once.</strong> This report makes {n(N, 'tests.m')} comparisons. Looking at "
        "that many, some would stand out by luck alone, so every p value is corrected together "
        f"(Benjamini-Hochberg, false discovery rate {n(N, 'set.fdr')}). A pattern is called only when it passes "
        "the gate and the correction. A called pattern is what happened in these points, a lead to test in the "
        "next set, not a promise.</p>",
        f"<p><strong>The patterns.</strong> Depth beyond the net: short inside {n(N, 'set.depth_mid')}, deep beyond "
        f"{n(N, 'set.depth_deep')}. Direction: from where the ball before it bounced (standing in for where you "
        f"hit it) to where your shot bounced, the middle within {n(N, 'set.middle')} of the centre line. A first "
        f"serve&rsquo;s T within {n(N, 'set.box_t')} of the centre line, wide beyond {n(N, 'set.box_w')}. "
        f"Every edge is ASSUMED, set before any session {tag('ASSUMED')}.</p>",
        "<p><strong>Who hit.</strong> Shots alternate from the typed server. "
        f"{n(N, 'rt.clash')} rallies where the watch&rsquo;s hitter disagreed and {n(N, 'rt.noserve')} whose first "
        "shot was not a serve give no shot patterns. "
        f"{n(N, 'rt.used')} of the table&rsquo;s {n(N, 'rt.rallies')} rallies matched a point on the sheet; "
        f"{n(N, 'rt.unused')} did not, and {n(N, 'rt.missing')} points name a rally the table does not have.</p>",
        "</section>"])


def _foot(rep: dict[str, Any]) -> list[str]:
    return ["<footer>",
            "<p>Report only: nothing here changes Ghost&rsquo;s coaching. This report is about where points were "
            "won, not about how to hit the ball: it gives no technique advice. The score is typed by hand on the "
            "points sheet, so every count from it is COUNT.</p>",
            f'<p class="lab legend">{tag("MEASURED")} seen by code {tag("PREDICTED")} placed, not seen '
            f'{tag("COUNT")} typed by hand or counted {tag("ASSUMED")} a setting {tag("MOCK")} made up '
            f'{tag("IMPORTED")} SwingVision&rsquo;s</p>', "</footer>"]


def page(rep: dict[str, Any]) -> tuple[str, N_]:
    """(the HTML, the ledger as JSON); refuses (PageError) a numeral the ledger lacks or a blocked finding."""
    L = build_ledger(rep)
    N = L.as_json()
    out = _head(rep, N)
    fs = findings(rep, N)
    out.append('<section class="find"><h2>The biggest findings</h2><ol class="big-list">')
    for i, f in enumerate(fs):
        cls = ' class="lead"' if i == 0 and rep["best"] else ""
        out.append(f"<li{cls}>{f}</li>")
    out.append("</ol></section>")
    fig = chart(rep, N)
    if fig:
        g0 = chart_groups(rep)[0]
        out.append(f'<section class="fig"><h2>{e(ft.FAMILIES[g0["family"]][0])}: share of points won '
                   f'{tag(share_label(g0["cls"], rep["mock"]))}</h2><figure>{fig}</figure>'
                   '<p class="key"><span class="k-you">orange: your points won, faint below the shot gate&rsquo;s '
                   'floor</span><span class="k-ghost">cyan: the best called pattern</span><span>white: the '
                   f'{n(N, "set.ci")} interval</span></p></section>')
    out.append(f'<p class="soft p1note">Each share is points won in these points, with its interval. A pattern is '
               f"called only when it passes the shot gate and the correction for {n(N, 'tests.m')} comparisons; "
               "everything else is described. The detail is on page 2.</p>")
    out.append("</div>")
    out.append('<div class="sheet p2"><header class="head"><div><div class="lab">Ghost &middot; tactics &middot; '
               "detail</div><h1>The detail</h1></div></header>")
    for s in rep["sources"]:
        out.append(_source_section(rep, N, s))
    out.append(_method(rep, N))
    out += _foot(rep)
    out.append("</div></main></body></html>")
    text = "\n".join(out)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    if check.external_urls(text):
        raise PageError("the page would make an external request")
    return text, N


CSS = """
.find ol{margin:0;padding-left:6mm}.find li{font-weight:200;font-size:12.4pt;line-height:1.36;margin:0 0 2.4mm}
.find li .num{color:#FF8A3D;font-size:13.4pt}.find li.lead .num{color:#5BE7F0}
.find li.lead{border-left:1px solid #5BE7F0;padding-left:3mm;margin-left:-3mm}
.p1note{font-size:8.2pt;margin:2mm 0 0}
table.ev,table.pk,table.pp{font-size:7.8pt}table .iv{display:block;font-size:6.8pt;color:#8a8a8a}
table.ev tr.best td{color:#5BE7F0}table.ev tr.best td .num{color:#5BE7F0}
.called{color:#5BE7F0}.clsnote{font-size:7.8pt;margin:.6mm 0}
h3.lab{margin:2.5mm 0 1mm;font-weight:400}.cols2{display:grid;grid-template-columns:1fr 1fr;gap:2mm 6mm}
.wrap{overflow-x:auto}
@media (max-width:640px){main{padding:6mm 4mm}.cols2{grid-template-columns:1fr}
  .head,.p1 .head{grid-template-columns:1fr}.meta,.p1 .meta{justify-content:flex-start;flex-wrap:wrap}
  .p1 .head .lab{white-space:normal}}
"""


__all__ = ["CSS", "OPENERS", "PageError", "PROMISE", "TECHNIQUE", "build_ledger", "findings", "page", "screen"]
