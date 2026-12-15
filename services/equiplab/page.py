"""The lab's report as one self-contained HTML page: the verdict, the noise floor, a strip chart per goal.
Owner: aryan.

In the report package's look: report.page's CSS and its fonts inlined, inline SVG, no external request. Every
number on the page is a ledger entry's shown text (numbers.py) with its label beside it, and report.check's
number check runs on the page before anything is written (page() raises when a numeral has no ledger entry).

- Orange #FF8A3D dots: what the player did, one per shot (one per block for the zone goal, a share per shot
  means nothing). A white tick: the kit's median (pace, depth), its share (zone) or its spread (consistency),
  with the 95% interval as a line. A cyan #5BE7F0 marker: the better kit, only when the plan's rule called one.
- The kits are shown as stated (ASSUMED): Ghost never measured a string tension or any property of a frame.
- What was not measured (spin, feel, the kit itself) is said on the page.
- The sentences that read the numbers for the player are Ghost's coaching text, tagged so.
"""

from __future__ import annotations

import html
import math
from typing import Any

import numpy as np

from report import check
from report.page import CSS as REPORT_CSS
from report.page import _font_face, tag

from equiplab import analysis as an, plan as pl, stats
from equiplab.numbers import Ledger

YOU, GHOST, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
COACH_TAG = "Ghost's coaching text"
e = html.escape


class PageError(ValueError):
    """A page with a number the ledger does not hold (never written)."""


# ---- the ledger ----------------------------------------------------------------------------------------------

def _p(i: int, goal: str) -> str:
    return f"s{i}.{goal}"


def _kit_numbers(L: Ledger, plan: dict[str, Any]) -> None:
    for which in ("A", "B"):
        for j, tok in enumerate(check.numerals(plan["kit"][which])):
            L.add(f"kit.{which}.{j}", float(tok), "stated", plan["kit"]["label"], f"kit {which} as you stated it",
                  text=tok)


def _add_goal(L: Ledger, key: str, res: dict[str, Any], dl: str, pr: str) -> None:
    g = an.GOALS[res["goal"]]
    f = g.factor
    for kit in ("A", "B"):
        k = res["kits"][kit]
        L.count(f"{key}.{kit}.n", k["n"], f"kit {kit}'s shots with the {g.key} measured, in the blocks that count")
        L.count(f"{key}.{kit}.k", k["k"], f"kit {kit}'s blocks that count", unit="n")
        s = k.get("summary")
        if s:
            what = {"median": "median", "share": "share in the zone", "spread": "SD of the point"}[s["kind"]]
            L.add(f"{key}.{kit}.value", s["value"] * f, g.unit, dl, f"kit {kit}'s {what}")
            L.add(f"{key}.{kit}.low", s["low"] * f, g.unit, dl, f"kit {kit}'s {what}, 95% interval low end")
            L.add(f"{key}.{kit}.high", s["high"] * f, g.unit, dl, f"kit {kit}'s {what}, 95% interval high end")
            if s["kind"] == "share":
                L.count(f"{key}.{kit}.in", s["in"], f"kit {kit}'s shots in the zone")
        if k.get("unc") is not None:
            L.add(f"{key}.{kit}.unc", k["unc"] * f, g.unit, dl, f"kit {kit}: the median of each shot's own "
                  "measurement uncertainty")
    if res.get("shot_sd") is not None and math.isfinite(res["shot_sd"]):
        L.add(f"{key}.shot_sd", res["shot_sd"] * f, g.diff_unit, dl, "your shot-to-shot SD within a kit")
    t = res.get("test")
    if t:
        L.add(f"{key}.diff", abs(t["diff_raw"]) * f, g.diff_unit, dl, "B's blocks less A's, size (block means)")
        L.add(f"{key}.p", t["p"], "p", dl, "two-sided block permutation p")
    d = res.get("d")
    if d:
        L.add(f"{key}.d", d["d"], "d", dl, "d, B less A in the better direction, over the pooled shot SD")
        L.add(f"{key}.d_low", d["low"], "d", dl, "d, 95% interval low end")
        L.add(f"{key}.d_high", d["high"], "d", dl, "d, 95% interval high end")
    fl = res.get("floor")
    if fl:
        L.add(f"{key}.floor", fl["floor"] * f, g.diff_unit, pr, "noise floor: the smallest kit difference your own "
              "block-to-block spread can detect at 80% power, two-sided 5%")
    if res.get("kind") == "more":
        L.count(f"{key}.need", res["need"], "shots needed (both kits) from the gate", unit="n")
    c = res.get("checks") or {}
    o, fa, w = c.get("order") or {}, c.get("fatigue") or {}, c.get("warmup") or {}
    if o:
        L.add(f"{key}.order.later", abs(o["b_later_by"]), "blocks", "COUNT", "how much later B's blocks came")
        if o.get("adjusted") is not None:
            L.add(f"{key}.order.adjusted", abs(o["adjusted"]) * f, g.diff_unit, dl, "the gap allowing for a "
                  "steady drift through the session (least squares on kit and position)")
    if fa.get("second_less_first") is not None:
        L.add(f"{key}.fatigue.diff", abs(fa["second_less_first"]) * f, g.diff_unit, dl, "second half less first")
        L.add(f"{key}.fatigue.p", fa["p"], "p", dl, "two-sided block permutation p, second half against first")
    if fa.get("adjusted") is not None:
        L.add(f"{key}.fatigue.adjusted", abs(fa["adjusted"]) * f, g.diff_unit, dl, "the gap allowing for halves")
    if w.get("gap_without_first_pair") is not None:
        L.add(f"{key}.warmup.gap", abs(w["gap_without_first_pair"]) * f, g.diff_unit, dl, "the gap without pair one")
    if w.get("first_minutes") is not None:
        L.add(f"{key}.warmup.minutes", w["first_minutes"], "min", dl, "minutes after the warm-up at the first shot")


def ledger(sc: dict[str, Any], plan: dict[str, Any]) -> Ledger:
    """Every number the page shows (module doc)."""
    L = Ledger(mock=bool(sc["mock"]))
    dl, pr = L.data_label(), L.pred_label()
    L.count("plan.blocks", plan["n_blocks"], "blocks in the plan", unit="n")
    L.count("plan.per_block", plan["per_block"], "shots per block in the plan")
    L.count("plan.per_kit", plan["gate"]["per_kit_needed"], "shots per kit the gate needs for the smallest effect")
    L.count("plan.shots_needed", plan["gate"]["shots_needed"], "shots the gate needs, both kits", unit="n")
    L.count("plan.min_blocks", pl.MIN_BLOCKS_EACH, "blocks of each kit the test needs", unit="n")
    L.count("plan.min_scored", plan["rule"]["min_scored_per_block"], "shots with the goal measured a block needs")
    L.add("plan.min_d", plan["min_d"], "sd", "ASSUMED", "the smallest effect worth calling, in your own shot SDs")
    L.add("plan.alpha", plan["rule"]["alpha"] * 100, "%", "ASSUMED", "the test's two-sided level")
    L.add("plan.power", plan["rule"]["power"] * 100, "%", "ASSUMED", "the gate's and the noise floor's power")
    L.add("plan.ci", stats.CI_LEVEL * 100, "%", "ASSUMED", "the level of every interval shown")
    L.add("plan.warmup", pl.WARMUP_MIN, "min", "ASSUMED", "minutes after the warm-up the plan asks for")
    L.add("plan.order_share", pl.ORDER_SHARE * 100, "%", "ASSUMED", "order explains the gap below this share")
    _kit_numbers(L, plan)
    for i, s in enumerate(sc["sessions"], start=1):
        L.count(f"s{i}.shots", s["shots"], f"{s['name']}: shots read")
        for goal, res in s["goals"].items():
            if res.get("measured"):
                _add_goal(L, _p(i, goal), res, dl, pr)
                _axis(L, _p(i, goal), sc, goal, dl)
    return L


def _plotted(res: dict[str, Any], kit: str) -> list[float]:
    g = an.GOALS[res["goal"]]
    used = [b for b in res["blocks"] if b["used"] and b["kit"] == kit]
    if res["goal"] == "zone":
        return [b["mean"] * g.factor for b in used if b["mean"] is not None]
    return [v * g.factor for b in used for v in b["vals"]]


def _axis(L: Ledger, key: str, sc: dict[str, Any], goal: str, dl: str) -> None:
    """The chart's axis ends, once per goal (the first session holds them), from every session's plotted values."""
    if not key.startswith("s1."):
        return
    vals, marks = [], []
    for s in sc["sessions"]:
        res = s["goals"][goal]
        if not res.get("measured"):
            continue
        for kit in ("A", "B"):
            vals += _plotted(res, kit)
            sm = res["kits"][kit].get("summary")
            if sm:
                marks += [sm["low"] * an.GOALS[goal].factor, sm["high"] * an.GOALS[goal].factor]
    allv = [v for v in vals + marks if math.isfinite(v)]
    if not allv:
        return
    lo, hi = min(allv), max(allv)
    if goal == "zone":
        lo, hi = 0.0, 100.0
    else:
        pad = 0.04 * (hi - lo or 1.0)
        lo, hi = lo - pad, hi + pad
        if goal == "consistency":
            lo = 0.0
    unit = an.GOALS[goal].unit
    L.add(f"chart.{goal}.lo", lo, unit, dl, "the chart's left end, from the shots plotted")
    L.add(f"chart.{goal}.hi", hi, unit, dl, "the chart's right end, from the shots plotted")


# ---- pieces --------------------------------------------------------------------------------------------------

def n(N: dict[str, dict[str, Any]], key: str, with_tag: bool = True) -> str:
    ent = N[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


def ctag() -> str:
    return f'<span class="tag">[ {e(COACH_TAG)} ]</span>'


def _day(name: str) -> str:
    return an.session_date(name) or name


def _kit_line(plan: dict[str, Any], which: str) -> str:
    return f'<strong>Kit {which}</strong> {e(plan["kit"][which])}'


def explain(sc: dict[str, Any], i: int, N: dict[str, dict[str, Any]]) -> str:
    """One session's verdict on the plan's goal, read for the player (Ghost's coaching text)."""
    s = sc["sessions"][i - 1]
    goal = sc["goal"]
    res = s["goals"][goal]
    g = an.GOALS[goal]
    key = _p(i, goal)
    words = e(res["words"])
    kind = res["kind"]
    if kind in ("A", "B"):
        other = "A" if kind == "B" else "B"
        return (f"On {words}, kit {kind}&rsquo;s blocks were {n(N, key + '.diff')} {e(g.better)} than kit "
                f"{other}&rsquo;s, d {n(N, key + '.d', False)} (95% {n(N, key + '.d_low', False)} to "
                f"{n(N, key + '.d_high', False)}), and the block test gave p {n(N, key + '.p', False)}: more than "
                f"your own block-to-block spread makes by chance, on kit A&rsquo;s {n(N, key + '.A.n', False)} and "
                f"kit B&rsquo;s {n(N, key + '.B.n', False)}.")
    if kind == "none":
        way = e(g.better if res["test"]["diff"] > 0 else g.worse)
        return (f"On {words}, kit B&rsquo;s blocks came out {n(N, key + '.diff')} {way} than kit A&rsquo;s (p "
                f"{n(N, key + '.p', False)}), which your own block-to-block spread makes by chance. If either kit "
                f"changes it, by less than {n(N, key + '.floor')}.")
    if "test" in res and res["test"]["p"] <= stats.ALPHA and res.get("d"):
        return (f"On {words}, the block test beat chance (p {n(N, key + '.p', False)}), but a gap this small (d "
                f"{n(N, key + '.d', False)}) needs about {n(N, key + '.need', False)} shots in all before it can "
                "be called.")
    return (f"On {words}: {e(res.get('why') or 'not enough yet')}. The plan needs about "
            f"{n(N, key + '.need', False)} shots in all.")


def status_line(sc: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    ov = sc["overall"]
    if ov["status"] == an.FIRST_ONLY:
        return ("<strong>First session only.</strong> Play the same plan again on another day: the verdict counts "
                "once a later session agrees.")
    prev = ov["previous"]
    if ov["status"] == an.CONFIRMED:
        return (f"<strong>Confirmed in a later session.</strong> The session on {e(_day(prev['session']))} said the "
                f"same: {e(prev['verdict'])}.")
    return (f"<strong>Did not hold in the later session.</strong> The session on {e(_day(prev['session']))} said: "
            f"{e(prev['verdict'])}. Neither verdict is confirmed yet: play the plan a third time.")


def floor_line(sc: dict[str, Any], i: int, N: dict[str, dict[str, Any]]) -> str:
    res = sc["sessions"][i - 1]["goals"][sc["goal"]]
    key = _p(i, sc["goal"])
    fl = res.get("floor")
    if not fl:
        return '<p class="soft">No noise floor yet: it needs at least two blocks of each kit.</p>'
    why = ("your blocks varied no more than your shots do, so it comes from your shot-to-shot spread"
           if fl["shot_noise_only"] else "your blocks varied more than your shots alone would make them")
    return (f'<p class="floor"><span class="lab">Noise floor</span> {n(N, key + ".floor")}: with this session&rsquo;s '
            f"blocks, the smallest difference between the kits this plan can see at {n(N, 'plan.power', False)} "
            f"power ({why}). Smaller differences may be real but hide in the noise.</p>")


def strip_svg(sc: dict[str, Any], goal: str, N: dict[str, dict[str, Any]]) -> str:
    """The A vs B strip chart for one goal, a row per session and kit (module doc)."""
    rows = []
    for i, s in enumerate(sc["sessions"], start=1):
        res = s["goals"][goal]
        if not res.get("measured"):
            continue
        for kit in ("A", "B"):
            rows.append((i, s, res, kit))
    W, left, right, rh, top = 520.0, 112.0, 14.0, 24.0, 6.0
    H = top + rh * len(rows) + 22.0
    lo, hi = N[f"chart.{goal}.lo"]["value"], N[f"chart.{goal}.hi"]["value"]
    span = (hi - lo) or 1.0

    def X(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / span * (W - left - right)

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{e(an.WORDS[sc["sport"]][goal])}: '
           'each kit&rsquo;s shots, a row per session and kit">']
    for r, (i, s, res, kit) in enumerate(rows):
        y = top + rh * r + rh / 2
        called = res["primary"] and res["kind"] == kit
        sm = res["kits"][kit].get("summary")
        if called:
            out.append(f'<rect x="1" y="{y - rh / 2 + 1:.1f}" width="{W - 2:.0f}" height="{rh - 2:.1f}" fill="none" '
                       f'stroke="{GHOST}" stroke-width="0.8"/>')
        label = f"Kit {kit} &#183; {e(_day(s['name']))}"
        out.append(f'<text x="6" y="{y + 3:.1f}" fill="{GHOST if called else "#d8d8d8"}" font-size="9" '
                   f'font-family="DM Mono, monospace">{label}{" &#183; better" if called else ""}</text>')
        out.append(f'<line x1="{left:.0f}" x2="{W - right:.0f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#262626" '
                   'stroke-width="0.6"/>')
        vals = _plotted(res, kit)
        rng = np.random.default_rng(1000 * i + (1 if kit == "B" else 0))
        for v in vals:
            if math.isfinite(v):
                jy = y + float(rng.uniform(-6.5, 6.5))
                out.append(f'<circle cx="{X(v):.1f}" cy="{jy:.1f}" r="{2.6 if goal == "zone" else 1.7}" '
                           f'fill="{YOU}" fill-opacity="0.55"/>')
        if sm and all(math.isfinite(sm[k]) for k in ("value", "low", "high")):
            f = an.GOALS[goal].factor
            colour = GHOST if called else "#ffffff"
            out.append(f'<line x1="{X(sm["low"] * f):.1f}" x2="{X(sm["high"] * f):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                       f'stroke="{colour}" stroke-width="1.4"/>')
            out.append(f'<line x1="{X(sm["value"] * f):.1f}" x2="{X(sm["value"] * f):.1f}" y1="{y - 8:.1f}" '
                       f'y2="{y + 8:.1f}" stroke="{colour}" stroke-width="2"/>')
    ya = top + rh * len(rows) + 4
    out.append(f'<line x1="{left:.0f}" x2="{W - right:.0f}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="#555" '
               'stroke-width="0.6"/>')
    out.append(f'<text x="{left:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" font-family="DM Mono, '
               f'monospace">{e(N[f"chart.{goal}.lo"]["shown"])}</text>')
    out.append(f'<text x="{W - right:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" text-anchor="end" '
               f'font-family="DM Mono, monospace">{e(N[f"chart.{goal}.hi"]["shown"])}</text>')
    better = "lower is better" if not an.GOALS[goal].higher else "higher is better"
    out.append(f'<text x="{(left + W - right) / 2:.0f}" y="{ya + 12:.1f}" fill="#9a9a9a" font-size="8.5" '
               f'text-anchor="middle" font-family="DM Mono, monospace">{better}</text>')
    out.append("</svg>")
    return "".join(out)


TICK = {"pace": "median", "depth": "median", "zone": "share in the zone (a dot is one block)",
        "consistency": "SD of the point (a dot is one shot&rsquo;s distance from its block&rsquo;s average point)"}


def chart_section(sc: dict[str, Any], goal: str, N: dict[str, dict[str, Any]]) -> str:
    words = an.WORDS[sc["sport"]][goal]
    prim = goal == sc["goal"]
    head = (f'<h2>{e(goal)} &middot; <span class="soft">{e(words)}</span>'
            + (' <span class="pg">the plan&rsquo;s goal</span>' if prim else ' <span class="soft">described, never '
               "called</span>") + "</h2>")
    measured = [s for s in sc["sessions"] if s["goals"][goal].get("measured")]
    if not measured:
        why = sc["sessions"][-1]["goals"][goal].get("why") or "not measured"
        return f'<section class="goal">{head}<p class="soft">Not measured: {e(why)}.</p></section>'
    lab = N[f"chart.{goal}.lo"]["label"]
    called = prim and any(s["goals"][goal].get("kind") in ("A", "B") for s in measured)
    return (f'<section class="goal">{head}<figure>{strip_svg(sc, goal, N)}</figure>'
            f'<p class="key"><span class="k-you">dot: {"one block" if goal == "zone" else "one shot"} {tag(lab)}</span>'
            f'<span class="k-tick">white tick: {TICK[goal]}, line: its 95% interval</span>'
            + ('<span class="k-ghost">cyan: the kit the plan&rsquo;s rule called better</span>' if called else "")
            + "</p></section>")


def _cell(N: dict[str, dict[str, Any]], key: str) -> str:
    if key + ".value" not in N:
        return '<span class="soft">too few</span>'
    return (f'{n(N, key + ".value", False)}<span class="iv">{n(N, key + ".low", False)} to '
            f'{n(N, key + ".high", False)}</span>')


def table(sc: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    out = ['<section><h2>Every goal, every session</h2><table class="eq"><thead><tr><th class="lab">Goal</th>'
           f'<th class="lab r">Kit A <span class="n">({n(N, "plan.ci", False)})</span></th>'
           f'<th class="lab r">Kit B <span class="n">({n(N, "plan.ci", False)})</span></th>'
           '<th class="lab r">B less A</th>'
           f'<th class="lab r">d <span class="n">({n(N, "plan.ci", False)})</span></th><th class="lab r">p</th>'
           '<th class="lab">Verdict</th></tr></thead><tbody>']
    for i, s in enumerate(sc["sessions"], start=1):
        out.append(f'<tr class="sh"><td colspan="7"><strong>{e(_day(s["name"]))}</strong> <span class="soft">'
                   f'{e(s["name"])}, {n(N, f"s{i}.shots", False)} read</span> {tag(s["label"])}</td></tr>')
        for goal in pl.GOALS:
            res = s["goals"][goal]
            key = _p(i, goal)
            if not res.get("measured"):
                out.append(f'<tr><td>{e(goal)}</td><td colspan="6" class="soft">not measured: '
                           f'{e(res.get("why") or "")}</td></tr>')
                continue
            g = an.GOALS[goal]
            t = res.get("test")
            diff = "" if not t else (f'{n(N, key + ".diff", False)}<span class="iv">'
                                     f'{e(g.better if t["diff"] > 0 else g.worse)}</span>')
            dd = "" if not res.get("d") else (f'{n(N, key + ".d", False)}<span class="iv">'
                                               f'{n(N, key + ".d_low", False)} to {n(N, key + ".d_high", False)}'
                                               "</span>")
            p = "" if not t else n(N, key + ".p", False)
            verdict = e(res["verdict"]) if res["primary"] else '<span class="soft">described, not called</span>'
            out.append(f'<tr><td>{e(goal)}</td><td class="r">{_cell(N, key + ".A")}</td>'
                       f'<td class="r">{_cell(N, key + ".B")}</td><td class="r">{diff}</td><td class="r">{dd}</td>'
                       f'<td class="r">{p}</td><td>{verdict}</td></tr>')
    out.append("</tbody></table>")
    out.append('<p class="soft">Kit values: medians with their distribution-free interval (pace, depth), the share in '
               "the zone with its Wilson interval (too close to call counts as not in), the SD of the point with its "
               "chi-square interval (consistency). B less A: the difference of the kits&rsquo; block means. d: that "
               "difference over your pooled shot SD; its interval treats every shot as independent, so it is "
               "narrower than the block test allows, and the verdict rests on the block test. p: the two-sided block "
               "permutation test over blocks, never over shots. Only the noise floor is PREDICTED; the rest is "
               "computed from the shots.</p></section>")
    return "\n".join(out)


def checks_section(sc: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    goal = sc["goal"]
    g = an.GOALS[goal]
    out = ['<section><h2>Could the order explain it?</h2><ul class="rows">']
    for i, s in enumerate(sc["sessions"], start=1):
        res = s["goals"][goal]
        key = _p(i, goal)
        c = res.get("checks") or {}
        day = e(_day(s["name"]))
        if not c.get("order"):
            out.append(f"<li><strong>{day}</strong>: not enough blocks to check.</li>")
            continue
        o, fa, w = c["order"], c["fatigue"], c["warmup"]
        bits = [f"Kit B&rsquo;s blocks came {n(N, key + '.order.later', False)} later than A&rsquo;s on average."]
        if o.get("adjusted") is not None:
            way = g.better if o["adjusted"] > 0 else g.worse
            bits.append(f"Allowing for a steady drift through the session, B is {n(N, key + '.order.adjusted', False)} "
                        f"{e(way)}" + (": <strong>the order could explain the gap</strong>." if o["explains"]
                                       else ": the order does not explain the gap."))
        if fa.get("second_less_first") is not None:
            way = "better" if fa["second_less_first"] > 0 else "worse"
            bits.append(f"Your second half was {n(N, key + '.fatigue.diff', False)} {way} than your first (p "
                        f"{n(N, key + '.fatigue.p', False)}" + (", more than chance" if fa.get("clear") else "")
                        + ")" + (": <strong>tiring or warming up could explain the gap</strong>." if fa["explains"]
                                 else "."))
        if w.get("gap_without_first_pair") is not None:
            way = g.better if w["gap_without_first_pair"] > 0 else g.worse
            bits.append(f"Without the first pair of blocks, B is {n(N, key + '.warmup.gap', False)} {e(way)}"
                        + (": <strong>the first pair carries the gap</strong>." if w["carries"] else "."))
        if w.get("first_minutes") is not None:
            bits.append(f"The first shot came {n(N, key + '.warmup.minutes', False)} after the warm-up"
                        + (f", under the {n(N, 'plan.warmup')} the plan asks: warm up longer next time."
                           if w["early"] else "."))
        else:
            bits.append("No time since the warm-up in the data, so the warm-up is checked by the first pair only.")
        if not s.get("order_checked", True):
            bits.append("A serve table has no clock across clips, so the blocks are taken in the plan&rsquo;s order.")
        out.append(f"<li><strong>{day}</strong> {tag(sc['label'])}: {' '.join(bits)}</li>")
    out.append(f'</ul><p class="soft">The checks never change the verdict: the report says so when allowing for them '
               f"leaves less than {n(N, 'plan.order_share')} of the gap, or turns it round.</p></section>")
    return "\n".join(out)


def not_measured(sc: dict[str, Any]) -> str:
    items = ["<strong>Spin</strong>: Ghost has no spin measurement, so a kit that adds spin and loses pace looks "
             "only slower here.",
             "<strong>Feel and comfort</strong>: only you can say. Write a word down after each block; it is not "
             "scored.",
             "<strong>The kit itself</strong>: string tension, string type, frame weight, balance and stiffness are "
             "as you stated them (ASSUMED). Ghost never measured any of them, and the strings settle as you play.",
             "<strong>Why</strong>: the lab says whether the ball changed with the kit, not why. Your swing may "
             "have changed with the kit too."]
    if sc["sport"] == "tennis":
        items.insert(1, "<strong>Speed off the racket</strong>: the pace here is the average speed from your feet to "
                        "the bounce (serve&rsquo;s ball_speed_proxy_mps); spin and the bounce point change it too.")
    else:
        items.insert(1, "<strong>Zone and depth</strong> come from shotq&rsquo;s labels: the zone is shotq&rsquo;s "
                        "standard box around the session&rsquo;s target, and depth needs each drive&rsquo;s first "
                        "bounce.")
    return ('<section><h2>What this does not measure</h2><ul class="rows">'
            + "".join(f"<li>{t}</li>" for t in items) + "</ul></section>")


CSS = """
.eqv{font-weight:200;font-size:19pt;line-height:1.2;margin:1mm 0 1.5mm}.eqv.k-B,.eqv.k-A{color:#5BE7F0}
.eqv.k-none{color:#f4f4f4}.eqv.k-more{color:#b9b9b9}
.kits{display:grid;grid-template-columns:1fr 1fr;gap:4mm}.kits p{margin:0}
.goal figure{margin:1mm 0 0}.goal h2 .soft{font-family:'Sora',system-ui,sans-serif;letter-spacing:.02em;
  text-transform:none;font-size:8.4pt}.goal .pg{color:#5BE7F0;letter-spacing:.1em}
.key .k-tick{color:#d8d8d8}.floor{margin:1.5mm 0 0}.floor .lab{margin-right:2mm}
table.eq{font-size:7.8pt}table.eq td{padding:.8mm 2mm .8mm 0}table.eq .iv{display:block;font-size:6.8pt;
  color:#8a8a8a}table.eq .iv .num{color:#a8a8a8}table.eq tr.sh td{padding-top:2mm;border-top:1px solid #3a3a3a}
.status{margin:1mm 0 0}
.explain{margin:1.5mm 0 0}.sessions{margin:1mm 0 0;font-size:8.4pt}
"""


def page(sc: dict[str, Any], plan: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
    """(the page, its ledger as JSON); PageError when a numeral on the page has no ledger entry."""
    L = ledger(sc, plan)
    N = L.as_json()
    ov = sc["overall"]
    last = next(i for i, s in enumerate(sc["sessions"], start=1) if s["name"] == ov["session"])
    out: list[str] = []
    w = out.append
    w("<!DOCTYPE html>")
    w('<html lang="en-GB"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width, initial-scale=1">')
    w(f"<title>Ghost equipment lab: kit A against kit B ({e(sc['sport'])})</title>")
    w(f"<style>{_font_face()}\n{REPORT_CSS}{CSS}</style></head><body><main>")
    w('<div class="sheet p1">')
    w('<header class="head"><div>')
    w(f'<div class="lab">Ghost &middot; equipment lab &middot; {e(sc["sport"])} &middot; {e(sc["shot_words"])}</div>')
    w("<h1>Kit A against kit B</h1></div>")
    w(f'<div class="meta"><span class="lab">goal: {e(sc["goal"])}</span>'
      f'<span class="lab">{n(N, "plan.blocks", False)} blocks of {n(N, "plan.per_block", False)}</span>'
      f"{tag(sc['label'])}</div></header>")
    if sc["mock"]:
        w('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up sessions from equiplab.mock: no number '
          "here measures a real player, and the kits are made up too. The seeds were picked so each case shows its "
          "true answer; python -m equiplab.validate gives the real false-call rate.</div>")
    w(f'<section class="verdict"><h2>The verdict &middot; {e(an.WORDS[sc["sport"]][sc["goal"]])}</h2>')
    w(f'<p class="eqv k-{e(ov["kind"])}">{e(ov["verdict"][0].upper() + ov["verdict"][1:])}.</p>')
    w(f'<p class="explain">{explain(sc, last, N)} {ctag()}</p>')
    w(f'<p class="status">{status_line(sc, N)} {ctag()}</p>')
    w(floor_line(sc, last, N))
    if len(sc["sessions"]) > 1:
        each = "; ".join(f"{e(_day(s['name']))}: {e(s['verdict'])}" for s in sc["sessions"])
        w(f'<p class="sessions soft">Each session: {each}.</p>')
    w("</section>")
    w(f'<section><h2>The kits, as you stated them {tag(plan["kit"]["label"])}</h2><div class="kits">'
      f"<p>{_kit_line(plan, 'A')}</p><p>{_kit_line(plan, 'B')}</p></div>"
      '<p class="soft">Ghost measured the ball, not the kit: no string tension, weight, balance or any other '
      "property of a frame or its strings is measured here.</p></section>")
    for goal in pl.GOALS:
        w(chart_section(sc, goal, N))
    w(table(sc, N))
    w(checks_section(sc, N))
    w(not_measured(sc))
    notes = list(sc.get("notes") or []) + [x for s in sc["sessions"] for x in s.get("notes") or []]
    w('<footer>')
    w(f"<p>The plan, sealed before the first shot: seal-{e(plan['seal'][:12])}, written "
      f"{e(str(plan['written_at'])[:10])}. Rule: a kit is better when the block test gives p at most "
      f"{n(N, 'plan.alpha', False)} two-sided over {n(N, 'plan.blocks', False)} blocks, at least "
      f"{n(N, 'plan.min_blocks', False)} of each kit count (a block counts with {n(N, 'plan.min_scored', False)}), "
      f"and both kits have the gate&rsquo;s shots for the d seen; no difference needs "
      f"{n(N, 'plan.per_kit', False)} per kit, for an effect of {n(N, 'plan.min_d')}. "
      f"{e(plan['rule']['other_goals'][0].upper() + plan['rule']['other_goals'][1:])}.</p>")
    if notes:
        said = dict.fromkeys((x[0].upper() + x[1:]) if x.endswith(".") else (x[0].upper() + x[1:] + ".")
                             for x in notes if x)
        w(f"<p>{e(' '.join(said))}</p>")
    w(f'<p class="lab legend">{tag("MEASURED")} by code {tag("PREDICTED")} from your own spread, untested '
      f'{tag("ASSUMED")} stated or set, never measured {tag("MOCK")} made-up {tag("COUNT")} a count</p>')
    w("<p>Report only: nothing here changes Ghost&rsquo;s coaching.</p></footer>")
    w("</div></main></body></html>")
    text = "\n".join(out)
    bad = check.unsourced(text, N)
    if bad:
        raise PageError(f"numerals on the page with no ledger entry: {', '.join(bad)}")
    return text, N


__all__ = ["COACH_TAG", "CSS", "PageError", "explain", "ledger", "page", "strip_svg"]
