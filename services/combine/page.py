"""The board and a player's card as self-contained HTML pages (no network, no scripts). Owner: aryan.

The look follows components/ghost/DESIGN.md ("Afterimage"): black, fine lines, numbers in a mono face. Orange
(#FF8A3D) is what the player did; cyan (#5BE7F0) is the change after a cue (coachability). Each interval is drawn
as a line with the player's value as a dot, on the drill's own scale. Every page carries its label (MOCK in large
letters when it is MOCK) and the board's honesty lines. Before a page is returned, each drill's visible text is
checked against that sport's banned words, and the page's own text against every sport's (guards.py).
"""

from __future__ import annotations

import html
import re
from typing import Any

from combine import guards

ORANGE, CYAN = "#FF8A3D", "#5BE7F0"
TOP = 10  # rows shown open per drill; the rest sit under a details fold
STATUS_WORDS = {"ready": "measured by Ghost today",
                "needs_merge": "waiting on its measuring code (open pull request)",
                "needs_build": "measuring code not built yet: MOCK or typed-in numbers only"}
CSS = f"""
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #000; color: #e9e9e9; font: 15px/1.5 Sora, "Segoe UI", system-ui, sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 32px 20px 64px; }}
h1 {{ font-weight: 500; font-size: 28px; margin: 0 0 4px; letter-spacing: .01em; }}
h2 {{ font-weight: 500; font-size: 19px; margin: 40px 0 2px; }}
h3 {{ font-weight: 500; font-size: 15px; margin: 18px 0 6px; color: #bdbdbd; }}
p, li {{ color: #bdbdbd; }}
.mono, td.num {{ font-family: "DM Mono", ui-monospace, SFMono-Regular, Menlo, monospace; }}
.muted {{ color: #8a8a8a; }}
.label {{ display: inline-block; border: 1px solid #555; padding: 1px 8px; font-size: 12px; letter-spacing: .08em; }}
.mock {{ border: 1px solid {ORANGE}; color: {ORANGE}; padding: 10px 14px; margin: 16px 0; font-size: 18px;
         letter-spacing: .12em; }}
.chip {{ font-size: 12px; color: #8a8a8a; border: 1px solid #333; padding: 1px 6px; margin-left: 6px; }}
.wrap {{ overflow-x: auto; border-top: 1px solid #222; }}
table {{ border-collapse: collapse; width: 100%; min-width: 640px; }}
th, td {{ border-bottom: 1px solid #1c1c1c; padding: 7px 8px; text-align: left; vertical-align: top;
          font-weight: 400; }}
th {{ color: #8a8a8a; font-size: 12px; }}
td.num {{ white-space: nowrap; }}
.you {{ color: {ORANGE}; }}
.fix {{ color: {CYAN}; }}
.tier {{ font-family: "DM Mono", ui-monospace, monospace; color: #e9e9e9; }}
ul.small li {{ font-size: 13px; }}
svg {{ vertical-align: middle; }}
td.who {{ white-space: nowrap; }}
details {{ margin-top: 8px; }}
summary {{ cursor: pointer; color: #8a8a8a; padding: 6px 0; }}
summary:focus-visible {{ outline: 1px solid {CYAN}; outline-offset: 2px; }}
@media (max-width: 640px) {{ h1 {{ font-size: 22px; }} main {{ padding: 20px 12px 48px; }} }}
"""


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _n(v: float, unit: str) -> str:
    if unit == "fraction":
        return f"{100 * v:.0f}%"
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def _delta(v: float, unit: str) -> str:
    """A change: percentage points for a rate, else the unit's number with a sign."""
    if unit == "fraction":
        return f"{100 * v:+.0f} points"
    return ("+" if v >= 0 else "") + _n(v, unit)


def _bar(cell: dict[str, Any], lo: float, hi: float, colour: str = ORANGE) -> str:
    if "value" not in cell or not hi > lo:
        return ""
    w = 120.0

    def x(v: float) -> float:
        return 4 + (w - 8) * (min(max(v, lo), hi) - lo) / (hi - lo)

    return (f'<svg width="{w:.0f}" height="12" aria-hidden="true"><line x1="{x(cell["lo"]):.1f}" y1="6" '
            f'x2="{x(cell["hi"]):.1f}" y2="6" stroke="#666" stroke-width="1"/><circle cx="{x(cell["value"]):.1f}" '
            f'cy="6" r="3" fill="{colour}"/></svg>')


def _cell(cell: dict[str, Any], unit: str, lo: float, hi: float) -> str:
    if "value" not in cell:
        return f'<span class="muted">not measured: {_e(cell.get("not_measured", ""))}</span>'
    out = (f'<span class="you">{_n(cell["value"], unit)}</span> <span class="muted">({_n(cell["lo"], unit)} to '
           f'{_n(cell["hi"], unit)}, n {cell["n"]})</span> {_bar(cell, lo, hi)}')
    if "tier" in cell:
        out += f' <span class="tier">T{cell["tier"]}</span>'
    if "percentile" in cell:
        rng = (f' ({cell["pct_lo"]:.0f} to {cell["pct_hi"]:.0f})' if "pct_lo" in cell else "")
        out += f' <span class="muted">p{cell["percentile"]:.0f}{rng}</span>'
    return out


def _measure_head(m: dict[str, Any]) -> str:
    arrow = "higher is better" if m["better"] == "higher" else "lower is better"
    rel = m["reliability"]
    if m["ranked"]:
        icc = f"ICC {rel['icc']}" if rel.get("icc") is not None else "repeatability untested"
        state = f"ranked ({icc})"
    else:
        state = f"not ranked: {m['why_not_ranked']}"
        if rel.get("reps_for_scout_grade"):
            state += f"; about {rel['reps_for_scout_grade']} reps a run might get it there (ASSUMED)"
    if m["ranked"] and not m["percentiles"] and m.get("percentiles_need"):
        state += f"; percentiles after {m['percentiles_need']} more players"
    typed = " (typed in from a device)" if m["entered"] else ""
    return (f'{_e(m["name"])}{" (main)" if m["main"] else ""}<br><span class="muted">{_e(m["unit"])}, {arrow}'
            f'{typed}<br>{_e(state)}</span>')


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", fragment))


def _drill_section(d: dict[str, Any], drill_text: dict[str, str]) -> str:
    parts = [f'<h2>{_e(d["title"])} <span class="chip">{_e(d["sport"].replace("_", " "))}</span>'
             f'<span class="chip">{_e(STATUS_WORDS.get(d["status"], d["status"]))}</span></h2>',
             f'<p class="muted">{_e(drill_text.get(d["id"], ""))}</p>']
    if not d["groups"]:
        parts.append('<p class="muted">No counted runs yet.</p>')
    for g in d["groups"]:
        if g["conditions"]:
            parts.append("<h3>" + _e(", ".join(f"{k}: {v}" for k, v in g["conditions"].items())) + "</h3>")
        ms = g["measures"]
        scale = {}
        for m in ms:
            cells = [p["measures"][m["id"]] for p in g["players"] if "value" in p["measures"][m["id"]]]
            scale[m["id"]] = (min((c["lo"] for c in cells), default=0.0), max((c["hi"] for c in cells), default=1.0))
        head = "".join(f"<th>{_measure_head(m)}</th>" for m in ms)
        coach = any(p.get("coachability") for p in g["players"])
        rows = []
        for i, p in enumerate(g["players"]):
            tds = "".join(f'<td class="num">{_cell(p["measures"][m["id"]], m["unit"], *scale[m["id"]])}</td>'
                          for m in ms)
            c = p.get("coachability")
            ctd = ""
            if coach:
                if c and "change" in c:
                    unit = next(m["unit"] for m in ms if m["id"] == c["measure"])
                    ctd = (f'<td class="num"><span class="fix">{_delta(c["change"], unit)}</span> '
                           f'<span class="muted">({_delta(c["lo"], unit)} to {_delta(c["hi"], unit)}) '
                           f'{_e(c["verdict"])}</span></td>')
                else:
                    ctd = f'<td class="muted">{_e(c["status"]) if c else ""}</td>'
            rows.append(f'<tr><td class="mono who">{_e(p["player"])}<br><span class="muted">runs '
                        f'{_e(", ".join(map(str, p["runs"])))}</span></td>{tds}{ctd}</tr>')
        ch = ('<th>Coachability (EXPERIMENTAL)<br><span class="muted">change after one cue</span></th>'
              if coach else "")
        by = g.get("ordered_by")
        parts.append(f'<p class="muted">Ordered by {_e(by) if by else "player code (nothing ranks yet)"}; '
                     f'{len(g["players"])} players.</p>')
        thead = f"<thead><tr><th>Player</th>{head}{ch}</tr></thead>"
        parts.append(f'<div class="wrap"><table>{thead}<tbody>' + "".join(rows[:TOP]) + "</tbody></table></div>")
        if len(rows) > TOP:
            parts.append(f"<details><summary>The other {len(rows) - TOP} players</summary><div class=\"wrap\">"
                         f"<table>{thead}<tbody>" + "".join(rows[TOP:]) + "</tbody></table></div></details>")
    section = "\n".join(parts)
    guards.check_text([_text(section)], d["sport"], f"the board's {d['id']} section")
    return section


def _page(title: str, label: str, body: str) -> str:
    banner = ('<div class="mock">MOCK: every player and number on this page is made up</div>'
              if label == "MOCK" else "")
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{_e(title)}</title>'
            f'<style>{CSS}</style></head><body><main>{banner}{body}</main></body></html>\n')


def _check_everywhere(text: str, where: str) -> None:
    for sport in guards.SPORTS:
        guards.check_text([text], sport, where)


def board_html(board: dict[str, Any], drill_text: dict[str, str]) -> str:
    """The board as one page. drill_text: drill id -> the drill's instruction, shown under its title."""
    head = (f'<h1>Ghost Combine</h1><p><span class="label">{_e(board["label"])}</span> '
            f'<span class="muted">board made {_e(board["made"])}; report only</span></p>'
            '<ul class="small">' + "".join(f"<li>{_e(h)}</li>" for h in board["honesty"]) + "</ul>")
    _check_everywhere(_text(head), "the board's header")
    sections = [_drill_section(d, drill_text) for d in board["drills"]]
    tail = ""
    if board["left_out"]:
        tail += "<h2>Runs that did not count</h2><ul class=\"small\">" + "".join(
            f'<li><span class="mono">{_e(x["player"])}</span> {_e(x["drill"])} run {_e(x["run"])}: '
            f'{_e("; ".join(x["reasons"]))}</li>' for x in board["left_out"]) + "</ul>"
    if board["not_shown"]:
        tail += ("<h2>Players not shown</h2><p class=\"muted\">They did not agree to be shown to others, so they are "
                 "left off the board and out of everyone's tiers and percentiles.</p><ul class=\"small\">"
                 + "".join(f'<li><span class="mono">{_e(x["player"])}</span>: {_e(x["why"])}</li>'
                           for x in board["not_shown"]) + "</ul>")
    _check_everywhere(_text(tail), "the board's lists")
    return _page("Ghost Combine board", board["label"], head + "\n".join(sections) + tail)


def card_html(card: dict[str, Any]) -> str:
    """A player's own card: their scores per drill, and where they sit on the board's ranked measures."""
    head = (f'<h1>Combine card <span class="mono you">{_e(card["player"])}</span></h1>'
            f'<p><span class="label">{_e(card["label"])}</span> <span class="muted">made {_e(card["made"])}; '
            "report only</span></p><ul class=\"small\">" + "".join(f"<li>{_e(h)}</li>" for h in card["honesty"])
            + "</ul>")
    _check_everywhere(_text(head), "the card's header")
    parts = [head]
    for d in card["drills"]:
        rows = []
        for mid, c in d["measures"].items():
            unit = c.get("unit", "")
            val = (f'<span class="you">{_n(c["value"], unit)}</span> <span class="muted">({_n(c["lo"], unit)} to '
                   f'{_n(c["hi"], unit)}, n {c["n"]})</span>') if "value" in c else (
                f'<span class="muted">not measured: {_e(c.get("not_measured", ""))}</span>')
            where = ""
            if c.get("ranked_on_board") and "tier" in c:
                where = f'<span class="tier">T{c["tier"]}</span>'
                if "percentile" in c:
                    where += f' <span class="muted">p{c["percentile"]:.0f}</span>'
            elif "value" in c:
                where = f'<span class="muted">not ranked: {_e(c.get("why_not_ranked") or "no board yet")}</span>'
            rows.append(f'<tr><td>{_e(c.get("name", mid))}</td><td class="num">{val}</td><td>{where}</td></tr>')
        co = d.get("coachability")
        extra = ""
        if co and "change" in co:
            unit = d["measures"][co["measure"]].get("unit", "")
            name = d["measures"][co["measure"]].get("name", co["measure"])
            extra = (f'<p>Coachability (EXPERIMENTAL): after the cue "{_e(co["cue"])}", {_e(name)} changed by '
                     f'<span class="fix">{_delta(co["change"], unit)}</span> <span class="muted">('
                     f'{_delta(co["lo"], unit)} to {_delta(co["hi"], unit)}): {_e(co["verdict"])}. Nothing yet '
                     "shows this predicts how a player develops.</span></p>")
        notes = "".join(f"<li>{_e(n)}</li>" for n in d["notes"])
        section = (f'<h2>{_e(d["title"])} <span class="chip">{_e(d["sport"].replace("_", " "))}</span></h2>'
                   f'<p class="muted">runs {_e(", ".join(map(str, d["runs"])))}</p><div class="wrap"><table><thead>'
                   "<tr><th>Measure</th><th>Value (95% interval)</th><th>On the board</th></tr></thead><tbody>"
                   + "".join(rows) + f"</tbody></table></div>{extra}"
                   + (f'<ul class="small">{notes}</ul>' if notes else ""))
        guards.check_text([_text(section)], d["sport"], f"the card's {d['drill']} section")
        parts.append(section)
    return _page(f"Ghost Combine card {card['player']}", card["label"], "\n".join(parts))


__all__ = ["CYAN", "ORANGE", "board_html", "card_html"]
