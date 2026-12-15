"""The report as one self-contained HTML page in the Afterimage look, and the skeleton figure. Owner: aryan.

No external requests: the fonts are the repo's own OFL files (public/ghost/fonts) inlined as data: URIs, with
system fallbacks when they are not there; the figure is inline SVG. Every number is the ledger's `shown` text
with its label beside it. Orange #FF8A3D is what the player did, cyan #5BE7F0 the ghost or the fix, amber MOCK.
The page is laid out for A4 and prints on at most two pages.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import numpy as np

from physics.metrics import contact_frame
from physics.skeleton import ARM, BONES, L_HIP, L_SH, NOSE, R_HIP, R_SH, floor_basis, racket_bones, swing_hand
from physics.skeleton import to_array, up_vector

REPO_ROOT = Path(__file__).resolve().parents[2]
FONTS = REPO_ROOT / "public" / "ghost" / "fonts"
YOU, GHOST, MOCKC = "#FF8A3D", "#5BE7F0", "#E8B84A"
LINK_BACK = None  # an optional link back to Ghost's page; none yet, so the page links nowhere

e = html.escape


def _font_face() -> str:
    faces = [("Sora", "sora-latin.woff2", "normal", "200 400"), ("DM Mono", "dm-mono-latin-400.woff2", "normal", "400"),
             ("Instrument Serif", "instrument-serif-latin-400-italic.woff2", "italic", "400")]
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
body{font-family:'Sora',system-ui,-apple-system,'Segoe UI',sans-serif;font-weight:300;font-size:9.6pt;line-height:1.42}
main{max-width:186mm;margin:0 auto;padding:6mm 0}
.lab{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-size:7.4pt;letter-spacing:.14em;
  text-transform:uppercase;color:#b9b9b9}
.num{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;color:#fff;
  white-space:nowrap}
.tag{font-family:'DM Mono',ui-monospace,Menlo,Consolas,monospace;font-size:6.8pt;letter-spacing:.1em;
  white-space:nowrap;color:#9a9a9a}
.t-MEASURED{color:#FF8A3D}.t-PREDICTED{color:#5BE7F0}.t-MOCK,.t-PREDICTED-MOCK,.t-ASSUMED-MOCK{color:#E8B84A}
.t-ASSUMED{color:#b9b9b9}.t-COUNT{color:#8a8a8a}
section{border-top:1px solid #2c2c2c;padding:3.2mm 0 2.6mm;break-inside:avoid}
h1{font-weight:200;font-size:21pt;margin:1mm 0 1mm;letter-spacing:.01em}
h2{font-family:'DM Mono',ui-monospace,Menlo,monospace;font-weight:400;font-size:8pt;letter-spacing:.16em;
  text-transform:uppercase;margin:0 0 2mm;color:#fff}
.mock{border:1px dashed #E8B84A;color:#E8B84A;padding:2mm 3mm;margin:2mm 0 1mm;font-size:8.6pt}
.head{display:grid;grid-template-columns:1fr auto;gap:2mm 6mm;align-items:end}
.meta{display:flex;flex-wrap:wrap;gap:1mm 6mm}
.fix h3{font-weight:200;font-size:16pt;margin:0 0 1mm;color:#5BE7F0}
.retest h3{font-weight:200;font-size:16pt;margin:0 0 1mm}.retest .v-worked{color:#5BE7F0}
.retest .v-did_not_work{color:#FF8A3D}.retest .v-cant_tell{color:#b9b9b9}.retest p{margin:0 0 1.5mm}
blockquote{font-family:'Instrument Serif',Georgia,'Times New Roman',serif;font-style:italic;font-size:13pt;
  margin:1mm 0 2mm;padding-left:3mm;border-left:1px solid #5BE7F0;color:#5BE7F0}
blockquote.coach{color:#f4f4f4;border-left-color:#555;font-size:11pt}
.rows{list-style:none;margin:0;padding:0}
.rows li{border-top:1px solid #1f1f1f;padding:1.1mm 0}
.rows li:last-child{border-bottom:1px solid #1f1f1f}
table{width:100%;border-collapse:collapse}
th{text-align:left;font-weight:400}
th,td{border-top:1px solid #1f1f1f;padding:1mm 2mm 1mm 0;vertical-align:baseline}
tr:last-child td{border-bottom:1px solid #1f1f1f}
td.r,th.r{text-align:right}
.soft{color:#a8a8a8}
.grid2{display:grid;grid-template-columns:1.15fr 1fr;gap:6mm}
figure{margin:0}
svg{display:block;width:100%;height:auto;background:#000}
.key{display:flex;gap:5mm;flex-wrap:wrap;margin-top:1mm}
.key span::before{content:'';display:inline-block;width:5mm;height:0;border-top:1px solid currentColor;
  vertical-align:middle;margin-right:1.5mm}
.k-you{color:#FF8A3D}.k-ghost{color:#5BE7F0}.k-best{color:#FF8A3D;opacity:.6}
ol{margin:0;padding-left:5mm}
footer{border-top:1px solid #2c2c2c;padding-top:2.5mm;font-size:7.8pt;color:#a8a8a8}
footer p{margin:0 0 1.2mm}
@media screen{main{padding:10mm 6mm}}
@media print{main{max-width:none;padding:11mm 12mm;-webkit-box-decoration-break:clone;
  box-decoration-break:clone}}
"""


def tag(label: str) -> str:
    cls = "t-" + label.replace(" (", "-").replace(")", "")
    return f'<span class="tag {cls}">[ {e(label)} ]</span>'


def num(numbers: dict[str, dict[str, Any]], key: str | None, with_tag: bool = True) -> str:
    if not key or key not in numbers:
        return '<span class="soft">not measured</span>'
    ent = numbers[key]
    out = f'<span class="num">{e(ent["shown"])}</span>'
    return out + (" " + tag(ent["label"]) if with_tag else "")


# ---- the skeleton figure --------------------------------------------------------------------------------------

def _pose(swing: dict[str, Any], basis: tuple[np.ndarray, np.ndarray] | None = None):
    P = to_array(swing)
    hand = swing_hand(swing, P)
    c = contact_frame(swing, P, hand)
    up = up_vector(P)
    if basis is None:
        e1, e2 = floor_basis(up)
        wr = P[:, ARM[hand]["wr"]]
        h = e1 if np.nanstd(wr @ e1) >= np.nanstd(wr @ e2) else e2
        basis = (h, up)
    h, up = basis
    xy = np.stack([P @ h, P @ up], axis=-1)  # (frames, points, 2)
    return xy, c, hand, basis


def _lines(xy: np.ndarray, c: int, hand: str, tr, colour: str, width: float, dash: str = "",
           opacity: float = 1.0) -> list[str]:
    pose = xy[c]
    pairs = list(BONES) + racket_bones(hand)
    out = []
    for a, b in pairs:
        if a >= len(pose) or b >= len(pose) or not (np.all(np.isfinite(pose[a])) and np.all(np.isfinite(pose[b]))):
            continue
        (x1, y1), (x2, y2) = tr(pose[a]), tr(pose[b])
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
    sh = (pose[L_SH] + pose[R_SH]) / 2
    hp = (pose[L_HIP] + pose[R_HIP]) / 2
    if np.all(np.isfinite(sh)) and np.all(np.isfinite(hp)):
        (x1, y1), (x2, y2) = tr(sh), tr(hp)
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
    head = ""
    if np.all(np.isfinite(pose[NOSE])):
        hx, hy = tr(pose[NOSE])
        head = f'<ellipse cx="{hx:.1f}" cy="{hy:.1f}" rx="5" ry="6.5" fill="none"/>'
    wr = xy[:, ARM[hand]["wr"]]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (tr(p) for p in wr if np.all(np.isfinite(p))))
    path = f'<polyline points="{pts}" fill="none" stroke-opacity="0.45"/>' if pts else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return [f'<g stroke="{colour}" stroke-width="{width}" stroke-linecap="round" opacity="{opacity}"{d}>',
            path, *out, head, "</g>"]


def _panel(layers: list[tuple[np.ndarray, int, str, str, float, str]], x0: float, w: float, h: float) -> list[str]:
    allp = np.concatenate([np.concatenate([xy[c], xy[:, ARM[hand]["wr"]]]) for xy, c, hand, *_ in layers])
    allp = allp[np.all(np.isfinite(allp), axis=1)]
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    s = (min(w, h) - 24) / span
    cx, cy = (lo + hi) / 2

    def tr(p: np.ndarray) -> tuple[float, float]:
        return x0 + w / 2 + (float(p[0]) - cx) * s, h / 2 - (float(p[1]) - cy) * s

    out = [f'<rect x="{x0 + 0.5:.1f}" y="0.5" width="{w - 1:.1f}" height="{h - 1:.1f}" fill="none" '
           f'stroke="#2c2c2c"/>']
    for xy, c, hand, colour, width, dash in layers:
        out += _lines(xy, c, hand, tr, colour, width, dash)
    return out


def figure_svg(sk: dict[str, Any]) -> str:
    W, H = 360.0, 200.0
    t_xy, t_c, t_hand, basis = _pose(sk["typical"]["swing"])
    left = []
    if sk.get("ghost"):
        g_xy, g_c, g_hand, _ = _pose(sk["ghost"]["swing"], basis)
        left.append((g_xy, g_c, g_hand, GHOST, 2.2, ""))
    left.append((t_xy, t_c, t_hand, YOU, 1.0, ""))
    parts = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" '
             'aria-label="Skeleton at contact: a typical shot in orange with the ghost of the fix in cyan, and the '
             'best shot">']
    half = W / 2 - 4
    parts += _panel(left, 0, half, H)
    if sk.get("best"):
        b_xy, b_c, b_hand, _ = _pose(sk["best"]["swing"])
        parts += _panel([(b_xy, b_c, b_hand, YOU, 1.0, "3 2")], W / 2 + 4, half, H)
    parts.append("</svg>")
    return "\n".join(parts)


# ---- last time's fix, tested ----------------------------------------------------------------------------------

VERDICT = {"worked": "Worked", "did_not_work": "Didn't work", "cant_tell": "Can't tell yet"}


def _and(parts: list[str]) -> str:
    return " and ".join(p for p in parts if p)


def retest_section(r: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """The follow-up: last report's PREDICTED gain against the change measured in this session, and the verdict."""
    v = r["verdict"]
    out = ['<section class="retest"><h2>Last time&rsquo;s fix, tested</h2>',
           f'<h3 class="v-{e(v)}">{e(VERDICT[v])}</h3>',
           f'<p>Last time ({e(r.get("previous_date") or str(r.get("previous_session")))}): '
           f'<strong>{e(r.get("title") or str(r.get("fix")))}</strong>. Cue: <em>{e(r.get("cue") or "")}</em></p>',
           '<ul class="rows">',
           f"<li>Predicted last time: the ball lands {num(N, 'retest.pred_middle')} closer to your target "
           f'<span class="soft">(range {num(N, "retest.pred_low", False)} to {num(N, "retest.pred_high", False)}, '
           f"{'sealed in that report' if r.get('sealed') else 'as written in that report'})</span></li>"]
    gain = N.get("retest.gain")
    if gain:
        word = "closer to" if gain.get("direction") == "closer" else "further from"
        out.append(f"<li>Measured this time: {num(N, 'retest.miss_usual')} from target as usual "
                   f'<span class="soft">({num(N, "retest.usual_n", False)})</span>, '
                   f"{num(N, 'retest.miss_cue', False)} with the cue "
                   f'<span class="soft">({num(N, "retest.cue_n", False)})</span>: the ball landed '
                   f"{num(N, 'retest.gain')} {word} your target with the cue.</li>")
        yes = ("Not judged yet: too few drives" if r.get("why") == "too_few" else
               "Yes" if r.get("beats_chance") else "No")
        out.append(f"<li>Bigger than chance? <strong>{yes}</strong>. Drives vary by themselves; chance alone could "
                   f"move it by {num(N, 'retest.band')} here <span class=\"soft\">(the coach&rsquo;s retest rule: "
                   f"a change counts when it beats {num(N, 'retest.rule_se', False)}, standard errors of the change)"
                   "</span>.</li>")
    else:
        out.append(f"<li>Measured this time: {num(N, 'retest.usual_n', False)} as usual and "
                   f"{num(N, 'retest.cue_n', False)} with the cue had a measured front-wall point.</li>")
    if v == "worked":
        tail = {"below": " That is less than predicted: the fix helps, by less than Ghost said.",
                "inside": " That is inside the predicted range.",
                "above": " That is more than predicted."}.get(r.get("against_prediction") or "", "")
        say = f"The fix worked: with the cue the ball landed closer to your target, by more than chance.{tail}"
    elif v == "did_not_work":
        say = (f"The fix did not work as predicted: the change falls short of the prediction's low end, "
               f"{num(N, 'retest.pred_low', False)}, by more than chance would explain. The next fix below "
               "starts again from this session.")
    elif r.get("why") == "too_few":
        more = _and([f"{num(N, 'retest.more_usual', False)} more as usual" if N["retest.more_usual"]["value"] else "",
                     f"{num(N, 'retest.more_cue', False)} more with the cue" if N["retest.more_cue"]["value"] else ""])
        say = (f"Can't tell yet: too few drives. A retest needs at least {num(N, 'retest.need_usual', False)} as "
               f"usual and {num(N, 'retest.need_cue', False)} with the cue, each with a measured front-wall point. "
               f"Play {more} next time.")
    elif r.get("too_many"):
        say = (f"Can't tell yet: the change is too close to chance. Even {num(N, 'retest.more_total', False)} more "
               "would not settle it if they spread like these, so treat this fix as unproven.")
    else:
        say = (f"Can't tell yet: the change is within what chance could make. About "
               f"{num(N, 'retest.more_total', False)} more ({num(N, 'retest.more_usual', False)} as usual, "
               f"{num(N, 'retest.more_cue', False)} with the cue) would settle it, if they spread like these.")
    out.append(f"<li>{say}</li>")
    if N.get("retest.skipped_n"):
        out.append(f'<li class="soft">Left out: {num(N, "retest.skipped_n", False)} with no measured front-wall '
                   "point.</li>")
    out.append("</ul></section>")
    return "\n".join(out)


# ---- the page -------------------------------------------------------------------------------------------------

def render(rep: dict[str, Any]) -> str:
    N = rep["numbers"]
    fix, out = rep["fix"], []
    w = out.append
    w("<!DOCTYPE html>")
    w('<html lang="en-GB"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width, initial-scale=1">')
    w(f"<title>Ghost session report: {e(rep['player'])}</title>")
    w(f"<style>{_font_face()}\n{CSS}</style></head><body><main>")

    # header
    w('<header class="head"><div>')
    w('<div class="lab">Ghost &middot; session report</div>')
    w(f"<h1>{e(rep['player'])}</h1>")
    w('<div class="meta">'
      f'<span class="lab">{e(rep["date"] or "date not recorded")}</span>'
      f'<span class="lab">{e(rep["sport"])} &middot; {e(rep["stroke"])}</span>'
      f'<span class="lab">{num(N, "shots_clean", False)} analysed, of {num(N, "shots_total", False)} filmed</span>'
      "</div></div>")
    w(f'<div>{tag(rep["data_label"])}</div></header>')
    if rep["mock"]:
        w('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: none of these numbers are '
          "measurements of a real player, and the skeletons are made-up test swings.</div>")

    if rep.get("retest"):
        w(retest_section(rep["retest"], N))

    # the fix, beside the figure
    w('<section class="grid2"><div class="fix">')
    w("<h2>Your one fix</h2>")
    if fix.get("fix"):
        w(f"<h3>{e(fix['title'])}</h3>")
        coach = rep.get("coach") or {}
        cue = coach.get("cue") if coach.get("used") else None
        w(f"<blockquote>{e(cue or fix['cue'])}</blockquote>")
        w('<ul class="rows">')
        w(f"<li>Change {num(N, 'fix.size')} <span class=\"soft\">{e(fix.get('size_direction', ''))}: "
          f"{e(fix.get('column_words', ''))}</span></li>")
        w(f"<li>The ball should land {num(N, 'fix.gain_middle')} closer to your target "
          f'<span class="soft">(range {num(N, "fix.gain_low", False)} to {num(N, "fix.gain_high", False)}, '
          f'from {num(N, "fix.gain_hits", False)})</span></li>')
        w(f"<li>A retest of {num(N, 'fix.balls_after', False)} can tell a gain of {num(N, 'fix.detectable')} "
          "from chance</li>")
        w(f'<li class="soft">Fix finder: {e(str(fix.get("finder")))}. Found on '
          f'{num(N, "fix_hits_n", False)} ' + ("furthest from target" if fix["on"] == "worst" else
                                               "of this session") + ".</li>")
        w("</ul>")
    else:
        w('<h3 class="soft">No fix this time</h3>')
        w(f"<p>{e(fix.get('none_why', ''))}</p>")
    coach = rep.get("coach")
    if coach and coach.get("used") and coach.get("sentences"):
        w('<div class="lab">The coach said ' + tag("RECORDED") + "</div>")
        w(f'<blockquote class="coach">{e(" ".join(coach["sentences"]))}</blockquote>')
    elif coach and not coach.get("used"):
        w(f'<p class="soft">Saved coach turn not used: {e(coach["why"])}.</p>')
    w("</div>")
    sk = rep["skeleton"]
    w("<figure>")
    w('<h2>Your swing at contact</h2>')
    if sk.get("typical"):
        w(figure_svg(sk))
        w('<div class="key"><span class="k-you">typical shot</span>'
          + ('<span class="k-ghost">ghost: the fix ' + tag(N["fix.size"]["label"]) + "</span>"
             if sk.get("ghost") else "")
          + ('<span class="k-best">best shot</span>' if sk.get("best") else "") + "</div>")
        w(f'<figcaption class="soft">Skeletons {tag(sk["label"])}'
          + (f' {e(sk["ghost_why"])}.' if sk.get("ghost_why") else "") + "</figcaption>")
    else:
        w(f'<p class="soft">No skeleton figure: {e(sk.get("why", ""))}.</p>')
    w("</figure></section>")

    # measured
    w("<section><h2>What we measured</h2>")
    best_word = {"shotq": "your best shots", "miss": "your best shots"}.get(rep["best_worst"]["basis"])
    w('<table><thead><tr><th class="lab">Measure</th><th class="lab r">This session</th>'
      + (f'<th class="lab r">{best_word}</th>' if best_word else "") + '<th class="lab r">Label</th></tr></thead>'
      "<tbody>")
    for m in rep["measured"]:
        lab = N[m["all"]]["label"]
        w(f"<tr><td>{e(m['what'])}"
          + (f' <span class="soft">(missing on {num(N, m["column"] + ".missing_n", False)}: '
             f'{e(m["partial_why"])})</span>' if m.get("partial_why") else "")
          + f'</td><td class="r">{num(N, m["all"], False)} <span class="soft">from '
          f'{num(N, m["column"] + ".all_n", False)}</span></td>'
          + (f'<td class="r">{num(N, m.get("best"), False)}'
             + (f' <span class="soft">from {num(N, m["column"] + ".best_n", False)}</span>' if m.get("best") else "")
             + "</td>" if best_word else "")
          + f'<td class="r">{tag(lab)}</td></tr>')
    w("</tbody></table>")
    basis = rep["best_worst"]
    if basis["basis"] == "shotq":
        w(f'<p class="soft">Medians over clean shots. Best shots are the ones shotq labels good by where the '
          f'ball hit the front wall (rule {e(str(basis["rule"]))}).</p>')
    elif basis["basis"] == "miss":
        w('<p class="soft">Medians over clean shots. Best shots are the ones closest to your target on the front '
          "wall.</p>")
    else:
        w(f'<p class="soft">Medians over clean shots. No best shots: {e(basis.get("why") or "")}.</p>')
    w("</section>")

    # best vs worst
    con = rep.get("contrast")
    if con:
        w("<section><h2>Best shots against worst shots</h2>")
        w('<table><thead><tr><th class="lab">Measure</th><th class="lab r">Best</th><th class="lab r">Worst</th>'
          "</tr></thead><tbody>")
        for m in rep["measured"]:
            if m.get("best") and m.get("worst"):
                w(f"<tr><td>{e(m['what'])}</td><td class=\"r\">{num(N, m['best'], False)}</td>"
                  f"<td class=\"r\">{num(N, m['worst'], False)}</td></tr>")
        w("</tbody></table>")
        w(f'<p class="soft">shotq labelled {num(N, "shotq.good", False)} good and {num(N, "shotq.bad", False)} '
          f"bad. Its test of the body numbers: {e(str(con.get('status')))}"
          + (f" ({e(str(con['multiple']))})" if con.get("multiple") else "")
          + (". Measures that separate: " + e(", ".join(con["separates"])) if con.get("separates") else "")
          + f". {tag(rep['data_label'])} A difference here is a lead to test on "
          "court, not a cause.</p>")
        w("</section>")

    # not measured
    w("<section><h2>What we could not measure this time, and why</h2><ul class=\"rows\">")
    for n in rep["not_measured"]:
        cnt = f' {num(N, n["count_key"], False)}' if n.get("count_key") else ""
        w(f"<li><strong>{e(n['what'])}</strong>{cnt}: <span class=\"soft\">{e(n['why'])}</span></li>")
    w("</ul></section>")

    # next session
    w("<section><h2>Next session: try this</h2><ol>")
    w("<li>Warm up as usual, and film from the same spot as today.</li>")
    if fix.get("fix"):
        w(f"<li>Play one block of {num(N, 'next.drives', False)}: the first {num(N, 'next.before', False)} as "
          f"you usually play, then {num(N, 'next.after', False)} with the cue: "
          f"<em>{e(fix['cue'])}</em></li>")
        w(f"<li>Change only what the cue says. Ghost measures whether the ball lands closer to your target, "
          f"against its prediction of {num(N, 'fix.gain_middle')}.</li>")
    else:
        w(f"<li>Play one block of {num(N, 'next.drives', False)} as you usually play, so the next report has more "
          f"shots to find a fix in (a retest needs at least {num(N, 'next.retest', False)}).</li>")
    for a in rep["advice"]:
        w(f"<li>{e(a)}</li>")
    w("</ol></section>")

    # footer
    w("<footer>")
    w("<p><strong>How these numbers were made.</strong> Ghost's code measured every number from your phone video "
      "and its sound (and the watch, when you wore one): ball speed from the sound of racket and front wall, the "
      "body from the skeleton at contact. The fix comes from Ghost's fix finder, which predicts what one change "
      "would do to the ball; it is a prediction until your next session tests it. No number on this page was "
      "written by hand or guessed by an AI. report.json lists every number with its source.</p>")
    w(f"<p>{tag('MEASURED')} measured by code from this session. {tag('PREDICTED')} simulated by the fix "
      f"finder. {tag('MOCK')} made-up demo data. {tag('ASSUMED')} a set value, not measured. Counts are counts of "
      "shots or balls. Orange is what you did; cyan is the ghost of the fix.</p>")
    w(f'<p class="lab">Session {e(rep["session"])} &middot; {e(rep["schema"])}</p>')
    w("</footer></main></body></html>")
    return "\n".join(x for x in out if x) + "\n"
