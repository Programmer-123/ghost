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
.key > span::before{content:'';display:inline-block;width:5mm;height:0;border-top:1px solid currentColor;
  vertical-align:middle;margin-right:1.5mm}
.k-you{color:#FF8A3D}.k-ghost{color:#5BE7F0}.k-best{color:#FF8A3D;opacity:.6}
ol{margin:0;padding-left:5mm}
footer{border-top:1px solid #2c2c2c;padding-top:2.5mm;font-size:7.8pt;color:#a8a8a8}
footer p{margin:0 0 1.2mm}
.big{font-weight:200;font-size:15pt;line-height:1.3;margin:0 0 2mm}.big .num{color:#FF8A3D;font-size:19pt}
.key-imp .rows li,.fix p{margin:0}
.fix h3{margin-top:1mm}
.see{display:grid;grid-template-columns:94mm 1fr;gap:5mm;align-items:start}
.key{font-size:7.4pt;gap:1mm 4mm}
.p1 h1{font-size:17pt;margin:0}.p1 .head{gap:1mm 6mm;align-items:end;grid-template-columns:auto 1fr}
.p1 .head .lab{white-space:nowrap}.cuedrill{display:grid;grid-template-columns:1fr 1.25fr;gap:5mm;align-items:start}
.cuedrill blockquote{margin:.5mm 0 0}.cuedrill p{margin:0}.p1 .meta{justify-content:flex-end}
.p1 .mock{font-size:7.8pt;padding:1.2mm 2.5mm}.p1 section{padding:2.6mm 0 2mm}
.meas td.r{white-space:nowrap}.n{font-family:'DM Mono',ui-monospace,Menlo,monospace;font-size:6.8pt;color:#8a8a8a}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:6mm}.cols2 section{border-top:1px solid #2c2c2c}
.p2 footer{font-size:7pt}.p2 th,.p2 td{padding:.55mm 2mm .55mm 0}.p2 .rows li{padding:.7mm 0}
.p2 h2{margin-bottom:1.2mm}.p2 p{margin:1mm 0}
.retest h2 span{font-family:'Sora',system-ui,sans-serif;letter-spacing:.02em;font-size:10pt}
.retest .big{font-size:13pt}.retest .big .num{font-size:15pt}
.stills{display:grid;grid-template-columns:1fr 1fr;gap:2.5mm;align-content:start}
.stills figure{margin:0}.stills img{display:block;width:100%;height:auto;border:1px solid #2c2c2c}
.stills figcaption{font-family:'DM Mono',ui-monospace,Menlo,monospace;font-size:7.4pt;color:#FF8A3D;margin-top:1mm}
.stills p{grid-column:1 / -1;margin:0}
.next{border-top:1px solid #2c2c2c;padding-top:2.6mm;margin:0 0 1.5mm}
.nm{margin:0 0 1.5mm;font-size:8.4pt}.legend{margin:0;font-size:6.8pt}
.p2{break-before:page;page-break-before:always}
.p2 h1{font-size:15pt}.p2{font-size:8.3pt;line-height:1.32}.p2 section{padding:2.4mm 0 2mm}
@media screen{main{padding:10mm 6mm}.p2{margin-top:12mm;border-top:2px dashed #333;padding-top:6mm}}
@media print{main{max-width:none;padding:0}.sheet{padding:10mm 12mm}}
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


# Edits that turn the body about the vertical axis: a view from above shows them; a side view hides them.
TURN_EDITS = ("shoulder_turn", "stance_open")
MOVED_M = 0.02  # a joint that moved more than 2 cm between the swing and its ghost is drawn as changed


def _fix_edit(fix_id: str | None) -> str | None:
    from physics.ghost import FIXES

    return FIXES.get(fix_id or "", (None, 0))[0]


def _fix_frame(t: np.ndarray, g: np.ndarray, c: int) -> tuple[int, np.ndarray]:
    """The frame where the ghost differs most from the swing (a shoulder-turn fix is largest at the top of the
    backswing and zero at contact), and how far each joint moved there."""
    n = min(len(t), len(g))
    d = np.linalg.norm(g[:n] - t[:n], axis=-1)  # (frames, points), metres
    d = np.where(np.isfinite(d), d, 0.0)
    f = int(np.argmax(d.max(axis=1))) if d.size and d.max() > 0 else c
    return f, d[f]


def _moment(f: int, c: int) -> str:
    return "at contact" if f == c else ("in your backswing" if f < c else "after contact")


def _label(x: float, y: float, text: str, colour: str, anchor: str = "start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="10" text-anchor="{anchor}" '
            f'font-family="DM Mono, ui-monospace, monospace">{e(text)}</text>')


def _turn_panel(P_t: np.ndarray, P_g: np.ndarray, f: int, x0: float, w: float, h: float,
                pair: tuple[int, int], title: str, note: str) -> list[str]:
    """Seen from above at frame f: the hips (grey, they don't move) and the line across the shoulders (or hips)
    for your swing (orange) and the ghost (cyan), an arrow from one to the other and the change written below."""
    e1, e2 = floor_basis(up_vector(P_t))
    flat = lambda P: np.stack([P[f] @ e1, P[f] @ e2], axis=-1)
    t, g = flat(P_t), flat(P_g)
    a, b = pair
    pts = np.array([t[a], t[b], g[a], g[b], t[L_HIP], t[R_HIP]])
    if not np.all(np.isfinite(pts)):
        return [_label(x0 + 8, 13, title, "#bdbdbd"), _label(x0 + w / 2, h / 2, "not enough joints seen", "#bdbdbd",
                                                              "middle")]
    centre = (t[L_HIP] + t[R_HIP]) / 2
    span = max(float(np.abs(pts - centre).max()), 1e-6)
    top, bottom = 32.0, 34.0
    s = 0.40 * min(w, h - top - bottom) / span
    cx, cy = x0 + w / 2, top + (h - top - bottom) / 2

    def tr(p):
        return cx + (float(p[0]) - centre[0]) * s, cy - (float(p[1]) - centre[1]) * s

    out = [f'<rect x="{x0 + 0.5:.1f}" y="0.5" width="{w - 1:.1f}" height="{h - 1:.1f}" fill="none" '
           f'stroke="#2c2c2c"/>', _label(x0 + 8, 13, title, "#bdbdbd"),
           _label(x0 + 8, 25, "seen from above", "#7a7a7a")]
    (x1, y1), (x2, y2) = tr(t[L_HIP]), tr(t[R_HIP])
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#666" stroke-width="2" '
               'stroke-dasharray="3 3"/>')
    out.append(_label(x2 + 4, y2 + 3, "hips", "#7a7a7a"))
    for p, colour, wd in ((t, YOU, 4.0), (g, GHOST, 4.0)):
        (x1, y1), (x2, y2) = tr(p[a]), tr(p[b])
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
                   f'stroke-width="{wd}" stroke-linecap="round"/>')
        out.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="3.5" fill="{colour}"/>')
    # arrow along a circle about the centre, from your shoulder end to the ghost's
    c0 = tr(centre)
    p1, p2 = tr(t[b]), tr(g[b])
    r = float(np.hypot(p1[0] - c0[0], p1[1] - c0[1])) + 10
    a1 = np.arctan2(p1[1] - c0[1], p1[0] - c0[0])
    a2 = np.arctan2(p2[1] - c0[1], p2[0] - c0[0])
    d = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
    q1 = (c0[0] + r * np.cos(a1), c0[1] + r * np.sin(a1))
    q2 = (c0[0] + r * np.cos(a1 + d), c0[1] + r * np.sin(a1 + d))
    out.append(f'<path d="M{q1[0]:.1f},{q1[1]:.1f} A{r:.1f},{r:.1f} 0 0 {1 if d > 0 else 0} {q2[0]:.1f},{q2[1]:.1f}" '
               f'fill="none" stroke="{GHOST}" stroke-width="1.5" marker-end="url(#arrow)"/>')
    out.append(_label(x0 + w / 2, h - 12, note, GHOST, "middle"))
    return out


def _view_panel(layers, x0: float, w: float, h: float, title: str, extra=None) -> list[str]:
    """One panel: its title at the top, the poses below, scaled to fit."""
    top = 30.0
    allp = np.concatenate([xy[f][np.all(np.isfinite(xy[f]), axis=1)] for xy, f, *_ in layers])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    s = (min(w, h - top) - 36) / span
    cx, cy = (lo + hi) / 2

    def tr(p: np.ndarray) -> tuple[float, float]:
        return x0 + w / 2 + (float(p[0]) - cx) * s, top + (h - top) / 2 - (float(p[1]) - cy) * s

    out = [f'<rect x="{x0 + 0.5:.1f}" y="0.5" width="{w - 1:.1f}" height="{h - 1:.1f}" fill="none" '
           f'stroke="#2c2c2c"/>'] + [_label(x0 + 8, 13 + 12 * i, line, "#bdbdbd" if i == 0 else "#7a7a7a")
                                      for i, line in enumerate(title.split("|"))]
    for xy, f, hand, colour, width, opacity in layers:
        out += _lines(xy, f, hand, tr, colour, width, opacity=opacity)
    if extra:
        out += extra(tr)
    return out


def figure_svg(sk: dict[str, Any], change: str | None = None) -> str:
    """Two panels. Left: the fix, at the moment it changes the swing most, from the view that shows it (from
    above for a turn, from the side otherwise): your typical shot thin in orange, the ghost thick in cyan, the
    joints the fix moves circled, and the change written beside them. Right: your best shot at contact, from
    the side. `change` is the ledger's shown text for the fix's size (e.g. "8.0°")."""
    W, H = 360.0, 210.0
    half = W / 2 - 4
    t_xy, t_c, t_hand, side = _pose(sk["typical"]["swing"])
    title, extra, layers = "", None, []
    parts = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="Left: the fix, your typical shot in '
             'orange and the ghost with the fix in cyan. Right: your best shot.">',
             f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{GHOST}"/></marker></defs>']
    ghost = sk.get("ghost")
    if ghost:
        P_t = to_array(sk["typical"]["swing"])
        P_g = to_array(ghost["swing"])
        f, moved = _fix_frame(P_t, P_g, t_c)
        edit = _fix_edit(ghost.get("fix"))
        if edit in TURN_EDITS:
            pair = (L_SH, R_SH) if edit == "shoulder_turn" else (L_HIP, R_HIP)
            what = "shoulder turn" if edit == "shoulder_turn" else "stance change"
            turn_panel = _turn_panel(P_t, P_g, f, 0, half, H, pair, "The fix, " + _moment(f, t_c),
                                     f"{change or ''} {'more ' if edit == 'shoulder_turn' else ''}{what}".strip())
        else:
            turn_panel = None
            g_v = np.stack([P_g @ side[0], P_g @ side[1]], axis=-1)
            title = f"The fix, {_moment(f, t_c)}|seen from the side"

            def extra(tr, f=f, moved=moved, g_v=g_v):
                out = []
                for j in np.flatnonzero(moved > MOVED_M):
                    if j < g_v.shape[1] and np.all(np.isfinite(g_v[f, j])):
                        x, y = tr(g_v[f, j])
                        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="none" stroke="{GHOST}" '
                                   f'stroke-width="1.4"/>')
                if out and change:
                    out.append(_label(half / 2, H - 22, change + " change", GHOST, "middle"))
                    out.append(_label(half / 2, H - 10, "at the circled joints", GHOST, "middle"))
                return out
            layers = [(t_xy, f, t_hand, YOU, 1.0, 0.55), (g_v, f, t_hand, GHOST, 2.2, 0.95)]
        if float(np.max(moved)) <= MOVED_M:
            parts += [f'<rect x="0.5" y="0.5" width="{half - 1:.1f}" height="{H - 1:.1f}" fill="none" '
                      f'stroke="#2c2c2c"/>', _label(8, 13, "The fix", "#bdbdbd"),
                      _label(half / 2, H / 2, "no joint moves: this fix", "#bdbdbd", "middle"),
                      _label(half / 2, H / 2 + 14, "shows only in the ball", "#bdbdbd", "middle")]
        elif turn_panel is not None:
            parts += turn_panel
        else:
            parts += _view_panel(layers, 0, half, H, title, extra)
    else:
        parts += _view_panel([(t_xy, t_c, t_hand, YOU, 1.0, 1.0)], 0, half, H,
                             "Your typical shot, at contact|seen from the side")
    if sk.get("best"):
        b_xy, b_c, b_hand, _ = _pose(sk["best"]["swing"])
        parts += _view_panel([(b_xy, b_c, b_hand, YOU, 1.2, 1.0)], W / 2 + 4, half, H,
                             "Your best shot, at contact|seen from the side")
    parts.append("</svg>")
    return "\n".join(parts)


# ---- last time's fix, tested ----------------------------------------------------------------------------------

VERDICT = {"worked": "Worked", "did_not_work": "Didn't work", "cant_tell": "Can't tell yet"}


def _and(parts: list[str]) -> str:
    return " and ".join(p for p in parts if p)


def count(N: dict[str, dict[str, Any]], key: str) -> str:
    """A bare count from the ledger (unit n), without its tag."""
    return num(N, key, False)


def count_tag(N: dict[str, dict[str, Any]], key: str) -> str:
    """The tag beside a count: the label of the outcomes it counts (MEASURED, PREDICTED or MOCK)."""
    ent = N.get(key) or {}
    return tag(str(ent.get("of_label") or ent.get("label") or "COUNT"))


def verdict_say(r: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """The retest's verdict in plain words (report/retest.py's rule, unchanged)."""
    v = r["verdict"]
    if v == "worked":
        tail = {"below": " That is less than predicted: the fix helps, by less than Ghost said.",
                "inside": " That is inside the predicted range.",
                "above": " That is more than predicted."}.get(r.get("against_prediction") or "", "")
        return f"The fix worked: with the cue the ball landed closer to your target, by more than chance.{tail}"
    if v == "did_not_work":
        return (f"The fix did not work as predicted: the change falls short of the prediction's low end, "
                f"{num(N, 'retest.pred_low', False)}, by more than chance would explain. The next fix below "
                "starts again from this session.")
    if r.get("why") == "too_few":
        more = _and([f"{num(N, 'retest.more_usual', False)} more as usual" if N["retest.more_usual"]["value"] else "",
                     f"{num(N, 'retest.more_cue', False)} more with the cue" if N["retest.more_cue"]["value"] else ""])
        return (f"Can't tell yet: too few drives. A retest needs at least {num(N, 'retest.need_usual', False)} as "
                f"usual and {num(N, 'retest.need_cue', False)} with the cue, each with a measured front-wall point. "
                f"Play {more} next time.")
    if r.get("too_many"):
        return (f"Can't tell yet: the change is too close to chance. Even {num(N, 'retest.more_total', False)} more "
                "would not settle it if they spread like these, so treat this fix as unproven.")
    return (f"Can't tell yet: the change is within what chance could make. About "
            f"{num(N, 'retest.more_total', False)} more ({num(N, 'retest.more_usual', False)} as usual, "
            f"{num(N, 'retest.more_cue', False)} with the cue) would settle it, if they spread like these.")


def _rate(N: dict[str, dict[str, Any]], n: str, of: str) -> float | None:
    a, b = (N.get(n) or {}).get("value"), (N.get(of) or {}).get("value")
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None


def zone_disagrees(fo: dict[str, Any], N: dict[str, dict[str, Any]]) -> str | None:
    """When the zone rate with the cue is no higher than without it, the baseline it was compared with, else None.

    The retest rule judges distance from target; the zone count is what the player sees. A "Worked" headline beside a
    zone count that did not rise reads as false, so the page says plainly that the two disagree."""
    if not fo.get("cue"):
        return None
    cue = _rate(N, "retest.zone_cue_n", "retest.zone_cue_of")
    for key, base in (("usual", "as usual today"), ("prev", "last time")):
        if fo.get(key):
            ref = _rate(N, f"retest.zone_{key}_n", f"retest.zone_{key}_of")
            if cue is not None and ref is not None:
                return base if cue <= ref else None
    return None


def followup_block(r: dict[str, Any], fo: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """Page 1's opening on a follow-up: the zone count last time and today, then the verdict in plain words."""
    v = r["verdict"]
    split = zone_disagrees(fo, N) if v == "worked" else None
    head = "Closer, but not more in the zone yet" if split else VERDICT[v]
    out = [f'<section class="retest"><h2>Last time&rsquo;s fix, tested: <span class="v-{e(v)}">{e(head)}'
           "</span></h2>"]
    today = ""
    if fo.get("cue"):
        today = (f"today, with the cue, <span class=\"num\">{count(N, 'retest.zone_cue_n')}</span> of "
                 f"{count(N, 'retest.zone_cue_of')} {count_tag(N, 'retest.zone_cue_n')}")
        if fo.get("usual"):
            today += (f' <span class="soft">({count(N, "retest.zone_usual_n")} of {count(N, "retest.zone_usual_of")}'
                      " as usual)</span>")
    if fo.get("prev") and today:
        out.append(f'<p class="big">Last time <span class="num">{count(N, "retest.zone_prev_n")}</span> of '
                   f'{count(N, "retest.zone_prev_of")} {count_tag(N, "retest.zone_prev_n")} hit your target zone; '
                   f"{today}.</p>")
    elif today:
        out.append(f'<p class="big">Drives in your target zone: {today}. <span class="soft">'
                   f'({e(fo.get("prev_why", ""))}.)</span></p>')
    elif "retest.gain" in N:
        out.append(f"<p>Drives in the zone weren&rsquo;t counted today ({e(fo.get('cue_why', ''))}). From your "
                   f"target: {num(N, 'retest.miss_usual')} as usual, {num(N, 'retest.miss_cue', False)} with the "
                   "cue.</p>")
    out.append(f"<p>Last time&rsquo;s fix: <strong>{e(r.get('title') or str(r.get('fix')))}</strong>. "
               f'{verdict_say(r, N)} <span class="soft">(Judged on distance from target, by the coach&rsquo;s '
               "retest rule; the numbers are overleaf.)</span></p>")
    if split:
        out.append(f"<p>But your share of drives in the zone with the cue was no higher than {e(split)}. Keep the cue "
                   "for one more session: Ghost calls it a win when the zone count rises too.</p>")
    out.append("</section>")
    return "\n".join(out)


def retest_detail(r: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """Page 2: last report's PREDICTED gain against the change measured in this session."""
    out = ['<section class="retest"><h2>Last time&rsquo;s fix: the numbers</h2>',
           '<ul class="rows">',
           f'<li>Last time ({e(r.get("previous_date") or str(r.get("previous_session")))}): '
           f'<strong>{e(r.get("title") or str(r.get("fix")))}</strong>, cue <em>{e(r.get("cue") or "")}</em>. '
           f"Predicted: the ball lands {num(N, 'retest.pred_middle')} closer to your target "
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
    if N.get("retest.skipped_n"):
        out.append(f'<li class="soft">Left out: {num(N, "retest.skipped_n", False)} with no measured front-wall '
                   "point.</li>")
    out.append("</ul></section>")
    return "\n".join(out)


# ---- page 1: your session ---------------------------------------------------------------------------------------

def _best_line(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """Your best drives against all of them, on the fix's own measure (a lead, not a cause)."""
    col = rep["fix"].get("column")
    b, a = N.get(f"{col}.best"), N.get(f"{col}.all")
    if not col or not b or not a or b["value"] == a["value"]:
        return ""
    who = "best drives" if rep["best_worst"]["basis"] != "shotq" else "best drives (the ones Ghost rated good)"
    return (f"<li>In your {who}, your {e(rep['fix'].get('column_words', ''))} was {num(N, f'{col}.best', False)}, "
            f"against {num(N, f'{col}.all')} over all your drives.</li>")


def key_improvement(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    oc = rep.get("outcome") or {}
    z, ln = oc.get("zone") or {}, oc.get("length") or {}
    out = ['<section class="key-imp"><h2>The key improvement</h2>']
    if z.get("ok") and z.get("shots"):  # shot types: each block's own target, front wall and/or floor
        out.append(f'<p class="big"><span class="num">{count(N, "outcome.zone_n")}</span> of your '
                   f'{count(N, "outcome.zone_of")} shots hit their block&rsquo;s target '
                   f'{count_tag(N, "outcome.zone_n")}</p>')
        out.append('<ul class="rows">')
        out.append(f"<li>{count(N, 'outcome.miss_n')} missed a part of their target"
                   + (f" and {count(N, 'outcome.unsure_n')} were too close to call" if z.get("unsure") else "")
                   + ", over the blocks judged as a whole (Target practice above).</li>")
    elif z.get("ok"):
        out.append(f'<p class="big"><span class="num">{count(N, "outcome.zone_n")}</span> of your '
                   f'{count(N, "outcome.zone_of")} drives hit your target zone on the front wall '
                   f'{count_tag(N, "outcome.zone_n")}</p>')
        out.append('<ul class="rows">')
        typical = (f"Your typical drive landed {num(N, 'miss_m.all')} from your target. " if "miss_m.all" in N
                   and not rep.get("practice") else "")  # miss_m is from session.yaml's one target
        if z.get("top_fault"):
            out.append(f"<li>{typical}Most misses went {e(z['top_fault'])}: {count(N, 'outcome.top_fault_n')} of "
                       f"{count(N, 'outcome.miss_n')}." + (f" {count(N, 'outcome.unsure_n')} more were too close "
                                                           "to call." if z.get("unsure") else "") + "</li>")
        elif typical:
            out.append(f"<li>{typical}</li>")
    else:
        out.append(f"<p>Ghost couldn&rsquo;t count drives in your target zone this time: {e(z.get('why', ''))}.</p>")
        out.append('<ul class="rows">')
        if "miss_m.all" in N and not rep.get("practice"):
            out.append(f"<li>Your drives landed a median {num(N, 'miss_m.all')} from your target.</li>")
    out.append(_best_line(rep, N))
    if ln.get("ok"):
        out.append(f"<li>Length: {count(N, 'outcome.length_good')} of {count(N, 'outcome.length_n')} landed a good "
                   f"length, {count(N, 'outcome.length_short')} landed short (first bounce too near the short line) "
                   f"and {count(N, 'outcome.length_long')} hit the back wall first "
                   f"{count_tag(N, 'outcome.length_n')}.</li>")
    elif z.get("shots"):
        out.append(f'<li class="soft">Length: {e(ln.get("why") or "judged per block in Target practice")}.</li>')
    else:
        out.append(f'<li class="soft">Length isn&rsquo;t measured yet: {e(ln.get("why") or "no bounce tracking")}.'
                   "</li>")
    out.append("</ul></section>")
    return "\n".join(x for x in out if x)


def cause_and_fix(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    fix = rep["fix"]
    out = ['<section class="fix"><h2>The cause and how to fix it</h2>']
    if not fix.get("fix"):
        out.append('<h3 class="soft">No fix this time</h3>')
        out.append(f"<p>{e(fix.get('none_why', ''))}</p></section>")
        return "\n".join(out)
    whose = (f"the {num(N, 'fix_hits_n', False)} furthest from your target" if fix["on"] == "worst"
             else "your drives")
    out.append(f"<h3>{e(fix['title'])}</h3>")
    out.append(f"<p>Ghost&rsquo;s fix finder says the one change most likely to help is your "
               f"{e(fix.get('column_words', ''))}. {e(fix['title'])} by {num(N, 'fix.size', False)} and "
               f"{whose} should land about {num(N, 'fix.gain_middle')} closer to it "
               f"<span class=\"soft\">(likely {num(N, 'fix.gain_low', False)} to "
               f"{num(N, 'fix.gain_high', False)})</span>.</p>")
    coach = rep.get("coach") or {}
    cue = coach.get("cue") if coach.get("used") else None
    out.append(f'<div class="cuedrill"><div><div class="lab">The cue: feel this</div>'
               f'<blockquote>{e(cue or fix["cue"])}</blockquote></div>')
    if fix.get("drill"):
        drill = e(fix["drill"]).replace("{n}", count(N, "next.cue_n"))
        out.append(f'<p><span class="lab">The drill</span> {drill} <span class="tag">[ '
                   f'{e(fix.get("drill_source", ""))} ]</span></p>')
    out.append("</div></section>")
    return "\n".join(out)


def see_it(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    sk, st = rep["skeleton"], rep.get("stills") or {}
    out = ['<section><h2>See it in yourself</h2><div class="see">', "<figure>"]
    if sk.get("typical"):
        out.append(figure_svg(sk, N["fix.size"]["shown"] if sk.get("ghost") and "fix.size" in N else None))
        out.append('<figcaption class="key"><span class="k-you">orange: your typical drive</span>'
                   + ('<span class="k-ghost">cyan: the ghost with the fix ' + tag(N["fix.size"]["label"]) + "</span>"
                      if sk.get("ghost") else "")
                   + ('<span class="soft">right: your best drive</span>' if sk.get("best") else "")
                   + f'<span class="soft">skeletons {tag(sk["label"])}'
                   + (f' {e(sk["ghost_why"])}.' if sk.get("ghost_why") else "") + "</span></figcaption>")
    else:
        out.append(f'<p class="soft">No skeleton figure: {e(sk.get("why", ""))}.</p>')
    out.append("</figure>")
    shots = [(k, st.get(k)) for k in ("typical", "best") if isinstance(st.get(k), dict)]
    if any(s.get("src") for _, s in shots):
        out.append('<div class="stills">')
        for k, s in shots:
            cap = "your typical drive" if k == "typical" else "your best drive"
            if s.get("src"):
                out.append(f'<figure><img src="{s["src"]}" alt="{cap}, at contact, from your own clip">'
                           f"<figcaption>{cap}</figcaption></figure>")
            else:
                out.append(f'<p class="soft">{cap}: {e(s.get("why", ""))}.</p>')
        out.append(f'<p class="soft">At contact, from your own clip {tag(rep["data_label"])}</p></div>')
    elif st:
        whys = [s.get("why") for _, s in shots if s.get("why")] + ([st["why"]] if st.get("why") else [])
        out.append(f'<p class="soft">No frames from your clip: {e("; ".join(dict.fromkeys(whys)))}.</p>')
    else:
        out.append('<p class="soft">Send Ghost your video with the session to see these two drives as you played them.'
                   "</p>")
    out.append("</div></section>")
    return "\n".join(out)


def next_line(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    if rep["fix"].get("fix"):
        return (f'<p class="next"><strong>Next session:</strong> film from the same spot, play '
                f"{num(N, 'next.before', False)} as usual, then {num(N, 'next.after', False)} with the cue. Ghost "
                "counts how many hit the zone and tells you whether the fix worked.</p>")
    return (f'<p class="next"><strong>Next session:</strong> film from the same spot and play '
            f"{num(N, 'next.drives', False)} as usual, so Ghost has more drives to find a fix in.</p>")


# ---- the page -------------------------------------------------------------------------------------------------

def render(rep: dict[str, Any]) -> str:
    N = rep["numbers"]
    fix, out = rep["fix"], []
    w = out.append
    w("<!DOCTYPE html>")
    w('<html lang="en-GB"><head><meta charset="utf-8">')
    w('<meta name="viewport" content="width=device-width, initial-scale=1">')
    w(f"<title>Ghost session report: {e(rep['player'])}</title>")
    tp = rep.get("practice")
    if tp:
        from report import practice
    w(f"<style>{_font_face()}\n{CSS}{practice.css(tp) if tp else ''}</style></head><body><main>")

    # ---- page 1: your session
    w('<div class="sheet p1" id="page1">')
    w('<header class="head"><div>')
    w(f'<div class="lab">Ghost &middot; your session &middot; {e(rep["date"] or "date not recorded")}</div>')
    w(f"<h1>{e(rep['player'])}</h1></div>")
    w('<div class="meta">'
      f'<span class="lab">{e(rep["sport"])} &middot; {e(rep["stroke"])}</span>'
      f'<span class="lab">{num(N, "shots_clean", False)} analysed, of {num(N, "shots_total", False)} filmed</span>'
      f'{tag(rep["data_label"])}</div></header>')
    if rep["mock"]:
        w('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: no number here measures a '
          "real player, and the skeletons are made-up test swings.</div>")
    if rep.get("retest"):
        w(followup_block(rep["retest"], rep.get("followup") or {}, N))
    if tp:  # target practice leads page 1
        w(practice.page1(rep, N))
    w(key_improvement(rep, N))
    w(cause_and_fix(rep, N))
    w(see_it(rep, N))
    w(next_line(rep, N))
    shorts = [n.get("short") or n["what"] for n in rep["not_measured"]]
    w(f'<p class="soft nm">Not measured this time: {e(", ".join(shorts))} (why, overleaf).</p>')
    w(f'<p class="lab legend">{tag("MEASURED")} by code {tag("PREDICTED")} Ghost&rsquo;s prediction, untested '
      f'{tag("MOCK")} made-up</p>')
    w("</div>")

    # ---- page 2: the detail
    w('<div class="sheet p2" id="page2">')
    w('<header><div class="lab">Ghost &middot; session report &middot; the detail</div>'
      "<h1>The detail <span class=\"soft\">(for coaches and the curious)</span></h1></header>")
    if rep.get("retest"):
        w(retest_detail(rep["retest"], N))
    if tp:
        w(practice.page2(rep, N))

    w('<section class="fixd"><h2>Your one fix, in numbers</h2>')
    if tp:
        w('<p class="soft">With a target per block, the fix finder still works on the distance from '
          "session.yaml&rsquo;s one target: (measure.build&rsquo;s miss_m), not from each block&rsquo;s."
          + (" With shot types it looks only at the straight-drive blocks: its faults and its distance are the "
             "straight drive&rsquo;s." if tp.get("shots") else "") + "</p>")
    if fix.get("fix"):
        w('<ul class="rows">')
        w(f"<li>{e(fix['title'])}: change {num(N, 'fix.size')} <span class=\"soft\">"
          f"{e(fix.get('size_direction', ''))}: {e(fix.get('column_words', ''))}</span></li>")
        w(f"<li>The ball should land {num(N, 'fix.gain_middle')} closer to your target "
          f'<span class="soft">(range {num(N, "fix.gain_low", False)} to {num(N, "fix.gain_high", False)}, '
          f'from {num(N, "fix.gain_hits", False)})</span>. A retest of {num(N, "fix.balls_after", False)} can tell '
          f"a gain of {num(N, 'fix.detectable')} from chance.</li>")
        w(f'<li class="soft">Fix finder: {e(str(fix.get("finder")))}, on the '
          f'{num(N, "fix_hits_n", False)} ' + ("furthest from target" if fix["on"] == "worst" else
                                               "of this session") + ". It predicts the mean distance from target, "
          "not drives in the zone (a box judged with each ball&rsquo;s own uncertainty), so the first page gives "
          "the gain in centimetres.</li>")
        w("</ul>")
    else:
        w(f"<p>No fix this time: {e(fix.get('none_why', ''))}</p>")
    coach = rep.get("coach")
    if coach and coach.get("used") and coach.get("sentences"):
        w('<div class="lab">The coach said ' + tag("RECORDED") + "</div>")
        w(f'<blockquote class="coach">{e(" ".join(coach["sentences"]))}</blockquote>')
    elif coach and not coach.get("used"):
        w(f'<p class="soft">Saved coach turn not used: {e(coach["why"])}.</p>')
    w("</section>")

    # measured, with best against worst beside it
    con = rep.get("contrast")
    basis = rep["best_worst"]
    best_word = {"shotq": "Best", "miss": "Best"}.get(basis["basis"])
    worst_on = bool(con)
    w("<section><h2>What we measured" + (", best shots against worst shots" if worst_on else "") + "</h2>")
    w('<table class="meas"><thead><tr><th class="lab">Measure</th><th class="lab r">This session</th>'
      + (f'<th class="lab r">{best_word}</th>' if best_word else "")
      + ('<th class="lab r">Worst</th>' if worst_on else "") + '<th class="lab r">Label</th></tr></thead><tbody>')
    for m in rep["measured"]:
        lab = N[m["all"]]["label"]
        col = m["column"]
        w(f"<tr><td>{e(m['what'])}"
          + (f' <span class="soft">(missing on {num(N, col + ".missing_n", False)}: '
             f'{e(m["partial_why"])})</span>' if m.get("partial_why") else "")
          + f'</td><td class="r">{num(N, m["all"], False)} <span class="n">{num(N, col + ".all_n", False)}</span></td>'
          + (f'<td class="r">{num(N, m.get("best"), False)}'
             + (f' <span class="n">{num(N, col + ".best_n", False)}</span>' if m.get("best") else "")
             + "</td>" if best_word else "")
          + (f'<td class="r">{num(N, m.get("worst"), False)}'
             + (f' <span class="n">{num(N, col + ".worst_n", False)}</span>' if m.get("worst") else "")
             + "</td>" if worst_on else "")
          + f'<td class="r">{tag(lab)}</td></tr>')
    w("</tbody></table>")
    if basis["basis"] == "shotq" and (tp or {}).get("shots"):
        w(f'<p class="soft">Medians over clean shots, with how many each rests on. Best and worst shots are the ones '
          f'in and out of their own block&rsquo;s target (rule {e(str(basis["rule"]))}): its front-wall box by '
          "shotq&rsquo;s height and aim, its floor zone by the first bounce, both when both are set.</p>")
    elif basis["basis"] == "shotq":
        w(f'<p class="soft">Medians over clean shots, with how many each rests on. Best and worst shots are the ones '
          f'shotq labels good and bad by where the ball hit the front wall (rule {e(str(basis["rule"]))}); your target '
          "zone is shotq&rsquo;s: a drive is in it when its height and its aim on the front wall both pass.</p>")
    elif basis["basis"] == "miss":
        w('<p class="soft">Medians over clean shots. Best shots are the ones closest to your target on the front '
          "wall.</p>")
    else:
        w(f'<p class="soft">Medians over clean shots. No best shots: {e(basis.get("why") or "")}.</p>')
    if con:
        w(f'<p class="soft"><strong>Best shots against worst shots.</strong> shotq labelled '
          f'{num(N, "shotq.good", False)} good and {num(N, "shotq.bad", False)} '
          f"bad. Its test of the body numbers: {e(str(con.get('status')))}"
          + (f" ({e(str(con['multiple']))})" if con.get("multiple") else "")
          + (". Measures that separate: " + e(", ".join(con["separates"])) if con.get("separates") else "")
          + f". {tag(rep['data_label'])} A difference here is a lead to test on "
          "court, not a cause.</p>")
    w("</section>")

    # not measured
    w('<div class="cols2">')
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
    w("</ol></section></div>")

    # footer
    w("<footer>")
    w("<p><strong>How these numbers were made.</strong> Ghost&rsquo;s code measured every number from your phone "
      "video and its sound (and the watch, when worn): ball speed from the sounds of racket and front wall, the "
      "body from the skeleton at contact, the zone by shotq&rsquo;s rule on where the ball hit the front wall"
      + (" and, for a floor zone, by where bounce tracking found the first bounce" if (tp or {}).get("shots") else "")
      + ". "
      "The fix finder predicts what one change would do to the ball, until your next session tests it. The cue "
      "and the drill are Ghost&rsquo;s coaching text, not measured. No number here was written by hand or guessed "
      "by an AI; report.json lists each with its source.</p>")
    w(f"<p>{tag('MEASURED')} measured by code. {tag('PREDICTED')} simulated by the fix finder, or a front-wall "
      f"point shotq can&rsquo;t count as measured. {tag('MOCK')} made-up demo data. {tag('ASSUMED')} a set value. "
      "Counts are tagged with the label of what they count. Orange is what you did; cyan the ghost of the fix.</p>")
    w(f'<p class="lab">Session {e(rep["session"])} &middot; {e(rep["schema"])}</p>')
    w("</footer></div></main></body></html>")
    return "\n".join(x for x in out if x) + "\n"
