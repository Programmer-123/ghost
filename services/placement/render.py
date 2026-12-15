"""The planner's page: one self-contained HTML file with inline SVG, no scripts, no links out. Owner: aryan.

A top-down court with each top placement's phone and view cone, the phone's-eye view of the court lines for the top
two placements and for the 11 Dec fit, the checks, and every ASSUMED number with its check. Dark background, fine
light grey court lines, orange #FF8A3D for the phone and the player. No cyan: there is no ghost on this page.
Every number on it comes from the record it is drawn from (placement.json holds the same numbers).
"""

from __future__ import annotations

import html
import math
import re
from typing import Any

import numpy as np

from placement import court
from placement.camera import camera
from placement.io import HTML_MARK
from placement.lenses import ASSUMPTIONS, MARGIN_PX

ORANGE = "#FF8A3D"
LINE = "#c9ccd1"
DIM = "#6b7078"
TEXT = "#e8e9eb"
BG = "#0e0f11"
E = html.escape

CSS = f"""
:root {{ color-scheme: dark; }}
body {{ margin: 0; background: {BG}; color: {TEXT}; font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }}
main {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 60px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; font-weight: 650; }}
h2 {{ font-size: 18px; margin: 34px 0 10px; font-weight: 620; }}
h3 {{ font-size: 15px; margin: 18px 0 6px; font-weight: 620; }}
p, li {{ color: #c7cad0; }}
.tag {{ display: inline-block; border: 1px solid {DIM}; border-radius: 4px; padding: 0 6px; font-size: 12px;
        letter-spacing: .04em; color: {TEXT}; margin-right: 6px; }}
.tag.or {{ border-color: {ORANGE}; color: {ORANGE}; }}
.card {{ border: 1px solid #25282d; border-radius: 8px; padding: 14px 16px; margin: 12px 0; background: #131518; }}
.card .do {{ color: {TEXT}; font-size: 16px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
th, td {{ text-align: left; padding: 5px 8px; border-bottom: 1px solid #23262b; vertical-align: top; }}
th {{ color: #9aa0a6; font-weight: 560; }}
.num {{ font-variant-numeric: tabular-nums; }}
.ok {{ color: {TEXT}; }} .no {{ color: {ORANGE}; }}
svg {{ display: block; width: 100%; height: auto; }}
figure {{ margin: 0; }} figcaption {{ font-size: 13px; color: #9aa0a6; margin-top: 4px; }}
.wrap {{ overflow-x: auto; }}
"""


SEARCH_META = ('<meta name="claude:search" content="A planning page for where to stand a phone or tablet on a '
               'tripod to film squash drives. It shows a top-down court with the camera and its view, the '
               "camera's view of the court lines, and plain setup steps with each assumption marked. Dark page "
               'with fine grey lines and orange markers.">')


def _segments(cam, a: np.ndarray, b: np.ndarray, n: int = 48) -> list[np.ndarray]:
    """The parts of the 3D segment a-b in front of the lens, as pixel polylines."""
    s = np.linspace(0.0, 1.0, n)
    X = a[None, :] + s[:, None] * (b - a)[None, :]
    ok = cam.depth(X) > 0.05
    out, run = [], []
    for k in range(n):
        if ok[k]:
            run.append(X[k])
        elif run:
            out.append(np.array(run))
            run = []
    if run:
        out.append(np.array(run))
    return [np.clip(cam.project(r), -5000.0, 7000.0) for r in out if len(r) >= 2]


def _poly(uv: np.ndarray) -> str:
    return " ".join(f"{u:.1f},{v:.1f}" for u, v in uv)


def eye_view(rep: dict[str, Any], title: str) -> str:
    """The phone's-eye view of one placement: court lines, the marks it needs, the zone and the player."""
    p = rep["placement"]
    cam = camera(np.array([p["x"], p["height_m"], p["z"]]), p["yaw_deg"], p["pitch_deg"], p["hfov_deg"], p["width"],
                 p["height"])
    w, h = cam.width, cam.height
    band = 0.08 * w
    cid = "clip-" + re.sub(r"[^a-z0-9]+", "-", title.lower())
    out = [f'<svg viewBox="{-band:.0f} {-band:.0f} {w + 2 * band:.0f} {h + 2 * band:.0f}" role="img" '
           f'aria-label="{E(title)}"><defs><clipPath id="{cid}"><rect x="{-band:.0f}" y="{-band:.0f}" '
           f'width="{w + 2 * band:.0f}" height="{h + 2 * band:.0f}"/></clipPath></defs>',
           f'<rect x="{-band:.0f}" y="{-band:.0f}" width="{w + 2 * band:.0f}" height="{h + 2 * band:.0f}" '
           f'fill="#08090a"/><rect x="0" y="0" width="{w}" height="{h}" fill="#141619" stroke="{DIM}" '
           f'stroke-width="2"/>',
           f'<rect x="{MARGIN_PX}" y="{MARGIN_PX}" width="{w - 2 * MARGIN_PX}" height="{h - 2 * MARGIN_PX}" '
           f'fill="none" stroke="{DIM}" stroke-width="1.5" stroke-dasharray="8 8"/>', f'<g clip-path="url(#{cid})">']
    zone = [((0.0, 0.0, 5.0), (court.W, 0.0, 5.0)), ((court.W, 0.0, 5.0), (court.W, 0.0, 9.0)),
            ((court.W, 0.0, 9.0), (0.0, 0.0, 9.0)), ((0.0, 0.0, 9.0), (0.0, 0.0, 5.0))]
    ring = [seg for a, b in zone for seg in _segments(cam, np.array(a), np.array(b), 16)]
    if len(ring) == 4:
        out.append(f'<polygon points="{_poly(np.vstack(ring))}" fill="{LINE}" fill-opacity="0.07" stroke="{LINE}" '
                   'stroke-opacity="0.35" stroke-width="2" stroke-dasharray="10 8"/>')
    for name, (a, b) in {**court.LINES, **court.DRAW_EXTRA}.items():
        for seg in _segments(cam, np.array(a, float), np.array(b, float)):
            out.append(f'<polyline points="{_poly(seg)}" fill="none" stroke="{LINE}" stroke-width="2.2" '
                       'stroke-linejoin="round"/>')
    body = court.body_points(p["hand"], rep["body"]["player_height_m"])
    for i in range(8):
        for j in range(i + 1, 8):
            if int(np.sum(np.abs(body[i] - body[j]) > 1e-9)) == 1 and float(np.min(cam.depth(body[[i, j]]))) > 1.0:
                for seg in _segments(cam, body[i], body[j], 8):
                    out.append(f'<polyline points="{_poly(seg)}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    for group in ("wall", "floor"):
        for name, m in rep[group]["marks"].items():
            if m["px"] is None:
                continue
            u, v = m["px"]
            if not (-band <= u <= w + band and -band <= v <= h + band):
                continue
            fill = TEXT if m["in_frame"] else "none"
            out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="10" fill="{fill}" stroke="{TEXT}" stroke-width="2.5">'
                       f'<title>{E(name)}: {"in frame" if m["in_frame"] else "not counted"}</title></circle>')
    t = cam.project(court.target_point(p["hand"]))[0]
    if np.all(np.isfinite(t)):
        out.append(f'<circle cx="{t[0]:.1f}" cy="{t[1]:.1f}" r="16" fill="none" stroke="{TEXT}" stroke-width="2" '
                   'stroke-dasharray="4 4"><title>front wall strike target</title></circle>')
    out.append("</g></svg>")
    return "".join(out)


def top_down(plan: dict[str, Any], dec11: dict[str, Any] | None) -> str:
    """The court from above, front wall at the top, with each top placement's phone and view cone."""
    s, pad = 40.0, 34.0
    behind = float(plan["grid"]["max_behind_glass_m"])
    W, L = court.W, court.L
    vw, vh = W * s + 2 * pad + 150, (L + behind) * s + 2 * pad

    def X(x: float) -> float:
        return pad + x * s

    def Z(z: float) -> float:
        return pad + z * s

    out = [f'<svg viewBox="0 0 {vw:.0f} {vh:.0f}" role="img" aria-label="the court from above">',
           f'<defs><clipPath id="td"><rect x="{X(0):.1f}" y="{Z(0):.1f}" width="{W * s:.1f}" '
           f'height="{(L + behind) * s:.1f}"/></clipPath></defs>',
           f'<rect x="{X(0):.1f}" y="{Z(L):.1f}" width="{W * s:.1f}" height="{behind * s:.1f}" fill="none" '
           f'stroke="{DIM}" stroke-dasharray="5 5"/>',
           f'<text x="{X(W) + 8:.1f}" y="{Z(L) + 16:.1f}" fill="{DIM}" font-size="12">behind the glass</text>',
           f'<text x="{X(W) + 8:.1f}" y="{Z(L) + 30:.1f}" fill="{DIM}" font-size="12">'
           f'(up to {behind:.1f} m, A12)</text>',
           f'<rect x="{X(0):.1f}" y="{Z(5):.1f}" width="{W * s:.1f}" height="{4 * s:.1f}" fill="{LINE}" '
           f'fill-opacity="0.07" stroke="{LINE}" stroke-opacity="0.35" stroke-dasharray="6 5"/>',
           f'<text x="{X(W) + 8:.1f}" y="{Z(7):.1f}" fill="{DIM}" font-size="12">landing zone</text>',
           f'<text x="{X(W) + 8:.1f}" y="{Z(7) + 14:.1f}" fill="{DIM}" font-size="12">5 to 9 m</text>',
           f'<text x="{X(W / 2):.1f}" y="{Z(0) - 10:.1f}" fill="{DIM}" font-size="12" text-anchor="middle">'
           'front wall</text>']
    for a, b in list(court.LINES.values()) + [court.DRAW_EXTRA[k] for k in ("box_left_inner", "box_left_back",
                                                                              "box_right_inner", "box_right_back")]:
        if a[1] == 0.0 and b[1] == 0.0:
            out.append(f'<line x1="{X(a[0]):.1f}" y1="{Z(a[2]):.1f}" x2="{X(b[0]):.1f}" y2="{Z(b[2]):.1f}" '
                       f'stroke="{LINE}" stroke-width="1.2"/>')
    bx = court.body_points(plan["grid"]["hand"], plan["grid"]["player_height_m"])
    out.append(f'<rect x="{X(bx[:, 0].min()):.1f}" y="{Z(bx[:, 2].min()):.1f}" width="{np.ptp(bx[:, 0]) * s:.1f}" '
               f'height="{np.ptp(bx[:, 2]) * s:.1f}" fill="{ORANGE}" fill-opacity="0.18" stroke="{ORANGE}"/>')
    out.append(f'<text x="{X(W) + 8:.1f}" y="{Z(5.6):.1f}" fill="{ORANGE}" font-size="12">player at contact</text>')
    phones = [(str(r["rank"]), r["placement"], 1.0 if r["rank"] <= 2 else 0.45) for r in plan["top"]][::-1]
    if dec11 is not None:
        phones.append(("11 Dec", dec11, 0.0))
    for label, p, alpha in phones:
        cx, cz = X(p["x"]), Z(p["z"])
        if alpha >= 1.0:
            hf = math.radians(p["hfov_deg"]) / 2
            yw = math.radians(p["yaw_deg"])
            r = 30.0 * s
            pts = [(cx, cz)] + [(cx + r * math.sin(yw + d), cz - r * math.cos(yw + d)) for d in (-hf, hf)]
            out.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{ORANGE}" '
                       f'fill-opacity="0.05" stroke="{ORANGE}" stroke-opacity="0.6" '
                       'stroke-width="1" clip-path="url(#td)"/>')
        if alpha > 0:
            out.append(f'<circle cx="{cx:.1f}" cy="{cz:.1f}" r="6" fill="{ORANGE}" fill-opacity="{alpha:.2f}"/>')
            out.append(f'<text x="{cx + 9:.1f}" y="{cz + 4:.1f}" fill="{ORANGE}" font-size="13" '
                       f'fill-opacity="{max(alpha, 0.7):.2f}">{E(label)}</text>')
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{cz:.1f}" r="6" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
            out.append(f'<text x="{cx - 9:.1f}" y="{cz + 4:.1f}" fill="{LINE}" font-size="12" text-anchor="end">'
                       f'{E(label)} (fit)</text>')
    out.append("</svg>")
    return "".join(out)


def _yes(b: bool) -> str:
    return '<span class="ok">yes</span>' if b else '<span class="no">no</span>'


def _summary_rows(rep: dict[str, Any]) -> str:
    w, f, z, b, ball = rep["wall"], rep["floor"], rep["zone"], rep["body"], rep["ball"]
    rows = [
        ("Front wall map (mapclick: 2 of tin, service, out on each side)", _yes(w["solvable"]),
         f"{w['n_in_frame']} of 6 marks: {', '.join(w['in_frame']) or 'none'}"),
        ("Floor map (bounce: 4 or more floor points)", _yes(f["solvable"]),
         f"{f['n_in_frame']} of 14 points: {', '.join(f['in_frame']) or 'none'}"),
        ("Landing zone 5 to 9 m, full width", _yes(z["all_in_view"]), f"{z['n_in_view']} of {z['n_points']} points; "
         f"ball {z['ball_px']['min']} to {z['ball_px']['max']} px on that floor"),
        ("Whole body at the contact spots", _yes(b["all_in_view"]), f"{b['n_in_view']} of {b['n_points']} corners; "
         f"hides {100 * b['target_hidden_share']:.0f}% of the strike area"),
        ("Ball at the front wall target", E(ball["verdict"]), f"{ball['px_at_target']} px wide; one frame moves it "
         f"{ball['step_px_per_frame']['240']} px at 240 fps, {ball['step_px_per_frame']['60']} px at 60 fps"),
        ("Spare margin beyond 20 px, aim slack", "", f"{rep['margin_px']} px, about {rep['aim_slack_deg']} deg"),
    ]
    return "".join(f"<tr><td>{a}</td><td>{b}</td><td class='num'>{c}</td></tr>" for a, b, c in rows)


def page(record: dict[str, Any]) -> str:
    plan, dec, lens_px = record["plan"], record["dec11"], record["fov_test_px"]
    fit = dec["fits"][0]
    top = plan["top"]
    cards = []
    for rep in top:
        gu = "".join(f"<li>{E(g)}</li>" for g in rep["gives_up"]) or "<li>nothing listed</li>"
        cards.append(f'<div class="card"><div><span class="tag or">{rep["rank"]}</span><span class="tag">'
                     f'{E(rep["placement"]["lens"])}</span><span class="tag">{E(rep["placement"]["where"])}</span>'
                     f'<span class="tag">PREDICTED</span></div><p class="do">{E(rep["instructions"])}</p>'
                     f'<div class="wrap"><table>{_summary_rows(rep)}</table></div><h3>What it gives up</h3>'
                     f'<ul>{gu}</ul></div>')
    views = [f'<figure>{eye_view(r, "placement " + str(r["rank"]))}<figcaption>Placement {r["rank"]}: what the phone '
             f'sees ({E(r["placement"]["lens"])}). Filled dots are marks at least 20 px inside the frame (dashed '
             'box); the orange box is the player over the contact spots; the dashed ring is the front wall strike '
             'target.</figcaption></figure>' for r in top[:2]]
    checks = "".join(f"<tr><td>{E(c['id'])}</td><td>{E(c['what'])}</td><td class='num'>{E(str(c['model']))}</td>"
                     f"<td class='num'>{E(str(c['observed']))}</td><td>{E(c['bar'])}</td><td>{_yes(c['ok'])}</td></tr>"
                     for c in fit["checks"])
    fits = "".join(f"<tr><td class='num'>{f['hfov_deg']}</td><td class='num'>{f['from_forehand_wall_m']}</td>"
                   f"<td class='num'>{f['from_front_wall_m']}</td><td class='num'>{f['height_m']}</td>"
                   f"<td class='num'>{f['yaw_deg']}</td><td class='num'>{f['pitch_deg']}</td>"
                   f"<td class='num'>{f['rms_sd']}</td><td>{_yes(f['all_ok'])}</td></tr>" for f in dec["fits"])
    v = fit["planner_verdict"]
    assumed = "".join(f"<tr><td>{E(a['id'])}</td><td>{E(a['what'])}</td><td>{E(a['check'].format(**lens_px))}</td>"
                      "</tr>" for a in ASSUMPTIONS)
    bl = "".join(f"<tr><td>{E(k)}</td><td class='num'>{d['spots']}</td><td class='num'>{d['passing']}</td>"
                 f"<td class='num'>{d['best_ball_px']}</td></tr>" for k, d in plan["by_lens"].items())
    half = plan.get("forehand_half")
    half_html = ("" if half is None else
                 f"<p>For context only (not ranked): if only the forehand half of the landing zone had to be in view, "
                 f"the best placement would be: {E(half['instructions'])} The ball would be {half['ball_px']} px "
                 f"wide at the wall. It gives up the backhand half of the landing zone, which the brief asks for.</p>")
    on_court = sum(1 for r in top if r["placement"]["where"] == "on court")
    none_on_court = ("" if on_court else "<p>No spot on court passes: from on court, the floor 9 m from the front "
                     "wall is too close to the lens to see from wall to wall, even at 0.5x.</p>")
    best = top[0] if top else None
    lead = ("<p>No placement passes every requirement on this grid.</p>" if best is None else
            f"<p>{plan['n_passing']} of {plan['n_spots']} spots pass every requirement (each at its best aim). "
            f"The best: {E(best['instructions'])}</p>")
    dec_view = eye_view(fit["report"], "11 Dec fit")
    return f"""<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8">{HTML_MARK}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ghost: where to put the phone</title>
{SEARCH_META}<style>{CSS}</style></head>
<body><main>
<h1>Where to put the phone</h1>
<p><span class="tag">PREDICTED</span><span class="tag">report only</span>Every number here is a pinhole camera
model's output for a planned placement, from inputs marked ASSUMED below. Nothing was filmed for it. Check the
ASSUMED inputs on court before the session (the table at the end says how).</p>
{lead}{none_on_court}
<h2>The top placements</h2>
{''.join(cards)}
{half_html}
<h2>The court from above</h2>
<div class="grid2"><figure>{top_down(plan, fit["report"]["placement"])}<figcaption>Front wall at the top. Orange
dots: the top placements' phones (1 and 2 bright, with their horizontal view as cones). Grey ring: the 11 Dec phone
as fitted below. Orange box: the player over the forehand contact spots (ASSUMED A6, A7).</figcaption></figure>
<div><h3>Spots searched</h3><div class="wrap"><table><tr><th>lens</th><th>spots</th><th>passing</th>
<th>best ball px</th></tr>{bl}</table></div>
<p>Each spot is judged at its best aim: yaw {plan['grid']['yaw_deg'][0]} to {plan['grid']['yaw_deg'][1]} deg,
pitch {plan['grid']['pitch_deg'][0]} to {plan['grid']['pitch_deg'][1]} deg, roll 0. A ball at least 4 px wide at
the front wall ranks first; then the ball's width times the share of the strike area your body does not hide, plus
the spare margin over 100 (capped at 100 px, about 4 deg at 1x): 100 px of spare margin counts as 1 px of ball
(ASSUMED weighting).</p></div></div>
<h2>What the phone sees</h2>
<div class="grid2">{''.join(views)}</div>
<h2>The 11 Dec check</h2>
<p>A sanity check of the model, not proof. The 11 Dec frame (iPhone behind aryan, 1x, 1920 x 1080 at 60 fps)
showed the front-left floor corner just outside the left edge, the out line above the top and the floor only to
about 3.8 m. A 1x placement fitted to those observations and to the front-right corner's line-fit pixels:</p>
<div class="wrap"><table><tr><th>hfov (deg)</th><th>from forehand wall (m)</th><th>from front wall (m)</th>
<th>height (m)</th><th>yaw (deg)</th><th>pitch (deg)</th><th>rms (sd)</th><th>all checks</th></tr>{fits}</table></div>
<div class="wrap"><table><tr><th></th><th>check (at {fit['hfov_deg']} deg)</th><th>model</th><th>observed</th>
<th>bar</th><th>ok</th></tr>{checks}</table></div>
<p>Both fields of view fit about as well, at different distances and heights, so the frame does not fix the lens.
O3 itself came from bounce's PREDICTED floor map, and O4 from a line fit (not clicks). O5 checks that the fitted
wall scale agrees with the ball's own size; it does not check the field of view. The planner on the fitted 11 Dec
placement: front wall map {_yes(v['wall_solvable'])} ({E(v['wall_missing'])}); floor map
{_yes(v['floor_solvable'])} ({E(v['floor_missing'])}); landing zone {E(v['zone_in_view'])} points in view; whole
body {_yes(v['body_in_view'])}. That is why none of its wall points, floor bounces or shot labels could count.</p>
<div class="grid2"><figure>{dec_view}<figcaption>The 11 Dec fit ({fit['hfov_deg']} deg): what the model says that
phone saw. Hollow dots are marks that do not count (outside or within 20 px of the edge). The player stood too near
this phone to draw.</figcaption></figure><div></div></div>
<h2>ASSUMED numbers, and the check for each</h2>
<div class="wrap"><table><tr><th></th><th>assumed</th><th>check on court</th></tr>{assumed}</table></div>
<h2>Check your own placement</h2>
<p>After setting up, measure the tripod spot and run, from services/ (example numbers):</p>
<p><code>python -m placement check --lens 1x --from-forehand-wall 0.4 --behind-glass 4.0 --height 2.1 --yaw -24
--pitch -14</code></p>
<p>It prints each check. The real test is the first clip: open one frame in mapclick and see the marks.</p>
<h2>Limits</h2>
<ul><li>A pinhole lens with no distortion: a real 0.5x picture bends near its edges unless lens correction is on.</li>
<li>The fields of view are ASSUMED; stabilisation crops a few degrees. Run the 8 m test (A1, A2, A4).</li>
<li>Nothing in the way is modelled except the player's body as a column: not the glass's frame or door, not a
second player, not the racket arm raised.</li>
<li>Through the glass, reflections and dirt are not modelled.</li>
<li>The ball's width is its size at the target in pixels; motion blur, light and the 240 fps exposure are not.</li>
</ul>
</main></body></html>
"""
