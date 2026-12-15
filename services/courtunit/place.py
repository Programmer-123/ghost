"""`courtunit place`: from one frame, before any ball is hit, is everything the measurement needs in view? Owner: aryan.

Camera A (behind the court, facing the front wall) must see both front-wall corners at floor level, the out line's
two ends, the short line's two ends, the T and the floor 5 to 9 m from the front wall (drive bounces, BOUNCE.md).
Camera B (twoview's spot by the front wall, facing back) must see 6 or more court landmarks and the T, hold the
hitting spot near the middle of the frame and be level. These lists are ASSUMED from MAPCLICK.md, BOUNCE.md and
TWOVIEW.md.

A point counts as in view only when it is SEEN, MEASURED: found court lines of two directions meet where the fitted
camera puts it, and it sits 20 px (at 1920 wide) inside the edges. Where a point is not seen, the fitted camera
(PREDICTED, with the ASSUMED standard court sizes) says where it is: "17 px outside the left edge". When the lines
leave the camera loose, every plausible camera (fit.py) is asked, and only what they all agree on is said.
The verdict: GO (all in view), MOVE THE PHONE (something is out or at an edge) or CANNOT TELL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from courtunit import court as ct
from courtunit.camera import Camera, aim, angles, focal_from_fov
from courtunit.fit import MATCH_PX, Fit, describe
from courtunit.lines import Features, direction_bin, distance

MARGIN_PX_1920 = 20.0  # a point must sit 20 px inside every edge at 1920 wide (placement's bar), scaled. ASSUMED
EVIDENCE_RADIUS_M = 1.0  # line pixels within this many metres of a point count as seeing it. ASSUMED
EVIDENCE_MIN = 2  # matched model points needed on each of two lines. ASSUMED
CENTRE_SHARE = 0.3  # camera B's hitting spot within 30% of the frame's size of its middle. ASSUMED
MAX_BACK_M = 8.0  # the advice tries steps back up to this far. ASSUMED
WIDE_FOV_DEG = 100.0  # the "wider lens" option the advice tries. ASSUMED
GO, MOVE, CANNOT = "GO", "MOVE THE PHONE", "CANNOT TELL"


@dataclass
class ItemResult:
    id: str
    what: str
    status: str  # ok, edge, out, not_found, unsure
    label: str
    message: str
    seen: bool | None = None
    inside_px: float | None = None
    inside_range_px: list[float] | None = None
    side: str | None = None
    value: float | None = None


@dataclass
class PlaceResult:
    camera: str
    verdict: str
    items: list[ItemResult]
    reasons: list[str]
    advice: list[str]
    fit: dict
    frame: dict
    mode: str
    report_only: bool = True
    sizes: dict = field(default_factory=lambda: dict(ct.SIZES))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema"] = "courtunit-place-v1"
        d["labels"] = {"MEASURED": "found in this frame (line pixels, or a person's clicks)",
                       "PREDICTED": "placed by the camera fitted to this frame, with ASSUMED court sizes",
                       "ASSUMED": "a standard court size or a threshold chosen by hand"}
        return d


def _side(cam: Camera, X: np.ndarray, margin: float) -> str:
    """Which edge a point is beyond (or nearest to): left, right, top or bottom. A point behind the lens counts as
    beyond the bottom edge (for a phone facing the court that is the floor under and behind it)."""
    uv = cam.project(np.atleast_2d(X))[0]
    if not np.all(np.isfinite(uv)) or cam.depth(np.atleast_2d(X))[0] <= 0.2:
        return "bottom"
    gaps = {"left": uv[0], "right": cam.width - 1 - uv[0], "top": uv[1], "bottom": cam.height - 1 - uv[1]}
    return min(gaps, key=gaps.get)


def _outside_text(cam: Camera, X: np.ndarray) -> str:
    """Plain words for where a point outside the frame is: '17 px outside the left edge', or two edges."""
    uv = cam.project(np.atleast_2d(X))[0]
    if not np.all(np.isfinite(uv)) or cam.depth(np.atleast_2d(X))[0] <= 0.2:
        return "below and behind the phone"
    parts = []
    for gap, edge in ((uv[0], "left"), (cam.width - 1 - uv[0], "right"), (uv[1], "top"),
                      (cam.height - 1 - uv[1], "bottom")):
        if gap < 0:
            parts.append((gap, f"{abs(gap):.0f} px outside the {edge} edge"))
    if not parts:
        side = _side(cam, X, 0.0)
        gaps = {"left": uv[0], "right": cam.width - 1 - uv[0], "top": uv[1], "bottom": cam.height - 1 - uv[1]}
        return f"{gaps[side]:.0f} px inside the {side} edge"
    return " and ".join(t for _, t in sorted(parts))


def seen(cam: Camera, feat: Features | None, check: ct.Check, lines: tuple[ct.Line, ...]) -> bool:
    """MEASURED: two of the point's lines, running in different court directions, have found pixels near it."""
    if feat is None:
        return False
    X = np.asarray(ct.POINTS[check.points[0]], float)
    cam_lv = cam.scaled(feat.fine.scale)
    names = [ln.name for ln in lines]
    axes = set()
    for name in check.lines:
        if name not in names:
            continue
        S = ct.samples((lines[names.index(name)],), 0.1)
        near = np.linalg.norm(S.P - X, axis=1) <= EVIDENCE_RADIUS_M
        if not near.any():
            continue
        P, D, K = S.P[near], S.D[near], S.kind[near]
        uv, uv2 = cam_lv.project(P), cam_lv.project(P + 0.05 * D)
        b = direction_bin(uv2[:, 0] - uv[:, 0], uv2[:, 1] - uv[:, 1])
        d = distance(feat.fine, K, b, uv, bilinear=True)
        if int(np.sum(np.nan_to_num(d, nan=99.0) <= MATCH_PX)) >= EVIDENCE_MIN:
            axes.add(lines[names.index(name)].axis)
    return len(axes) >= 2


def _one(v: float) -> str:
    if not np.isfinite(v):
        return "behind the phone"
    return f"{abs(v):.0f} px {'outside' if v < 0 else 'inside'}"


def _span(rng: list[float]) -> str:
    return f"from {_one(rng[0])} to {_one(rng[1])}"


MOVE_WORDS = {"left": "pan left or step back", "right": "pan right or step back", "top": "tilt up or step back",
              "bottom": "tilt down, raise the phone or step back"}


def judge_point(check: ct.Check, cams: list[Camera], feat: Features | None, lines: tuple[ct.Line, ...],
                margin: float, clicked: dict[str, list[float]] | None = None) -> ItemResult:
    X = np.asarray([ct.POINTS[check.points[0]]], float)
    best = cams[0]
    ins = np.array([float(c.inside_px(X)[0]) for c in cams])
    side = _side(best, X[0], margin)
    if clicked is not None:
        is_seen = check.points[0] in clicked
        label_seen = "MEASURED (hand-clicked)"
    else:
        is_seen = seen(best, feat, check, lines)
        label_seen = "MEASURED (found in this frame)"
    rng = [round(float(np.min(ins)), 1), round(float(np.max(ins)), 1)]
    r = ItemResult(check.id, check.what, "", "", "", is_seen, round(float(ins[0]), 1), rng, side)
    if is_seen:
        if clicked is not None:
            u, v = clicked[check.points[0]]
            w, h = best.width, best.height
            gap = min(u, w - 1 - u, v, h - 1 - v)
            r.inside_px = round(float(gap), 1)
        if (r.inside_px or 0.0) >= margin:
            r.status, r.label = "ok", label_seen
            r.message = f"in view, seen ({r.inside_px:.0f} px inside the {side} edge)"
        else:
            r.status, r.label = "edge", label_seen
            r.message = (f"seen but only {r.inside_px:.0f} px from {side} edge (needs {margin:.0f}): "
                         f"{MOVE_WORDS.get(side, 'move the phone')} a little")
        return r
    if np.max(ins) < margin:
        r.status, r.label = "out", "PREDICTED"
        r.message = f"not seen; {_outside_text(best, X[0])}: {MOVE_WORDS.get(side, 'move the phone')}"
        if len(cams) > 1 and np.isfinite(rng[0]) and rng[1] - rng[0] >= 1:
            r.message += f" (every camera that fits the lines: {_span(rng)})"
    elif np.min(ins) >= margin:
        r.status, r.label = "not_found", "PREDICTED"
        if clicked is not None:
            r.message = (f"not clicked, but the clicked camera puts it in view ({ins[0]:.0f} px inside the {side} "
                         "edge): click it if you can see it, or list it under not_in_view")
        else:
            r.message = (f"should be in view ({ins[0]:.0f} px inside the {side} edge) but no court lines were found "
                         "meeting there: if someone or something hides it, clear it and run again; else check by eye")
    else:
        r.status, r.label = "unsure", "PREDICTED"
        r.message = (f"not seen, and the lines do not fix the camera well enough to say if it is in view "
                     f"({_span(rng)} the frame's edge)")
    return r


def zone_share(cam: Camera) -> float:
    return float(np.mean(cam.inside_px(ct.zone_points()) >= 0.0))


def judge_zone(check: ct.Check, cams: list[Camera]) -> ItemResult:
    shares = [zone_share(c) for c in cams]
    Z = ct.zone_points()
    best = cams[0]
    inside = best.inside_px(Z) >= 0
    far = [z for z in ct.ZONE_Z if np.all(inside[Z[:, 2] == z])]
    out_sides = [_side(best, p, 0.0) for p in Z[~inside]]
    side = max(set(out_sides), key=out_sides.count) if out_sides else None
    rows = f"rows fully in view: {', '.join(f'{z:.0f} m' for z in far) or 'none'}"
    r = ItemResult(check.id, check.what, "", "PREDICTED", "", None, None, None, side, round(min(shares), 3))
    if min(shares) >= check.need:
        r.status = "ok"
        r.message = f"all {len(Z)} floor points of the zone in view ({rows})"
    elif max(shares) < check.need:
        r.status = "out"
        r.message = (f"{100 * shares[0]:.0f}% of the zone's {len(Z)} floor points in view ({rows}); most of the rest "
                     f"are beyond the {side} edge: {MOVE_WORDS.get(side or 'bottom', 'move the phone')}")
        if side == "bottom":
            r.message += " (the floor near the phone needs the phone further back and higher, tilted down)"
    else:
        r.status = "unsure"
        r.message = (f"the plausible cameras put {100 * min(shares):.0f}% to {100 * max(shares):.0f}% of the zone in "
                     "view: the lines do not fix the camera well enough to say")
    return r


def judge_count(check: ct.Check, cams: list[Camera], margin: float) -> ItemResult:
    X = np.array([ct.POINTS[n] for n in check.points], float)
    counts = [int(np.sum(c.inside_px(X) >= margin)) for c in cams]
    names = [n for n, ok in zip(check.points, cams[0].inside_px(X) >= margin) if ok]
    r = ItemResult(check.id, check.what, "", "PREDICTED", "", None, None, None, None, float(min(counts)))
    if min(counts) >= check.need:
        r.status, r.message = "ok", f"{min(counts)} landmarks in view ({', '.join(names)})"
    elif max(counts) < check.need:
        r.status, r.message = "out", f"only {counts[0]} landmarks in view ({', '.join(names) or 'none'}); needs " \
                                     f"{check.need:.0f}: tilt down or step along the wall towards the middle"
    else:
        r.status, r.message = "unsure", f"the plausible cameras see {min(counts)} to {max(counts)} landmarks"
    return r


def judge_centre(check: ct.Check, cams: list[Camera]) -> ItemResult:
    X = np.asarray([ct.HIT_SPOT_B], float)
    offs = []
    for c in cams:
        uv = c.project(X)[0]
        offs.append(max(abs(uv[0] - c.cx) / c.width, abs(uv[1] - c.cy) / c.height) if np.all(np.isfinite(uv))
                    else np.inf)
    r = ItemResult(check.id, check.what, "", "PREDICTED", "", None, None, None, None, round(float(offs[0]), 3))
    if max(offs) <= CENTRE_SHARE:
        r.status, r.message = "ok", f"the hitting spot is {100 * offs[0]:.0f}% of the frame from its middle"
    elif min(offs) > CENTRE_SHARE:
        uv = cams[0].project(X)[0]
        side = _side(cams[0], X[0], 0.0)
        if np.all(np.isfinite(uv)):
            dx, dy = uv[0] - cams[0].cx, uv[1] - cams[0].cy
            side = ("left" if dx < 0 else "right") if abs(dx) / cams[0].width > abs(dy) / cams[0].height else \
                ("top" if dy < 0 else "bottom")
        word = {"left": "pan left", "right": "pan right", "top": "tilt up", "bottom": "tilt down"}.get(side, "re-aim")
        r.side = side
        r.status, r.message = "out", f"the hitting spot is {100 * offs[0]:.0f}% of the frame from its middle " \
                                     f"(needs {100 * CENTRE_SHARE:.0f}% or less): {word}"
    else:
        r.status, r.message = "unsure", "the plausible cameras disagree on where the hitting spot is"
    return r


def judge_level(check: ct.Check, cams: list[Camera]) -> ItemResult:
    rolls = [angles(c.R)[2] for c in cams]
    r = ItemResult(check.id, check.what, "", "PREDICTED", "", None, None, None, None, round(rolls[0], 1))
    worst = max(abs(v) for v in rolls)
    if worst <= check.need:
        r.status, r.message = "ok", f"roll {rolls[0]:.1f} deg"
    else:
        r.status = "out"
        r.message = f"roll {rolls[0]:.1f} deg (needs within {check.need:.0f}): level the phone's long side"
    return r


def _rotations(yaw: float, pitch: float, roll: float, dys: np.ndarray, dps: np.ndarray) -> np.ndarray:
    return np.array([aim(yaw + dy, pitch + dp, roll) for dy in dys for dp in dps])


def _inside_batch(Rs: np.ndarray, C: np.ndarray, f: float, w: int, h: int, X: np.ndarray) -> np.ndarray:
    """How far inside the frame (px) each point X (n, 3) is for each rotation Rs (m, 3, 3); -inf when behind."""
    Xc = np.einsum("mij,nj->mni", Rs, X - C)
    z = Xc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = f * Xc[..., 0] / z + (w - 1) / 2.0
        v = f * Xc[..., 1] / z + (h - 1) / 2.0
        d = np.minimum(np.minimum(u, w - 1 - u), np.minimum(v, h - 1 - v))
    return np.where(z > 0.2, d, -np.inf)


def requirements_met_batch(Rs: np.ndarray, C: np.ndarray, f: float, w: int, h: int, camera: str,
                           margin: float, optional: frozenset[str] = frozenset()) -> np.ndarray:
    """For each rotation: would a camera there see everything (by projection only)? Used to search for a fix."""
    ok = np.ones(len(Rs), bool)
    for chk in ct.checks_for(camera):
        if chk.id in optional:
            continue
        if chk.kind == "point":
            ok &= _inside_batch(Rs, C, f, w, h, np.asarray([ct.POINTS[chk.points[0]]]))[:, 0] >= margin
        elif chk.kind == "zone":
            ok &= np.mean(_inside_batch(Rs, C, f, w, h, ct.zone_points()) >= 0.0, axis=1) >= chk.need
        elif chk.kind == "count":
            X = np.array([ct.POINTS[n] for n in chk.points], float)
            ok &= np.sum(_inside_batch(Rs, C, f, w, h, X) >= margin, axis=1) >= chk.need
        elif chk.kind == "centre":
            Xc = np.einsum("mij,j->mi", Rs, np.asarray(ct.HIT_SPOT_B) - C)
            with np.errstate(divide="ignore", invalid="ignore"):
                du = np.abs(f * Xc[:, 0] / Xc[:, 2]) / w
                dv = np.abs(f * Xc[:, 1] / Xc[:, 2]) / h
            ok &= (Xc[:, 2] > 0.2) & (np.maximum(du, dv) <= CENTRE_SHARE)
    return ok


TURN_STEPS = np.arange(-30.0, 30.1, 2.0)  # the advice tries pan and tilt every 2 deg. ASSUMED


def _best_turn(cam: Camera, camera: str, margin: float, C: np.ndarray | None = None,
               f: float | None = None, optional: frozenset[str] = frozenset()) -> tuple[float, float] | None:
    yaw, pitch, roll = angles(cam.R)
    Rs = _rotations(yaw, pitch, roll, TURN_STEPS, TURN_STEPS)
    ok = requirements_met_batch(Rs, cam.C if C is None else np.asarray(C, float), cam.f if f is None else f,
                                cam.width, cam.height, camera, margin, optional)
    if not ok.any():
        return None
    dy, dp = np.meshgrid(TURN_STEPS, TURN_STEPS, indexing="ij")
    cost = np.where(ok, np.abs(dy).ravel() + np.abs(dp).ravel(), np.inf)
    i = int(np.argmin(cost))
    return float(dy.ravel()[i]), float(dp.ravel()[i])


def _turned(cam: Camera, dyaw: float, dpitch: float) -> Camera:
    """The same camera turned dyaw degrees right and dpitch degrees up about its lens."""
    yaw, pitch, roll = angles(cam.R)
    return Camera(cam.f, cam.cx, cam.cy, aim(yaw + dyaw, pitch + dpitch, roll), cam.C, cam.width, cam.height)


def _turn_words(dy: float, dp: float) -> str:
    parts = []
    if abs(dy) >= 1:
        parts.append(f"pan {'right' if dy > 0 else 'left'} {abs(dy):.0f} deg")
    if abs(dp) >= 1:
        parts.append(f"tilt {'up' if dp > 0 else 'down'} {abs(dp):.0f} deg")
    return " and ".join(parts) or "no turn"


def advise(cam: Camera, camera: str, margin: float, optional: frozenset[str] = frozenset()) -> list[str]:
    """The smallest pan and tilt, else the smallest step, that the fitted camera says would fit everything, with
    this lens and with a wider one. PREDICTED, from a camera fitted to one frame and the ASSUMED court sizes."""
    out = []
    for f, lens in ((cam.f, "With this lens"), (focal_from_fov(cam.width, cam.height, WIDE_FOV_DEG),
                                                 f"With a {WIDE_FOV_DEG:.0f} deg lens (the wider 0.5x lens, if it "
                                                 "films at the frame rate you need)")):
        if f < cam.f * 0.98 and out and out[0].startswith("PREDICTED: With this lens, from where it stands"):
            break  # a turn already fits with the lens in use: no need for another lens
        out.append(f"PREDICTED: {lens}, {_move_words(cam, camera, margin, f, optional)}")
    out.append("Run place again after moving.")
    return out


def _move_words(cam: Camera, camera: str, margin: float, f: float, optional: frozenset[str]) -> str:
    turn = _best_turn(cam, camera, margin, f=f, optional=optional)
    if turn is not None:
        return f"from where it stands, {_turn_words(*turn)} should fit everything."
    moves = []
    if camera == "A":
        for back in np.arange(0.5, MAX_BACK_M + 0.01, 0.5):
            for up in (0.0, -0.5, 0.5, 1.0):
                C = cam.C + np.array([0.0, up, back])
                if C[1] < 0.3:
                    continue
                t = _best_turn(cam, camera, margin, C, f, optional)
                if t is not None:
                    moves.append((back + abs(up), back, up, t))
            if moves:
                break
    else:
        for along in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5):
            for up in (0.0, -0.3, 0.3):
                C = cam.C + np.array([along, up, 0.0])
                t = _best_turn(cam, camera, margin, C, f, optional) if 0.2 < C[0] < ct.W - 0.2 else None
                if t is not None:
                    moves.append((abs(along) + abs(up), along, up, t))
    if not moves:
        return f"no pan, tilt or step tried (up to {MAX_BACK_M:.0f} m back) fits everything."
    _, a, up, t = min(moves, key=lambda m: m[0])
    if camera == "A":
        z_new = cam.C[2] + a
        where = (f", {z_new - ct.L:.1f} m behind the back wall" if z_new > ct.L else "")
        step = f"step back {a:.1f} m (to about {z_new:.1f} m from the front wall{where})"
    else:
        step = f"move {abs(a):.1f} m along the wall towards the {'right' if a > 0 else 'left'} wall"
    if up:
        step += f", {'raise' if up > 0 else 'lower'} the phone {abs(up):.1f} m"
    return f"no pan or tilt fits everything from here: {step}, then {_turn_words(*t)}."


def judge(fitres: Fit, feat: Features | None, camera: str, width: int, height: int, frame_info: dict,
          clicked: dict[str, list[float]] | None = None, optional: frozenset[str] = frozenset(),
          not_in_view: list[str] | None = None) -> PlaceResult:
    """Every check for the frame, the verdict and the advice. Checks named in `optional` are reported but do not
    change the verdict (--no-out-line: placement's ranked 1x spots give up the out line)."""
    mode = "clicks" if clicked is not None else "lines"
    marked = [c for c in ct.checks_for(camera) if c.kind == "point" and c.points[0] in (not_in_view or [])
              and c.id not in optional]
    if marked and (not fitres.ok or fitres.camera is None):
        items = [ItemResult(c.id, c.what, "out", "MEASURED (marked not in view by hand)",
                            "marked not in view; no camera could be fitted to say which way to move") for c in marked]
        return PlaceResult(camera, MOVE, items, [f"{i.what}: {i.message}" for i in items],
                           ["Use placement's plan (python -m placement plan) for where to stand, then run place "
                            "again."],
                           {"ok": False, "why": fitres.why}, frame_info, mode)
    if not fitres.ok or fitres.camera is None:
        return PlaceResult(camera, CANNOT, [], [f"the camera could not be fitted: {fitres.why}"],
                           ["Run it on another frame (nobody on court, lights on), give --fov from the GhostCapture "
                            "sidecar, or click the marks with mapclick and run place with --clicks (list unseen "
                            "marks under not_in_view)."],
                           {"ok": False, "why": fitres.why}, frame_info, mode)
    margin = MARGIN_PX_1920 * width / 1920.0
    cams = [fitres.camera] + [c for c in fitres.plausible if c is not fitres.camera][: 7]
    lines = ct.lines_for(camera)
    items = []
    for chk in ct.checks_for(camera):
        if chk.kind == "point":
            items.append(judge_point(chk, cams, feat, lines, margin, clicked))
        elif chk.kind == "zone":
            items.append(judge_zone(chk, cams))
        elif chk.kind == "count":
            items.append(judge_count(chk, cams, margin))
        elif chk.kind == "centre":
            items.append(judge_centre(chk, cams))
        elif chk.kind == "level":
            items.append(judge_level(chk, cams))
    for i in items:
        if i.id in (not_in_view or []) and i.status != "out":
            i.status, i.label = "out", "MEASURED (marked not in view by hand)"
            i.message = "marked not in view by hand; " + i.message
        if i.id in optional and i.status != "ok":
            i.message += " (optional here: not counted in the verdict)"
    bad = [i for i in items if i.status in ("out", "edge") and i.id not in optional]
    unsure = [i for i in items if i.status in ("unsure", "not_found") and i.id not in optional]
    if bad:
        verdict = MOVE
    elif unsure:
        verdict = CANNOT
    else:
        verdict = GO
    reasons = [f"{i.what}: {i.message}" for i in bad + unsure]
    advice = advise(fitres.camera, camera, margin, optional) if bad else []
    if unsure and not bad:
        advice.append("Check the items above by eye on the phone's screen, or click the marks with mapclick and run "
                      "place with --clicks.")
    fit_d = {"ok": True, "why": fitres.why, "camera": describe(fitres.camera), "plausible_cameras": len(cams),
             "matched_share": round(fitres.matched_share, 3)}
    return PlaceResult(camera, verdict, items, reasons, advice, fit_d, frame_info, mode)


def report_text(res: PlaceResult) -> str:
    tag = {"ok": " OK ", "edge": "EDGE", "out": "MOVE", "not_found": " ?? ", "unsure": " ?? "}
    lines = [f"courtunit place: camera {res.camera} (report only; court sizes ASSUMED standard)"]
    fr = res.frame
    lines.append(f"Frame: {fr.get('source', '?')} {fr.get('width', '?')} x {fr.get('height', '?')}"
                 + (f", median grey {fr['median_grey']}, contrast {fr['grey_range_5_95']}, line sharpness "
                    f"{fr['line_sharpness']} (MEASURED)" if "line_sharpness" in fr else ""))
    if res.fit.get("ok"):
        cam = res.fit["camera"]
        lines.append(f"Camera fit ({res.mode}): {res.fit['why']}")
        lines.append(f"  lens at x {cam['lens_m'][0]} m, height {cam['lens_m'][1]} m, {cam['lens_m'][2]} m from the "
                     f"front wall; yaw {cam['yaw_deg']}, pitch {cam['pitch_deg']}, roll {cam['roll_deg']} deg; "
                     f"view {cam['fov_deg']} deg (PREDICTED)")
    for it in res.items:
        lines.append(f"  [{tag.get(it.status, it.status)}] {it.what}: {it.message} ({it.label})")
    lines.append(f"VERDICT: {res.verdict}")
    if not res.items:
        lines += [f"  - {r}" for r in res.reasons]
    lines += [f"  {a}" for a in res.advice]
    return "\n".join(lines)
