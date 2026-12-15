"""The best-5 / worst-5 reel: picks the shots, plans each cut and draws its caption. Owner: aryan.

Best = the good shots with the highest score (the worst component's margin over its tolerance), worst = the bad
shots with the lowest; uncertain and unlabelled shots are never in the reel. Each cut runs from PRE_S before
contact to POST_S after the later of the wall sound and the bounce, at most MAX_CUT_S, and plays slowed down
(at most MAX_SLOW times, OUT_FPS frames a second). Under every frame a panel gives the shot's outcome numbers
in orange (#FF8A3D, what the player did), its label (MEASURED, PREDICTED or MOCK) and "report only". The found
bounce point, when bounces.json gives its pixel, is ringed in orange around the bounce frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from shotq.rule import BAD, GOOD, RULE_ID, Outcome, ShotLabel, Target

K = 5
PRE_S = 0.40
POST_S = 0.35
NO_WALL_POST_S = 0.60  # after contact, when the hit has no wall time
MAX_CUT_S = 2.0
OUT_FPS = 30.0
MAX_SLOW = 4.0
OUT_W = 960
PANEL_H = 132
TITLE_S = 1.2
ORANGE = (61, 138, 255)  # #FF8A3D in BGR: what the player did
WHITE = (245, 245, 245)
GREY = (170, 170, 170)
PANEL = (24, 24, 24)


@dataclass
class Pick:
    kind: str  # "best" or "worst"
    rank: int  # 1 = the best of the best (or the worst of the worst)
    label: ShotLabel


def pick(labels: list[ShotLabel], order: dict[str, int], k: int = K) -> list[Pick]:
    """The k best good shots and the k worst bad shots (ties go to the earlier hit)."""
    good = sorted([lb for lb in labels if lb.label == GOOD and lb.score is not None],
                  key=lambda lb: (-float(lb.score), order.get(lb.hit_id, 0)))
    bad = sorted([lb for lb in labels if lb.label == BAD and lb.score is not None],
                 key=lambda lb: (float(lb.score), order.get(lb.hit_id, 0)))
    return [Pick("best", i + 1, lb) for i, lb in enumerate(good[:k])] + \
        [Pick("worst", i + 1, lb) for i, lb in enumerate(bad[:k])]


def window_s(t_contact: float | None, t_wall: float | None, t_bounce: float | None) -> tuple[float, float] | None:
    """(start, end) of a cut on the clip's clock, or None when the hit has no time at all."""
    if t_contact is None and t_wall is None:
        return None
    start = (t_contact if t_contact is not None else t_wall - 0.1) - PRE_S  # type: ignore[operator]
    if t_wall is None:
        end = t_contact + NO_WALL_POST_S  # type: ignore[operator]
    else:
        end = max(t_wall, t_bounce if t_bounce is not None and t_bounce > t_wall else t_wall) + POST_S
    return start, min(end, start + MAX_CUT_S)


def frames_for(times: np.ndarray, start: float, end: float, fps: float) -> list[int]:
    """The frame numbers a cut keeps: every step-th frame from start to end (step keeps the slow-down within
    MAX_SLOW at OUT_FPS)."""
    step = max(1, int(round(fps / (OUT_FPS * MAX_SLOW))))
    a = int(np.searchsorted(times, start, side="left"))
    b = int(np.searchsorted(times, end, side="right")) - 1
    return list(range(a, b + 1, step)) if b >= a else []


def step_for(fps: float) -> int:
    return max(1, int(round(fps / (OUT_FPS * MAX_SLOW))))


def _m(x: float | None, nd: int = 2) -> str:
    return "?" if x is None else f"{x:.{nd}f}"


def caption(p: Pick, o: Outcome, target: Target, n_kind: int, pace: tuple[float | None, str]) -> list[str]:
    """Four ASCII lines for a cut's panel (the first carries the verdict, the rest the numbers)."""
    lb = p.label
    head = (f"{p.kind.upper()} {p.rank} of {n_kind}   hit {lb.hit_id}   {lb.label.upper()}   "
            f"score {lb.score:+.2f} (+/-{lb.score_unc:.2f})")
    wall = "front wall: not found"
    if o.wall_y_m is not None and o.wall_x_m is not None:
        u = next((c.unc_m for c in lb.components if c.name == "height"), None)  # the u the rule used (map included)
        u_a = next((c.unc_m for c in lb.components if c.name == "aim"), None)  # differs only with a wall calibration
        assumed = " ASSUMED" if target.source.endswith("ASSUMED") else ""
        both = u is not None and u_a is not None and abs(u - u_a) > 1e-9
        wall = (f"front wall: {o.wall_y_m:.2f} m high ({assumed.strip() + ' ' if assumed else ''}target "
                f"{target.y_m:.2f}), {o.wall_x_m:.2f} m from side wall (target {target.x_m:.2f}), "
                + (f"+/-{_m(u, 3)} m high, +/-{_m(u_a, 3)} m across with map error" if both else
                   f"+/-{_m(u, 3)} m with map error"))
    if lb.rule == "wall":
        bounce = "bounce: not used (wall rule)"
    elif o.bounce_y_m is None:
        bounce = f"bounce: not found ({o.bounce_why})" if o.bounce_why else "bounce: not found"
    else:
        bounce = (f"bounce: {o.bounce_y_m:.2f} m from front wall (+/-{_m(o.bounce_unc_y_m)}), "
                  f"{_m(o.bounce_x_m)} m from side wall (+/-{_m(o.bounce_unc_x_m)})")
    speed, pace_label = pace
    if speed is not None:
        bounce += f"   pace {speed:.1f} m/s ({pace_label}, not scored)"
    faults = ("   " + "; ".join(lb.faults)) if lb.faults else ""
    tail = f"{lb.data_label} | rule {lb.rule_id.replace(RULE_ID, 'v1')} | report only{faults}"
    return [head, wall, bounce, tail]


def panel(img: np.ndarray, lines: list[str], data_label: str) -> np.ndarray:
    """img with the caption panel under it: the first three lines in orange (what the player did), the label line
    in white, and the label word boxed."""
    import cv2

    h, w = img.shape[:2]
    out = np.zeros((h + PANEL_H, w, 3), np.uint8)
    out[:h] = img
    out[h:] = PANEL
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = h + 26
    for i, text in enumerate(lines):
        colour = ORANGE if i < 3 else WHITE
        scale = 0.62 if i == 0 else 0.5
        cv2.putText(out, text[:150], (12, y), font, scale, colour, 2 if i == 0 else 1, cv2.LINE_AA)
        y += 30 if i == 0 else 28
    tag = f"{data_label} - report only"
    (tw, th), _ = cv2.getTextSize(tag, font, 0.6, 2)
    cv2.rectangle(out, (w - tw - 22, 8), (w - 6, 16 + th + 8), PANEL, -1)
    cv2.putText(out, tag, (w - tw - 14, 16 + th), font, 0.6, WHITE, 2, cv2.LINE_AA)
    return out


def ring(img: np.ndarray, px: tuple[float, float], scale: float, radius: int = 14) -> None:
    import cv2

    c = (int(round(px[0] * scale)), int(round(px[1] * scale)))
    cv2.circle(img, c, radius, ORANGE, 2, cv2.LINE_AA)


def title_card(size: tuple[int, int], lines: list[str]) -> np.ndarray:
    import cv2

    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = PANEL
    y = h // 2 - 20 * len(lines)
    for i, text in enumerate(lines):
        scale = 0.9 if i == 0 else 0.6
        colour = ORANGE if i == 0 else WHITE
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, text, (max(10, (w - tw) // 2), y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
        y += 44 if i == 0 else 34
    return img


def plan(picks: list[Pick], infos: dict[str, Any], times: np.ndarray, fps: float) -> list[dict[str, Any]]:
    """For each pick: its cut's window, frame numbers and bounce frame (all on the clip's clock)."""
    out = []
    for p in picks:
        inf = infos[p.label.hit_id]
        w = window_s(inf.t_contact_s, inf.t_wall_s, inf.t_bounce_s)
        frames = frames_for(times, w[0], w[1], fps) if w is not None else []
        bframe = None
        if inf.t_bounce_s is not None:
            bframe = int(np.argmin(np.abs(times - inf.t_bounce_s)))
        out.append({"kind": p.kind, "rank": p.rank, "hit_id": p.label.hit_id, "clip": inf.clip,
                    "window_s": list(w) if w else None, "frames": frames, "bounce_frame": bframe,
                    "why_empty": "" if frames else "no frames in the clip for this hit's times"})
    return out
