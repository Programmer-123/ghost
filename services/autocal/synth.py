"""The simulated world the synthetic checks run in, registered before any check was run (MOCK). Owner: aryan.

Every range below was written down before validate was first run, and was not changed after seeing a result
(git shows this file committed before the first validate table). The world is the verdict; nothing else was
tried and kept.

Normal views (A1 to A4). A phone in landscape, 1920 x 1080:
- where: 70% "behind" (x 0.3..6.1 m, 8.8..10.5 m from the front wall, so some stand behind a glass back wall),
  30% "beside" (0.3..0.8 m from a side wall, 6.0..9.5 m from the front wall); lens 0.8..1.8 m high;
- aimed at a point 1.5..4.9 m across, 0.5..1.5 m high, 1.0..5.0 m from the front wall; rolled N(0, 2 deg);
- its real field of view 69.4 deg x (1 + N(0, 0.02)), while the solver is told 69.4 deg by the sidecar;
- its principal point N(0, 8 px) off centre; lens distortion k1 U(-0.02, 0.02) and k2 U(-0.005, 0.005).
  The solver fits k1, cx and cy with priors but has NO k2 term: k2 is a lens error it is not told about;
- each painted band off its plan by U(-1.5, 1.5) cm across itself; the solver assumes N(0, 1 cm);
- each painted band missing (worn or unpainted) with chance 0.10;
- one capsule player 1.6..1.9 m tall on the forehand side (x 3.5..6.0, z 4.5..7.5), arm and racket blurred by
  5..25 px of motion;
- light: walls 205..245 grey, side walls 85..97% of that, a wooden floor, red paint, an uneven light (ramp up to
  25%, vignette up to 30%), shake blur 0..4 px, optical blur sd 0.7..1.8 px, noise sd 2..8 grey levels, JPEG
  quality 40..85.

Hard views (A5): six kinds, drawn in turn, from the same phone spots and looks. 1 front wall middle, zoomed in
(25..35 deg); 2 one front corner, zoomed in (25..35 deg), the left/right twin of the other corner; 3 the floor
just in front of the phone; 4 a side wall; 5 a normal view 60..85% hidden by something close to the lens; 6 a
normal view with faded paint (line colour 60..90% of the way to the wall's), heavy blur (sd 2.5..4 px) and noise
(sd 10..15). In 1, 2 and 6 the lines are there but may be too few or too faint; in 3 and 4 the view is outside
the search's range of aims, so a refusal there is expected by construction (said in A5's row).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from autocal import court as ct
from autocal import render as rd
from autocal.camera import NOMINAL_FOV_DEG, Camera, focal_from_fov, look_at

WIDTH, HEIGHT = 1920, 1080
HARD_KINDS = ("front wall middle, zoomed", "one front corner, zoomed", "floor near the phone", "a side wall",
              "60-85% hidden close to the lens", "faded paint, heavy blur and noise")


@dataclass(frozen=True)
class Trial:
    """One simulated view: the frame, the truth and what the solver is told."""

    image: np.ndarray
    cam: Camera  # the true camera (with the k2 and principal point the solver is not told)
    told_fov_deg: float  # what the GhostCapture sidecar says
    paint_shift: dict
    wall_px: np.ndarray  # true pixels of the four wall points (4, 2)
    wall_in_frame: np.ndarray
    kind: str
    lines_in_view: int  # court lines with 20 or more 5 cm points in the frame (the player not counted)


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def phone_spot(rng: np.random.Generator, behind_only: bool = False) -> np.ndarray:
    if behind_only or rng.random() < 0.7:
        return np.array([_u(rng, 0.3, 6.1), _u(rng, 0.8, 1.8), _u(rng, 8.8, 10.5)])
    x = _u(rng, 0.3, 0.8) if rng.random() < 0.5 else _u(rng, 5.6, 6.1)
    return np.array([x, _u(rng, 0.8, 1.8), _u(rng, 6.0, 9.5)])


def look(rng: np.random.Generator) -> rd.Look:
    bands = [n for n in ct.BANDS]
    hand = (_u(rng, 0.3, 0.9), _u(rng, 0.6, 1.6), _u(rng, -0.4, 0.6))
    player = rd.Player(x=_u(rng, 3.5, 6.0), z=_u(rng, 4.5, 7.5), height=_u(rng, 1.6, 1.9), radius=_u(rng, 0.18, 0.26),
                       hand=hand, colour=tuple(int(v) for v in rng.integers(20, 231, 3)), blur_px=_u(rng, 5, 25),
                       blur_deg=_u(rng, 0, 180))
    return rd.Look(wall=_u(rng, 205, 245), side=_u(rng, 0.85, 0.97),
                   floor=(int(rng.integers(80, 121)), int(rng.integers(130, 176)), int(rng.integers(170, 221))),
                   line=(int(rng.integers(25, 66)), int(rng.integers(20, 61)), int(rng.integers(150, 216))),
                   tin=_u(rng, 170, 235), sky=_u(rng, 30, 90), light_ramp=_u(rng, 0, 0.25), light_deg=_u(rng, 0, 360),
                   vignette=_u(rng, 0, 0.3), shake_px=_u(rng, 0, 4), shake_deg=_u(rng, 0, 180),
                   blur_sd_px=_u(rng, 0.7, 1.8), noise_sd=_u(rng, 2, 8), jpeg_quality=int(rng.integers(40, 86)),
                   dropped=tuple(b for b in bands if rng.random() < 0.10),
                   paint_shift=tuple((b, _u(rng, -0.015, 0.015)) for b in bands), players=(player,))


def camera(rng: np.random.Generator, C: np.ndarray, target: np.ndarray, fov_deg: float) -> Camera:
    """The true camera: real focal off the told one by N(0, 2%), principal point and distortion as registered."""
    f = focal_from_fov(WIDTH, HEIGHT, fov_deg) * (1.0 + 0.02 * rng.standard_normal())
    R = look_at(C, target, float(rng.normal(0.0, 2.0)))
    cx = (WIDTH - 1) / 2 + 8.0 * rng.standard_normal()
    cy = (HEIGHT - 1) / 2 + 8.0 * rng.standard_normal()
    return Camera(f=f, cx=cx, cy=cy, R=R, C=C, width=WIDTH, height=HEIGHT, k1=_u(rng, -0.02, 0.02),
                  k2=_u(rng, -0.005, 0.005))


def true_wall_points(shift: dict) -> np.ndarray:
    X = ct.wall_points(ct.FOUR_WALL_POINTS).copy()
    for i, n in enumerate(ct.FOUR_WALL_POINTS):
        X[i] += shift.get("tin" if n.startswith("tin") else "service", 0.0) * ct.band_side(
            "tin" if n.startswith("tin") else "service")
    return X


def lines_in_view(cam: Camera, lk: rd.Look) -> int:
    S = ct.samples(0.05)
    inside = cam.in_frame(S.P)
    n = 0
    for i, ln in enumerate(ct.LINES):
        if ln.name in lk.dropped:
            continue
        if int((inside & (S.line == i)).sum()) >= 20:
            n += 1
    return n


def _trial(rng: np.random.Generator, cam: Camera, lk: rd.Look, told_fov: float, kind: str) -> Trial:
    img = rd.render(cam, lk, seed=int(rng.integers(0, 2 ** 31)))
    shift = dict(lk.paint_shift)
    X = true_wall_points(shift)
    return Trial(img, cam, told_fov, shift, cam.project(X), cam.in_frame(X), kind, lines_in_view(cam, lk))


def normal_trial(seed: int) -> Trial:
    """One registered normal view (A1 to A4). MOCK."""
    rng = np.random.default_rng(seed)
    C = phone_spot(rng)
    target = np.array([_u(rng, 1.5, 4.9), _u(rng, 0.5, 1.5), _u(rng, 1.0, 5.0)])
    return _trial(rng, camera(rng, C, target, NOMINAL_FOV_DEG), look(rng), NOMINAL_FOV_DEG, "normal")


def hard_trial(seed: int, kind: int) -> Trial:
    """One registered hard view (A5), kind 0..5 as HARD_KINDS. MOCK."""
    rng = np.random.default_rng(seed)
    lk = look(rng)
    fov = NOMINAL_FOV_DEG
    if kind == 0:
        C = phone_spot(rng, behind_only=True)
        fov = _u(rng, 25, 35)
        target = np.array([_u(rng, 2.2, 4.2), _u(rng, 0.8, 2.5), 0.0])
    elif kind == 1:
        C = phone_spot(rng, behind_only=True)
        fov = _u(rng, 25, 35)
        target = np.array([0.0 if rng.random() < 0.5 else ct.W, _u(rng, 0.5, 2.0), 0.05])
    elif kind == 2:
        C = phone_spot(rng)
        target = np.array([C[0] + _u(rng, -1.0, 1.0), 0.0, C[2] - _u(rng, 1.5, 3.0)])
    elif kind == 3:
        C = phone_spot(rng)
        target = np.array([0.0 if rng.random() < 0.5 else ct.W, _u(rng, 1.0, 3.0), _u(rng, 3.0, 8.0)])
    elif kind == 4:
        C = phone_spot(rng)
        target = np.array([_u(rng, 1.5, 4.9), _u(rng, 0.5, 1.5), _u(rng, 1.0, 5.0)])
        share = _u(rng, 0.60, 0.85)
        if rng.random() < 0.5:  # a band left showing at one side or the top
            u0 = _u(rng, 0.0, 1.0 - share)
            lk = replace(lk, occluders=((u0, 0.0, u0 + share, 1.0),))
        else:
            v0 = _u(rng, 0.0, 1.0 - share)
            lk = replace(lk, occluders=((0.0, v0, 1.0, v0 + share),))
    else:
        C = phone_spot(rng)
        target = np.array([_u(rng, 1.5, 4.9), _u(rng, 0.5, 1.5), _u(rng, 1.0, 5.0)])
        k = _u(rng, 0.6, 0.9)
        line = tuple(int(round(c + k * (lk.wall - c))) for c in lk.line)
        lk = replace(lk, line=line, blur_sd_px=_u(rng, 2.5, 4.0), noise_sd=_u(rng, 10, 15))
    if np.linalg.norm(target - C) < 0.5:
        target = C + np.array([0.0, 0.0, -2.0])
    return _trial(rng, camera(rng, C, target, fov), lk, fov, HARD_KINDS[kind])
