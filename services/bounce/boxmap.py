"""The box's own floor map: the 4 taped corners are floor points of known place, seen near the bounce. Owner: aryan.

The key idea (BOXCOUNT.md): the tape is the calibration. A homography H takes the floor to the image; 4 corners fix
it exactly (8 numbers from 8 pixel coordinates), with no camera model at all. A pixel inside the tape's quadrilateral
in the image is inside the box on the floor, whatever the lens or the phone's place, because a homography keeps
straight lines and which side of a line a point is on. So the box is judged in the box's own frame, where the
corners are exactly the plan's metres, and the tape's own placement error on court does not matter (the tape is the
box).

What it adds:
- The ball's height. A ball's centre is a radius above the floor at touch-down. Its pixel, mapped through H, lands
  on the floor behind it, further from the lens by r / (camera height - r) of the lens's floor distance (about 2 cm
  at 4 m from a lens 1.9 m up). The floor point under the centre is moved back towards the lens by that share, with
  the lens centre from the corner camera (below).
- The corner camera. bounce's finder fits the ball's two arcs in metres, so it needs a camera: the pinhole with
  square pixels and a centred principal point (7 numbers) that best explains the 4 corners (8 numbers) and the side
  wall's floor edge clicks, with a focal prior from the lens (LENS_HFOV, ASSUMED, sd LENS_REL_SD) and, when box.yaml
  gives the phone's place by tape measure, a prior on the lens centre (PHONE_SD_M per axis). Four corners seen from
  4 to 6 m fix the camera's distance and focal length only loosely (10 % and 30 cm off in the MOCK world), and the
  finder's wall rule then misreads the ball's direction, so the tape measure matters. It is started from
  H's own decomposition. Its fit is the map's own check: corners that no pinhole explains (wrong order, a wrong
  corner, a moved phone) are refused.
- The checks. When the forehand side wall's floor edge (the nick) is clicked, each click is mapped through H and
  must lie on the wall line (x = 0 from the forehand wall) within EDGE_K of its own sd plus EDGE_SLACK_M; else the
  corners and the wall disagree (a corner mis-clicked, the box not against the wall) and the map is refused. The
  same for the service box's back line (PR #195 put the box's near edge on its back edge, 7.14 m from the front
  wall): each near_line_px click must map to 7.14 m within the same allowance, and lie between the side wall and
  the service box's inner line; else the near tape is off the painted line, or a corner is mis-clicked. Both lines'
  clicks also join the corner camera's fit as points on a known floor line.
- The map's local error: the corners are clicked to CLICK_SD_PX (ASSUMED), so H is drawn N_SAMPLES times from the
  corners moved by that much, and the floor point under a pixel scatters by `local_sd`. Near the box this is a few
  millimetres; far from the box it grows quickly, which is why the box decides only near itself.

Two more maps, for MOCK bar M6 only (the count uses the 4-corner map, H): the corners plus the edge clicks in one
least-squares homography (`fit_h_with_edge`), and a full clicked court map (bounce.floor.solve_clicks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bounce import court
from bounce import floor as fl
from bounce.boxfile import BOX_END_M, CORNERS, LINE_END_FH_M, BoxError, BoxFile, PlanBox
from bounce.camera import Camera, apply_h, focal_from_fov, rodrigues

CLICK_SD_PX = 1.5  # a tape corner clicked on a 1080p still with the page's loupe. ASSUMED
LENS_HFOV = {"1x": 70.0, "0.5x": 106.0}  # an iPhone 17's lenses across a 16:9 frame. ASSUMED
DEFAULT_LENS = "1x"
LENS_REL_SD = 0.06  # the focal prior's sd when only the lens is named. ASSUMED
HFOV_REL_SD = 0.02  # ... when hfov_deg is given (a measured lens)
EDGE_K = 3.0  # an edge click this many of its own sds off the wall line fails the check
EDGE_SLACK_M = 0.03  # plus this: the tape's wall corners sit at the nick, not exactly on it. ASSUMED
PHONE_SD_M = 0.05  # box.yaml phone: the lens's place by tape measure, sd per axis. ASSUMED
MAX_RMS_K = 4.0  # corner camera rms above this many CLICK_SD_PX: the corners fit no pinhole
MIN_AREA_PX = 300.0  # a box smaller than this in the image is too far or mis-clicked
IN_FRAME_PX = 1.0  # a corner must be at least this far inside the frame
N_SAMPLES = 200
BALL_R_M = fl.BALL_R_M


class BoxMapError(BoxError):
    """Corners or edge clicks that fail the box map's own checks."""


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3 x 3 H with dst ~ H src for 4 point pairs (exact), or the least-squares DLT for more."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def _fh_frame(plan: PlanBox) -> tuple[np.ndarray, np.ndarray]:
    """(corner floor points in court x, z (n x 2), the same from the forehand wall and front wall)."""
    cc = plan.corners_court()
    fh = plan.corners_fh()
    return (np.array([[cc[k][0], cc[k][2]] for k in CORNERS]), np.array([fh[k] for k in CORNERS], float))


@dataclass
class BoxMap:
    box: BoxFile
    H: np.ndarray  # floor (court x, z) -> pixel, exact through the 4 corners
    Hinv: np.ndarray
    cam: Camera  # the corner camera
    cov: np.ndarray  # its 7 x 7 covariance (bounce.floor's parameters)
    rms_px: float
    focal_prior_px: float
    edge_check: dict[str, Any] = field(default_factory=dict)
    samples_H: list[np.ndarray] = field(default_factory=list)
    line_check: dict[str, Any] = field(default_factory=dict)

    @property
    def plan(self) -> PlanBox:
        return self.box.plan

    def floor_of(self, px: np.ndarray, height_m: float = BALL_R_M, H: np.ndarray | None = None) -> np.ndarray:
        """(n, 2) court (x, z) of the point at height_m whose image is px, through H (the box's own map) and the
        corner camera's lens centre for the height (module doc)."""
        p0 = apply_h(np.linalg.inv(H) if H is not None else self.Hinv, np.atleast_2d(np.asarray(px, float)))
        C = self.cam.C
        share = (C[1] - height_m) / C[1]
        return np.c_[C[0] + (p0[:, 0] - C[0]) * share, C[2] + (p0[:, 1] - C[2]) * share]

    def local_sd(self, px: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
        """(n, 2) sd (court x, z) of the floor point under each pixel from the corners' click error alone."""
        pts = np.stack([self.floor_of(px, height_m, H=h) for h in self.samples_H])
        return np.nanstd(pts, axis=0)

    def floor_map(self) -> fl.FloorMap:
        """The corner camera as a bounce floor map, for the finder (its arcs are fitted in metres)."""
        label = fl.MEASURED_OK if self.box.label() == "MEASURED" else "PREDICTED"
        return fl.FloorMap(self.cam, self.cov, "box corners", label,
                           "4 taped box corners" + (" and the side wall edge" if self.box.edge_px else "") +
                           (" and the service box's back line" if self.box.near_line_px else ""),
                           4, self.rms_px, {"focal_px": self.cam.f, "focal_prior_px": self.focal_prior_px,
                                            "lens_court_xyz": self.cam.C, "why_label": self.box.why_label(
                                                self.box.label()), "provenance": self.box.provenance})

    def describe(self) -> dict[str, Any]:
        c = self.cam
        return {"basis": "the 4 taped corners (exact homography); the corner camera only for the arcs and the "
                         "ball's height", "corners_px": {k: [round(float(v), 2) for v in self.box.corners_px[k]]
                                                         for k in CORNERS},
                "corner_camera": {"rms_px": round(self.rms_px, 2), "focal_px": round(c.f, 1),
                                  "focal_prior_px": round(self.focal_prior_px, 1),
                                  "lens_court_xyz_m": [round(float(v), 3) for v in c.C],
                                  "lens_from_forehand_wall_m": round(self.plan.from_forehand(float(c.C[0])), 3),
                                  "lens_height_m": round(float(c.C[1]), 3),
                                  "lens_from_front_wall_m": round(float(c.C[2]), 3)},
                "side_wall_check": self.edge_check, "service_line_check": self.line_check,
                "click_sd_px": CLICK_SD_PX}


def _focal_prior(box: BoxFile) -> tuple[float, float, str]:
    w, h = box.image_size
    if box.hfov_deg is not None:
        return focal_from_fov(w, h, box.hfov_deg), HFOV_REL_SD, f"hfov {box.hfov_deg:g} deg (given)"
    lens = box.lens or DEFAULT_LENS
    if lens not in LENS_HFOV:
        raise BoxMapError(f"box.yaml lens {lens!r}: give {' or '.join(LENS_HFOV)}, or hfov_deg")
    return focal_from_fov(w, h, LENS_HFOV[lens]), LENS_REL_SD, f"{lens} lens, {LENS_HFOV[lens]:g} deg (ASSUMED)"


def _decompose(H: np.ndarray, f: float, cx: float, cy: float,
               floor_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(R, C) of the pinhole whose floor homography is H (floor x, z -> pixel), for focal f; None when it fails.
    bounce's R takes court to camera (Xc = R (X - C)), so H ~ K [R e_x, R e_z, -R C]: columns 0 and 2 of R and t."""
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    M = np.linalg.solve(K, H)
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    for s in (1.0, -1.0):
        c0, c2, t = s * lam * M[:, 0], s * lam * M[:, 1], s * lam * M[:, 2]
        R = np.stack([c0, np.cross(c2, c0), c2], axis=1)
        u, _, vt = np.linalg.svd(R)
        R = u @ vt
        if np.linalg.det(R) < 0:
            continue
        C = -R.T @ t
        X = np.c_[floor_pts[:, 0], np.zeros(len(floor_pts)), floor_pts[:, 1]]
        if C[1] > 0.2 and np.all((X - C) @ R[2] > 0.3):
            return R, C
    return None


def _check_quad(box: BoxFile) -> None:
    w, h = box.image_size
    q = box.corner_array()
    for k, p in zip(CORNERS, q):
        if not (IN_FRAME_PX <= p[0] <= w - 1 - IN_FRAME_PX and IN_FRAME_PX <= p[1] <= h - 1 - IN_FRAME_PX):
            raise BoxMapError(f"corner {k} at [{p[0]:.0f}, {p[1]:.0f}] is out of the {w} x {h} frame: all 4 box "
                              "corners must be in frame (move or turn the phone)")
    d = np.roll(q, -1, axis=0) - q
    cross = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
    if not (np.all(cross > 0) or np.all(cross < 0)):
        raise BoxMapError("the 4 corners do not make a box in the image (they cross or fold): check that each "
                          f"click has the right name ({', '.join(CORNERS)}, in order round the box)")
    area = 0.5 * abs(float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])))
    if area < MIN_AREA_PX:
        raise BoxMapError(f"the box is only {area:.0f} px^2 in the image: too far from the phone or mis-clicked")


def _residuals(p: np.ndarray, base: Camera, pts: list, lines: list, f0: float, rel: float,
               phone: np.ndarray | None) -> np.ndarray:
    r = fl._residuals(p, base, pts, lines, f0, rel, CLICK_SD_PX)
    return r if phone is None else np.r_[r, (base.C + p[3:6] - phone) / PHONE_SD_M]


def phone_court(box: BoxFile) -> np.ndarray | None:
    """The tape-measured lens position (box.yaml phone) in court coordinates, or None."""
    if not box.phone:
        return None
    p = box.phone
    return np.array([box.plan.x_court(p["from_forehand_wall_m"]), p["height_m"], p["from_front_wall_m"]])


def corner_camera(box: BoxFile, H: np.ndarray) -> tuple[Camera, np.ndarray, float, float]:
    """(camera, its covariance, rms px, focal prior px) fitted to the corners and the edge clicks (module doc)."""
    from scipy.optimize import least_squares

    w, h = box.image_size
    f0, rel, _ = _focal_prior(box)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    plan = box.plan
    cc = plan.corners_court()
    pts = [(cc[k], box.corners_px[k]) for k in CORNERS]
    a, b = plan.wall_line_court()
    lines = [(a, b, q) for q in box.edge_px]
    if box.near_line_px:
        a, b = plan.near_line_court()
        lines += [(a, b, q) for q in box.near_line_px]
    phone = phone_court(box)
    best = None
    court_xz, _ = _fh_frame(plan)
    for fs in (1.0, 0.9, 1.1):
        dec = _decompose(H, f0 * fs, cx, cy, court_xz)
        if dec is None:
            continue
        R, C = dec
        base = Camera(f0 * fs, cx, cy, R, C, w, h)
        try:
            sol = least_squares(_residuals, np.zeros(7), args=(base, pts, lines, f0, rel, phone), method="trf",
                                x_scale=np.array([0.02, 0.02, 0.02, 0.2, 0.2, 0.2, 0.05]), max_nfev=600)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or sol.cost < best[0].cost:
            best = (sol, base)
    if best is None:
        raise BoxMapError("no camera explains the 4 corners (the corners may be in the wrong order)")
    sol, base = best
    p = sol.x
    cam = Camera(base.f * math.exp(float(p[6])), cx, cy, rodrigues(p[:3]) @ base.R, base.C + p[3:6], w, h)
    n_click = 2 * len(pts) + len(lines)
    resid = sol.fun[:n_click] * CLICK_SD_PX
    rms = float(np.sqrt(np.mean(resid ** 2)))
    dof = n_click - 7
    scale = max(1.0, float((sol.fun[:n_click] ** 2).sum()) / dof) if dof > 0 else 1.0
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * scale
    return cam, cov, rms, f0


def _click_sd(bm: BoxMap, q: np.ndarray, axis: int) -> np.ndarray:
    """sd of each click's floor coordinate (axis 0 = court x, 1 = z): the map's own scatter and the click's error,
    half a pixel's step either way along u and v."""
    sd_map = bm.local_sd(q, 0.0)[:, axis]
    J = [(bm.floor_of(q + d, 0.0)[:, axis] - bm.floor_of(q - d, 0.0)[:, axis]) / 1.0
         for d in (np.array([0.5, 0.0]), np.array([0.0, 0.5]))]
    return np.hypot(sd_map, CLICK_SD_PX * np.hypot(J[0], J[1]))


def _edge_check(bm: BoxMap) -> dict[str, Any]:
    box = bm.box
    if not box.edge_px:
        return {"clicked": 0, "result": "not clicked: no check of the corners against the side wall (click a few "
                                        "points along the forehand side wall's floor edge)"}
    q = np.array(box.edge_px, float)
    fh = np.array([box.plan.from_forehand(x) for x in bm.floor_of(q, 0.0)[:, 0]])
    lim = EDGE_K * _click_sd(bm, q, 0) + EDGE_SLACK_M
    off = np.abs(fh)
    worst = int(np.argmax(off / lim))
    out = {"clicked": int(len(q)), "off_wall_m": [round(float(v), 4) for v in fh],
           "allowed_m": [round(float(v), 4) for v in lim], "passed": bool(np.all(off <= lim))}
    out["result"] = ("passed: every edge click lies on the side wall's line in the box's map" if out["passed"] else
                     f"FAILED: edge click {worst + 1} is {100 * fh[worst]:+.1f} cm from the wall line in the box's "
                     f"map (allowed {100 * lim[worst]:.1f} cm)")
    return out


def _near_line_check(bm: BoxMap) -> dict[str, Any]:
    box = bm.box
    if not box.near_line_px:
        return {"clicked": 0, "result": "not clicked: no check of the corners against the service box's back line "
                                        "(click a few points along its back edge, past the box's open corner)"}
    q = np.array(box.near_line_px, float)
    xz = bm.floor_of(q, 0.0)
    off = xz[:, 1] - BOX_END_M
    fh = np.array([box.plan.from_forehand(x) for x in xz[:, 0]])
    lim = EDGE_K * _click_sd(bm, q, 1) + EDGE_SLACK_M
    along = (fh >= -EDGE_SLACK_M) & (fh <= LINE_END_FH_M + EDGE_SLACK_M)
    worst = int(np.argmax(np.abs(off) / lim))
    out = {"clicked": int(len(q)), "off_line_m": [round(float(v), 4) for v in off],
           "from_forehand_wall_m": [round(float(v), 3) for v in fh], "allowed_m": [round(float(v), 4) for v in lim],
           "passed": bool(np.all(np.abs(off) <= lim) and np.all(along))}
    if out["passed"]:
        out["result"] = "passed: every click lies on the service box's back line in the box's map"
    elif not np.all(along):
        k = int(np.argmin(along))
        out["result"] = (f"FAILED: line click {k + 1} maps {fh[k]:.2f} m from the side wall, off the service box's "
                         f"back line (it runs 0 to {LINE_END_FH_M:.2f} m)")
    else:
        out["result"] = (f"FAILED: line click {worst + 1} is {100 * off[worst]:+.1f} cm from the line's back edge "
                         f"in the box's map (allowed {100 * lim[worst]:.1f} cm)")
    return out


def build(box: BoxFile, seed: int = 0) -> BoxMap:
    """The box map, with its checks (module doc). Raises BoxMapError with the reason when a check fails."""
    _check_quad(box)
    court_xz, _ = _fh_frame(box.plan)
    q = box.corner_array()
    H = homography(court_xz, q)
    J = []
    for c in court_xz:  # the map must not fold inside the box: one sign of the Jacobian's determinant
        e = 1e-3
        du = (apply_h(H, c + [e, 0.0]) - apply_h(H, c - [e, 0.0]))[0] / (2 * e)
        dv = (apply_h(H, c + [0.0, e]) - apply_h(H, c - [0.0, e]))[0] / (2 * e)
        J.append(du[0] * dv[1] - du[1] * dv[0])
    if not (all(j > 0 for j in J) or all(j < 0 for j in J)):
        raise BoxMapError("the corners make a folded map: check their names")
    cam, cov, rms, f0 = corner_camera(box, H)
    if rms > MAX_RMS_K * CLICK_SD_PX:
        raise BoxMapError(f"the corners fit no pinhole camera (rms {rms:.1f} px): check their names and order, and "
                          "that the still is from this phone spot")
    if np.any(cam.depth(np.c_[court_xz[:, 0], np.zeros(4), court_xz[:, 1]]) < 0.3):
        raise BoxMapError("the corner camera puts the box behind the lens: check the corners' names")
    rng = np.random.default_rng(seed)
    samples = [homography(court_xz, q + rng.normal(0.0, CLICK_SD_PX, q.shape)) for _ in range(N_SAMPLES)]
    bm = BoxMap(box, H, np.linalg.inv(H), cam, cov, rms, f0, {}, samples)
    bm.edge_check = _edge_check(bm)
    bm.line_check = _near_line_check(bm)
    if box.edge_px and not bm.edge_check["passed"]:
        raise BoxMapError("the side wall check failed: " + bm.edge_check["result"] + ". Re-click the corners at "
                          "the tape's outer corners, and the edge on the wall's floor line, or retape the box "
                          "against the wall")
    if box.near_line_px and not bm.line_check["passed"]:
        raise BoxMapError("the service line check failed: " + bm.line_check["result"] + ". Re-click the corners "
                          "at the tape's outer corners and the line on its back edge, or retape the box's near side "
                          "just behind the service box's back line")
    return bm


# ---- the other maps (MOCK bar M6 only) -------------------------------------------------------------------------------


def fit_h_with_edge(box: BoxFile, H0: np.ndarray) -> np.ndarray:
    """One least-squares homography through the 4 corners and the edge clicks (each on the wall's floor line)."""
    from scipy.optimize import least_squares

    court_xz, _ = _fh_frame(box.plan)
    q = box.corner_array()
    e = np.array(box.edge_px, float).reshape(-1, 2)
    x_wall = box.plan.x_court(0.0)

    def res(h8: np.ndarray) -> np.ndarray:
        H = np.append(h8, 1.0).reshape(3, 3)
        r = list(((apply_h(H, court_xz) - q) / CLICK_SD_PX).ravel())
        if len(e):
            line = np.linalg.inv(H).T @ np.array([1.0, 0.0, -x_wall])  # the wall line x = x_wall in the image
            n = math.hypot(line[0], line[1])
            r += list((e @ line[:2] + line[2]) / n / CLICK_SD_PX)
        return np.array(r)

    sol = least_squares(res, (H0 / H0[2, 2]).ravel()[:8], method="lm")
    return np.append(sol.x, 1.0).reshape(3, 3)


def court_map(clicks: dict[str, Any], width: int, height: int, fov_deg: float | None) -> fl.FloorMap:
    """A full clicked court map (bounce's own solve), for M6."""
    pts, lines = fl.parse_clicks(clicks)
    return fl.solve_clicks(pts, lines, width, height, fov_deg=fov_deg, from_session=False,
                           basis="full clicked court map (M6 only)")


def court_floor_of(fm: fl.FloorMap, px: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    return fm.cam.on_plane(np.atleast_2d(px), height_m)[:, [0, 2]]


def in_box_px(bm: BoxMap, px: np.ndarray) -> bool:
    """Whether a pixel is inside the clicked quadrilateral (a test helper and the review page's drawing aid)."""
    import cv2

    return cv2.pointPolygonTest(bm.box.corner_array().astype(np.float32).reshape(-1, 1, 2),
                                (float(px[0]), float(px[1])), False) >= 0


def court_line_px(bm: BoxMap, a_fh: tuple[float, float], b_fh: tuple[float, float], n: int = 2) -> np.ndarray:
    """Pixels of a floor segment given from the forehand wall and the front wall, through the box's map."""
    s = np.linspace(0.0, 1.0, n)
    pts = np.array([[bm.plan.x_court(a_fh[0] + t * (b_fh[0] - a_fh[0])), a_fh[1] + t * (b_fh[1] - a_fh[1])]
                    for t in s])
    return apply_h(bm.H, pts)


__all__ = ["BoxMap", "BoxMapError", "build", "homography", "court", "CLICK_SD_PX", "LENS_HFOV"]
