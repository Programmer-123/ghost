"""Every balltrack pass bar, measured and printed one line a check, and the pre-registered court test. Owner: aryan.

    python -m balltrack.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m balltrack.validate --real [--session NAME] [--json [PATH]]

A line reads: the check's id, PASS, FAIL, REPORT or NOT RUN, its label, what it checks, the value and the bar.
REPORT means no bar: the number is printed for the reader. A PASS near its bar says MARGINAL, with the exact rule
beside it (core.near_min: at or above the bar by less than the smaller of 10% of the bar and half the room left to
100%; core.near_max: at or below the bar and within 10% of it).
Everything --synthetic prints is MOCK (render.py's simulated clips); the planted sizes are printed first, ASSUMED.

How each bar is read, fixed in this code before the first full validate run (held-out test clips only; a clip's
side, train, calibrate or test, comes from its seed's place and is fixed before any result):
- B1: of held-out frames where the ball is VISIBLE (render.py: at least 60% of its disc in view and its centre in
  the crop), the share where the detector reports a find (confidence at least 50%) within 3 px of the ball's
  centre at the middle of the exposure. Bar: at least 90%.
- B2: of held-out frames with no ball in view (ABSENT: under 5% of its disc in view, or a clip with no ball), the
  share where the detector reports a find. Bar: below 2%. Frames in between (PARTIAL) are in neither B1 nor B2.
- B3: the median wall-impact error, in cm on the plane of ball centres, through wall_point.py's own link and
  turn fit (compare.py), over held-out clips whose turn is in view (compare.turn_in_view, from the truth only:
  the ball VISIBLE on at least 3 frames each side of the impact within 6 frames). A clip where no point is found
  counts as an infinite error. Bar: at most 5 cm. The median over every clip with a ball is a REPORT beside it.
- B4: of all held-out frames where a find is reported at 90% confidence or more, the share within 3 px of the
  ball (a find on a frame with no ball in view is wrong). Bar: at least 85%. A reliability table is a REPORT.
- B5: the package tests must take under 25 s on one thread with the model re-trained in them. validate cannot
  time pytest itself; it times the same small pipeline the tests run (TEST_SIZES clips, render, train,
  calibrate, detect) and checks that no model file (.pkl, .joblib, .npz) sits in the package folder. That time is
  a lower bound on the tests' time (said after the review): pytest also runs the court-path tests and prints its
  own time.

Added after the review, as REPORT text only (no bar, threshold, seed, world or reading moved): each B1 to B4 row
quotes the same reading on the mismatch world (rows M1 to M4); W1 says why it is not like for like and quotes W2;
the court test prints the rows each fold trained on and a 95% interval on each share.

Exit codes. --synthetic: 1 when any check FAILs, else 0. --real: 3 when it was NOT RUN (too few hand-clicked frames
compared), so it never exits 0 after comparing nothing; 1 when the court test is falsified; 0 only when the
prediction held. 2: bad arguments, or an input that can't be read or must not be opened: an error, never a verdict.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, before sklearn loads
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import textwrap  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402

from balltrack import compare, detector, features  # noqa: E402
from balltrack.core import (ASSUMED, B1_PX, B1_SHARE, B2_SHARE, B3_CM, B4_CONF, B4_SHARE, B5_SECONDS,  # noqa: E402
                            DEV_BASE, FIND_MIN, HAND_CLICKS, MARGIN_MAX_TEXT, MARGIN_MIN_TEXT, MOCK, PREDICTED,
                            REPORT_ONLY, RIGHT_PX, TEST_BASE, TEST_SIZES, VALIDATE_BASE, VALIDATE_SIZES,
                            BalltrackError, Sizes, clip_seed, near_max, near_min)
from balltrack.io import REPORT_DIR, check_json_path, data_sessions, gather, write_json  # noqa: E402
from balltrack.render import (ABSENT, ABSENT_SHARE, CROP_H, CROP_W, MISMATCH, VERDICT, VISIBLE,  # noqa: E402
                              VISIBLE_SHARE, Clip, World, render_clip)

PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"
TIMING = "TIMING on this machine"
NO_NUMBERS = "no numbers"
WIDTH = 120
BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)
MODEL_FILES = (".pkl", ".pickle", ".joblib", ".npz", ".npy")
# The court test (--real), fixed on Tue 8 Dec 2026 before any data session with hand clicks exists.
REAL_MIN_FRAMES = 20  # hand-clicked frames that must enter the comparison for a verdict
REAL_SHARE = 0.80  # the learned finder within 3 px of the hand click on at least this share of them ...
REAL_FOLDS = 2  # ... held out by clip: clips sorted by session and name, clip i in fold i % 2


class ValidateError(BalltrackError):
    """The arguments don't fit together."""


@dataclass(frozen=True)
class Check:
    id: str
    what: str
    value: str
    bar: str
    status: str
    label: str = MOCK
    marginal: bool = False
    numbers: dict[str, Any] = field(default_factory=dict)
    lines: tuple[str, ...] = ()
    margin_rule: str = ""  # the exact MARGINAL rule this row's flag uses (core.MARGIN_MIN_TEXT or MARGIN_MAX_TEXT)

    def text(self) -> list[str]:
        bar = f"   bar: {self.bar}" if self.bar else ""
        mark = f"   MARGINAL: {self.margin_rule}" if self.marginal and self.status == PASS else ""
        out = wrap(f"{self.id:<4} {self.status:<7} [{self.label}] {self.what}: {self.value}{bar}{mark}")
        for ln in self.lines:
            out += wrap(ln, indent=8)
        return out


def wrap(text: str, indent: int = 13) -> list[str]:
    return textwrap.wrap(text, width=WIDTH, subsequent_indent=" " * indent, break_on_hyphens=False) or [""]


def say(text: str) -> None:
    for ln in wrap(text, indent=2):
        print(ln, flush=True)


def pct(x: float, digits: int = 1) -> str:
    return "undefined" if x is None or not math.isfinite(x) else f"{100 * x:.{digits}f}%"


def cm(x: float) -> str:
    return "infinite (more than half failed)" if not math.isfinite(x) else f"{x:.2f} cm"


def share(a: int, b: int) -> float:
    return a / b if b else math.nan


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval on a share k of n (NaN when n is 0)."""
    if not n:
        return math.nan, math.nan
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---- the seeds and the clips -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Seeds:
    """Set k of the validate seeds. Development used core.DEV_BASE only, the tests core.TEST_BASE."""

    base: int
    k: int

    @property
    def model(self) -> int:
        return int(self.base) + 101 * int(self.k)


def seed_set(k: int, base: int = VALIDATE_BASE) -> Seeds:
    if k < 0:
        raise ValidateError("--seed-set must be 0 or more")
    return Seeds(base, k)


def clips(world: World, seeds: Seeds, role: str, n: int) -> list[Clip]:
    return [render_clip(world, clip_seed(seeds.base, seeds.k, role, i)) for i in range(n)]


def planted_text(w: World) -> str:
    return (f"{w.name} world (ASSUMED, MOCK): ball 40 mm at {w.speed_mps[0]:g} to {w.speed_mps[1]:g} m/s; ball "
            f"contrast {w.ball_contrast[0]:g} to {w.ball_contrast[1]:g} grey on a wall of {w.wall_grey[0]:g} to "
            f"{w.wall_grey[1]:g}; noise sd {w.noise_sd[0]:g} to {w.noise_sd[1]:g} grey; exposure "
            f"{w.exposure_frames[0]:g} to {w.exposure_frames[1]:g} of a frame (motion blur); lens blur sd "
            f"{w.psf_sd_px:g} px; flicker up to {100 * w.flicker[1]:g}%; red lines {w.line_dark[0]:g} to "
            f"{w.line_dark[1]:g} grey darker; still wall marks Poisson mean {w.marks_mean:g}, {w.mark_dark[0]:g} to "
            f"{w.mark_dark[1]:g} grey dark; short-lived distractor spots Poisson mean {w.spots_mean:g} a clip, "
            f"{w.spot_life[0]} to {w.spot_life[1]} frames, {w.spot_dark_share[0]:g} to {w.spot_dark_share[1]:g} of "
            f"the ball's contrast, {w.spot_size_share[0]:g} to {w.spot_size_share[1]:g} of its size; player and "
            f"racket cross the crop in {100 * w.player_share:g}% of clips (player {w.player_grey[0]:g} to "
            f"{w.player_grey[1]:g} grey, racket {w.racket_grey[0]:g} to {w.racket_grey[1]:g}); "
            f"{100 * w.no_ball_share:g}% of clips have no ball; wall sound's moment off the impact by sd "
            f"{w.sound_sd_frames:g} frame; camera {w.focal_px:g} px focal length at {w.cam_z[0]:g} to {w.cam_z[1]:g} m "
            f"from the front wall, {w.cam_x[0]:g} to {w.cam_x[1]:g} m from the left wall, {w.cam_y[0]:g} to "
            f"{w.cam_y[1]:g} m high; impact {w.impact_x[0]:g} to {w.impact_x[1]:g} m from the left wall, "
            f"{w.impact_y[0]:g} to {w.impact_y[1]:g} m high; incoming direction {w.yaw_deg[0]:g} to {w.yaw_deg[1]:g} "
            f"deg sideways and {w.pitch_deg[0]:g} to {w.pitch_deg[1]:g} deg up; rebound keeps {w.rebound_normal[0]:g} "
            f"to {w.rebound_normal[1]:g} of the speed into the wall and {w.rebound_along[0]:g} to "
            f"{w.rebound_along[1]:g} along it, under gravity; flicker at 100 Hz")


def settings_text() -> str:
    """The detector's fixed settings (chosen in code, not measured), printed so the doc quotes only printed numbers."""
    t = detector.TREES
    return (f"settings (fixed in code): a frame is VISIBLE with at least {VISIBLE_SHARE:g} of the ball's disc in view "
            f"and its centre in the crop, ball-free under {ABSENT_SHARE:g}, else PARTIAL; background the "
            f"{features.BG_PERCENTILE:g}th percentile of the window; spots are maxima of a DoG with sds d/2.8 and "
            f"twice that (d the ball's size in px) above {features.SPOT_SIGMAS:g} noise sds and "
            f"{features.SPOT_MIN:g} grey, at most {features.MAX_SPOTS} a frame; position within "
            f"{features.REFINE_BALLS:g} ball; big dark regions are over {features.BIG_DISCS:g} discs or "
            f"{features.BIG_LEN:g} balls long; {features.N_FEATURES} features a spot ({features.PATCH} x "
            f"{features.PATCH} patch, frames {', '.join(f'{o:+d}' for o in features.SUPPORT)} and +-1 around); "
            f"training labels: ball within {detector.POS_PX:g} px, not ball beyond "
            f"{detector.NEG_PX:g} px; boosted trees: {t['max_iter']} trees of at most {t['max_leaf_nodes']} leaves, "
            f"learning rate {t['learning_rate']:g}; isotonic calibration; not found below {FIND_MIN:g} confidence")


# ---- scoring -----------------------------------------------------------------------------------------------------

@dataclass
class Scored:
    """Per-frame and per-clip results of both detectors on one set of held-out clips."""

    visible: int = 0
    b1_ok: int = 0
    absent: int = 0
    b2_false: int = 0
    partial: int = 0
    hi: int = 0
    hi_right: int = 0
    conf: list[float] = field(default_factory=list)
    conf_right: list[bool] = field(default_factory=list)
    wp_visible_ok: int = 0
    wp_absent_any: int = 0
    ours_cm: list[float] = field(default_factory=list)  # clips with the turn in view
    wp_cm: list[float] = field(default_factory=list)
    ours_all_cm: list[float] = field(default_factory=list)  # every clip with a ball
    wp_all_cm: list[float] = field(default_factory=list)
    ball_clips: int = 0
    in_view: int = 0
    scale: list[float] = field(default_factory=list)
    ball_px: list[float] = field(default_factory=list)
    cnr: list[float] = field(default_factory=list)  # ball contrast over noise sd, per clip with a ball
    why_ours: dict[str, int] = field(default_factory=dict)
    why_wp: dict[str, int] = field(default_factory=dict)
    by_player: dict[str, list[int]] = field(default_factory=lambda: {"with": [0, 0, 0, 0], "without": [0, 0, 0, 0]})


def score(model: detector.Model, test: list[Clip], with_wall_point: bool = True) -> Scored:
    s = Scored()
    for c in test:
        fr = detector.detect(model, c.frames, c.ball_px)
        ok = detector.right(c, fr.xy)
        vis, ab = c.state == VISIBLE, c.state == ABSENT
        s.visible += int(vis.sum())
        s.b1_ok += int((vis & fr.found & ok).sum())
        s.absent += int(ab.sum())
        s.b2_false += int((ab & fr.found).sum())
        s.partial += int((~vis & ~ab).sum())
        bp = s.by_player["with" if c.planted.get("player") else "without"]
        bp[0] += int((vis & fr.found & ok).sum())
        bp[1] += int(vis.sum())
        bp[2] += int((ab & fr.found).sum())
        bp[3] += int(ab.sum())
        hi = fr.found & (fr.conf >= B4_CONF)
        s.hi += int(hi.sum())
        s.hi_right += int((hi & ok).sum())
        s.conf += [float(v) for v in fr.conf[fr.found]]
        s.conf_right += [bool(v) for v in ok[fr.found]]
        wp = compare.wall_point_frames(c) if with_wall_point else None
        if wp is not None:
            s.wp_visible_ok += int((vis & detector.right(c, wp.xy)).sum())
            s.wp_absent_any += int((ab & wp.any).sum())
        if not c.has_ball:
            continue
        s.ball_clips += 1
        s.scale.append(c.cm_per_px)
        s.ball_px.append(c.ball_px)
        s.cnr.append(float(c.planted["ball_contrast_grey"]) / float(c.planted["noise_sd_grey"]))
        io = compare.impact(c, compare.learned_cands(c, fr))
        iw = compare.impact(c, wp.cands) if wp is not None else None
        s.ours_all_cm.append(io.error_cm)
        if iw is not None:
            s.wp_all_cm.append(iw.error_cm)
        if compare.turn_in_view(c):
            s.in_view += 1
            s.ours_cm.append(io.error_cm)
            if not io.ok:
                s.why_ours[io.why] = s.why_ours.get(io.why, 0) + 1
            if iw is not None:
                s.wp_cm.append(iw.error_cm)
                if not iw.ok:
                    s.why_wp[iw.why] = s.why_wp.get(iw.why, 0) + 1
    return s


def reliability(s: Scored) -> list[dict[str, Any]]:
    conf, right = np.asarray(s.conf), np.asarray(s.conf_right, bool)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (conf >= lo) & (conf < hi)
        rows.append({"from": lo, "to": min(hi, 1.0), "finds": int(m.sum()),
                     "mean_confidence": float(conf[m].mean()) if m.any() else None,
                     "share_right": float(right[m].mean()) if m.any() else None})
    return rows


def reliability_lines(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    out = []
    for r in rows:
        mc = "-" if r["mean_confidence"] is None else f"{r['mean_confidence']:.3f}"
        sr = "-" if r["share_right"] is None else f"{r['share_right']:.3f}"
        out.append(f"    confidence {r['from']:.1f} to {r['to']:.1f}: {r['finds']} finds, mean confidence {mc}, "
                   f"share within {RIGHT_PX:g} px {sr}")
    return tuple(out)


def why_text(why: dict[str, int]) -> str:
    return "; ".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda kv: -kv[1])) or "none"


def easy_note(s: Scored) -> str:
    q = np.percentile(s.cnr, [10, 50, 90]) if s.cnr else [math.nan] * 3
    return (f"ball contrast over noise sd (ASSUMED planted, per clip) 10th/50th/90th percentile {q[0]:.1f}/"
            f"{q[1]:.1f}/{q[2]:.1f}: the ball is far darker than the noise, so a clean, fully visible ball is easy by "
            "construction (row D1 splits the misses by the player)")


def mismatch_notes(mm: Scored | None) -> dict[str, str]:
    """For each of B1 to B4, the same reading on the mismatch world (rows M1 to M4), quoted in the B row."""
    if mm is None:
        return {k: f"; the same reading on the mismatch world is row M{k[1]} (REPORT)"
                for k in ("B1", "B2", "B3", "B4")}
    m3 = compare.median_with_failures(mm.ours_cm)
    head = "; on the mismatch world (fainter ball, longer exposure, more noise) the same reading is row M"
    return {"B1": f"{head}1: {mm.b1_ok} of {mm.visible} ({pct(share(mm.b1_ok, mm.visible))})",
            "B2": f"{head}2: {mm.b2_false} of {mm.absent} ({pct(share(mm.b2_false, mm.absent), 2)})",
            "B3": f"{head}3: {cm(m3)}, a point found on {sum(math.isfinite(v) for v in mm.ours_cm)} of "
                  f"{mm.in_view} clips",
            "B4": f"{head}4: {mm.hi_right} of {mm.hi} ({pct(share(mm.hi_right, mm.hi))})"}


def synthetic_checks(model: detector.Model, s: Scored, world: str = "verdict",
                     mm: Scored | None = None) -> list[Check]:
    note = mismatch_notes(mm)
    b1 = share(s.b1_ok, s.visible)
    b2 = share(s.b2_false, s.absent)
    b3 = compare.median_with_failures(s.ours_cm)
    b3_all = compare.median_with_failures(s.ours_all_cm)
    b4 = share(s.hi_right, s.hi)
    scale = float(np.median(s.scale)) if s.scale else math.nan
    bpx = float(np.median(s.ball_px)) if s.ball_px else math.nan
    found = sum(math.isfinite(v) for v in s.ours_cm)
    rel = reliability(s)
    checks = [
        Check("B1", f"held-out visible frames with a find within {B1_PX:g} px of the ball",
              f"{s.b1_ok} of {s.visible} ({pct(b1)}); {easy_note(s)}{note['B1']}",
              f"at least {100 * B1_SHARE:g}%", PASS if b1 >= B1_SHARE else FAIL,
              marginal=near_min(b1, B1_SHARE) if b1 >= B1_SHARE else False, margin_rule=MARGIN_MIN_TEXT,
              numbers={"ok": s.b1_ok, "visible": s.visible, "share": b1, "partial_frames_left_out": s.partial}),
        Check("B2", "held-out ball-free frames with a false find",
              f"{s.b2_false} of {s.absent} ({pct(b2, 2)}); {s.partial} PARTIAL frames are in neither B1 nor B2"
              f"{note['B2']}",
              f"below {100 * B2_SHARE:g}%", PASS if b2 < B2_SHARE else FAIL,
              marginal=near_max(b2, B2_SHARE) if b2 < B2_SHARE else False, margin_rule=MARGIN_MAX_TEXT,
              numbers={"false": s.b2_false, "absent": s.absent, "share": b2}),
        Check("B3", "median wall-impact error through wall_point.py's own link and turn fit, held-out clips whose turn "
              "is in view (a clip with no point found counts as infinite)",
              f"{cm(b3)} over {s.in_view} clips ({found} found; why not: {why_text(s.why_ours)}); scale "
              f"{scale:.3f} cm per px at the wall (ASSUMED, the synthetic camera), ball {bpx:.2f} px across; easy "
              "by construction where the turn is seen: the renderer's flight is the turn fit's own model "
              f"(a straight path at a steady speed, but for gravity){note['B3']}",
              f"at most {B3_CM:g} cm", PASS if b3 <= B3_CM else FAIL,
              marginal=near_max(b3, B3_CM) if b3 <= B3_CM else False, margin_rule=MARGIN_MAX_TEXT,
              numbers={"median_cm": b3, "clips": s.in_view, "found": found, "cm_per_px": scale, "ball_px": bpx,
                       "errors_cm": s.ours_cm}),
        Check("B3a", "the same over every held-out clip with a ball, the turn in view or not",
              f"{cm(b3_all)} over {s.ball_clips} clips; in {s.ball_clips - s.in_view} of them the ball is not in "
              "view on 3 frames each side of the impact (the player or racket hides it, or it leaves the crop)",
              "", REPORT, numbers={"median_cm": b3_all, "clips": s.ball_clips, "turn_in_view": s.in_view}),
        Check("B4", f"of finds reported at {100 * B4_CONF:g}% confidence or more, the share within {RIGHT_PX:g} px",
              f"{s.hi_right} of {s.hi} ({pct(b4)}); confidence is isotonic, fitted on separate calibration clips, "
              f"calibrated and tested in the same MOCK world{note['B4']}",
              f"at least {100 * B4_SHARE:g}%", PASS if b4 >= B4_SHARE else FAIL,
              marginal=near_min(b4, B4_SHARE) if b4 >= B4_SHARE else False, margin_rule=MARGIN_MIN_TEXT,
              numbers={"right": s.hi_right, "finds": s.hi, "share": b4}),
        Check("D1", "B1 and B2 split by whether the player and racket cross the crop in the clip",
              "; ".join(f"{k} the player: B1 {v[0]} of {v[1]} ({pct(share(v[0], v[1]))}), B2 {v[2]} of {v[3]} "
                        f"({pct(share(v[2], v[3]), 2)})" for k, v in s.by_player.items()), "", REPORT,
              numbers={k: {"b1_ok": v[0], "visible": v[1], "b2_false": v[2], "absent": v[3]}
                       for k, v in s.by_player.items()}),
        Check("R1", "reliability of reported confidence on held-out frames (finds only, confidence at least "
              f"{FIND_MIN:g})", f"{len(s.conf)} finds", "", REPORT, numbers={"bins": rel},
              lines=reliability_lines(rel)),
    ]
    return checks


def wall_point_checks(s: Scored, tag: str = "W", world: str = "verdict") -> list[Check]:
    from measure.wall_point import MAX_PER_FRAME

    w1 = share(s.wp_visible_ok, s.visible)
    w1b = share(s.wp_absent_any, s.absent)
    w2 = compare.median_with_failures(s.wp_cm)
    both = [(a, b) for a, b in zip(s.ours_cm, s.wp_cm) if math.isfinite(a) and math.isfinite(b)]
    better = sum(a < b for a, b in both)
    diff = float(np.median([a - b for a, b in both])) if both else math.nan
    ours = compare.median_with_failures(s.ours_cm)
    n_ours, n_wp = sum(math.isfinite(v) for v in s.ours_cm), sum(math.isfinite(v) for v in s.wp_cm)
    unlike = (f"not like for like (said after the review): the like-for-like result is row {tag}2, through the same "
              f"turn fit: wall_point.py {cm(w2)} with a point found on {n_wp} of {len(s.wp_cm)} clips, the learned "
              f"finder {cm(ours)} with {n_ours} of {len(s.ours_cm)}; per frame, the learned finder's answer is one "
              "calibrated pick that also looks at frames +-1, +-2 and +-4, while the darkest candidate is a "
              "one-frame pick by darkness and is not wall_point.py's answer (its answer is the turn of a track); "
              f"the ball-free share counts any of up to {MAX_PER_FRAME} candidates against one thresholded find")
    note = ("a REPORT, not a verdict on wall_point.py: it was tuned on real footage, so MOCK frames may favour or "
            "disfavour either detector")
    return [
        Check(f"{tag}1", f"wall_point.py's detector on the same {world} frames: its darkest candidate within "
              f"{RIGHT_PX:g} px on visible frames, and ball-free frames with any candidate",
              f"{s.wp_visible_ok} of {s.visible} ({pct(w1)}); {s.wp_absent_any} of {s.absent} ({pct(w1b)}) "
              f"ball-free frames have a candidate; {unlike}; {note}", "", REPORT,
              numbers={"darkest_within": w1, "absent_with_candidate": w1b}),
        Check(f"{tag}2", f"wall_point.py's impact error through the same turn fit, the same {world} clips whose "
              "turn is in view", f"{cm(w2)} over {len(s.wp_cm)} clips "
              f"({sum(math.isfinite(v) for v in s.wp_cm)} found; why not: {why_text(s.why_wp)}); where both found "
              f"a point ({len(both)} clips) the learned finder was nearer in {better}, median difference "
              f"(learned minus wall_point) {diff:.2f} cm; {note}", "", REPORT,
              numbers={"median_cm": w2, "errors_cm": s.wp_cm, "both_found": len(both), "learned_nearer": better,
                       "median_difference_cm": diff}),
    ]


def mismatch_checks(s: Scored) -> list[Check]:
    m1, m2 = share(s.b1_ok, s.visible), share(s.b2_false, s.absent)
    m3, m4 = compare.median_with_failures(s.ours_cm), share(s.hi_right, s.hi)
    pre = ("the mismatch world (render.MISMATCH: fixed in code before any validate-seed result; also scored on "
           "development seeds while building), the model trained on the verdict world: ")
    return [
        Check("M1", pre + "B1's reading", f"{s.b1_ok} of {s.visible} ({pct(m1)})", "", REPORT,
              numbers={"share": m1}),
        Check("M2", pre + "B2's reading", f"{s.b2_false} of {s.absent} ({pct(m2, 2)})", "", REPORT,
              numbers={"share": m2}),
        Check("M3", pre + "B3's reading", f"{cm(m3)} over {s.in_view} clips "
              f"({sum(math.isfinite(v) for v in s.ours_cm)} found)", "", REPORT, numbers={"median_cm": m3}),
        Check("M4", pre + "B4's reading", f"{s.hi_right} of {s.hi} ({pct(m4)})", "", REPORT,
              numbers={"share": m4}),
    ]


def package_model_files() -> list[str]:
    here = Path(__file__).resolve().parent
    return sorted(str(p.relative_to(here)) for p in here.rglob("*") if p.suffix.lower() in MODEL_FILES)


def b5_check(sizes: Sizes = TEST_SIZES) -> Check:
    """The tests' own pipeline, timed here, and no model file in the package folder."""
    t0 = time.perf_counter()
    seeds = seed_set(0, base=TEST_BASE)
    model = detector.train(clips(VERDICT, seeds, "train", sizes.train), clips(VERDICT, seeds, "calibrate",
                           sizes.calibrate), seeds.model)
    score(model, clips(VERDICT, seeds, "test", sizes.test))
    seconds = time.perf_counter() - t0
    files = package_model_files()
    ok = seconds < B5_SECONDS and not files
    return Check("B5", "the tests' main pipeline (render, train, calibrate, score with wall_point.py beside it, at "
                 f"the tests' sizes {sizes.train}/{sizes.calibrate}/{sizes.test} clips) on one thread, and no model "
                 "file in the package folder", f"{seconds:.1f} s; model files: {', '.join(files) or 'none'}; a lower "
                 "bound on the tests' own time (said after the review): pytest also runs the court-path tests and "
                 "the rest, and prints its own time, which docs/frontier/BALLTRACK.md quotes; validate does not run "
                 "pytest", f"under {B5_SECONDS:g} s and no model file",
                 PASS if ok else FAIL, label=TIMING, marginal=near_max(seconds, B5_SECONDS) if ok else False,
                 margin_rule=MARGIN_MAX_TEXT,
                 numbers={"seconds": seconds, "model_files": files})


# ---- the table -----------------------------------------------------------------------------------------------

def summary(checks: list[Check]) -> str:
    count = {k: sum(c.status == k for c in checks) for k in (PASS, FAIL, REPORT, NOT_RUN)}
    words = ", ".join(f"{n} {k}" for k, n in count.items() if n or k in (PASS, FAIL))
    failed = [c.id for c in checks if c.status == FAIL]
    marginal = [c.id for c in checks if c.marginal and c.status == PASS]
    return words + (f"; FAILED: {', '.join(failed)}" if failed else "") + (
        f"; MARGINAL: {', '.join(marginal)}" if marginal else "")


def exit_code(checks: list[Check], real: bool) -> int:
    if any(c.status == FAIL for c in checks):
        return 1
    if real and any(c.status == NOT_RUN for c in checks):
        return 3
    return 0


def as_report(checks: list[Check], mode: str, label: str | None, seconds: float, code: int,
              extra: dict[str, Any]) -> dict[str, Any]:
    return {"command": f"validate --{mode}", "mode": mode, "label": label, "report_only": REPORT_ONLY,
            "seconds": round(seconds, 1), "exit_code": code, "summary": summary(checks),
            "failed": [c.id for c in checks if c.status == FAIL],
            "marginal": [c.id for c in checks if c.marginal and c.status == PASS],
            "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "status": c.status,
                        "label": c.label, "marginal": c.marginal, "numbers": c.numbers, "lines": list(c.lines)}
                       for c in checks], **extra}


def json_path(args: argparse.Namespace) -> Path | None:
    """The --json path, checked by the write guard before the run, so a long run never ends in a refused path."""
    if args.json is None:
        return None
    name = (f"validate_synthetic_seed{args.seed_set}" if args.synthetic else "validate_real")
    path = Path(args.json) if args.json else REPORT_DIR / f"{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    return check_json_path(path)


def _write(args: argparse.Namespace, report: dict[str, Any]) -> None:
    path = getattr(args, "json_path", None)
    if path is None:
        return
    print(f"table written to {write_json(path, report)}")


def run_synthetic(seeds: Seeds, sizes: Sizes = VALIDATE_SIZES, b5: bool = True,
                  out: Callable[[Check], None] | None = None) -> tuple[list[Check], dict[str, Any]]:
    """Every synthetic check, in order. out is called with each check as it is done."""
    def add(*cs: Check) -> None:
        for c in cs:
            checks.append(c)
            if out is not None:
                out(c)

    checks: list[Check] = []
    train = clips(VERDICT, seeds, "train", sizes.train)
    cal = clips(VERDICT, seeds, "calibrate", sizes.calibrate)
    model = detector.train(train, cal, seeds.model)
    test = clips(VERDICT, seeds, "test", sizes.test)
    s = score(model, test)
    mm = score(model, clips(MISMATCH, seeds, "mismatch", sizes.mismatch))
    add(*synthetic_checks(model, s, mm=mm))
    add(*wall_point_checks(s, "W", "verdict"))
    add(*mismatch_checks(mm))
    add(*wall_point_checks(mm, "V", "mismatch"))
    if b5:
        add(b5_check())
    info = {"train_spots": model.n_train_spots, "train_ball_spots": model.n_pos,
            "calibration_frames": model.info.get("calibration_frames"),
            "test_clips": len(test), "test_ball_clips": s.ball_clips}
    return checks, info


def synthetic_main(args: argparse.Namespace) -> int:
    import cv2

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    seeds = seed_set(args.seed_set)
    sz = VALIDATE_SIZES
    tag = " (the verdict seeds)" if seeds.k == 0 else " (fresh seeds)"
    say(f"balltrack.validate --synthetic: every number is MOCK (simulated clips from render.py); seed set {seeds.k}"
        f"{tag}; clips split by clip before any result: {sz.train} train, {sz.calibrate} calibrate, {sz.test} test "
        f"(verdict world), {sz.mismatch} mismatch-world test clips; frames are a {CROP_W} x {CROP_H} px crop of a "
        "1080p frame around the wall region where the ball strikes, 41 frames a clip (20 either side of the "
        "wall sound's frame, as wall_point.py reads); report only")
    say("one seed set is not the verdict: run --seed-set 1 as well; docs/frontier/BALLTRACK.md reports both. Seeds: "
        f"set {seeds.k} of base {seeds.base}; development used base {DEV_BASE} only and the tests use base "
        f"{TEST_BASE}, so no clip is shared between them")
    say(planted_text(VERDICT))
    say(planted_text(MISMATCH))
    say(settings_text())
    say("id   status  [label] what: value   bar")

    def show(c: Check) -> None:
        for ln in c.text():
            print(ln, flush=True)

    checks, info = run_synthetic(seeds, sz, out=show)
    code = exit_code(checks, real=False)
    seconds = time.perf_counter() - t0
    say(f"model: {info['train_spots']} training spots ({info['train_ball_spots']} ball), "
        f"{info['calibration_frames']} calibration frames; trained again on every run, never saved")
    print(f"{summary(checks)} in {seconds:.0f} s; exit {code}")
    _write(args, as_report(checks, "synthetic", MOCK, seconds, code,
                     {"seed_set": seeds.k, "seed_base": seeds.base, "sizes": sz.__dict__, "info": info,
                      "assumed": {"label": ASSUMED, "verdict": VERDICT.numbers(), "mismatch": MISMATCH.numbers()}}))
    return code


# ---- the court test ----------------------------------------------------------------------------------------------

def folds(windows: list[Any]) -> list[int]:
    """Each window's fold: clips sorted by session and name, clip i in fold i % REAL_FOLDS. Fixed before scoring."""
    keys = sorted({(w.session, w.clip.lower()) for w in windows})
    fold_of = {k: i % REAL_FOLDS for i, k in enumerate(keys)}
    return [fold_of[(w.session, w.clip.lower())] for w in windows]


def real_check(names: list[str], raw_root: Path | None = None, processed_root: Path | None = None,
               media: Any = None, sizes: Sizes = VALIDATE_SIZES, min_frames: int = REAL_MIN_FRAMES,
               seeds: Seeds | None = None,
               base: tuple[np.ndarray, np.ndarray, list[Any]] | None = None) -> tuple[Check, dict[str, Any]]:
    """The pre-registered court test on the sessions' hand clicks, or NOT RUN with why.

    base: the MOCK training rows (X, y) and calibration spots, already worked out (the tests pass the rows of
    their own session-trained clips to save time); validate never passes it, so it renders and works them out from
    `sizes` and `seeds`."""
    from measure.wall_point import candidates

    what = (f"court test: the learned finder (PREDICTED on real frames) within {RIGHT_PX:g} px of the hand click "
            "on held-out clips' clicked frames, beside wall_point.py's darkest candidate on the same frames")
    bar = (f"at least {100 * REAL_SHARE:g}% and at least wall_point.py's share, on at least {min_frames} compared "
           "frames")
    if not names:
        return Check("C1", what, "NOT RUN: no data session with a fixes.jsonl in data/processed/sessions; 0 of 0 "
                     "clicked frames compared", bar, NOT_RUN, label=NO_NUMBERS), {"sessions": []}
    g = gather(names, raw_root, processed_root, media)
    m = g.clicks
    extra: dict[str, Any] = {"sessions": g.sessions, "clicks_in_force": m, "skipped": g.skipped,
                             "loaded": len(g.windows)}
    skipped = "; ".join(f"{k} {v}" for k, v in g.skipped.items()) or "none"
    if len(g.windows) < min_frames:
        return Check("C1", what, f"NOT RUN: 0 of {m} clicked frames compared ({len(g.windows)} could be read, "
                     f"{min_frames} needed; not read: {skipped}). Nothing was compared", bar, NOT_RUN,
                     label=HAND_CLICKS), extra
    seeds = seeds or seed_set(0)
    if base is None:
        X0, y0 = detector.training_rows(clips(VERDICT, seeds, "train", sizes.train))
        cal = detector.calibration_spots(clips(VERDICT, seeds, "calibrate", sizes.calibrate))
    else:
        X0, y0, cal = base
    fold = folds(g.windows)
    wins = [features.prepare(w.frames, w.ball_px) for w in g.windows]
    spots = [features.find_spots(win) for win in wins]
    ours_ok = wp_ok = compared = 0
    per: list[dict[str, Any]] = []
    fold_info: list[dict[str, Any]] = []
    for f in range(REAL_FOLDS):
        test = [i for i, fw in enumerate(fold) if fw == f]
        if not test:
            fold_info.append({"fold": f, "held_out_frames": 0, "held_out_clips": [], "trained_on_clips": [],
                              "trained_on_hit_ids": [], "real_rows": 0, "real_ball_rows": 0,
                              "mock_rows": int(y0.size), "mock_ball_rows": int(y0.sum())})
            continue
        train_idx = [i for i, fw in enumerate(fold) if fw != f]
        rows = [detector.click_rows(spots[i], g.windows[i].k, g.windows[i].click) for i in train_idx]
        X = np.concatenate([X0] + [r[0] for r in rows])
        y = np.concatenate([y0] + [r[1] for r in rows])
        real_y = np.concatenate([np.zeros(0, int)] + [r[1] for r in rows])
        fold_info.append({"fold": f, "held_out_frames": len(test),
                          "held_out_clips": sorted({f"{g.windows[i].session}/{g.windows[i].clip}" for i in test}),
                          "trained_on_clips": sorted({f"{g.windows[i].session}/{g.windows[i].clip}"
                                                      for i in train_idx}),
                          "trained_on_hit_ids": [g.windows[i].hit_id for i in train_idx],
                          "real_rows": int(real_y.size), "real_ball_rows": int(real_y.sum()),
                          "mock_rows": int(y0.size), "mock_ball_rows": int(y0.sum())})
        model = detector.calibrate(detector.fit_rows(X, y, seeds.model), cal)
        for i in test:
            w = g.windows[i]
            fr = detector.detect_spots(model, wins[i], spots[i])
            cands, _ = candidates(w.frames, w.times, w.mask, w.ball_px)
            a = bool(fr.found[w.k]) and float(np.hypot(*(fr.xy[w.k] - w.click))) <= RIGHT_PX
            top = cands[w.k][0] if cands[w.k] else None
            b = top is not None and float(math.hypot(top.x - w.click[0], top.y - w.click[1])) <= RIGHT_PX
            compared += 1
            ours_ok += int(a)
            wp_ok += int(b)
            per.append({"session": w.session, "clip": w.clip, "hit_id": w.hit_id, "fold": f, "learned_within": a,
                        "wall_point_within": b, "confidence": float(fr.conf[w.k])})
    so, sw = share(ours_ok, compared), share(wp_ok, compared)
    io_, iw = wilson(ours_ok, compared), wilson(wp_ok, compared)
    numbers = {"compared": compared, "clicks_in_force": m, "learned_within": ours_ok, "wall_point_within": wp_ok,
               "learned_share": so, "wall_point_share": sw, "learned_interval_95": list(io_),
               "wall_point_interval_95": list(iw), "folds": fold_info, "per_frame": per}
    lines = tuple(fold_line(fi) for fi in fold_info)
    if compared < min_frames:
        return Check("C1", what, f"NOT RUN: {compared} of {m} clicked frames compared, {min_frames} needed; "
                     "nothing is concluded", bar, NOT_RUN, label=HAND_CLICKS,
                     numbers={"not_a_result": numbers}, lines=lines), extra
    ok = so >= REAL_SHARE and so >= sw
    value = (f"{compared} of {m} clicked frames compared (not read: {skipped}); learned finder within "
             f"{RIGHT_PX:g} px of the hand click on {ours_ok} ({pct(so)}), wall_point.py's darkest candidate on "
             f"{wp_ok} ({pct(sw)}); 95% intervals (Wilson, added after the review): learned {pct(io_[0])} to "
             f"{pct(io_[1])}, wall_point.py {pct(iw[0])} to {pct(iw[1])}; hand clicks are labels, not MEASURED ball "
             "positions; one player, report only")
    return Check("C1", what, value, bar, PASS if ok else FAIL, label=PREDICTED, numbers=numbers,
                 lines=lines), extra


def fold_line(fi: dict[str, Any]) -> str:
    """One fold's training, printed under C1 (added after the review)."""
    head = f"    fold {fi['fold']} (added after the review): "
    if not fi["held_out_frames"]:
        return head + "holds no clip with hand clicks, so it is not scored"
    tot = fi["mock_rows"] + fi["real_rows"]
    held = (f"{fi['held_out_frames']} clicked frames of {len(fi['held_out_clips'])} clips held out; trained on "
            f"{fi['mock_rows']} MOCK rows ({fi['mock_ball_rows']} ball)")
    if not fi["real_rows"]:
        return (head + held + " and zero hand-click rows: no other clip has hand clicks, so this fold tests the "
                "MOCK-trained finder only; calibrated on MOCK clips only")
    return (head + held + f" and {fi['real_rows']} rows ({fi['real_ball_rows']} ball) from the hand clicks of "
            f"{len(fi['trained_on_clips'])} other clips ({len(fi['trained_on_hit_ids'])} clicked frames), "
            f"{pct(share(fi['real_rows'], tot), 2)} of the training rows, with no extra weight; calibrated on MOCK "
            "clips only")


def real_main(args: argparse.Namespace) -> int:
    import cv2

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    names = [args.session] if args.session else data_sessions()
    say("balltrack.validate --real: the pre-registered court test (docs/frontier/BALLTRACK.md, section 4) on hand "
        "clicks of data sessions, read only; the finders' outputs on real frames are PREDICTED; hand clicks are "
        "labels; report only")
    check, extra = real_check(names)
    for ln in check.text():
        print(ln)
    code = exit_code([check], real=True)
    seconds = time.perf_counter() - t0
    print(f"{summary([check])} in {seconds:.0f} s; exit {code}")
    top = None if check.label == NO_NUMBERS else check.label
    _write(args, as_report([check], "real", top, seconds, code,
                           {"minimum_frames": REAL_MIN_FRAMES, "share_bar": REAL_SHARE, **extra}))
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m balltrack.validate", description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the pre-registered court test on hand clicks")
    ap.add_argument("--seed-set", type=int, default=None,
                    help="--synthetic: 0 (the default) is the verdict seeds; 1 and up re-run on fresh seeds")
    ap.add_argument("--session", help="--real: one data session (default: every data session with a fixes.jsonl)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"also write the table as JSON (default folder {REPORT_DIR})")
    args = ap.parse_args(argv)
    try:
        if args.real and args.seed_set is not None:
            raise ValidateError("--seed-set is for --synthetic only")
        if args.synthetic and args.session:
            raise ValidateError("--session is for --real only")
        if args.synthetic and args.seed_set is None:
            args.seed_set = 0
        args.json_path = json_path(args)
        return real_main(args) if args.real else synthetic_main(args)
    except (ValueError, OSError) as exc:  # InputError, ValidateError, SessionError, FrameError and the rest
        print(f"balltrack.validate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


__all__ = ["Check", "NOT_RUN", "REAL_FOLDS", "REAL_MIN_FRAMES", "REAL_SHARE", "Scored", "Seeds", "ValidateError",
           "b5_check", "exit_code", "fold_line", "folds", "json_path", "main", "mismatch_checks", "mismatch_notes",
           "package_model_files", "real_check", "run_synthetic", "score", "seed_set", "summary", "synthetic_checks",
           "wall_point_checks", "wilson"]

if __name__ == "__main__":
    raise SystemExit(main())
