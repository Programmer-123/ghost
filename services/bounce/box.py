"""python -m bounce.box: count IN / OUT against the coach's taped floor box from one clip (REPORT only). Owner: aryan.

    python -m bounce.box count --clip <video> --box box.yaml --out <new folder>
    python -m bounce.box mock --world tidy --seed 7001 --out <new folder>      (a MOCK set, end to end)
    python -m bounce.box click --clip <video> --out box.yaml [--frame N]       (the box page, local only)
    python -m bounce.box review --count <folder> --out review.json             (the blind review page, local only)
    python -m bounce.box score --count <folder> --review review.json [--hand N]
    python -m bounce.box pixels --clip <video> --hits <hits table> --out <new folder>   (DIAGNOSTIC, see below)

count (docs/frontier/BOXCOUNT.md): the box file's 4 corners give the floor map (boxmap.py: an exact homography, the
side wall's floor edge as its check); the clip's sound gives every ball's front-wall moment (boxwall.py); from each
wall moment bounce's finder (finder.py, unchanged) finds the first floor bounce's pixel with its uncertainty; the
pixel goes through the box's own map and the call is IN, OUT, UNSURE (the 2 SD region crosses an edge) or NOT SEEN
(with the finder's why) (boxcall.py). It writes count.json and count.txt: one row per ball and the set's line
"IN n of N (u too close to call, s not seen)". Labels: MOCK for a MOCK box or --mock; MEASURED only for a real clip
with corners hand-clicked by a named person; otherwise PREDICTED. report_only is always true: nothing in coach,
measure, model or the trial code reads it, and it never writes docs/showcase/results.json.

Refusals, each with its reason: a corner missing or out of the frame, a box map failing its own checks (the side
wall's floor edge, the service box's back line, a pinhole fit), a clip whose frame size is not the still's, a frame
rate below 60, no sound or slowed sound, an --out that already holds outputs, or one inside a raw, trials or session
folder or docs/showcase.

pixels (DIAGNOSTIC, never MEASURED, in no bar): the finder's kink pixel and time per hit of a hit table, with no box
and no metres, for checking the finder by eye on real footage that has no taped box (BOXCOUNT.md, "A first look").
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from bounce import boxcall, boxmap, boxwall
from bounce import io as bio
from bounce.boxfile import BoxFile, read_box
from bounce.finder import HitIn, measure_clip

OUTPUTS = ("count.json", "count.txt")
MIN_FPS = 59.0  # "frame rate below 60" (BOXCOUNT_BARS.md G1): a 59.94 fps clip is a 60 fps clip
REVIEW_AFTER_S = 1.0  # a ball with no bounce: the review page shows its wall moment to this long after


class CountError(ValueError):
    """A refusal of the count, with its reason."""


def check_out(out: str | Path, clip: Path) -> Path:
    try:
        out_dir = bio.check_out(out, clip.parent if "sessions" in [p.lower() for p in clip.resolve().parts] else None)
    except bio.BounceIOError as exc:
        raise CountError(str(exc)) from exc
    clash = [out_dir / n for n in OUTPUTS if (out_dir / n).exists()]
    if clash:
        raise CountError(f"{out_dir} already holds {', '.join(q.name for q in clash)}: the count never overwrites, "
                         "give a new --out")
    return out_dir


def check_fps(fps: float) -> None:
    if not math.isfinite(fps) or fps < MIN_FPS:
        raise CountError(f"the clip is {fps:.2f} fps: the count needs 60 fps or more (Slo-mo 240 fps is best)")


def phone_of(box: BoxFile, bm: boxmap.BoxMap) -> tuple[tuple[float, float, float], str]:
    """(from the forehand wall, from the front wall, height) of the lens: the box file's tape measure, else the
    corner camera's."""
    if box.phone:
        p = box.phone
        return (p["from_forehand_wall_m"], p["from_front_wall_m"], p["height_m"]), "box.yaml phone (tape measure)"
    C = bm.cam.C
    return (box.plan.from_forehand(float(C[0])), float(C[2]), float(C[1])), "the corner camera"


def count_balls(clip: Any, frames: Any, audio: Any, box: BoxFile, bm: boxmap.BoxMap, reader: Any
                ) -> tuple[list[boxcall.BallCall], list[boxwall.BallSound], dict[str, Any]]:
    """Every ball's call in one clip (module doc). frames: a frame clock (t, fps); audio: the clip's sound."""
    plan = bm.plan
    phone, phone_basis = phone_of(box, bm)
    fh_t, h_t = plan.from_forehand(float(plan.wall_target_court()[0])), float(plan.wall_target_court()[1])
    geometry = boxwall.geometry_for(phone, plan.hand, box.hitting_spot, (fh_t, h_t), box.feed)
    wm = boxwall.wall_moments(audio, geometry)
    heard = [s for s in wm.balls if s.t_wall_s is not None]
    hits = [HitIn(f"ball-{s.ball:03d}", s.t_wall_s, s.t_floor_s) for s in heard]
    found, finfo = (measure_clip(clip, frames, hits, bm.floor_map(), reader, hand=plan.hand,
                                 wall_xyz=plan.wall_target_court()) if hits else ([], {}))
    by_ball = {s.ball: b for s, b in zip(heard, found)}
    calls: list[boxcall.BallCall] = []
    for s in wm.balls:
        b = by_ball.get(s.ball)
        if b is None:
            calls.append(boxcall.BallCall(s.ball, f"ball-{s.ball:03d}", None, "NOT SEEN", s.why))
        else:
            calls.append(boxcall.judge(s.ball, s.t_wall_s, b, bm))
    info = {"wall_moments": {"method": "the clip's sound (boxwall.py): one racket sound and its front wall sound per "
                                       "ball, loudest pair first", "phone_from": phone_basis,
                             "phone_fh_front_h_m": [round(float(v), 3) for v in phone], **wm.info,
                             "onsets": wm.n_onsets},
            "finder": {k: v for k, v in finfo.items() if k != "noise_grey"},
            "sounds": [s.row() for s in wm.balls]}
    return calls, wm.balls, info


def review_window(c: boxcall.BallCall, s: boxwall.BallSound) -> tuple[float, float]:
    """The times the review page shows for a ball: round its bounce, else from its wall (or racket) sound on."""
    if c.t_bounce_s is not None:
        return float(c.t_bounce_s) - 0.15, float(c.t_bounce_s) + 0.15
    t0 = s.t_wall_s if s.t_wall_s is not None else (s.t_racket_s or 0.0)
    return float(t0), float(t0) + REVIEW_AFTER_S


def report_for(label: str, why_label: str, clip_name: str, clip_path: str, box: BoxFile, bm: boxmap.BoxMap,
               calls: list[boxcall.BallCall], sounds: list[boxwall.BallSound], info: dict[str, Any],
               frames: Any) -> dict[str, Any]:
    line = boxcall.set_line(calls)
    rows = []
    for c, s in zip(calls, sounds):
        r = c.row()
        r["label"] = label
        r["review_window_s"] = [round(v, 4) for v in review_window(c, s)]
        rows.append(r)
    return {
        "report_only": True, "label": label, "why_label": why_label, "what": "In/Out against the coach's taped "
        "floor box: the first floor bounce after the front wall, per ball; tape counts IN",
        "label_rule": "MOCK for a MOCK box or --mock; MEASURED only for a real clip whose box corners were "
                      "hand-clicked by a named person; otherwise PREDICTED",
        "clip": clip_name, "clip_path": clip_path, "box": box.plan.words(), "box_file": str(box.path or ""),
        "fps": round(float(frames.fps), 3), "frame_clock": getattr(frames, "source", ""),
        "box_map": bm.describe(), "set": line, "line": line["words"],
        "calls_rule": "IN: inside and 2 sd or more from every open edge; OUT: outside and 2 sd or more from the box; "
                      "UNSURE: the 2 SD region crosses an edge; NOT SEEN: no bounce found (why given). The forehand "
                      "side wall is the box's wall side, never an edge",
        "counts": {"why_not_seen": dict(Counter(c.why.split(" (")[0] for c in calls if c.call == "NOT SEEN"))},
        **info, "balls": rows}


def format_count(rep: dict[str, Any]) -> str:
    bmd = rep["box_map"]
    cc = bmd["corner_camera"]
    wm = rep["wall_moments"]
    lines = [f"bounce box count ({rep['label']}, report_only: true) clip {rep['clip']}, {rep['fps']} fps",
             f"box: {rep['box']}",
             f"map: 4 taped corners; corner camera rms {cc['rms_px']} px, lens {cc['lens_from_forehand_wall_m']} m "
             f"from the forehand wall, {cc['lens_from_front_wall_m']} m from the front wall, {cc['lens_height_m']} m "
             f"up; side wall check: {bmd['side_wall_check']['result']}; service line check: "
             f"{bmd['service_line_check']['result']}",
             f"wall moments: {wm['pairs']} racket and wall sound pairs, {wm['lonely_loud_sounds']} racket-loud "
             f"sounds with no wall sound (NOT SEEN)",
             "", f"{rep['label']}: {rep['line']}", ""]
    for b in rep["balls"]:
        head = f"  ball {b['ball']:>3}  wall {b['t_wall_s'] if b['t_wall_s'] is not None else '-':>9}  {b['call']:<8}"
        if b["call"] == "NOT SEEN":
            lines.append(f"{head} {b['why']}")
        else:
            lines.append(f"{head} px {b['bounce_px']}  x {b['x_m']:.3f} m, z {b['z_m']:.3f} m; "
                         f"{b['edge_dist_m']:+.3f} +/- {b['edge_dist_sd_m']:.3f} m from the {b['edge']}: {b['why']}")
    return "\n".join(lines) + "\n"


def write_count(out_dir: Path, rep: dict[str, Any]) -> None:
    bio.write_json(out_dir / "count.json", rep)
    bio.write_new(out_dir / "count.txt", format_count(rep))


def count(clip: str | Path, box_path: str | Path, out: str | Path, *, mock: bool = False, reader: Any = None,
          clock_fn: Any = None, audio_fn: Any = None, size_fn: Any = None) -> dict[str, Any]:
    """The count command (module doc). reader, clock_fn, audio_fn and size_fn replace the clip's own (tests)."""
    clip_p = bio.check_read(Path(clip)).resolve()
    out_dir = check_out(out, clip_p)
    if not clip_p.is_file():
        raise CountError(f"{clip_p}: no such clip")
    box = read_box(box_path)
    label = box.label(forced_mock=mock)
    bm = boxmap.build(box)
    size = (size_fn or bio.frame_size)(clip_p)
    if tuple(size) != tuple(box.image_size):
        raise CountError(f"the clip's frames are {size[0]} x {size[1]} but the box was clicked on a "
                         f"{box.image_size[0]} x {box.image_size[1]} still: click the corners on a still of this "
                         "clip, from this phone spot")
    frames = (clock_fn or bio.frame_clock)(clip_p)
    check_fps(float(frames.fps))
    try:
        audio = (audio_fn or boxwall.load_sound)(clip_p)
    except boxwall.WallSoundError as exc:
        raise CountError(str(exc)) from exc
    calls, sounds, info = count_balls(clip_p, frames, audio, box, bm, reader or bio.reader())
    rep = report_for(label, box.why_label(label), clip_p.name, str(clip_p), box, bm, calls, sounds, info, frames)
    write_count(out_dir, rep)
    return rep


def mock(world: str, seed: int, out: str | Path, n_balls: int = 40) -> dict[str, Any]:
    """One MOCK set end to end (boxsynth): its box.yaml, sound and frames in memory, the same count, labelled
    MOCK. Also writes truth.json (the simulated calls), which the review and score commands refuse for R bars."""
    from bounce import boxsynth as bx
    from bounce.boxfile import box_text

    out_dir = check_out(out, Path(out).expanduser().resolve() / "mock-clip")
    bs = bx.make_set(int(seed), bx.WORLDS[world], bx.RECOMMENDED, n_balls=n_balls)
    bm = boxmap.build(bs.box)
    clock = bx.set_clock(bs)
    calls, sounds, info = count_balls(None, clock, bx.set_audio(bs), bs.box, bm,
                                      bx.set_reader(bx.Renderer(bs), clock))
    rep = report_for("MOCK", bs.box.why_label("MOCK"), bs.box.clip, "", bs.box, bm, calls, sounds, info, clock)
    rep["mock_world"] = {"world": world, "seed": int(seed), "setup": bs.setup.words()}
    write_count(out_dir, rep)
    bio.write_new(out_dir / "box.yaml", box_text(bs.box, "MOCK: made by bounce.boxsynth"))
    truth = [{"ball": b.k + 1, "truth_in": b.truth_in, "edge_m": round(b.truth_edge_m, 4), "kind": b.flight.kind}
             for b in bs.balls]
    bio.write_json(out_dir / "truth.json", {"label": "MOCK", "report_only": True, "balls": truth})
    return rep


# ---- pixels: the DIAGNOSTIC ------------------------------------------------------------------------------------------


def pixels(clip: str | Path, hits_path: str | Path, out: str | Path, *, fov: float = 70.0,
           phone: tuple[float, float, float] | None = None, aim_at: tuple[float, float] | None = None,
           hand: str = "right", reader: Any = None, clock_fn: Any = None) -> dict[str, Any]:
    """The finder's kink pixel and time per hit (module doc). The camera is ASSUMED (phone position from the
    arguments, aimed at aim_at on the floor, fov across): only the finder's window plan and its expected ball size
    use it. Its metres are thrown away; the label is DIAGNOSTIC."""
    from bounce import floor as fl
    from bounce.camera import Camera, focal_from_fov, look_at

    clip_p = bio.check_read(Path(clip)).resolve()
    out_dir = check_out(out, clip_p)
    rows = bio.read_hits(Path(hits_path))
    mine = [r for r in rows if str(r.get("clip")) in (clip_p.name, clip_p.stem)] or rows
    w, h = bio.frame_size(clip_p)
    fh, front, height = phone or (1.0, 8.2, 1.3)
    tx, tz = aim_at or (3.2, 4.0)
    xc = 6.4 - fh if hand == "right" else fh
    C = np.array([xc, height, front])
    R = look_at(C, np.array([6.4 - tx if hand == "right" else tx, 0.0, tz]))
    cam = Camera(focal_from_fov(w, h, fov), (w - 1) / 2.0, (h - 1) / 2.0, R, C, w, h)
    fm = fl.FloorMap(cam, np.eye(7) * 1e-6, "ASSUMED camera (pixels diagnostic)", "PREDICTED",
                     "an assumed camera: no floor map, no metres", 0, float("nan"), {})
    frames = (clock_fn or bio.frame_clock)(clip_p)
    hits = [HitIn(str(r.get("hit_id")), None if r.get("t_wall_s") is None else float(r["t_wall_s"]), None)
            for r in mine]
    found, info = measure_clip(clip_p, frames, hits, fm, reader or bio.reader(), hand=hand)
    out_rows = [{"hit_id": b.hit_id, "found": b.found, "why": b.why, "frame": b.frame, "t_bounce_s": b.t_bounce_s,
                 "kink_px": b.px, "kink_f": b.kink_f, "rms_px": b.rms_px, "n_before": b.n_before,
                 "n_after": b.n_after} for b in found]
    rep = {"label": "DIAGNOSTIC", "report_only": True,
           "what": "the finder's kink pixel and time per hit; no floor map, no box, no metres: check each by eye "
                   "against the frames. Never MEASURED, in no bar",
           "camera": {"ASSUMED": True, "phone_fh_front_h_m": [fh, front, height], "aim_fh_front_m": [tx, tz],
                      "hfov_deg": fov},
           "clip": clip_p.name, "fps": round(float(frames.fps), 3), "hits": len(hits),
           "found": sum(b.found for b in found),
           "why_not": dict(Counter(b.why.split(" (")[0] for b in found if not b.found)),
           "finder": {k: v for k, v in info.items() if k != "noise_grey"}, "rows": out_rows}
    bio.write_json(out_dir / "pixels.json", rep)
    lines = [f"bounce box pixels (DIAGNOSTIC, report_only: true, no metres) clip {clip_p.name}",
             f"found a kink for {rep['found']} of {rep['hits']} hits; not found: {rep['why_not']}", ""]
    for r in out_rows:
        lines.append(f"  {r['hit_id']}: frame {r['frame']}, t {r['t_bounce_s']} s, px {r['kink_px']}, "
                     f"F {r['kink_f']}" if r["found"] else f"  {r['hit_id']}: not found: {r['why']}")
    bio.write_new(out_dir / "pixels.txt", "\n".join(lines) + "\n")
    return rep


# ---- the command line ------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bounce.box", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="count IN / OUT on one clip")
    c.add_argument("--clip", required=True)
    c.add_argument("--box", required=True, help="box.yaml (the 4 tape corners clicked on a still of this clip)")
    c.add_argument("--out", required=True, help="a new folder for count.json and count.txt")
    c.add_argument("--mock", action="store_true", help="label the count MOCK")
    m = sub.add_parser("mock", help="one MOCK set end to end (labelled MOCK)")
    m.add_argument("--world", choices=("tidy", "messy"), default="tidy")
    m.add_argument("--seed", type=int, default=7001)
    m.add_argument("--balls", type=int, default=40)
    m.add_argument("--out", required=True)
    k = sub.add_parser("click", help="the corner page: click the 4 tape corners on a still (127.0.0.1 only)")
    k.add_argument("--clip", required=True)
    k.add_argument("--out", required=True, help="the new box.yaml")
    k.add_argument("--frame", type=int, default=None)
    k.add_argument("--size", default="standard", choices=("small", "standard", "big"))
    k.add_argument("--hand", default="right", choices=("right", "left"))
    k.add_argument("--port", type=int, default=8771)
    k.add_argument("--lens", default="1x", choices=("1x", "0.5x"), help="the lens the clip was filmed on")
    r = sub.add_parser("review", help="the blind review page (127.0.0.1 only)")
    r.add_argument("--count", required=True, help="a count folder (count.json)")
    r.add_argument("--out", required=True, help="the new review file")
    r.add_argument("--reviewer", default="")
    r.add_argument("--port", type=int, default=8772)
    s = sub.add_parser("score", help="the R bars from a count and a blind review")
    s.add_argument("--count", required=True, action="append", help="a count folder (give one per set)")
    s.add_argument("--review", required=True, action="append", help="its review file (same order)")
    s.add_argument("--hand", action="append", type=int, help="the live hand count of IN for each set (R4)")
    p = sub.add_parser("pixels", help="DIAGNOSTIC: the finder's kink pixels on a clip with no box (no metres)")
    p.add_argument("--clip", required=True)
    p.add_argument("--hits", required=True, help="hits.parquet (or .csv / .json) with hit_id, clip, t_wall_s")
    p.add_argument("--out", required=True)
    p.add_argument("--phone", nargs=3, type=float, metavar=("FH", "FRONT", "H"),
                   help="phone position, m (default 1.0 8.2 1.3: the 11 Dec back spot)")
    p.add_argument("--aim", nargs=2, type=float, metavar=("FH", "FRONT"), help="floor point aimed at (ASSUMED)")
    p.add_argument("--fov", type=float, default=70.0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "count":
            rep = count(a.clip, a.box, a.out, mock=a.mock)
            print(f"{rep['label']}: {rep['line']} (report_only)")
        elif a.cmd == "mock":
            rep = mock(a.world, a.seed, a.out, a.balls)
            print(f"MOCK: {rep['line']} (report_only)")
        elif a.cmd == "click":
            from bounce.boxpage import serve_click

            serve_click(a.clip, a.out, frame=a.frame, size=a.size, hand=a.hand, port=a.port, lens=a.lens)
        elif a.cmd == "review":
            from bounce.boxpage import serve_review

            serve_review(a.count, a.out, reviewer=a.reviewer, port=a.port)
        elif a.cmd == "score":
            from bounce.boxscore import score_text

            print(score_text(a.count, a.review, a.hand))
        elif a.cmd == "pixels":
            rep = pixels(a.clip, a.hits, a.out, fov=a.fov, phone=tuple(a.phone) if a.phone else None,
                         aim_at=tuple(a.aim) if a.aim else None)
            print(f"DIAGNOSTIC: found a kink for {rep['found']} of {rep['hits']} hits (no metres)")
    except (ValueError, OSError) as exc:  # every refusal here (CountError, BoxError, the pages', the scorer's)
        print(f"bounce box: refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
