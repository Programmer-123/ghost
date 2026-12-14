"""The command line: each hit's first floor bounce for one session, written to --out. Owner: aryan.

    python -m bounce --session <folder> [--hits <hits.parquet>] --out <dir> [--sheet]
                     [--spot A] [--floor-file <yaml>] [--autocal <suggested.json>] [--fov DEG] [--no-sound]

The floor map comes from pilot_eye.yaml's floor_px for the phone spot, or a clicks file (--floor-file, same
block), or an autocal report (--autocal, PREDICTED). Labels: MOCK for a mock session (the repo's rule: --mock,
session.yaml mock: true, a build summary.json labelled MOCK or holding a mock recording), MEASURED only for a real
recording with a clicked floor map from the session (4 or more floor points, and a floor_px block whose source and
clicked_by name no machine), else PREDICTED. Every output says report_only: true. Writes bounces.json, report.txt
and with --sheet contact sheets, all in --out; an --out that already holds any of them is refused before any work.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from bounce import floor as fl
from bounce import io as bio
from bounce.finder import Bounce, HitIn, measure_clip

ORANGE = (61, 138, 255)  # #FF8A3D in BGR: what the player did
WHITE = (255, 255, 255)


def floor_map(folder: Path, raw: dict[str, Any], spot: str, size: tuple[int, int], *, floor_file: Path | None,
              autocal: Path | None, fov: float | None) -> fl.FloorMap:
    hand = str(raw.get("hand", "right")).lower()
    if autocal is not None:
        return fl.from_autocal(bio.read_json(autocal), hand, *size)
    phone = raw.get("phone") or {}
    start = None
    try:
        fh = float(phone["from_forehand_wall_m"])
        start = np.array([6.4 - fh if hand == "right" else fh, float(phone["height_m"]),
                          float(phone["from_front_wall_m"])])
    except (KeyError, TypeError, ValueError):
        pass
    if floor_file is not None:
        data = bio.read_yaml(floor_file)
        block = bio.floor_block(data, spot) if bio.FLOOR_KEY in data else data
        if block is None:
            raise fl.FloorMapError(f"{floor_file}: no floor_px block for spot {spot}")
        pts, lines = fl.parse_clicks(block)
        return fl.solve_clicks(pts, lines, *size, fov_deg=fov, start_c=start, from_session=False,
                               basis=f"clicks from {floor_file.name} (outside the session): PREDICTED",
                               prov=fl.provenance(block))
    block = bio.floor_block(bio.read_eye(folder), spot)
    if block is None:
        raise fl.FloorMapError(f"no floor map: pilot_eye.yaml has no floor_px for spot {spot}. Click floor points "
                               "(docs/frontier/BOUNCE.md), or pass --autocal <suggested.json> (PREDICTED)")
    pts, lines = fl.parse_clicks(block)
    return fl.solve_clicks(pts, lines, *size, fov_deg=fov, start_c=start, from_session=True,
                           prov=fl.provenance(block))


def label_for(raw: dict[str, Any], fm: fl.FloorMap, mock: bool, sums: list[dict[str, Any]] | None = None) -> str:
    if bio.is_mock(raw, sums or [], mock):
        return "MOCK"
    return "MEASURED" if fm.label == fl.MEASURED_OK else "PREDICTED"


def run(session: str | Path, out: str | Path, *, hits_path: str | Path | None = None, spot: str | None = None,
        floor_file: str | Path | None = None, autocal: str | Path | None = None, fov: float | None = None,
        sound: bool = True, sheet: bool = False, mock: bool = False, reader: Any = None,
        clock_fn: Any = None) -> dict[str, Any]:
    folder = bio.check_read(Path(session).expanduser()).resolve()
    out_dir = bio.check_out(out, folder)
    clash = bio.existing_outputs(out_dir)
    if clash:
        raise bio.BounceIOError(f"{out_dir} already holds {', '.join(q.name for q in clash)}: bounce never "
                                "overwrites, give a new --out")
    raw = bio.read_session(folder)
    spot = (spot or str((raw.get("phone") or {}).get("spot") or "A")).upper()
    hand = str(raw.get("hand", "right")).lower()
    rows = bio.read_hits(Path(hits_path) if hits_path else bio.default_hits(folder))
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_clip.setdefault(str(r.get("clip")), []).append(r)
    target = raw.get("target") or {}
    fh_t, h_t = float(target.get("from_forehand_wall_m", 0.8)), float(target.get("height_m", 1.78))
    wall_xyz = np.array([6.4 - fh_t if hand == "right" else fh_t, h_t, 0.0])
    results: list[Bounce] = []
    clips_info: dict[str, Any] = {}
    fm = None
    for clip_name, crow in by_clip.items():
        clip = bio.find_clip(folder, clip_name)
        if clip is None:
            results += [Bounce(str(r.get("hit_id")), False, f"clip {clip_name} not found") for r in crow]
            continue
        size = bio.frame_size(clip)
        if fm is None:
            fm = floor_map(folder, raw, spot, size, floor_file=Path(floor_file) if floor_file else None,
                           autocal=Path(autocal) if autocal else None, fov=fov)
        frames = (clock_fn or bio.frame_clock)(clip)
        t_walls = [r.get("t_wall_s") for r in crow]
        floors, sound_note = ([None] * len(crow), "off (--no-sound)")
        if sound:
            floors, sound_note = bio.floor_sounds(clip, folder / "session.yaml", t_walls)
        hits = [HitIn(str(r.get("hit_id")), None if r.get("t_wall_s") is None else float(r["t_wall_s"]), f)
                for r, f in zip(crow, floors)]
        found, info = measure_clip(clip, frames, hits, fm, reader or bio.reader(), hand=hand, wall_xyz=wall_xyz,
                                   keep_tiles=sheet)
        info["floor_sound"] = sound_note
        info["frame_clock"] = getattr(frames, "source", "")
        clips_info[clip.name] = info
        results += found
    if fm is None:
        raise bio.BounceIOError("no clip of the hit table was found in the session folder")
    label = label_for(raw, fm, mock, bio.summaries(folder, Path(hits_path) if hits_path else None))
    report = {
        "report_only": True, "label": label, "session": folder.name, "what": "first floor bounce after the front "
        "wall, per hit: bounce_x_m from the forehand side wall, bounce_y_m from the front wall, unc = "
        "2.5 sd per axis (fit, bounce time, floor map)",
        "label_rule": "MOCK for a mock session (session.yaml, a build summary.json or a recording says mock); "
                      "MEASURED only for a real recording with a clicked floor map from the session's pilot_eye.yaml "
                      "(4 or more floor points, clicked by a person); otherwise PREDICTED",
        "floor_map": {**fl.describe(fm), "zone": fl.zone_report(fm)},
        "clips": clips_info,
        "counts": {"hits": len(results), "found": sum(b.found for b in results),
                   "why_not": dict(Counter(b.why.split(" (")[0] for b in results if not b.found))},
        "side_wall_first": "not handled: a side wall kink is not taken for a floor bounce, but it is not reported",
        "bounces": [{**b.row(), "label": label} for b in results],
    }
    if sheet:
        imgs = [r for r in (sheet_row(b) for b in results) if r is not None]
        report["sheets"] = [str(p) for p in bio.write_sheets(
            imgs, out_dir, "bounce-sheet", f"{label} report_only: orange = found bounce and track; -3..+3 frames")] \
            if imgs else []
    bio.write_json(out_dir / "bounces.json", report)
    bio.write_new(out_dir / "report.txt", format_report(report))
    return report


def sheet_row(b: Bounce) -> np.ndarray | None:
    import cv2

    if not b.tiles:
        return None
    x0, y0 = b.tile_origin or (0, 0)
    side = max(max(g.shape) for g in b.tiles.values())
    scale = max(1, int(round(220 / side)))
    cells = []
    for i in range((b.frame or 0) - 3, (b.frame or 0) + 4):
        g = b.tiles.get(i)
        img = (np.zeros((side, side), np.uint8) if g is None
               else np.pad(g, ((0, side - g.shape[0]), (0, side - g.shape[1]))))
        big = cv2.cvtColor(cv2.resize(img, (side * scale, side * scale), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)

        def at(p: Any) -> tuple[int, int]:
            return int(round((float(p[0]) - x0 + 0.5) * scale)), int(round((float(p[1]) - y0 + 0.5) * scale))

        for q in b.track_px:
            cv2.circle(big, at(q), 1, ORANGE, -1)
        if i == b.frame and b.px:
            cv2.circle(big, at(b.px), scale * 6, ORANGE, 1)
        cv2.putText(big, f"{i - (b.frame or 0):+d}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        cells.append(big)
    row = np.concatenate(cells, axis=1)
    band = np.zeros((22, row.shape[1], 3), np.uint8)
    words = (f"{b.hit_id} x {b.bounce_x_m} +/- {b.unc_x_m} m, y {b.bounce_y_m} +/- {b.unc_y_m} m"
             if b.found else f"{b.hit_id} NOT FOUND: {b.why}")
    cv2.putText(band, words[:150], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return np.concatenate([band, row], axis=0)


def format_report(rep: dict[str, Any]) -> str:
    fm = rep["floor_map"]
    z = fm.get("zone", {})
    lines = [f"bounce ({rep['label']}, report_only: true) session {rep['session']}",
             f"floor map: {fm['basis']} (rms {fm['rms_px']} px, focal {fm['focal_px']} px)",
             f"floor in view from the bottom row to the front wall: z <= {z.get('floor_seen_from_z_m')} m; "
             f"bounce zone points in view {z.get('zone_points_in_view')}/{z.get('zone_points')}",
             f"one pixel in the bounce zone: along {z.get('cm_per_px_along')} cm, across {z.get('cm_per_px_across')} "
             f"cm; map sd along {z.get('map_sd_cm_along')} cm, across {z.get('map_sd_cm_across')} cm",
             f"found {rep['counts']['found']} of {rep['counts']['hits']}; not found: {rep['counts']['why_not']}", ""]
    for b in rep["bounces"]:
        if b["found"]:
            lines.append(f"  {b['hit_id']}: x {b['bounce_x_m']:.2f} +/- {b['unc_x_m']:.2f} m from the forehand wall, "
                         f"y {b['bounce_y_m']:.2f} +/- {b['unc_y_m']:.2f} m from the front wall, frame {b['frame']}, "
                         f"F {b['kink_f']}, floor sound: {b['floor_sound']}")
        else:
            lines.append(f"  {b['hit_id']}: not found: {b['why']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bounce", description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True, help="the session folder (session.yaml, phone/ clips); read only")
    ap.add_argument("--hits", help="hits.parquet (default: the session's built table)")
    ap.add_argument("--out", default=str(bio.DEFAULT_OUT), help="a new folder for the outputs")
    ap.add_argument("--spot", help="phone spot for floor_px (default: session.yaml phone.spot)")
    ap.add_argument("--floor-file", help="a yaml with a floor_px block (clicks made outside the session): PREDICTED")
    ap.add_argument("--autocal", help="an autocal suggested.json to use as the floor map (PREDICTED)")
    ap.add_argument("--fov", type=float, help="the lens's horizontal field of view in degrees, when known")
    ap.add_argument("--no-sound", action="store_true", help="do not look for floor sounds")
    ap.add_argument("--sheet", action="store_true", help="also write contact sheets around each bounce")
    ap.add_argument("--mock", action="store_true", help="label everything MOCK")
    a = ap.parse_args(argv)
    try:
        rep = run(a.session, a.out, hits_path=a.hits, spot=a.spot, floor_file=a.floor_file, autocal=a.autocal,
                  fov=a.fov, sound=not a.no_sound, sheet=a.sheet, mock=a.mock)
    except ValueError as exc:
        print(f"bounce: {exc}", file=sys.stderr)
        return 2
    print(format_report(rep), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
