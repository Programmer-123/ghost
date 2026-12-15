"""The courtunit command line: `place` (is everything in view?), `radar` (does the radar agree?) and
`radar-template` (a sheet to type readings into). Owner: aryan.

    python -m courtunit place --frame <image or clip> [--camera A|B] [--fov DEG] [--clicks FILE] [--json OUT]
    python -m courtunit radar --hits <hits.parquet|csv> --radar <radar.csv> [--units mph] [--json OUT]
    python -m courtunit radar-template --out <radar.csv> [--hits <hits.parquet|csv>] [--shots 60] [--units mph]

Exit codes: place 0 GO, 2 MOVE THE PHONE, 3 CANNOT TELL; radar 0 PASS, 2 FAIL, 3 NOT ENOUGH SHOTS, 4 NOT VALID;
1 for a problem with the input (the message says what to do). Every report is "report_only": true.
"""

from __future__ import annotations

import argparse
import sys

from courtunit import io
from courtunit.errors import BadFrameError, CourtUnitError

PLACE_CODES = {"GO": 0, "MOVE THE PHONE": 2, "CANNOT TELL": 3}
RADAR_CODES = {"PASS": 0, "FAIL": 2, "NOT ENOUGH SHOTS": 3, "NOT VALID": 4}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m courtunit", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("place", help="from one frame: is everything the measurement needs in view?")
    p.add_argument("--frame", required=True, help="a still (PNG/JPEG) or a clip; a clip's first usable frame is used")
    p.add_argument("--camera", choices=("A", "B"), default="A")
    p.add_argument("--fov", type=float, default=None, help="the lens's horizontal field of view in degrees "
                   "(default: the GhostCapture sidecar beside the clip, else unknown)")
    p.add_argument("--clicks", default=None, help="clicked marks: mapclick's pilot_eye_clicks.yaml or name: [u, v]")
    p.add_argument("--spot", default=None, help="the spot in a mapclick clicks file (default: the camera letter)")
    p.add_argument("--no-out-line", action="store_true", help="report the out line's ends but do not let them "
                   "change the verdict (placement's ranked 1x spots give it up)")
    p.add_argument("--json", default=None, help="also write the report as JSON here (a new file)")
    r = sub.add_parser("radar", help="pair radar gun readings with the measured launch speed")
    r.add_argument("--hits", required=True)
    r.add_argument("--radar", required=True)
    r.add_argument("--units", choices=("mps", "mph", "kmh"), default=None)
    r.add_argument("--column", default="speed_launch_mps", help="the hit table's speed column (keep the default)")
    r.add_argument("--json", default=None)
    t = sub.add_parser("radar-template", help="write a radar CSV to fill in at the court")
    t.add_argument("--out", required=True)
    t.add_argument("--hits", default=None, help="take the shot ids from this hit table")
    t.add_argument("--shots", type=int, default=60, help="without --hits: number the shots 1 to N")
    t.add_argument("--units", choices=("mps", "mph", "kmh"), default="mph")
    return ap


def _place(a: argparse.Namespace) -> int:
    from courtunit import clicks, court, fit, lines, place

    fov, fov_src = a.fov, "--fov" if a.fov else None
    if fov is None and not io.is_image(a.frame):
        fov, why = io.sidecar_fov(a.frame)
        fov_src = why if fov else None
        if fov is None:
            print(f"Field of view: unknown ({why}); the fit tries 60 to 100 deg (ASSUMED)")
    optional = frozenset({"out_left", "out_right"}) if a.no_out_line else frozenset()
    if a.clicks:
        img, _, info = io.first_good_frame(a.frame, lambda im: None)
        h, w = img.shape[:2]
        pts, missing = io.read_clicks(a.clicks, a.spot or a.camera, set(court.POINTS))
        fitres = clicks.fit_clicks(pts, w, h, a.camera, fov)
        info = {**info, "width": w, "height": h, **lines.quality(img)}
        res = place.judge(fitres, None, a.camera, w, h, info, clicked=pts, optional=optional, not_in_view=missing)
    else:
        try:
            img, feat, info = io.first_good_frame(a.frame, lines.features)
        except BadFrameError as exc:
            print(f"VERDICT: CANNOT TELL\n  - {exc}")
            return PLACE_CODES["CANNOT TELL"]
        h, w = img.shape[:2]
        fitres = fit.fit(feat, a.camera, fov)
        info = {**info, "width": w, "height": h, **feat.quality}
        res = place.judge(fitres, feat, a.camera, w, h, info, optional=optional)
    if fov_src:
        res.frame["fov_deg"] = fov
        res.frame["fov_source"] = fov_src
    print(place.report_text(res))
    if a.json:
        io.write_json(a.json, res.to_dict())
        print(f"Wrote {a.json}")
    return PLACE_CODES[res.verdict]


def _radar(a: argparse.Namespace) -> int:
    from courtunit import radar

    res = radar.pair(io.read_table(a.hits), io.read_radar(a.radar), a.column, a.units)
    print(radar.report_text(res))
    if a.json:
        io.write_json(a.json, res.to_dict())
        print(f"Wrote {a.json}")
    return RADAR_CODES[res.verdict]


def _template(a: argparse.Namespace) -> int:
    from courtunit import radar

    if a.hits:
        hits = io.read_table(a.hits)
        col = "hit_no" if "hit_no" in hits.columns else "hit_id"
        if col not in hits.columns:
            raise CourtUnitError("the hit table has neither hit_no nor hit_id: use --shots N instead")
        ids = [radar._key(v) for v in hits[col].tolist()]
    else:
        if a.shots < 1:
            raise CourtUnitError("--shots must be 1 or more")
        ids = [str(i) for i in range(1, a.shots + 1)]
    io.write_text(a.out, radar.template(ids, a.units))
    print(f"Wrote {a.out}: {len(ids)} rows, readings in {a.units}")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        return {"place": _place, "radar": _radar, "radar-template": _template}[a.cmd](a)
    except CourtUnitError as exc:
        print(f"courtunit: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
