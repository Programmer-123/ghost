"""The checks: bounce on synthetic clips with a known answer (MOCK), and on a real session (REPORT only).
Owner: aryan.

    python -m bounce.validate --synthetic [--seed 0] [--json PATH]
    python -m bounce.validate --real <session folder> --hits <hits.parquet> --out <dir> [--floor-file F | --autocal A]

The bars were written here before the first full run and are never moved to fit a result (COMMON.md rule 7):

  V1  60 fps: share of clear bounces found with |length error| <= 15 cm and |width error| <= 8 cm   >= 0.85
  V2  60 fps: share of found clear bounces whose stated unc covers the true error on both axes        >= 0.90
  V3  240 fps: share of clear bounces found with both errors <= 5 cm                                    >= 0.85
  V4  240 fps: coverage as V2                                                                           >= 0.90
  V5  every rate: share of bounces OUTSIDE the frame for which a bounce is claimed (it cannot be seen)  <= 0.10
  R*  REPORT rows (no bar): 120 fps found share, errors and coverage; hidden bounces; error medians; the floor map's
      error per pixel; the floor sound prior. Added after review: per rate, the fit and time shares alone scored
      with the scene's exact camera as the map (R{fps}e: their coverage at COVER_K, and the median |error| / sd,
      which a calibrated normal puts at 0.67), and how often the frame floor sets the time share and how often the
      chi^2 profile's band alone would have given 0 (R{fps}f).

"Clear" is decided from the simulation's truth only (synth.py), never from the finder. Length is along the court
(z, from the front wall), width across it. Each clip has its own seed: seed x 1000 + fps x 10 + clip number.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from bounce import floor as fl
from bounce import synth
from bounce.finder import HitIn, measure_clip
from bounce.fit import COVER_K

BARS = {
    "V1": (60, "found_ok", 0.85, ">=", 0.15, 0.08),
    "V2": (60, "coverage", 0.90, ">=", None, None),
    "V3": (240, "found_ok", 0.85, ">=", 0.05, 0.05),
    "V4": (240, "coverage", 0.90, ">=", None, None),
    "V5": (0, "outside_claimed", 0.10, "<=", None, None),
}
N_CLIPS = {60: 40, 120: 20, 240: 32}


@dataclass
class Outcome:
    fps: float
    seed: int
    clear: bool
    why_not_clear: str
    found: bool
    why: str
    err_len: float | None
    err_wid: float | None
    unc_len: float | None
    unc_wid: float | None
    sound: str
    zone: dict[str, Any]
    time_basis: str = ""
    band_zero: bool = False  # the profile band's share was 0 on both axes (the time share before the floor)
    truth_err: tuple[float, float] | None = None  # (length, width) error of the refit with the exact camera, m
    truth_sd: tuple[float, float] | None = None  # its fit + time sd (length, width), m


def run_clip(seed: int, fps: float) -> Outcome:
    sc = synth.make_scene(seed, fps)
    pts, lines = fl.parse_clicks(sc.clicks)
    fm = fl.solve_clicks(pts, lines, synth.W_PX, synth.H_PX, from_session=False)
    hits = [HitIn(f"mock-{seed}", sc.t_wall_heard, sc.t_floor_heard)]
    out, _ = measure_clip(None, sc.clock, hits, fm, synth.reader_for(sc.frames), wall_xyz=np.array(synth.TARGET_WALL),
                          truth_cam=sc.cam)
    b = out[0]
    el = ew = None
    if b.found and b.court_xz is not None:
        el, ew = b.court_xz[1] - sc.bounce_xz[1], b.court_xz[0] - sc.bounce_xz[0]
    zone = fl.zone_report(fm) if seed % 10 == 0 else {}
    te = tsd = None
    tf = b.truth_fit if b.found else None
    if tf is not None:
        te = (tf["court_xz"][1] - sc.bounce_xz[1], tf["court_xz"][0] - sc.bounce_xz[0])
        tsd = (float(np.hypot(tf["fit_sd"][1], tf["time_sd"][1])), float(np.hypot(tf["fit_sd"][0], tf["time_sd"][0])))
    band = b.parts_cm.get("time_band") if b.found else None
    return Outcome(fps, seed, sc.clear, sc.why, b.found, b.why, el, ew, b.unc_y_m, b.unc_x_m, b.floor_sound, zone,
                   b.time_basis, bool(band is not None and max(band) == 0.0), te, tsd)


def run_set(fps: int, n: int, seed: int) -> list[Outcome]:
    return [run_clip(seed * 1000 + fps * 10 + i, float(fps)) for i in range(n)]


def stats(outs: list[Outcome], lim_len: float | None = None, lim_wid: float | None = None) -> dict[str, Any]:
    clear = [o for o in outs if o.clear]
    found = [o for o in clear if o.found and o.err_len is not None]
    ok = [o for o in found if lim_len is None  # type: ignore[operator]
          or (abs(o.err_len) <= lim_len and abs(o.err_wid) <= lim_wid)]
    cov = [o for o in found if abs(o.err_len) <= o.unc_len and abs(o.err_wid) <= o.unc_wid]  # type: ignore[operator]
    el = np.array([abs(o.err_len) for o in found]) if found else np.array([])  # type: ignore[arg-type]
    ew = np.array([abs(o.err_wid) for o in found]) if found else np.array([])  # type: ignore[arg-type]
    return {"clips": len(outs), "clear": len(clear), "found": len(found), "found_ok": len(ok),
            "found_ok_share": len(ok) / len(clear) if clear else float("nan"),
            "coverage_share": len(cov) / len(found) if found else float("nan"),
            "err_len_cm_median": round(100 * float(np.median(el)), 2) if el.size else None,
            "err_len_cm_p90": round(100 * float(np.percentile(el, 90)), 2) if el.size else None,
            "err_wid_cm_median": round(100 * float(np.median(ew)), 2) if ew.size else None,
            "err_wid_cm_p90": round(100 * float(np.percentile(ew, 90)), 2) if ew.size else None,
            "unc_len_cm_median": round(100 * float(np.median([o.unc_len for o in found])), 2) if found else None}


def rows_for(sets: dict[int, list[Outcome]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(cid: str, what: str, value: Any, bar: str, verdict: str) -> None:
        rows.append({"id": cid, "what": what, "value": value, "bar": bar, "verdict": verdict, "label": "MOCK"})

    for cid, (fps, kind, bar, op, ll, lw) in BARS.items():
        if cid == "V5":
            outside = [o for s in sets.values() for o in s if o.why_not_clear == "bounce outside the frame"]
            v = sum(o.found for o in outside) / len(outside) if outside else float("nan")
            add(cid, f"bounces outside the frame that are claimed ({len(outside)} clips, all rates)", round(v, 3),
                f"<= {bar}", "PASS" if outside and v <= bar else "FAIL")
            continue
        s = stats(sets[fps], ll, lw)
        if kind == "found_ok":
            v = s["found_ok_share"]
            what = (f"{fps} fps: clear bounces found within {100 * ll:.0f} cm length and {100 * lw:.0f} cm width "
                    f"({s['found_ok']}/{s['clear']})")
        else:
            v = s["coverage_share"]
            what = f"{fps} fps: stated unc covers the true error on both axes ({s['found']} found clear bounces)"
        passed = v == v and (v >= bar if op == ">=" else v <= bar)
        add(cid, what, round(v, 3), f"{op} {bar}", "PASS" if passed else "FAIL")
    for fps, outs in sets.items():
        s = stats(outs)
        add(f"R{fps}a", f"{fps} fps: clear bounces found (any error), of {s['clear']} clear in {s['clips']} clips",
            round(s["found"] / s["clear"], 3) if s["clear"] else None, "none", "REPORT")
        add(f"R{fps}b", f"{fps} fps: |error| cm, length median / p90, width median / p90",
            f"{s['err_len_cm_median']} / {s['err_len_cm_p90']}, {s['err_wid_cm_median']} / {s['err_wid_cm_p90']}",
            "none", "REPORT")
        add(f"R{fps}c", f"{fps} fps: coverage of the stated unc; median stated unc along the court (cm)",
            f"{round(s['coverage_share'], 3) if s['found'] else None}; {s['unc_len_cm_median']}", "none", "REPORT")
    for fps, outs in sets.items():
        found = [o for o in outs if o.clear and o.found]
        ex = [o for o in found if o.truth_err is not None and o.truth_sd is not None]
        if ex:
            k = COVER_K
            cov = sum(abs(o.truth_err[0]) <= k * o.truth_sd[0] and abs(o.truth_err[1]) <= k * o.truth_sd[1]
                      for o in ex) / len(ex)  # type: ignore[index]
            za = np.median([abs(o.truth_err[0]) / max(o.truth_sd[0], 1e-9) for o in ex])  # type: ignore[index]
            zc = np.median([abs(o.truth_err[1]) / max(o.truth_sd[1], 1e-9) for o in ex])  # type: ignore[index]
            add(f"R{fps}e", f"{fps} fps, exact camera as the map ({len(ex)} found clear): fit + time coverage at "
                f"{k} sd; median |error|/sd along, across (calibrated: 0.67)",
                f"{cov:.3f}; {za:.2f}, {zc:.2f}", "none", "REPORT")
        if found:
            add(f"R{fps}f", f"{fps} fps: time share set by the frame floor / profile band alone 0 (of {len(found)} "
                "found clear)", f"{sum(o.time_basis == 'frame floor' for o in found) / len(found):.2f} / "
                f"{sum(o.band_zero for o in found) / len(found):.2f}", "none", "REPORT")
    s120 = stats(sets[120], 0.10, 0.06) if 120 in sets else None
    if s120 is not None:
        add("R120d", "120 fps: clear bounces found within 10 cm length and 6 cm width (no bar in the spec)",
            round(s120["found_ok_share"], 3), "none", "REPORT")
    hidden = [o for s in sets.values() for o in s if o.why_not_clear.startswith("ball hidden")]
    hid_ok = [o for o in hidden if o.found and o.err_len is not None and abs(o.err_len) <= o.unc_len
              and abs(o.err_wid) <= o.unc_wid]  # type: ignore[operator]
    add("R_hidden", f"ball hidden near the bounce ({len(hidden)} clips): claimed / claimed and covered",
        f"{sum(o.found for o in hidden)} / {len(hid_ok)}", "none", "REPORT")
    zones = [o.zone for s in sets.values() for o in s if o.zone.get("cm_per_px_along")]
    if zones:
        add("R_map", "floor map in the bounce zone (MOCK clicks, 1.5 px noise): cm per px along / across, map sd "
            "along / across (medians over clips)",
            f"{np.median([z['cm_per_px_along']['median'] for z in zones]):.2f} / "
            f"{np.median([z['cm_per_px_across']['median'] for z in zones]):.2f}, "
            f"{np.median([z['map_sd_cm_along']['median'] for z in zones]):.2f} / "
            f"{np.median([z['map_sd_cm_across']['median'] for z in zones]):.2f}", "none", "REPORT")
    used = [o for s in sets.values() for o in s if o.sound.startswith("used")]
    left = [o for s in sets.values() for o in s if "not used" in o.sound]
    add("R_sound", "floor sound used as a prior / heard but left out (synthetic: 10% of sounds are wrong)",
        f"{len(used)} / {len(left)}", "none", "REPORT")
    return rows


def print_rows(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        print(f"{r['id']:<9} {r['verdict']:<6} {str(r['value']):<34} bar {r['bar']:<8} {r['what']}")


def synthetic(seed: int = 0, n: dict[int, int] | None = None) -> list[dict[str, Any]]:
    n = n or N_CLIPS
    return rows_for({fps: run_set(fps, k, seed) for fps, k in n.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bounce.validate")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--real", help="a session folder (read only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write the table as JSON here (a new file)")
    ap.add_argument("--hits")
    ap.add_argument("--out")
    ap.add_argument("--floor-file")
    ap.add_argument("--autocal")
    ap.add_argument("--fov", type=float)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.synthetic:
        rows = synthetic(a.seed)
        label = "MOCK"
    else:
        from bounce.__main__ import run

        if not a.out:
            print("bounce.validate: --real needs --out <new folder>", file=sys.stderr)
            return 2
        rep = run(a.real, a.out, hits_path=a.hits, floor_file=a.floor_file, autocal=a.autocal, fov=a.fov,
                  sheet=True)
        label = rep["label"]
        found = [b for b in rep["bounces"] if b["found"]]
        rows = [{"id": "RR1", "what": "hits with a bounce found", "value": f"{len(found)}/{len(rep['bounces'])}",
                 "bar": "none", "verdict": "REPORT", "label": label},
                {"id": "RR2", "what": "why not found", "value": json.dumps(rep["counts"]["why_not"]), "bar": "none",
                 "verdict": "REPORT", "label": label},
                {"id": "RR3", "what": "median stated unc (cm) across / along",
                 "value": (f"{100 * np.median([b['unc_x_m'] for b in found]):.1f} / "
                           f"{100 * np.median([b['unc_y_m'] for b in found]):.1f}") if found else None,
                 "bar": "none", "verdict": "REPORT", "label": label}]
    print(f"bounce.validate ({label}, report_only: true), {time.time() - t0:.0f} s")
    print_rows(rows)
    if a.json:
        from pathlib import Path

        from bounce.io import write_json

        write_json(Path(a.json), {"report_only": True, "label": label, "rows": rows})
    return 1 if any(r["verdict"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
