"""The front-wall point's court test on a person's wall marks, and shotq's wall calibration file. Owner: aryan.

    python -m mapclick.walltest --session <folder> [--hits <hits.parquet>] [--marks <wall_marks.yaml>]
                                [--out <dir>] [--mock]

Report only, added 15 Dec 2026 (contract frontier-specs/wall-calibration-v1.md, bars written before the first run).
The marks are mapclick's (python -m mapclick <session> ... --marks wall): for each hit, the ball's centre clicked at
its front-wall impact, or why not. Each click is mapped through the session's wall map exactly as measure maps a
hand wall click (measure.fixes.wall_map on pilot_eye.yaml's wall_px for the clip's spot, spot_for, then map_ball
with the hit's geometry, _geometry; nothing reimplemented, measure is only read). measure.wall_point's found point
(the hit table's wall_x_m, wall_y_m, src_wall_point "auto") went through the same map, so the map's own error cancels
and the test scores what wall_unc_m claims to cover.

Metric A: of the hits marked visible on which wall_point ran ("auto" or "failed"), the share it found (bar 0.70);
of those found and scored, the share whose found point is within COVER_K x sd of the hand point on both axes, with
sd = wall_unc_m / COVER_K (bar 0.90). Axes: across (wall_x_m, from the forehand side wall) and up (wall_y_m).
Verdict PASS, FAIL or NOT RUN (nothing visible, or nothing found could be scored).

Calibration (wall-calibration-v1, the contract shotq --wall-calibration reads): per axis, image_scale =
max(1.0, median(|err| / sd) / 0.6745) over the scored hits, never below 1.0 (a calibration only widens), with
map_hash, the map-hash-v1 of the wall_px block it was made with. wall-calibration.json is written only when at least
one hit was scored and A ran (calibration_problems); otherwise walltest.md and walltest.json say why.

Labels: MOCK for a mock session (session.yaml mock: true, a MOCK summary.json beside the hit table, a row whose flags
say MOCK, or --mock); MEASURED only when the marks are a person's (source hand-clicked, a clicked_by, no machine word
by bounce's rule, read through mapclick.floormap) AND the wall_px block is too (the same rule); else PREDICTED.
Writes walltest.md, walltest.json (and wall-calibration.json) in --out, never over an existing file (checked before
any work), never inside a raw or trials folder, docs/showcase or the session folder. Nothing imports this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mapclick import floormap as fm
from mapclick import io
from mapclick import maps
from mapclick import marks as mk
from mapclick import wallmarks as wm

MARKS_SCHEMA = wm.SCHEMA
CAL_SCHEMA = "wall-calibration-v1"
MADE_BY = "mapclick.walltest"
CAL_KEYS = ("schema", "session", "made_by", "report_only", "created_utc", "label", "n_visible", "n_found", "n_scored",
            "cover_k", "image_scale", "coverage_before", "coverage_after", "bars", "verdict", "note", "map_hash")
VERDICTS = ("PASS", "FAIL", "NOT RUN")
BARS = {"A_coverage": 0.90, "A_found": 0.70}  # wall-calibration-v1, pre-registered 15 Dec 2026 before the first run
COVER_K = 2.5  # wall_unc_m read as 2.5 sd per axis: bounce's and shotq's k (bounce.fit.COVER_K, not imported)
NORMAL_MEDIAN_ABS = 0.6745  # median |z| of a standard normal
AXES = ("across", "up")  # wall_x_m (from the forehand side wall), wall_y_m (above the floor)
OUTPUTS = ("walltest.md", "walltest.json", "wall-calibration.json")
DEFAULT_OUT = io.PROCESSED / "frontier" / "mapclick" / "walltest"
RAN = ("auto", "failed")  # src_wall_point values on which measure.wall_point ran
MAP_HASH_OF = "wall_px"
VISIBLE = wm.VISIBLE


class WallTestError(io.MapClickError):
    """Inputs the wall test cannot score, in plain words with what to do."""


@dataclass
class HitScore:
    hit_id: str
    status: str
    src_wall_point: str
    ran: bool
    found: bool
    scored: bool = False
    why: str = ""
    hand_frame: int | None = None
    hand_px: list[float] | None = None
    hand_xy: list[float] | None = None  # wall_x_m (from the forehand side wall), wall_y_m (height), m
    found_xy: list[float] | None = None
    wall_unc_m: float | None = None
    err_cm: list[float] | None = None  # found - hand: across, up
    sd_cm: list[float] | None = None  # wall_unc_m / COVER_K on both axes
    ratio: list[float] | None = None  # |err| / sd
    covered: bool | None = None
    covered_after: bool | None = None


# ---- the core: pure functions on numbers ----------------------------------------------------------------------

def scale(ratios: Any) -> float:
    """max(1.0, median(|err| / sd) / 0.6745): 1.0 when the stated sd is right or cautious (or nothing was scored),
    above 1 by how far it is short. Never below 1.0: calibration only widens."""
    r = np.asarray(ratios, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 1.0
    return max(1.0, float(np.median(np.abs(r))) / NORMAL_MEDIAN_ABS)


def covered(err: Any, sd: Any, k: float = COVER_K, factor: Any = 1.0) -> bool:
    """|err| <= k x factor x sd on both axes."""
    e, s = np.abs(np.asarray(err, float)), np.asarray(sd, float) * np.asarray(factor, float)
    return bool(np.all(e <= k * s))


def share(flags: list[bool]) -> float | None:
    return None if not flags else float(np.mean(flags))


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _pair_text(v: Any) -> list[str] | None:
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(_number(x) for x in v):
        return [f"{float(v[0]):.3f}", f"{float(v[1]):.3f}"]
    return None


def map_hash(block: Any, spot: str, of: str = MAP_HASH_OF) -> dict[str, str] | None:
    """map-hash-v1 of one spot's pilot_eye.yaml block (frontier-specs/wall-calibration-v1.md): its two-number clicks
    and line clicks as 3-decimal text, provenance left out, as sorted compact JSON, sha256. None without a block."""
    if not isinstance(block, dict):
        return None
    points: dict[str, list[str]] = {}
    lines: dict[str, list[list[str]]] = {}
    for k, v in block.items():
        if str(k) == "lines" and isinstance(v, dict):
            for name, qs in v.items():
                got = [q for q in (_pair_text(x) for x in qs) if q is not None] if isinstance(qs, (list, tuple)) else []
                if got:
                    lines[str(name)] = got
            continue
        q = _pair_text(v)
        if q is not None:
            points[str(k)] = q
    text = json.dumps({"of": of, "points": points, "lines": lines}, sort_keys=True, separators=(",", ":"))
    return {"of": of, "spot": str(spot).strip().upper(), "sha256": hashlib.sha256(text.encode("ascii")).hexdigest()}


def score(hs: HitScore, found_xy: Any, wall_unc_m: Any, hand_xy: Any) -> HitScore:
    """Metric A's numbers for one found hit (module doc), in place."""
    found, hand = np.asarray(found_xy, float), np.asarray(hand_xy, float)
    unc = float(wall_unc_m)
    err = 100.0 * (found - hand)
    sd = np.full(2, max(100.0 * unc / COVER_K, 1e-6))
    hs.found_xy = [round(float(c), 4) for c in found]
    hs.wall_unc_m = round(unc, 4)
    hs.err_cm = [round(float(c), 3) for c in err]
    hs.sd_cm = [round(float(c), 3) for c in sd]
    hs.ratio = [round(float(c), 4) for c in np.abs(err) / sd]
    hs.covered = covered(err, sd)
    hs.scored = True
    return hs


def scales_and_cover(items: list[HitScore]) -> tuple[dict[str, float], float | None, float | None]:
    """The per-axis scale over the scored hits, and their coverage before and after it is applied."""
    done = [s for s in items if s.ratio is not None]
    ratios = np.array([s.ratio for s in done], float).reshape(-1, 2)
    sc = {ax: round(scale(ratios[:, i]), 4) for i, ax in enumerate(AXES)}
    for s in done:
        s.covered_after = covered(s.err_cm, s.sd_cm, factor=[sc[ax] for ax in AXES])
    return sc, share([bool(s.covered) for s in done]), share([bool(s.covered_after) for s in done])


def verdict(n_visible: int, n_found: int, cov: float | None) -> dict[str, str]:
    """The pre-registered verdict (wall-calibration-v1): PASS, FAIL or NOT RUN, with why."""
    if n_visible == 0:
        return {"verdict": "NOT RUN", "why": "no hit was marked visible on a hit measure.wall_point ran on"}
    if n_found / n_visible < BARS["A_found"]:
        return {"verdict": "FAIL", "why": f"found {n_found} of {n_visible} visible impacts "
                                          f"({n_found / n_visible:.2f} < {BARS['A_found']})"}
    if cov is None:
        return {"verdict": "NOT RUN", "why": "no found wall point could be scored"}
    if cov < BARS["A_coverage"]:
        return {"verdict": "FAIL", "why": f"coverage {cov:.3f} < {BARS['A_coverage']} (wall_unc_m is overconfident "
                                          "on this footage)"}
    return {"verdict": "PASS", "why": f"coverage {cov:.3f} >= {BARS['A_coverage']} and found "
                                      f"{n_found / n_visible:.2f} >= {BARS['A_found']}"}


def calibration_problems(cal: dict[str, Any], sessions: set[str]) -> list[str]:
    """Why shotq would refuse this wall calibration (empty when it accepts it): exactly the contract's keys, schema,
    made_by, report_only true, cover_k 2.5, image_scale JSON numbers >= 1.0, counts that add up with one scored hit,
    verdict A run, the bars, a map_hash, and the session one of the given names."""
    probs = []
    if set(cal) != set(CAL_KEYS):
        probs.append(f"keys differ from the contract: missing {sorted(set(CAL_KEYS) - set(cal))}, extra "
                     f"{sorted(set(cal) - set(CAL_KEYS))}")
    if cal.get("schema") != CAL_SCHEMA or cal.get("made_by") != MADE_BY or cal.get("report_only") is not True:
        probs.append("schema, made_by or report_only is not the contract's")
    if cal.get("label") not in ("MEASURED", "PREDICTED", "MOCK"):
        probs.append(f"label {cal.get('label')!r}")
    if cal.get("session") not in sessions:
        probs.append(f"session {cal.get('session')!r} is not {sorted(sessions)}")
    if cal.get("cover_k") != COVER_K:
        probs.append(f"cover_k is {cal.get('cover_k')!r}, not {COVER_K}")
    sc = cal.get("image_scale")
    if not isinstance(sc, dict) or set(sc) != set(AXES) or not all(_number(v) and v >= 1.0 for v in sc.values()):
        probs.append(f"image_scale is not {{across, up}} numbers >= 1.0: {sc!r}")
    counts = [cal.get(k) for k in ("n_visible", "n_found", "n_scored")]
    if not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in counts):
        probs.append("n_visible, n_found or n_scored is not a count")
    elif not counts[2] <= counts[1] <= counts[0]:
        probs.append("the counts do not add up (n_scored <= n_found <= n_visible)")
    elif counts[2] == 0:
        probs.append("no hit was scored (nothing measured)")
    ver = cal.get("verdict")
    if not isinstance(ver, dict) or set(ver) != {"A"} or ver.get("A") not in VERDICTS:
        probs.append(f"verdict {ver!r}")
    elif ver["A"] == "NOT RUN":
        probs.append("Metric A was not run (nothing measured)")
    for key in ("coverage_before", "coverage_after"):
        cov = cal.get(key)
        if not isinstance(cov, dict) or set(cov) != {"A"} or not _number(cov.get("A")):
            probs.append(f"{key} is not {{A: number}}: {cov!r}")
    if cal.get("bars") != BARS:
        probs.append("bars are not the pre-registered ones")
    if not isinstance(cal.get("note"), str) or not isinstance(cal.get("created_utc"), str):
        probs.append("note or created_utc is not text")
    mh = cal.get("map_hash")
    if (not isinstance(mh, dict) or set(mh) != {"of", "spot", "sha256"} or mh.get("of") != MAP_HASH_OF
            or not isinstance(mh.get("spot"), str) or not isinstance(mh.get("sha256"), str)
            or len(mh["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in mh["sha256"])):
        probs.append(f"map_hash is not {{of: wall_px, spot, sha256: 64 hex}}: {mh!r}")
    return probs


# ---- inputs -----------------------------------------------------------------------------------------------------

def read_marks(path: Path) -> dict[str, Any]:
    """mapclick's wall_marks.yaml, checked for its shape."""
    p = io.no_trials(Path(path).expanduser())
    if p.is_symlink() or not p.is_file():
        raise WallTestError(f"{p}: no wall marks file. Mark the impacts first: python -m mapclick <session> --spot A "
                            "--video <clip> --by <your name> --marks wall")
    data = io.read_yaml_text(p)[1]
    if data.get("schema") != MARKS_SCHEMA or not isinstance(data.get("hits"), dict):
        raise WallTestError(f"{p}: not a mapclick wall marks file (schema {MARKS_SCHEMA})")
    for hid, m in data["hits"].items():
        if not isinstance(m, dict):
            raise WallTestError(f"{p}: hit {hid} is not a mapping")
        if m.get("status") == VISIBLE and not all(_number(m.get(k)) for k in ("u", "v", "frame")):
            raise WallTestError(f"{p}: hit {hid} is marked visible without frame, u and v")
    return data


def read_rows(path: Path) -> list[dict[str, Any]]:
    return mk.read_hit_rows(path)


def _summary_mock(hits_path: Path) -> bool:
    p = hits_path.parent / "summary.json"
    if not p.is_file() or p.is_symlink():
        return False
    try:
        data = json.loads(io.no_trials(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    recs = data.get("recordings") if isinstance(data.get("recordings"), list) else []
    return str(data.get("label", "")).upper() == "MOCK" or any(isinstance(r, dict) and r.get("mock") for r in recs)


def is_mock(raw: dict[str, Any], hits_path: Path, rows: list[dict[str, Any]], forced: bool = False) -> bool:
    """--mock, session.yaml mock: true, a MOCK summary.json beside the hit table, or a row whose flags say MOCK."""
    return bool(forced or raw.get("mock") or _summary_mock(hits_path)
                or any("MOCK" in str(r.get("flags") or "") for r in rows))


def person_made(block: Any, what: str) -> tuple[bool, str]:
    """(a person's clicks, why not) by mapclick's provenance: source hand-clicked, a clicked_by, and no machine word
    in either (bounce's rule, through mapclick.floormap)."""
    if not isinstance(block, dict):
        return False, f"no {what}"
    prov = {k: str(block.get(k) or "") for k in ("source", "clicked_by")}
    if prov["source"] != maps.SOURCE:
        return False, f"{what}'s source is {prov['source']!r}, not {maps.SOURCE!r} (mapclick's word)"
    if not prov["clicked_by"].strip():
        return False, f"{what} names no clicked_by"
    machine = fm.machine_made(prov)
    return (not machine), machine.replace("floor_px", what)


def label_for(mock: bool, marks: dict[str, Any], wall_block: Any) -> tuple[str, str]:
    if mock:
        return "MOCK", "a mock session"
    ok, why = person_made(marks, "the wall marks")
    if not ok:
        return "PREDICTED", why
    ok, why = person_made(wall_block, "the wall_px block")
    if not ok:
        return "PREDICTED", f"the wall map is not a person's clicks by mapclick's provenance ({why})"
    return "MEASURED", "a person's wall marks and a person's clicked wall map from the session (real recording)"


def default_marks(folder: Path) -> Path:
    return wm.marks_path(folder.name)


def default_hits(folder: Path) -> Path:
    return mk.default_hits(folder)


def check_out(out: str | Path, folder: Path) -> Path:
    """The --out folder: never a link, never inside a raw or trials folder, docs/showcase or the session folder."""
    p = io.no_trials(Path(out).expanduser())
    showcase = io.REPO / "docs" / "showcase"
    for q in (p.absolute(), p.resolve()):
        if "raw" in [x.lower() for x in q.parts]:
            raise WallTestError(f"{p}: walltest never writes inside a raw folder (data/raw); give another --out")
        for root in {showcase.absolute(), showcase.resolve()}:
            if root in (q, *q.parents):
                raise WallTestError(f"{p}: walltest never writes in docs/showcase")
        for s in {folder.absolute(), folder.resolve()}:
            if s in (q, *q.parents):
                raise WallTestError(f"{p}: walltest never writes inside the session folder; give another --out")
    if p.is_symlink():
        raise io.UnsafePathError(f"{p} is a symlink: walltest never writes through one")
    return p


def _write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


# ---- the run ----------------------------------------------------------------------------------------------------

def run(session: str | Path, out: str | Path, *, hits_path: str | Path | None = None,
        marks_path: str | Path | None = None, mock: bool = False, now: datetime | None = None) -> dict[str, Any]:
    from acoustic.geometry import load_geometry
    from measure.fixes import _geometry, map_ball, spot_for, wall_map
    from measure.pilot import load_eye

    folder = io.no_trials(Path(session).expanduser())
    if not folder.is_dir() or not (folder / "session.yaml").is_file():
        raise WallTestError(f"{folder}: not a session folder with a session.yaml")
    folder = folder.resolve()
    out_dir = check_out(out, folder)
    clash = [out_dir / n for n in OUTPUTS if (out_dir / n).exists() or (out_dir / n).is_symlink()]
    if clash:
        raise WallTestError(f"{out_dir} already holds {', '.join(q.name for q in clash)}: the wall test never "
                            "overwrites, give a new --out")
    raw = io.read_session(folder)
    hpath = Path(hits_path) if hits_path else default_hits(folder)
    rows = read_rows(hpath)
    mpath = Path(marks_path) if marks_path else default_marks(folder)
    marks = read_marks(mpath)
    if str(marks.get("session", folder.name)) != folder.name:
        raise WallTestError(f"the wall marks are for session {marks.get('session')}, not {folder.name}")
    clip = str(marks.get("clip") or "")
    mine = {str(r.get("hit_id")): r for r in rows if mk._same_clip(r.get("clip"), clip)}
    if not mine:
        raise WallTestError(f"the hit table has no hits in clip {clip!r} (the clip the marks were made on)")
    hits = {str(k): v for k, v in marks["hits"].items()}
    missing = [h for h, m in hits.items() if h not in mine and m.get("status") != wm.NOT_MARKED]
    if missing:
        raise WallTestError(f"the marks name hits that clip {clip} of the hit table does not have "
                            f"({', '.join(missing[:5])}): mark the hits of the same hit table")
    first = next(iter(mine.values()))
    spot = spot_for(raw, clip, first.get("cam_spot") or (raw.get("phone") or {}).get("spot"))
    if spot is None:
        raise WallTestError("the clip's phone spot is not known (session.yaml phone.spot or pilot.recordings)")
    if marks.get("spot") is not None and str(marks["spot"]).strip().upper() != spot:
        raise WallTestError(f"the marks were made for spot {marks['spot']}, but measure maps clip {clip} from spot "
                            f"{spot}: mark the clip again with --spot {spot}")
    try:
        eye = load_eye(folder)
    except ValueError as exc:
        raise WallTestError(f"pilot_eye.yaml cannot be read ({exc})") from exc
    wmap, why = wall_map(eye, spot)
    if wmap is None:
        raise WallTestError(f"no wall map to map the marks through: {why}")
    blocks = eye.get("wall_px") if isinstance(eye.get("wall_px"), dict) else {}
    block = {str(k).strip().upper(): v for k, v in blocks.items()}.get(spot)
    mh = map_hash(block, spot)
    assert mh is not None  # wall_map found the block
    try:
        geo = load_geometry(folder / "session.yaml")
    except (OSError, ValueError) as exc:
        raise WallTestError(f"session.yaml cannot give measure's geometry ({exc}), so measure could not have made "
                            "these wall points either") from exc
    mocked = is_mock(raw, hpath, list(mine.values()), mock)
    label, label_why = label_for(mocked, marks, block)

    scores = []
    for hid, m in hits.items():
        r = mine.get(hid, {})
        src = str(r.get("src_wall_point") or "")
        wx, wy = r.get("wall_x_m"), r.get("wall_y_m")
        hs = HitScore(hid, str(m.get("status")), src, src in RAN, src == "auto" and _number(wx) and _number(wy))
        scores.append(hs)
        if hs.status != VISIBLE:
            hs.why = "not marked visible"
            continue
        hs.hand_frame = int(m["frame"])
        uv = [float(m["u"]), float(m["v"])]
        hs.hand_px = [round(c, 2) for c in uv]
        mb = map_ball(wmap, uv, _geometry(geo, r.get("block"), clip))
        if not mb["on_wall"]:
            hs.why = "the click does not map onto the front wall through the wall map"
            continue
        hs.hand_xy = [float(mb["wall_x_m"]), float(mb["wall_y_m"])]
        if not hs.ran:
            hs.why = ("a hand wall click is in force (fixes.jsonl): not wall_point's" if src == "hand" else
                      f"measure.wall_point did not run on this hit ({wm._why_failed(r)})")
            continue
        if not hs.found:
            hs.why = f"measure.wall_point did not find it ({wm._why_failed(r)})"
            continue
        unc = r.get("wall_unc_m")
        if not (_number(unc) and float(unc) > 0):
            hs.why = f"the found point has no usable wall_unc_m ({unc!r})"
            continue
        score(hs, [float(wx), float(wy)], unc, hs.hand_xy)
    names = {folder.name} | ({str(raw["session"])} if raw.get("session") else set())
    inputs = {"hits": str(hpath), "marks": str(mpath), "spot": spot, "clip": clip,
              "marks_clicked_by": marks.get("clicked_by"), "marks_source": marks.get("source"),
              "marks_date": marks.get("date")}
    wall = {"spot": spot, "basis": wmap.basis, "map_hash": mh,
            "provenance": {k: block.get(k) for k in ("source", "clicked_by", "date", "note") if k in block}}
    return finish(scores, out_dir, folder.name, label, label_why, inputs, wall, now, names)


def finish(scores: list[HitScore], out_dir: Path, session: str, label: str, label_why: str, inputs: dict[str, Any],
           wall: dict[str, Any], now: datetime | None, names: set[str] | None = None) -> dict[str, Any]:
    """The numbers, verdict and calibration from the scores, written to out_dir (wall-calibration.json only when shotq
    would accept it: calibration_problems)."""
    vis = [h for h in scores if h.status == VISIBLE and h.ran]
    n_found = sum(h.found for h in vis)
    scored = [h for h in vis if h.scored]
    img_scale, cov, cov_after = scales_and_cover(scored)
    v = verdict(len(vis), n_found, cov)
    created = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    note = (f"Report only. The scales come from at most {len(scored)} scored hits of one clip of one session "
            f"({session}); they never go below 1.0, so calibration only widens wall_unc_m. wall_unc_m is read as "
            f"{COVER_K} sd per axis (bounce's and shotq's k; wall_point states none). The marks and the found points "
            "go through the same wall map, so its own error cancels and is not measured here. A hand mark carries "
            f"its own click error, which the metric counts as error. Label {label}: {label_why}.")
    if v["verdict"] == "NOT RUN":
        note += f" Metric A was not run ({v['why']}): image_scale is 1.0, no change."
    calibration = {
        "schema": CAL_SCHEMA, "session": session, "made_by": MADE_BY, "report_only": True, "created_utc": created,
        "label": label, "n_visible": len(vis), "n_found": n_found, "n_scored": len(scored), "cover_k": COVER_K,
        "image_scale": img_scale, "coverage_before": {"A": _r(cov)}, "coverage_after": {"A": _r(cov_after)},
        "bars": dict(BARS), "verdict": {"A": v["verdict"]}, "note": note, "map_hash": dict(wall["map_hash"]),
    }
    measured = len(scored) > 0 and v["verdict"] != "NOT RUN"
    probs = calibration_problems(calibration, names or {session})
    if measured and probs:
        raise WallTestError(f"the calibration breaks wall-calibration-v1 ({'; '.join(probs)}): nothing written")
    cal_file = {"written": measured, "path": str(out_dir / "wall-calibration.json") if measured else None,
                "why_not": "" if measured else f"no hit was scored ({v['why']}), and shotq refuses a calibration "
                "with nothing measured"}
    statuses: dict[str, int] = {}
    for h in scores:
        statuses[h.status] = statuses.get(h.status, 0) + 1
    claimed = [h.hit_id for h in scores if h.found and h.status not in (VISIBLE, wm.NOT_MARKED)]
    left = [{"hit_id": h.hit_id, "why": h.why} for h in scores if h.status == VISIBLE and not h.ran]
    report = {
        "report_only": True, "label": label, "label_why": label_why, "session": session, "made_by": MADE_BY,
        "created_utc": created, "what": "the front-wall point's court test (frontier-specs/wall-calibration-v1.md)",
        "inputs": inputs, "wall_map": wall, "map_hash": dict(wall["map_hash"]), "bars": dict(BARS),
        "cover_k": COVER_K, "verdict": v,
        "metric_a": {"n_marked": len(scores), "statuses": statuses, "n_visible": len(vis), "n_found": n_found,
                     "found_share": _r(n_found / len(vis)) if vis else None, "n_scored": len(scored),
                     "coverage": _r(cov), "coverage_after": _r(cov_after), "image_scale": img_scale,
                     "median_ratio": _medians(scored), "visible_but_not_wall_points": left,
                     "claimed_where_marked_not_visible": claimed, "hits": [asdict(h) for h in scores]},
        "calibration": calibration, "calibration_file": cal_file,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_new(out_dir / "walltest.json", json.dumps(io._plain(report), indent=2) + "\n")
    if cal_file["written"]:
        _write_new(out_dir / "wall-calibration.json", json.dumps(io._plain(calibration), indent=2) + "\n")
    _write_new(out_dir / "walltest.md", format_md(report))
    return report


def _r(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    f = float(x)
    return round(f, nd) if math.isfinite(f) else None


def _medians(items: list[HitScore]) -> dict[str, float] | None:
    done = [s.ratio for s in items if s.ratio is not None]
    if not done:
        return None
    r = np.asarray(done, float)
    return {ax: round(float(np.median(r[:, i])), 4) for i, ax in enumerate(AXES)}


def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pair(p: Any, nd: int = 2) -> str:
    return "" if p is None else f"{p[0]:.{nd}f}, {p[1]:.{nd}f}"


def format_md(rep: dict[str, Any]) -> str:
    """The plain report."""
    a, c, v, w = rep["metric_a"], rep["calibration"], rep["verdict"], rep["wall_map"]
    lines = [f"# wall point court test: {rep['session']} ({rep['label']}, report only)", "",
             f"Made by {rep['made_by']} at {rep['created_utc']}. {rep['what']}. Label {rep['label']}: "
             f"{rep['label_why']}. Marks by {rep['inputs'].get('marks_clicked_by')} "
             f"({rep['inputs'].get('marks_source')}), clip {rep['inputs'].get('clip')}, spot {w['spot']}. Wall map: "
             f"{w['basis']}; map_hash sha256 {w['map_hash']['sha256']}. Nothing here feeds results.json, the coach "
             "or the trials.", "",
             "## Verdict (bars pre-registered in wall-calibration-v1, 15 Dec 2026)", "",
             "| Test | What | Value | Bar | Verdict |", "|---|---|---|---|---|",
             f"| A coverage | found point within {rep['cover_k']} sd (= wall_unc_m) of the hand point, both axes | "
             f"{_f(a['coverage'])} ({a['n_scored']} scored) | >= {rep['bars']['A_coverage']} | {v['verdict']} |",
             f"| A found | visible impacts measure.wall_point found | {_f(a['found_share'])} ({a['n_found']} of "
             f"{a['n_visible']}) | >= {rep['bars']['A_found']} | |", "",
             f"A: {v['why']}.", "",
             "## Calibration for shotq (wall-calibration.json, wall-calibration-v1)", "",
             "wall-calibration.json written." if rep["calibration_file"]["written"] else
             f"**No wall-calibration.json written**: {rep['calibration_file']['why_not']}. The numbers it would hold:",
             "",
             f"- image_scale (wall_unc_m): across {c['image_scale']['across']}, up {c['image_scale']['up']}",
             f"- coverage before: {_f(c['coverage_before']['A'])}; after the scales: {_f(c['coverage_after']['A'])}",
             f"- {c['note']}", "",
             "## Hit by hit", "",
             f"The person's statuses: {a['statuses']}. Hits wall_point found where the person marked no visible "
             f"impact: {', '.join(a['claimed_where_marked_not_visible']) or 'none'}. Marked visible but not "
             f"wall_point's: {', '.join(x['hit_id'] for x in a['visible_but_not_wall_points']) or 'none'}.", "",
             "| hit | status | src_wall_point | found | hand frame | error across, up (cm) | sd (cm) | covered "
             "| why not scored |", "|---|---|---|---|---|---|---|---|---|"]
    for h in a["hits"]:
        lines.append(f"| {h['hit_id']} | {h['status']} | {h['src_wall_point']} | {'yes' if h['found'] else 'no'} | "
                     f"{h['hand_frame']} | {_pair(h['err_cm'])} | {_pair(h['sd_cm'])} | "
                     f"{'' if h['covered'] is None else ('yes' if h['covered'] else 'no')} | {h['why']} |")
    lines += ["", "## How to read this", "",
              "- Error is wall_point's found point minus the hand point, both mapped through the same wall map, so the "
              "map's own error cancels: this tests wall_unc_m, which leaves the map out by design.",
              "- A click is on a frame: at 60 fps the ball moves 15 to 30 cm in one, so a click away from the corner "
              "where the streak turns counts as wall_point's error.",
              "- walltest cannot check that the hit table was built with the wall map in pilot_eye.yaml now: rebuild "
              "the session after any change to wall_px.",
              "- Few hits make wide estimates: a scale from a handful of hits is a first look, not a calibration.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapclick.walltest", description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True, help="the session folder the hit table was built from (read only)")
    ap.add_argument("--hits", help="the hit table (default: the session's built hits.parquet)")
    ap.add_argument("--marks", help="mapclick's wall_marks.yaml (default: data/processed/mapclick/<session>/)")
    ap.add_argument("--out", help="a new folder for walltest.md, walltest.json and wall-calibration.json "
                                  "(default: data/processed/frontier/mapclick/walltest/<session>)")
    ap.add_argument("--mock", action="store_true", help="label everything MOCK")
    a = ap.parse_args(argv)
    out = a.out or str(DEFAULT_OUT / Path(a.session).expanduser().resolve().name)
    try:
        rep = run(a.session, out, hits_path=a.hits, marks_path=a.marks, mock=a.mock)
    except ValueError as exc:
        print(f"mapclick.walltest: {exc}", file=sys.stderr)
        return 2
    c, cf = rep["calibration"], rep["calibration_file"]
    print(f"mapclick.walltest ({rep['label']}, report_only: true) session {rep['session']}: A {c['verdict']['A']}; "
          f"image_scale {c['image_scale']}; wrote {out}"
          + ("" if cf["written"] else f" (no wall-calibration.json: {cf['why_not']})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
