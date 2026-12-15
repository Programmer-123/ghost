"""bounce's pre-registered court test (docs/frontier/BOUNCE.md section 4) on a person's marks, and shotq's
calibration file. Owner: aryan.

    python -m bounce.courttest --session <folder> --bounces <bounces.json> [--marks <bounce_marks.yaml>]
                               --out <dir> [--spot A] [--floor-file F | --autocal A] [--fov DEG] [--mock]

The marks are mapclick's (python -m mapclick <session> ... --marks bounce): for each hit, the ball's centre clicked
at its first floor contact, or why not; plus painted floor points held out of the floor map. They are read here as
a file (nothing imports mapclick). The floor map is rebuilt with bounce's own code and must be the map bounces.json
was made with (the same floor homography), or nothing is scored.

Metric A (image to floor). Each hit the person marked visible is mapped through the same floor map (the ball's
centre on the plane one ball radius up, as bounce maps its own fit). Of those bounce found, the share whose found
point lies within COVER_K x sqrt(fit^2 + time^2 + registration^2) of the hand point on both axes (parts_cm; the map
part is left out, being common to both points); and the share of the visible ones bounce found.
Metric B (the floor map). Each held-out floor point's click, mapped through the map fitted without the held-out
points: the share within COVER_K x the map's own sd at that pixel (bounce.floor.pixel_sd_m) of the painted point.
Bars (pre-registered, unchanged): A coverage >= 0.90 and found >= 0.70; B coverage >= 0.90 over the held-out points
of all sessions tried (this command scores one session). NOT RUN when nothing was marked visible, or no floor point
was held out.

Calibration (bounce-calibration-v1, the contract shotq reads): per axis, scale = max(1.0, median(|err| / sd) /
0.6745), never below 1.0 (calibration only widens): image_scale from A's scored hits for the fit, time and
registration parts; map_scale from B's held-out points for the map part (null without any). calibration.json is
written only when it meets what shotq accepts (calibration_problems): at least one hit scored in Metric A and A not
NOT RUN. When nothing was measured, courttest.md and courttest.json say why and no calibration.json is written.
Added 15 Dec 2026 (additive, the schema unchanged): calibration.json may carry "map_hash", the map-hash-v1 of the
session's pilot_eye.yaml floor_px block the floor map was fitted from (frontier-specs/wall-calibration-v1.md), so
shotq can refuse it once that block changes. It is written only for the session's own floor_px (not for a
--floor-file or --autocal map); a reader must accept a file without it.

Labels: MOCK for a mock session (bounce's rule, or bounces.json says MOCK); MEASURED only when the marks are a
person's (source hand-clicked, mapclick's word, and no machine word in source or clicked_by, bounce's rule) AND the
floor map is a person's clicked floor map from the session (bounce's rule: bounces.json MEASURED, map "clicked floor
map"); else PREDICTED. Report only. Writes courttest.md, courttest.json (and calibration.json) in --out, never over an
existing file (checked before any work), never inside a raw or trials folder, docs/showcase or the session folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bounce import court
from bounce import floor as fl
from bounce import io as bio
from bounce.__main__ import floor_map as bounce_floor_map
from bounce.camera import Camera
from bounce.fit import BALL_R_M, COVER_K

MARKS_SCHEMA = "mapclick-bounce-marks-v1"
HAND_SOURCE = "hand-clicked"  # mapclick.maps.SOURCE, matched as text (nothing may import mapclick)
VISIBLE = "visible"
CAL_SCHEMA = "bounce-calibration-v1"
CAL_KEYS = ("schema", "session", "made_by", "report_only", "created_utc", "label", "n_visible", "n_found", "n_scored",
            "image_scale", "map_scale", "coverage_before", "coverage_after", "bars", "verdict", "note")
OPTIONAL_KEYS = ("map_hash",)  # added 15 Dec 2026: may be absent; nothing else may be added
MAP_HASH_OF = "floor_px"
VERDICTS = ("PASS", "FAIL", "NOT RUN")
MADE_BY = "bounce.courttest"
BARS = {"A_coverage": 0.90, "A_found": 0.70, "B_coverage": 0.90}  # BOUNCE.md section 4, pre-registered
NORMAL_MEDIAN_ABS = 0.6745  # median |z| of a standard normal
IMAGE_PARTS = ("fit", "time", "registration")  # parts_cm rows that A scores (the map part is common to both points)
AXES = ("across", "along")  # parts_cm's columns: court x (across), z (along, from the front wall)
OUTPUTS = ("courttest.md", "courttest.json", "calibration.json")
DEFAULT_OUT = bio.DEFAULT_OUT / "courttest"
MAP_SEED = 1  # the map's sd samples use the seed bounce's finder uses for its map part
HEIGHT_STEP_M = 0.01


class CourtTestError(ValueError):
    """Inputs the court test cannot score, in plain words with what to do."""


@dataclass
class HitScore:
    hit_id: str
    status: str
    found: bool
    scored: bool = False
    why: str = ""
    hand_frame: int | None = None
    bounce_frame: int | None = None
    hand_px: list[float] | None = None
    hand_xz: list[float] | None = None  # court x (from the left wall), z (from the front wall), m
    found_xz: list[float] | None = None
    err_cm: list[float] | None = None  # found - hand: across, along
    sd_cm: list[float] | None = None  # sqrt(fit^2 + time^2 + registration^2): across, along
    ratio: list[float] | None = None  # |err| / sd
    covered: bool | None = None
    covered_after: bool | None = None
    hand_shift_cm_per_cm_up: list[float] | None = None  # how far the hand point moves per cm the ball is higher


@dataclass
class HeldScore:
    name: str
    px: list[float]
    frame: int | None
    true_xz: list[float]
    mapped_xz: list[float] | None = None
    err_cm: list[float] | None = None
    sd_cm: list[float] | None = None
    ratio: list[float] | None = None
    covered: bool | None = None
    covered_after: bool | None = None
    why: str = ""


@dataclass
class Result:
    a_hits: list[HitScore]
    b_points: list[HeldScore]
    b_why: str = ""  # why B could not run at all ('' when it ran or had no points)
    b_map: dict[str, Any] = field(default_factory=dict)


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


def hand_point(cam: Camera, uv: Any, height_m: float = BALL_R_M) -> np.ndarray:
    """The court (x, z) under a clicked ball centre: the ray through the pixel meets the plane one ball radius up,
    as bounce maps its own fit's centre (finder: px = project(B), B one radius up)."""
    return cam.on_plane(np.atleast_2d(np.asarray(uv, float)), height_m)[0, [0, 2]]


def image_sd_cm(parts: dict[str, Any]) -> np.ndarray | None:
    """sqrt(fit^2 + time^2 + registration^2) per axis (across, along), cm; None when a part is missing."""
    try:
        rows = np.array([[float(v) for v in parts[name]] for name in IMAGE_PARTS], float)
    except (KeyError, TypeError, ValueError):
        return None
    if rows.shape != (3, 2) or not np.all(np.isfinite(rows)):
        return None
    return np.sqrt((rows ** 2).sum(axis=0))


def score_hits(rows: dict[str, dict[str, Any]], hits: dict[str, dict[str, Any]], cam: Camera) -> list[HitScore]:
    """Metric A's per-hit numbers (module doc). rows: bounces.json's rows by hit id; hits: the marks."""
    out = []
    for hid, m in hits.items():
        r = rows.get(hid, {})
        hs = HitScore(hid, str(m.get("status")), r.get("found") is True,
                      bounce_frame=r.get("frame") if isinstance(r.get("frame"), int) else None)
        out.append(hs)
        if hs.status != VISIBLE:
            hs.why = "not marked visible"
            continue
        hs.hand_frame = int(m["frame"]) if m.get("frame") is not None else None
        uv = np.array([float(m["u"]), float(m["v"])])
        hs.hand_px = [round(float(c), 2) for c in uv]
        hand = hand_point(cam, uv)
        if not np.all(np.isfinite(hand)):
            hs.why = "the click does not meet the floor through the floor map"
            continue
        hs.hand_xz = [round(float(c), 4) for c in hand]
        up = hand_point(cam, uv, BALL_R_M + HEIGHT_STEP_M)
        hs.hand_shift_cm_per_cm_up = [round(float(abs(c)), 2) for c in (up - hand) / HEIGHT_STEP_M]
        if not hs.found:
            hs.why = f"bounce did not find it: {r.get('why') or 'no row'}"
            continue
        sd = image_sd_cm(r.get("parts_cm") or {})
        xz = r.get("court_xz")
        if sd is None or not isinstance(xz, list) or len(xz) != 2:
            hs.why = "bounces.json lacks parts_cm fit, time and registration or court_xz: rerun bounce"
            continue
        found = np.asarray(xz, float)
        err = 100.0 * (found - hand)
        sd = np.maximum(sd, 1e-6)
        hs.found_xz = [round(float(c), 4) for c in found]
        hs.err_cm = [round(float(c), 3) for c in err]
        hs.sd_cm = [round(float(c), 3) for c in sd]
        hs.ratio = [round(float(c), 4) for c in np.abs(err) / sd]
        hs.covered = covered(err, sd)
        hs.scored = True
    return out


def score_held(cam: Camera, fm: fl.FloorMap, held: dict[str, dict[str, Any]]) -> list[HeldScore]:
    """Metric B's per-point numbers (module doc): each held-out click mapped through fm (the map fitted without
    them) onto the floor, against the painted point, with the map's own sd at that pixel."""
    out = []
    cams = fm.samples(seed=MAP_SEED)
    for name, q in sorted(held.items()):
        uv = np.array([float(q["u"]), float(q["v"])])
        truth = np.asarray(court.POINTS[name], float)[[0, 2]]
        hs = HeldScore(name, [round(float(c), 2) for c in uv], q.get("frame"), [round(float(c), 4) for c in truth])
        out.append(hs)
        mapped = hand_point(cam, uv, 0.0)
        sd = fm.pixel_sd_m(uv[None, :], height_m=0.0, cams=cams)[0]
        if not (np.all(np.isfinite(mapped)) and np.all(np.isfinite(sd))):
            hs.why = "the click does not meet the floor through the floor map"
            continue
        err = 100.0 * (mapped - truth)
        sd = np.maximum(100.0 * sd, 1e-6)
        hs.mapped_xz = [round(float(c), 4) for c in mapped]
        hs.err_cm = [round(float(c), 3) for c in err]
        hs.sd_cm = [round(float(c), 3) for c in sd]
        hs.ratio = [round(float(c), 4) for c in np.abs(err) / sd]
        hs.covered = covered(err, sd)
    return out


def scales_and_cover(items: list[Any]) -> tuple[dict[str, float], float | None, float | None]:
    """The per-axis scale over the scored items, and their coverage before and after it is applied."""
    done = [s for s in items if s.ratio is not None]
    ratios = np.array([s.ratio for s in done], float).reshape(-1, 2)
    sc = {ax: round(scale(ratios[:, i]), 4) for i, ax in enumerate(AXES)}
    for s in done:
        s.covered_after = covered(s.err_cm, s.sd_cm, factor=[sc[ax] for ax in AXES])
    return sc, share([bool(s.covered) for s in done]), share([bool(s.covered_after) for s in done])


def verdicts(n_visible: int, n_found: int, cov_a: float | None, n_held: int, cov_b: float | None,
             b_why: str = "") -> dict[str, dict[str, Any]]:
    """The pre-registered verdicts: PASS, FAIL or NOT RUN, each with why."""
    if n_visible == 0:
        a = ("NOT RUN", "no hit was marked visible")
    elif n_found / n_visible < BARS["A_found"]:
        a = ("FAIL", f"found {n_found} of {n_visible} visible bounces ({n_found / n_visible:.2f} < {BARS['A_found']})")
    elif cov_a is None:
        a = ("NOT RUN", "no found bounce could be scored")
    elif cov_a < BARS["A_coverage"]:
        a = ("FAIL", f"coverage {cov_a:.3f} < {BARS['A_coverage']} (fit, time and registration are overconfident "
                     "on this footage)")
    else:
        a = ("PASS", f"coverage {cov_a:.3f} >= {BARS['A_coverage']} and found {n_found / n_visible:.2f} >= "
                     f"{BARS['A_found']}")
    if b_why:
        b = ("NOT RUN", b_why)
    elif n_held == 0 or cov_b is None:
        b = ("NOT RUN", "no floor point was held out of the map (or none mapped onto the floor)")
    elif cov_b < BARS["B_coverage"]:
        b = ("FAIL", f"coverage {cov_b:.3f} < {BARS['B_coverage']} (the map's stated error is understated)")
    else:
        b = ("PASS", f"coverage {cov_b:.3f} >= {BARS['B_coverage']}")
    return {"A": {"verdict": a[0], "why": a[1]}, "B": {"verdict": b[0], "why": b[1]}}


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def calibration_problems(cal: dict[str, Any], sessions: set[str]) -> list[str]:
    """Why shotq would refuse this calibration (empty when it accepts it): every contract key and no other (but the
    optional map_hash, map-hash-v1 when present), made_by,
    report_only true, scales JSON numbers >= 1.0 (map_scale may be null), verdicts PASS, FAIL or NOT RUN, at least one
    scored hit and Metric A run, and the session one of the given names (session.yaml's session or the folder)."""
    probs = []
    if set(cal) - set(OPTIONAL_KEYS) != set(CAL_KEYS):
        probs.append(f"keys differ from the contract: missing {sorted(set(CAL_KEYS) - set(cal))}, extra "
                     f"{sorted(set(cal) - set(CAL_KEYS) - set(OPTIONAL_KEYS))}")
    if "map_hash" in cal:
        mh = cal["map_hash"]
        if (not isinstance(mh, dict) or set(mh) != {"of", "spot", "sha256"} or mh.get("of") != MAP_HASH_OF
                or not isinstance(mh.get("spot"), str) or not isinstance(mh.get("sha256"), str)
                or len(mh["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in mh["sha256"])):
            probs.append(f"map_hash is not {{of: floor_px, spot, sha256: 64 hex}}: {mh!r}")
    if cal.get("schema") != CAL_SCHEMA or cal.get("made_by") != MADE_BY or cal.get("report_only") is not True:
        probs.append("schema, made_by or report_only is not the contract's")
    if cal.get("label") not in ("MEASURED", "PREDICTED", "MOCK"):
        probs.append(f"label {cal.get('label')!r}")
    if cal.get("session") not in sessions:
        probs.append(f"session {cal.get('session')!r} is not {sorted(sessions)}")
    for key, nullable in (("image_scale", False), ("map_scale", True)):
        sc = cal.get(key)
        if sc is None and nullable:
            continue
        if not isinstance(sc, dict) or set(sc) != set(AXES) or not all(_number(v) and v >= 1.0 for v in sc.values()):
            probs.append(f"{key} is not {{along, across}} numbers >= 1.0: {sc!r}")
    for key in ("n_visible", "n_found", "n_scored"):
        if not isinstance(cal.get(key), int) or isinstance(cal.get(key), bool) or cal[key] < 0:
            probs.append(f"{key} is not a count")
    if cal.get("n_scored") == 0:
        probs.append("no hit was scored in Metric A (nothing measured)")
    ver = cal.get("verdict")
    if not isinstance(ver, dict) or set(ver) != {"A", "B"} or any(v not in VERDICTS for v in ver.values()):
        probs.append(f"verdict {ver!r}")
    elif ver["A"] == "NOT RUN":
        probs.append("Metric A was not run (nothing measured)")
    for key in ("coverage_before", "coverage_after"):
        cov = cal.get(key)
        if (not isinstance(cov, dict) or set(cov) != {"A", "B"} or not _number(cov.get("A"))
                or not (cov.get("B") is None or _number(cov["B"]))):
            probs.append(f"{key} is not {{A: number, B: number or null}}: {cov!r}")
    if cal.get("bars") != BARS:
        probs.append("bars are not the pre-registered ones")
    return probs


# ---- inputs -----------------------------------------------------------------------------------------------------

def read_marks(path: Path) -> dict[str, Any]:
    """mapclick's bounce_marks.yaml, checked for its shape."""
    p = bio.check_read(path)
    if not p.is_file():
        raise CourtTestError(f"{p}: no marks file. Mark the bounces first: python -m mapclick <session> --spot A "
                             "--video <clip> --by <your name> --marks bounce --bounces <bounces.json>")
    data = bio.read_yaml(p)
    if data.get("schema") != MARKS_SCHEMA or not isinstance(data.get("hits"), dict):
        raise CourtTestError(f"{p}: not a mapclick bounce marks file (schema {MARKS_SCHEMA})")
    for hid, m in data["hits"].items():
        if not isinstance(m, dict):
            raise CourtTestError(f"{p}: hit {hid} is not a mapping")
        if m.get("status") == VISIBLE and not all(isinstance(m.get(k), (int, float)) for k in ("u", "v", "frame")):
            raise CourtTestError(f"{p}: hit {hid} is marked visible without frame, u and v")
    held = data.get("held_out") or {}
    if not isinstance(held, dict):
        raise CourtTestError(f"{p}: held_out must map floor point names to clicks")
    for name, q in held.items():
        if name not in court.FLOOR_POINTS:
            raise CourtTestError(f"{p}: held_out {name!r} is not a painted floor point "
                                 f"({', '.join(court.FLOOR_POINTS)})")
        if not isinstance(q, dict) or not all(isinstance(q.get(k), (int, float)) for k in ("u", "v")):
            raise CourtTestError(f"{p}: held_out {name} needs u and v")
    return data


def read_bounces(path: Path) -> dict[str, Any]:
    data = bio.read_json(Path(path))
    if data.get("report_only") is not True or not isinstance(data.get("bounces"), list) or not isinstance(
            data.get("floor_map"), dict):
        raise CourtTestError(f"{path}: not a bounces.json written by python -m bounce")
    return data


def marks_label(marks: dict[str, Any]) -> tuple[bool, str]:
    """(the marks are a person's, why not): mapclick's source word and bounce's machine words."""
    prov = {k: str(marks.get(k) or "") for k in ("source", "clicked_by")}
    if prov["source"] != HAND_SOURCE:
        return False, f"the marks' source is {prov['source']!r}, not {HAND_SOURCE!r} (mapclick's word)"
    if not prov["clicked_by"].strip():
        return False, "the marks name no clicked_by"
    machine = fl.machine_made(prov)
    return (not machine), machine.replace("floor_px", "the marks'")


def label_for(bounces: dict[str, Any], fm: fl.FloorMap, marks: dict[str, Any], mock: bool) -> tuple[str, str]:
    if mock or str(bounces.get("label", "")).upper() == "MOCK":
        return "MOCK", "a mock session (bounce's rule)"
    ok, why = marks_label(marks)
    if not ok:
        return "PREDICTED", why
    if fm.label != fl.MEASURED_OK or bounces.get("label") != "MEASURED":
        return "PREDICTED", f"the floor map is not a person's clicked floor map from the session ({fm.basis})"
    return "MEASURED", "a person's marks and a person's clicked floor map from the session (real recording)"


def _start(raw: dict[str, Any]) -> np.ndarray | None:
    """The fit's starting lens position, as bounce.__main__.floor_map works it out."""
    hand = str(raw.get("hand", "right")).lower()
    phone = raw.get("phone") or {}
    try:
        fh = float(phone["from_forehand_wall_m"])
        return np.array([court.W - fh if hand == "right" else fh, float(phone["height_m"]),
                         float(phone["from_front_wall_m"])])
    except (KeyError, TypeError, ValueError):
        return None


def map_without(folder: Path, raw: dict[str, Any], spot: str, size: tuple[int, int], *, floor_file: Path | None,
                autocal: Path | None, fov: float | None, leave_out: set[str]) -> fl.FloorMap:
    """The floor map as bounce.__main__.floor_map builds it, with the named points left out of the fit (an autocal
    map has no clicks: it is returned as it is). With nothing left out it is bounce's own map (a test checks)."""
    if autocal is not None:
        return bounce_floor_map(folder, raw, spot, size, floor_file=None, autocal=autocal, fov=fov)
    if floor_file is not None:
        data = bio.read_yaml(floor_file)
        block = bio.floor_block(data, spot) if bio.FLOOR_KEY in data else data
        basis = f"clicks from {floor_file.name} (outside the session): PREDICTED"
    else:
        block = bio.floor_block(bio.read_eye(folder), spot)
        basis = ""
    if block is None:
        raise fl.FloorMapError(f"no floor_px block for spot {spot}")
    pts, lines = fl.parse_clicks(block)
    pts = {k: v for k, v in pts.items() if k not in leave_out}
    return fl.solve_clicks(pts, lines, *size, fov_deg=fov, start_c=_start(raw), from_session=floor_file is None,
                           basis=basis, prov=fl.provenance(block))


def same_map(fm: fl.FloorMap, stored: dict[str, Any]) -> str:
    """'' when fm is the floor map bounces.json was made with (its homography and image size), else why not."""
    d = fl.describe(fm)
    try:
        a = np.asarray(d["floor_homography_xz_to_px"], float)
        b = np.asarray(stored["floor_homography_xz_to_px"], float)
        size_ok = list(stored["image_size"]) == list(d["image_size"])
    except (KeyError, TypeError, ValueError):
        return "bounces.json has no floor homography"
    if not size_ok or a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-5):
        return "the floor map rebuilt from the session is not the one bounces.json was made with"
    return ""


# ---- the run ----------------------------------------------------------------------------------------------------

def default_marks(folder: Path) -> Path:
    return bio.REPO / "data" / "processed" / "mapclick" / folder.name / "bounce_marks.yaml"


def run(session: str | Path, bounces_path: str | Path, out: str | Path, *, marks_path: str | Path | None = None,
        spot: str | None = None, floor_file: str | Path | None = None, autocal: str | Path | None = None,
        fov: float | None = None, mock: bool = False, now: datetime | None = None) -> dict[str, Any]:
    folder = bio.check_read(Path(session).expanduser()).resolve()
    out_dir = bio.check_out(out, folder)
    clash = [out_dir / n for n in OUTPUTS if (out_dir / n).exists()]
    if clash:
        raise bio.BounceIOError(f"{out_dir} already holds {', '.join(q.name for q in clash)}: the court test never "
                                "overwrites, give a new --out")
    raw = bio.read_session(folder)
    bounces = read_bounces(Path(bounces_path))
    mpath = Path(marks_path) if marks_path else default_marks(folder)
    marks = read_marks(mpath)
    if str(marks.get("session", folder.name)) != folder.name:
        raise CourtTestError(f"the marks are for session {marks.get('session')}, not {folder.name}")
    clips = [str(c) for c in (bounces.get("clips") or {})]
    if clips and Path(str(marks.get("clip"))).stem.lower() not in {Path(c).stem.lower() for c in clips}:
        raise CourtTestError(f"the marks are for clip {marks.get('clip')}, but bounces.json for {', '.join(clips)}")
    stored = bounces["floor_map"]
    size = tuple(int(v) for v in stored.get("image_size") or marks.get("image_size") or ())
    if len(size) != 2:
        raise CourtTestError("bounces.json does not give the frame size of its floor map")
    if marks.get("image_size") and list(marks["image_size"]) != list(size):
        raise CourtTestError(f"the marks were clicked on {marks['image_size']} frames, bounce's map is for {size}")
    rows = {str(r.get("hit_id")): r for r in bounces["bounces"] if isinstance(r, dict)}
    hits = {str(k): v for k, v in marks["hits"].items()}
    missing = [h for h, m in hits.items() if h not in rows and m.get("status") != "not_marked"]
    if missing:
        raise CourtTestError(f"the marks name hits bounces.json does not have ({', '.join(missing[:5])}): mark the "
                             "hits of the same hit table")
    spot = (spot or str(marks.get("spot") or (raw.get("phone") or {}).get("spot") or "A")).upper()
    ff = Path(floor_file) if floor_file else None
    ac = Path(autocal) if autocal else None
    fm = bounce_floor_map(folder, raw, spot, size, floor_file=ff, autocal=ac, fov=fov)
    why = same_map(fm, stored)
    if why:
        raise CourtTestError(f"{why}: pass the --spot, --floor-file, --autocal and --fov bounce was run with, or "
                             "rerun bounce on the session as it is now")
    is_mock = bio.is_mock(raw, bio.summaries(folder, None), mock)
    label, label_why = label_for(bounces, fm, marks, is_mock)

    a_hits = score_hits(rows, hits, fm.cam)
    held = {str(k): v for k, v in (marks.get("held_out") or {}).items()}
    b_points: list[HeldScore] = []
    b_why, b_map = "", {}
    if held:
        try:
            fm_b = map_without(folder, raw, spot, size, floor_file=ff, autocal=ac, fov=fov, leave_out=set(held))
        except fl.FloorMapError as exc:
            b_why = f"the floor map cannot be fitted without the held-out points ({exc})"
        else:
            b_points = score_held(fm_b.cam, fm_b, held)
            b_map = {"label": fm_b.label, "n_floor_points": fm_b.n_floor_points, "rms_px": fm_b.rms_px,
                     "left_out": sorted(set(held)), "basis": fm_b.basis}
    names = {folder.name} | ({str(raw["session"])} if raw.get("session") else set())
    mh = map_hash(bio.floor_block(bio.read_eye(folder), spot), spot) if ff is None and ac is None else None
    return finish(Result(a_hits, b_points, b_why, b_map), out_dir, folder.name, label, label_why, bounces, marks,
                  fm, {"bounces": str(bounces_path), "marks": str(mpath), "spot": spot}, now, names, mh)


def finish(res: Result, out_dir: Path, session: str, label: str, label_why: str, bounces: dict[str, Any],
           marks: dict[str, Any], fm: fl.FloorMap, inputs: dict[str, Any], now: datetime | None,
           names: set[str] | None = None, mh: dict[str, str] | None = None) -> dict[str, Any]:
    """The numbers, verdicts and calibration from the scores, written to out_dir (calibration.json only when shotq
    would accept it: calibration_problems). mh: the floor_px block's map-hash-v1, written as map_hash when given."""
    vis = [h for h in res.a_hits if h.status == VISIBLE]
    n_found = sum(h.found for h in vis)
    scored = [h for h in vis if h.scored]
    img_scale, cov_a, cov_a_after = scales_and_cover(scored)
    held_done = [p for p in res.b_points if p.ratio is not None]
    if held_done:
        map_scale, cov_b, cov_b_after = scales_and_cover(held_done)
    else:
        map_scale, cov_b, cov_b_after = None, None, None
    v = verdicts(len(vis), n_found, cov_a, len(res.b_points), cov_b, res.b_why)
    created = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    note = (f"Report only. The scales come from at most {len(scored)} scored hits (Metric A) and "
            f"{len(held_done)} held-out floor points (Metric B) of one session ({session}); they never go below 1.0, "
            "so calibration only widens bounce's uncertainty. B's pre-registered bar is over the held-out points of "
            "all sessions tried; this file holds one session. A hand mark carries its own click error, which the "
            f"metric counts as error. Label {label}: {label_why}.")
    if v["A"]["verdict"] == "NOT RUN":
        note += f" Metric A was not run ({v['A']['why']}): image_scale is 1.0, no change."
    if v["B"]["verdict"] == "NOT RUN":
        note += f" Metric B was not run ({v['B']['why']}): map_scale is null."
    calibration = {
        "schema": CAL_SCHEMA, "session": session, "made_by": MADE_BY, "report_only": True, "created_utc": created,
        "label": label, "n_visible": len(vis), "n_found": n_found, "n_scored": len(scored),
        "image_scale": img_scale, "map_scale": map_scale,
        "coverage_before": {"A": _r(cov_a), "B": _r(cov_b)},
        "coverage_after": {"A": _r(cov_a_after), "B": _r(cov_b_after)},
        "bars": dict(BARS), "verdict": {k: v[k]["verdict"] for k in ("A", "B")}, "note": note,
    }
    if mh is not None:
        calibration["map_hash"] = dict(mh)
    measured = len(scored) > 0 and calibration["verdict"]["A"] != "NOT RUN"
    probs = calibration_problems(calibration, names or {session})
    if measured and probs:
        raise CourtTestError(f"the calibration breaks bounce-calibration-v1 ({'; '.join(probs)}): nothing written")
    cal_file = {"written": measured, "path": str(out_dir / "calibration.json") if measured else None,
                "why_not": "" if measured else f"no hit was scored in Metric A ({v['A']['why']}), and shotq refuses "
                "a calibration with nothing measured"}
    statuses: dict[str, int] = {}
    for h in res.a_hits:
        statuses[h.status] = statuses.get(h.status, 0) + 1
    claimed = [h.hit_id for h in res.a_hits if h.found and h.status != VISIBLE and h.status != "not_marked"]
    frames = [h.hand_frame - h.bounce_frame for h in scored if h.hand_frame is not None and h.bounce_frame is not None]
    report = {
        "report_only": True, "label": label, "label_why": label_why, "session": session, "made_by": MADE_BY,
        "created_utc": created, "what": "bounce's pre-registered court test (docs/frontier/BOUNCE.md section 4)",
        "inputs": {**inputs, "marks_clicked_by": marks.get("clicked_by"), "marks_source": marks.get("source"),
                   "marks_date": marks.get("date"), "clip": marks.get("clip"), "bounces_label": bounces.get("label")},
        "floor_map": fl.describe(fm),
        "map_hash": dict(mh) if mh is not None else None,
        "map_hash_why": "" if mh is not None else "the floor map is not the session's own floor_px (a floor file or "
                        "autocal), so no hash: shotq cannot check it against the session",
        "bars": dict(BARS), "cover_k": COVER_K, "verdicts": v,
        "metric_a": {"n_marked": len(res.a_hits), "statuses": statuses, "n_visible": len(vis), "n_found": n_found,
                     "found_share": _r(n_found / len(vis)) if vis else None, "n_scored": len(scored),
                     "coverage": _r(cov_a), "coverage_after": _r(cov_a_after), "image_scale": img_scale,
                     "median_ratio": _medians(scored),
                     "frame_diff_hand_minus_bounce": {"n": len(frames), "median": _r(np.median(frames)) if frames
                                                      else None, "max_abs": int(max(map(abs, frames))) if frames
                                                      else None},
                     "claimed_where_marked_not_visible": claimed,
                     "hits": [asdict(h) for h in res.a_hits]},
        "metric_b": {"n_held_out": len(res.b_points), "n_scored": len(held_done), "coverage": _r(cov_b),
                     "coverage_after": _r(cov_b_after), "map_scale": map_scale, "why_not_run": res.b_why,
                     "map_without_held_out": res.b_map, "median_ratio": _medians(held_done),
                     "points": [asdict(p) for p in res.b_points]},
        "calibration": calibration, "calibration_file": cal_file,
    }
    bio.write_json(out_dir / "courttest.json", report)
    if cal_file["written"]:
        bio.write_json(out_dir / "calibration.json", calibration)
    bio.write_new(out_dir / "courttest.md", format_md(report))
    return report


def _r(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    f = float(x)
    return round(f, nd) if math.isfinite(f) else None


def _medians(items: list[Any]) -> dict[str, float] | None:
    done = [s.ratio for s in items if s.ratio is not None]
    if not done:
        return None
    r = np.asarray(done, float)
    return {ax: round(float(np.median(r[:, i])), 4) for i, ax in enumerate(AXES)}


def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def format_md(rep: dict[str, Any]) -> str:
    """The plain report."""
    a, b, c, v = rep["metric_a"], rep["metric_b"], rep["calibration"], rep["verdicts"]
    lines = [f"# bounce court test: {rep['session']} ({rep['label']}, report only)", "",
             f"Made by {rep['made_by']} at {rep['created_utc']}. {rep['what']}. Label {rep['label']}: "
             f"{rep['label_why']}. Marks by {rep['inputs'].get('marks_clicked_by')} "
             f"({rep['inputs'].get('marks_source')}), clip {rep['inputs'].get('clip')}. Nothing here feeds "
             "results.json, the coach or the trials.", "",
             "## Verdicts (bars pre-registered in BOUNCE.md section 4)", "",
             "| Test | What | Value | Bar | Verdict |", "|---|---|---|---|---|",
             f"| A coverage | found point within {rep['cover_k']} x sqrt(fit^2 + time^2 + registration^2) of the hand "
             f"point, both axes | {_f(a['coverage'])} ({a['n_scored']} scored) | >= {rep['bars']['A_coverage']} | "
             f"{v['A']['verdict']} |",
             f"| A found | visible bounces bounce found | {_f(a['found_share'])} ({a['n_found']} of {a['n_visible']}) "
             f"| >= {rep['bars']['A_found']} | |",
             f"| B coverage | held-out floor point within {rep['cover_k']} x the map's sd | {_f(b['coverage'])} "
             f"({b['n_scored']} points) | >= {rep['bars']['B_coverage']} | {v['B']['verdict']} |", "",
             f"A: {v['A']['why']}. B: {v['B']['why']}.", "",
             "## Calibration for shotq (calibration.json, bounce-calibration-v1)", "",
             "calibration.json written." if rep["calibration_file"]["written"] else
             f"**No calibration.json written**: {rep['calibration_file']['why_not']}. The numbers it would hold:", "",
             f"- image_scale (fit, time, registration): across {c['image_scale']['across']}, along "
             f"{c['image_scale']['along']}",
             f"- map_scale (map part): {c['map_scale'] if c['map_scale'] is not None else 'null (no held-out point)'}",
             f"- coverage before: A {_f(c['coverage_before']['A'])}, B {_f(c['coverage_before']['B'])}; after the "
             f"scales: A {_f(c['coverage_after']['A'])}, B {_f(c['coverage_after']['B'])}",
             f"- {c['note']}",
             "- map_hash: " + (f"floor_px spot {rep['map_hash']['spot']}, sha256 {rep['map_hash']['sha256']} (shotq "
                               "refuses this calibration once the session's floor_px changes)" if rep.get("map_hash")
                               else f"none ({rep.get('map_hash_why')})"), "",
             "## Metric A, hit by hit", "",
             f"The person's statuses: {a['statuses']}. Hits bounce claimed where the person marked no visible bounce: "
             f"{', '.join(a['claimed_where_marked_not_visible']) or 'none'}. Hand frame minus bounce's frame on scored "
             f"hits: median {a['frame_diff_hand_minus_bounce']['median']}, largest "
             f"{a['frame_diff_hand_minus_bounce']['max_abs']}.", "",
             "| hit | status | found | hand frame | bounce frame | error across, along (cm) | sd across, along (cm) "
             "| covered | hand point moves per cm higher (cm) | why not scored |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for h in a["hits"]:
        lines.append(f"| {h['hit_id']} | {h['status']} | {'yes' if h['found'] else 'no'} | {h['hand_frame']} | "
                     f"{h['bounce_frame']} | {_pair(h['err_cm'])} | {_pair(h['sd_cm'])} | "
                     f"{'' if h['covered'] is None else ('yes' if h['covered'] else 'no')} | "
                     f"{_pair(h['hand_shift_cm_per_cm_up'])} | {h['why']} |")
    lines += ["", "## Metric B, held-out floor point by point", ""]
    if b["why_not_run"]:
        lines.append(f"Not run: {b['why_not_run']}.")
    elif not b["points"]:
        lines.append("No floor point was held out.")
    else:
        mw = b["map_without_held_out"]
        lines += [f"Map fitted without {', '.join(mw.get('left_out', []))}: {mw.get('label')}, "
                  f"{mw.get('n_floor_points')} floor points, rms {_f(mw.get('rms_px'), 2)} px.", "",
                  "| point | click (px) | error across, along (cm) | map sd across, along (cm) | covered |",
                  "|---|---|---|---|---|"]
        for p in b["points"]:
            lines.append(f"| {p['name']} | {_pair(p['px'], 1)} | {_pair(p['err_cm'])} | {_pair(p['sd_cm'])} | "
                         f"{'' if p['covered'] is None else ('yes' if p['covered'] else 'no')} {p['why']} |")
    lines += ["", "## How to read this", "",
              "- Error is bounce's found floor point minus the hand point, both mapped through the same floor map, so "
              "the map's own error cancels; that is why the map part is left out of A's sd.",
              "- A hand click at 60 fps can only be on a frame near the contact: the last column says how many cm the "
              "hand point moves along the court for each cm the ball's centre is above its contact height.",
              "- Few hits make wide estimates: a scale from a handful of hits is a first look, not a calibration.", ""]
    return "\n".join(lines)


def _pair(p: Any, nd: int = 2) -> str:
    return "" if p is None else f"{p[0]:.{nd}f}, {p[1]:.{nd}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bounce.courttest", description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True, help="the session folder bounce was run on (read only)")
    ap.add_argument("--bounces", required=True, help="the bounces.json python -m bounce wrote for the session")
    ap.add_argument("--marks", help="mapclick's bounce_marks.yaml (default: data/processed/mapclick/<session>/)")
    ap.add_argument("--out", help="a new folder for courttest.md, courttest.json and calibration.json "
                                  "(default: data/processed/frontier/bounce/courttest/<session>)")
    ap.add_argument("--spot", help="the phone spot of the floor map (default: the marks' spot)")
    ap.add_argument("--floor-file", help="as given to bounce, when bounce read its map from a clicks file")
    ap.add_argument("--autocal", help="as given to bounce, when bounce read its map from autocal")
    ap.add_argument("--fov", type=float, help="as given to bounce")
    ap.add_argument("--mock", action="store_true", help="label everything MOCK")
    a = ap.parse_args(argv)
    out = a.out or str(DEFAULT_OUT / Path(a.session).expanduser().resolve().name)
    try:
        rep = run(a.session, a.bounces, out, marks_path=a.marks, spot=a.spot, floor_file=a.floor_file,
                  autocal=a.autocal, fov=a.fov, mock=a.mock)
    except ValueError as exc:
        print(f"bounce.courttest: {exc}", file=sys.stderr)
        return 2
    c, cf = rep["calibration"], rep["calibration_file"]
    print(f"bounce.courttest ({rep['label']}, report_only: true) session {rep['session']}: A {c['verdict']['A']}, "
          f"B {c['verdict']['B']}; image_scale {c['image_scale']}, map_scale {c['map_scale']}; wrote {out}"
          + ("" if cf["written"] else f" (no calibration.json: {cf['why_not']})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
