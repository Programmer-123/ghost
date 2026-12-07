"""All of twoview's file reading and writing: session.yaml, detection folders, tie files, reports. Owner: aryan.

Nothing here writes into data/raw or over an existing processed file: reports go only where the
caller's --json or --out says. The detection folder layout that `twoview.validate --real` reads is
described at read_detections. The clock tie for real clips comes from `python -m secondcam.hometest`
(read_tie reads its --json output); this package does not find sounds in audio.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.geometry import Geometry, load_geometry

from twoview.court import LANDMARKS, from_tape
from twoview.errors import InputError

DETECTIONS_FILE = "detections.json"
TIE_FLOOR_S = 0.0005  # the sound tie is never trusted closer than this before the motion refines it
TIE_NO_TRAVEL_S = 0.005  # extra doubt when the sound's travel time was left in the tie


@dataclass(frozen=True)
class Session:
    """session.yaml as twoview uses it. Positions are in the right-hander's court (a left-hander's is mirrored)."""

    hand: str
    phone: np.ndarray
    contact: np.ndarray
    target: np.ndarray
    sound_speed: float
    geometry: Geometry = field(repr=False, default=None)


def read_session(path: str | Path) -> Session:
    """Read session.yaml with the repo's own reader (acoustic.geometry)."""
    try:
        g = load_geometry(path)
    except (OSError, ValueError) as e:
        raise InputError(f"could not read the session file {path}: {e}") from None

    def right(p: np.ndarray) -> np.ndarray:
        return from_tape(g.forehand_x(p[0]), p[2], p[1], "R")

    return Session(hand="R" if g.hand == "right" else "L", phone=right(g.phone), contact=right(g.contact),
                   target=right(g.target), sound_speed=g.c, geometry=g)


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a report as JSON. Every twoview report carries report_only: true."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def plain(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"cannot write {type(o).__name__} as JSON")

    p.write_text(json.dumps({"report_only": True, **payload}, indent=2, default=plain) + "\n", encoding="utf-8")
    return p


@dataclass
class Detections:
    """One camera's detections for a block of swings, as read from a detection folder."""

    folder: Path
    width: int
    height: int
    fps: float
    fov_deg: float | None  # the sidecar's video.field_of_view_deg, when there was a sidecar
    readout_s: float
    exposure_s: float
    clicks: dict[str, tuple[float, float]]  # court landmark name -> pixel
    lens_position: np.ndarray | None  # tape-measured lens position as court xyz (the real court, not mirrored)
    lens_position_sd_m: float
    swings: list[dict[str, Any]]  # each: t_contact_s (or None), frame_times_s (n,), tracks {name: (n, 2), NaN = none}
    label: str = "REAL"  # "MOCK" for made-up detections; anything else means they came from a real recording


def read_detections(folder: str | Path, hand: str = "R") -> Detections:
    """Read <folder>/detections.json, one camera's 2D detections. hand says which side wall is the forehand's.

    The file is JSON with three parts. Every time is in seconds on that clip's own audio clock (0 is the
    clip's first audio sample; a GhostCapture sidecar's frames.frame_times_us gives the frames).

        "camera":  width, height, fps; optional field_of_view_deg (the sidecar's video.field_of_view_deg),
                   readout_ms, shutter_s, and a tape-measured lens_position {from_front_wall_m,
                   from_forehand_wall_m, height_m} with lens_position_sd_m
        "clicks":  {landmark name: [u, v]} for six or more of court.LANDMARKS, clicked in one frame
        "swings":  a list, one entry per swing: t_contact_s (camera A's folder only; the moment of contact),
                   frame_times_s [n], and tracks {name: [[u, v] or null, ...]} with n entries each. Track names
                   are MediaPipe joint indices as text ("16" is the right wrist), "hoop_tip", "hoop_throat",
                   "hoop_left", "hoop_right" for the racket, and "ball".
        "label":   "MOCK" for made-up detections. Leave it out (or write "REAL") for detections found in a real
                   recording: validate --real then labels its lines PREDICTED, never MEASURED (that word is kept
                   for the counted measurement code)
    """
    path = Path(folder) / DETECTIONS_FILE
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise InputError(f"could not read {path}: {e}. A detection folder holds one file, {DETECTIONS_FILE} "
                         "(see twoview.io.read_detections for its layout).") from None
    except json.JSONDecodeError as e:
        raise InputError(f"{path} is not valid JSON ({e}).") from None
    try:
        cam = d["camera"]
        width, height, fps = int(cam["width"]), int(cam["height"]), float(cam["fps"])
    except (KeyError, TypeError, ValueError):
        raise InputError(f"{path} needs a \"camera\" part with width, height and fps.") from None
    clicks = {str(k): (float(v[0]), float(v[1])) for k, v in (d.get("clicks") or {}).items()}
    unknown = [k for k in clicks if k not in LANDMARKS]
    if unknown:
        raise InputError(f"{path}: unknown court landmark(s) {unknown}. The names are: {', '.join(LANDMARKS)}.")
    lens = cam.get("lens_position")
    if lens is not None:
        try:
            lens = from_tape(float(lens["from_forehand_wall_m"]), float(lens["from_front_wall_m"]),
                             float(lens["height_m"]), hand)
        except (KeyError, TypeError, ValueError) as e:
            raise InputError(f"{path}: lens_position needs from_front_wall_m, from_forehand_wall_m and height_m "
                             f"inside the court ({e}).") from None
    swings = []
    for k, sw in enumerate(d.get("swings") or []):
        try:
            times = np.asarray(sw["frame_times_s"], float)
            tracks = {}
            for name, pts in sw["tracks"].items():
                uv = np.array([[np.nan, np.nan] if q is None else [float(q[0]), float(q[1])] for q in pts], float)
                if uv.shape != (len(times), 2):
                    raise ValueError(f"track {name} has {len(uv)} entries for {len(times)} frames")
                tracks[str(name)] = uv
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise InputError(f"{path}: swing {k} is malformed ({e}). Each swing needs frame_times_s and tracks with "
                             "one [u, v] or null per frame.") from None
        tc = sw.get("t_contact_s")
        swings.append({"t_contact_s": None if tc is None else float(tc), "frame_times_s": times, "tracks": tracks})
    if not swings:
        raise InputError(f"{path} holds no swings.")
    fov = cam.get("field_of_view_deg")
    return Detections(folder=Path(folder), width=width, height=height, fps=fps,
                      fov_deg=None if fov is None else float(fov), readout_s=float(cam.get("readout_ms", 0.0)) / 1e3,
                      exposure_s=float(cam.get("shutter_s", 1e-3)),
                      clicks=clicks, lens_position=lens, lens_position_sd_m=float(cam.get("lens_position_sd_m", 0.03)),
                      swings=swings, label=str(d.get("label", "REAL")))


def write_detections(folder: str | Path, camera: dict[str, Any], clicks: dict[str, Any], swings: list[dict[str, Any]],
                     label: str) -> Path:
    """Write a detection folder in the layout read_detections reads. NaN pixels become null."""
    def pts(uv: np.ndarray) -> list[Any]:
        return [None if not np.isfinite(q).all() else [round(float(q[0]), 3), round(float(q[1]), 3)] for q in uv]

    out = [{"t_contact_s": sw.get("t_contact_s"), "frame_times_s": [float(t) for t in sw["frame_times_s"]],
            "tracks": {k: pts(v) for k, v in sw["tracks"].items()}} for sw in swings]
    path = Path(folder) / DETECTIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"report_only": True, "label": label, "camera": camera,
            "clicks": {k: [float(v[0]), float(v[1])] for k, v in clicks.items()}, "swings": out}
    path.write_text(json.dumps(body) + "\n", encoding="utf-8")
    return path


def read_tie(path: str | Path | None = None, offset_s: float | None = None, drift_ppm: float | None = None,
             sd_ms: float | None = None, block: str | None = None) -> tuple[tuple[float, float], float, str]:
    """The sound tie that starts the motion refinement: ((a, b), sd in seconds, where it came from).

    Either the --json output of `python -m secondcam.hometest` or plain numbers. That file holds one pair of
    clips per block, the oldest first. The last pair is used unless `block` names another: a piece of text that
    is in exactly one pair's file names (say "B03"). Its model, on each clip's own audio clock, is
    second_s = offset_s + (1 + drift_ppm / 1e6) x phone_s, which is this package's own = a + b x master with
    a = offset_s and b = 1 + drift_ppm / 1e6.
    """
    if path is not None:
        how = ("It should be the --json output of `python -m secondcam.hometest`, whose pairs hold offset_s and "
               "drift_ppm. Or pass --offset-s and --drift-ppm.")
        try:
            pairs = list(json.loads(Path(path).read_text(encoding="utf-8"))["pairs"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            raise InputError(f"could not read a clock tie from {path} ({type(e).__name__}: {e}). {how}") from None
        names = [f"{q.get('main', '?')} with {q.get('second', '?')}" if isinstance(q, dict) else "?" for q in pairs]
        hits = [k for k, name in enumerate(names) if block is None or block in name]
        if not pairs or (block is not None and len(hits) != 1):
            raise InputError(f"{path} holds {len(pairs)} pair(s) of clips" + ("" if block is None else
                             f" and --tie-block {block!r} names {len(hits)} of them (it must name exactly one)")
                             + ". The pairs: " + ("; ".join(names) or "none") + f". {how}")
        pair = pairs[hits[-1]]
        try:
            a, ppm = float(pair["offset_s"]), float(pair.get("drift_ppm") or 0.0)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise InputError(f"could not read a clock tie from {path} ({type(e).__name__}: {e}). {how}") from None
        unc = pair.get("offset_mid_unc_ms")
        sd = max(float(unc) / 1e3 if unc is not None else 0.003, TIE_FLOOR_S)
        note = f"secondcam.hometest ({Path(path).name}" + (f", {names[hits[-1]]})" if "main" in pair else ")")
        if not pair.get("sound_travel_taken_out", False):
            sd = float(np.hypot(sd, TIE_NO_TRAVEL_S))
            note += ", sound travel left in, so the tie is trusted less"
        if not pair.get("drift_fitted", True):
            note += ", drift not fitted"
    elif offset_s is not None:
        a, ppm, sd, note = float(offset_s), float(drift_ppm or 0.0), 0.003, "--offset-s and --drift-ppm"
    else:
        raise InputError("the two clocks need a first tie: pass --tie-json (the --json output of "
                         "`python -m secondcam.hometest`) or --offset-s with --drift-ppm.")
    if sd_ms is not None:
        sd = float(sd_ms) / 1e3
    return (a, 1.0 + ppm * 1e-6), sd, note
