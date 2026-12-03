"""Read-only data for the Ghost page's front-wall panel and three-clock strip (plan v3, Prompt 11 items 4 and 5).

    GET /measure/wall              where each of the player's hits struck the front wall, the target and the court
    GET /measure/clocks/{hit_id}   one hit's three clocks around contact: sound level, video frame ticks, watch samples

Mounted by pipeline/server.py. Nothing here measures a hit again or writes a file: it reads what
measure.build already wrote and the session's own recordings.

The front wall (`wall_points`)
------------------------------
Every hit of the player's session (coach.hits.load_table, so a reference player's rows never appear),
with the hit table's wall_x_m (from the side wall on the player's forehand side), wall_y_m (above the
floor), wall_unc_m, miss_m and src_wall_point (`auto`, or `hand` for a point clicked by hand on the
video). A hit with no wall point keeps its place in the list with `why_not`: the first flag that
mentions the wall point ("wall point not measured yet" today), else "wall point failed" or "not in the
hit table". The court lines come from services/physics/ball.py (and the service line from
acoustic/geometry.py), the target from session.yaml (labelled MEASURED when tape-measured, ASSUMED or
MOCK otherwise). Numbers from the MOCK fixture table are labelled MOCK.

The three clocks (`three_clocks`)
---------------------------------
All three on the phone's audio clock, the master clock, within WINDOW_S of the hit table's t_contact_s
(the racket sound's onset as the phone heard it):

- sound: the clip's own audio, as an RMS level in SOUND_BIN_S bins, in dB below full scale (dBFS);
- frames: each video frame's time from the GhostCapture sidecar (measure.frames.frame_clock, the same
  clock measure.build uses), the hit table's contact_frame, and any stretch with dropped frames;
- watch: each real watch sample (wrist.load), put on the phone's clock with the clip's fitted clock
  line from data/processed/sessions/<session>/sync/<clip stem>.json (written by measure.build), as the
  forearm's total turn rate |gyro| in deg/s. Grid points inside a gap in the recording (Recording.gaps,
  PR #37) are made up by interpolation, so they are left out, and the gaps are listed on the phone's
  clock so the page can draw them as gaps.

`clock` holds the clock fit's numbers: how far the watch mapping could be off at contact (the same
sync_unc_s the hit table's sync_unc_ms comes from), the drift, how many events the fit matched, and
the sound's travel time from the racket to the phone (`sound_delay_ms`). The fit took that travel time
off every sound before matching, so the watch and the frames show the moment of contact itself, while
the racket sound arrives sound_delay_ms later (about 13 ms from 4.5 m).

A lane that can't be built is null, and `missing` says why ("no watch file", "watch clock not fitted
for this clip", ...). A MOCK hit table has no recordings, so the route answers 404 with the reason, and
the page then shows its own clearly labelled MOCK example.

Response shapes (the page's TypeScript types are in app/ghost/wall-clocks.ts):

    /measure/wall   {session, mock, label, hand, player,
                     court: {width_m, tin_m, service_line_m, out_line_m, x_from, source},
                     target: {wall_x_m, wall_y_m, label},
                     hits: [{hit_id, block, hit_no, clean, wall_x_m, wall_y_m, wall_unc_m, miss_m,
                             src_wall_point, label, why_not}],
                     measured, hand_clicked, not_measured, why_not: [[reason, count], ...]}

    /measure/clocks/{hit_id}
                    {label, hit_id, session, clip, block, t_contact_s, t_wall_s, window_s: [-0.3, 0.3],
                     sound:  {t_s[], level_db[], bin_ms, rate_hz, unit, peak_db, peak_t_s} | null,
                     frames: {t_s[], first_index, fps, source, contact_frame, contact_frame_t_s, gaps_s} | null,
                     watch:  {t_s[], rate_dps[], rate_hz, device, quantity, gaps_s, peak_rate_dps, peak_t_s,
                              label} | null,
                     clock:  {offset_unc_ms, sync_unc_ms_table, drift_ppm, method, n_events, rms_ms, label,
                              sound_delay_ms, sound_delay_basis},
                     missing: {sound?, frames?, watch?}}

Run the service from services/ (python -m uvicorn pipeline.server:app --port 8000), then open
http://localhost:8000/measure/wall or /measure/clocks/<hit_id>.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi import APIRouter, HTTPException

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, HitTable, HitTableError, finite, load_table

WINDOW_S = 0.300  # the strip shows contact +- 300 ms
MAX_WINDOW_S = 1.0
SOUND_BIN_S = 0.0005  # 0.5 ms RMS bins: 24 samples at 48 kHz
SILENCE_DB = -100.0  # the floor for a bin of digital silence
FRAME_GAP = 1.5  # two frames further apart than this many frame steps: dropped frames between them

router = APIRouter(prefix="/measure", tags=["measure"])


class ClocksUnavailable(LookupError):
    """No recording to build the strip from: the MOCK table, a missing session folder or clip."""


# ---- the front wall -------------------------------------------------------------------------------------

def _why_no_point(row: dict[str, Any]) -> str:
    for flag in str(row.get("flags") or "").split(";"):
        if "wall point" in flag:
            return flag.strip()
    return "wall point failed" if row.get("src_wall_point") == "failed" else "not in the hit table"


def wall_points(table: HitTable) -> dict[str, Any]:
    """Every hit's front-wall point, the target and the court lines (see the module docstring)."""
    from acoustic.geometry import SERVICE_LINE_M
    from physics.ball import COURT_WIDTH_M, FRONT_OUT_M, TIN_M

    geo = table.geometry
    hits, why = [], Counter()
    for r in table.rows:
        x, y = finite(r.get("wall_x_m")), finite(r.get("wall_y_m"))
        has = x is not None and y is not None
        reason = None if has else _why_no_point(r)
        if reason:
            why[reason] += 1
        hits.append({
            "hit_id": str(r.get("hit_id")), "block": str(r.get("block")),
            "hit_no": None if finite(r.get("hit_no")) is None else int(r["hit_no"]),
            "clean": r.get("clean") is True,
            "wall_x_m": x, "wall_y_m": y,
            "wall_unc_m": finite(r.get("wall_unc_m")) if has else None,
            "miss_m": finite(r.get("miss_m")) if has else None,
            "src_wall_point": r.get("src_wall_point"),
            "label": table.data_label if has else None,
            "why_not": reason,
        })
    measured = sum(h["label"] is not None for h in hits)
    return {
        "session": table.session, "mock": table.mock, "label": table.data_label, "hand": geo.hand,
        "player": table.player,
        "court": {"width_m": COURT_WIDTH_M, "tin_m": TIN_M, "service_line_m": SERVICE_LINE_M,
                  "out_line_m": FRONT_OUT_M, "x_from": "forehand side wall",
                  "source": "services/physics/ball.py and acoustic/geometry.py"},
        "target": {"wall_x_m": round(geo.forehand_x(float(geo.target[0])), 3),
                   "wall_y_m": round(float(geo.target[1]), 3), "label": table.geometry_label},
        "hits": hits,
        "measured": measured,
        "hand_clicked": sum(h["label"] is not None and h["src_wall_point"] == "hand" for h in hits),
        "not_measured": len(hits) - measured,
        "why_not": [[reason, n] for reason, n in why.most_common()],
    }


# ---- the three clocks ------------------------------------------------------------------------------------

def _r(values: np.ndarray, nd: int) -> list[float]:
    return [round(float(v), nd) for v in values]


def sound_lane(samples: np.ndarray, rate: int, a: float, b: float, bin_s: float = SOUND_BIN_S) -> dict[str, Any] | None:
    """RMS level in dBFS, one value per bin_s bin, for audio-clock times a..b. None when a..b misses the recording."""
    n = max(1, int(round(bin_s * rate)))
    i0 = max(0, int(math.floor(a * rate)))
    i1 = min(len(samples), int(math.ceil(b * rate)))
    bins = (i1 - i0) // n
    if bins < 2:
        return None
    x = np.asarray(samples[i0:i0 + bins * n], float).reshape(bins, n)
    rms = np.sqrt(np.mean(x * x, axis=1))
    db = np.maximum(20.0 * np.log10(np.maximum(rms, 1e-12)), SILENCE_DB)
    t = (i0 + (np.arange(bins) + 0.5) * n) / rate
    k = int(np.argmax(db))
    return {"t_s": _r(t, 5), "level_db": _r(db, 1), "bin_ms": round(1000.0 * n / rate, 3), "rate_hz": int(rate),
            "unit": "dBFS", "quantity": f"RMS level in {1000.0 * n / rate:g} ms bins, dB below full scale",
            "peak_db": round(float(db[k]), 1), "peak_t_s": round(float(t[k]), 5)}


def frames_lane(t_frames: np.ndarray, fps: float, source: str, a: float, b: float,
                contact_frame: int | None) -> dict[str, Any] | None:
    """Frame times within a..b, the hit table's contact frame, and stretches with dropped frames."""
    t_frames = np.asarray(t_frames, float)
    idx = np.flatnonzero((t_frames >= a) & (t_frames <= b))
    if idx.size == 0:
        return None
    t = t_frames[idx]
    step = 1.0 / fps
    gaps = [[round(float(t[i]), 6), round(float(t[i + 1]), 6)] for i in np.flatnonzero(np.diff(t) > FRAME_GAP * step)]
    cf_t = None
    if contact_frame is not None and 0 <= contact_frame < t_frames.size:
        cf_t = round(float(t_frames[contact_frame]), 6)
    return {"t_s": _r(t, 6), "first_index": int(idx[0]), "fps": round(float(fps), 3), "source": source,
            "contact_frame": contact_frame, "contact_frame_t_s": cf_t, "gaps_s": gaps}


def watch_lane(rec: Any, fit: Any, a: float, b: float) -> dict[str, Any] | None:
    """The watch's real samples within phone times a..b, as |gyro| in deg/s, and its gaps on the phone's clock."""
    t_w = np.asarray(rec.t, float)
    gaps_w = tuple(getattr(rec, "gaps", ()) or ())
    real = np.ones(t_w.size, bool)
    for g0, g1 in gaps_w:  # grid points strictly inside a gap were interpolated, not recorded
        real &= ~((t_w > g0) & (t_w < g1))
    t_p = np.asarray(fit.to_phone(t_w), float)
    sel = real & (t_p >= a) & (t_p <= b)
    gaps = []
    for g0, g1 in gaps_w:
        p0, p1 = float(fit.to_phone(g0)), float(fit.to_phone(g1))
        if p0 < b and p1 > a:
            gaps.append([round(max(p0, a), 6), round(min(p1, b), 6)])
    if not sel.any() and not gaps:
        return None
    rate = np.degrees(np.linalg.norm(np.asarray(rec.gyro, float)[sel], axis=1))
    k = int(np.argmax(rate)) if rate.size else None
    return {"t_s": _r(t_p[sel], 6), "rate_dps": _r(rate, 1), "rate_hz": round(float(rec.rate_hz), 2),
            "device": getattr(rec, "device", "phone"),
            "quantity": "the forearm's total turn rate, |gyro| over all three axes, deg/s",
            "gaps_s": gaps,
            "peak_rate_dps": None if k is None else round(float(rate[k]), 1),
            "peak_t_s": None if k is None else round(float(t_p[sel][k]), 6),
            "label": "MOCK" if getattr(rec, "mock", False) else "MEASURED"}


# One clip holds many hits and one watch export often covers the whole session, so the last few files
# read are kept (keyed by their modification time, so a rebuilt file is read again).

@lru_cache(maxsize=2)
def _audio(path: str, mtime: float) -> tuple[np.ndarray, int]:
    from acoustic.audio import load_audio

    audio = load_audio(path, check_slowed=False)  # measure.build already refused slowed-down clips
    return audio.samples.astype(np.float32), audio.rate  # float32: a 4-minute clip is 46 MB, not 92


def _load_audio(clip: Path) -> tuple[np.ndarray, int]:
    return _audio(str(clip), clip.stat().st_mtime)


@lru_cache(maxsize=2)
def _recording(path: str, mtime: float) -> Any:
    from wrist.load import load_recording

    return load_recording(path, device="auto")


@lru_cache(maxsize=2)
def _session(folder: str, stamp: tuple[float, ...]) -> Any:
    from measure.session import load_session

    return load_session(folder)


def _load_session(folder: Path) -> Any:
    """measure.session.load_session, read again whenever session.yaml or the phone or watch folder changes."""
    parts = [folder / "session.yaml", folder / "phone", folder / "watch"]
    return _session(str(folder), tuple(p.stat().st_mtime if p.exists() else 0.0 for p in parts))


def _load_frames(take: Any) -> Any:
    from measure.frames import frame_clock
    from sync.run import media_info

    return frame_clock(take.clip, take.sidecar, media_info(take.clip))


def _load_recording(path: Path) -> Any:
    return _recording(str(path), path.stat().st_mtime)


def three_clocks(table: HitTable, hit_id: str, *, window_s: float = WINDOW_S,
                 raw_dir: Path | None = None, processed_dir: Path | None = None,
                 audio_fn: Callable[[Path], tuple[np.ndarray, int]] | None = None,
                 frames_fn: Callable[[Any], Any] | None = None,
                 recording_fn: Callable[[Path], Any] | None = None) -> dict[str, Any]:
    """One hit's sound level, frame ticks and watch samples within window_s of contact (module docstring).

    Raises HitTableError for an unknown hit and ClocksUnavailable when there is no recording to read.
    The *_fn arguments stand in for the file readers in tests.
    """
    from acoustic.audio import SlowedAudioError
    from measure.frames import FrameError
    from measure.session import SessionError
    from measure.watch import Track, clock_fit_from_sync, sync_unc_s
    from reference.hands import geometry_for
    from sync.run import sound_delay

    if table.mock:
        raise ClocksUnavailable("the hit table is the MOCK fixture, which has no recordings to read")
    row = table.row(hit_id)
    t_c = finite(row.get("t_contact_s"))
    if t_c is None:
        raise ClocksUnavailable(f"hit {hit_id} has no contact time")
    raw_dir = RAW_SESSIONS if raw_dir is None else raw_dir
    processed_dir = PROCESSED_SESSIONS if processed_dir is None else processed_dir
    try:
        session = _load_session(raw_dir / table.session)
    except SessionError as exc:
        raise ClocksUnavailable(f"the session's recordings are not on this computer: {exc}") from None
    take = next((t for t in session.takes if t.clip.name == row.get("clip")), None)
    if take is None:
        raise ClocksUnavailable(f"clip {row.get('clip')} is not in {raw_dir / table.session}")

    a, b = t_c - window_s, t_c + window_s
    missing: dict[str, str] = {}
    out: dict[str, Any] = {
        "label": "MEASURED", "hit_id": str(row["hit_id"]), "session": table.session, "clip": take.clip.name,
        "block": take.block, "t_contact_s": t_c, "t_wall_s": finite(row.get("t_wall_s")),
        "window_s": [-window_s, window_s], "sound": None, "frames": None, "watch": None, "clock": None,
        "missing": missing,
    }

    try:
        samples, rate = (audio_fn or _load_audio)(take.clip)
        out["sound"] = sound_lane(samples, rate, a, b)
        if out["sound"] is None:
            missing["sound"] = "contact outside the sound recording"
    except SlowedAudioError as exc:
        missing["sound"] = f"slowed-down sound, refused: {exc}"
    except (OSError, ValueError, RuntimeError) as exc:
        missing["sound"] = f"sound could not be read: {exc}"

    try:
        frames = (frames_fn or _load_frames)(take)
    except (FrameError, OSError, ValueError) as exc:
        frames, missing["frames"] = None, str(exc)
    else:
        if frames is None:
            missing["frames"] = "no video (sound only)"
    if frames is not None:
        cf = finite(row.get("contact_frame"))
        out["frames"] = frames_lane(frames.t, frames.fps, frames.source, a, b, None if cf is None else int(cf))
        if out["frames"] is None:
            missing["frames"] = "contact outside the video"

    geo = geometry_for(session.geo, take.hand)
    delay_s, _, delay_basis = sound_delay(geo, None)
    clock: dict[str, Any] = {"offset_unc_ms": None, "sync_unc_ms_table": finite(row.get("sync_unc_ms")),
                             "drift_ppm": None, "method": None, "n_events": None, "rms_ms": None, "label": None,
                             "sound_delay_ms": round(1000.0 * delay_s, 3), "sound_delay_basis": delay_basis}
    out["clock"] = clock
    sync_path = processed_dir / table.session / "sync" / f"{take.clip.stem}.json"
    if take.watch is None:
        missing["watch"] = "no watch file" + (f": {take.watch_source[6:]}" if take.watch_source.startswith("none: ") else "")
    elif not sync_path.is_file():
        missing["watch"] = ("watch clock not fitted for this clip: no sync file from measure.build "
                            f"({sync_path.relative_to(processed_dir)})")
    else:
        try:
            sync = json.loads(sync_path.read_text(encoding="utf-8"))
            fit = clock_fit_from_sync(sync)
            rec = (recording_fn or _load_recording)(take.watch)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            missing["watch"] = f"watch file or clock fit unreadable: {exc}"
        else:
            out["watch"] = watch_lane(rec, fit, a, b)
            if out["watch"] is None:
                missing["watch"] = "contact outside the watch recording"
            track = Track(rec=rec, fit=fit, rots=None, orientation="none", sign=1, sync=sync)
            clock.update({
                "offset_unc_ms": round(1000.0 * sync_unc_s(track, t_c), 3),
                "drift_ppm": finite(sync.get("drift_ppm")), "method": sync.get("method"),
                "n_events": sync.get("n_impacts"), "rms_ms": finite(sync.get("rms_ms")), "label": sync.get("label"),
            })
            if finite(sync.get("sound_delay_ms")) is not None:
                clock["sound_delay_ms"] = finite(sync.get("sound_delay_ms"))
                clock["sound_delay_basis"] = sync.get("sound_delay_basis") or delay_basis
            if sync.get("label") == "MOCK" and out["watch"] is not None:
                out["watch"]["label"] = "MOCK"
    if out["watch"] is not None and out["watch"]["label"] == "MOCK":
        out["label"] = "MOCK"  # a synthetic watch export makes the whole strip MOCK, as in sync.run
    return out


# ---- routes ----------------------------------------------------------------------------------------------

def _table() -> HitTable:
    try:
        return load_table()
    except HitTableError as exc:
        raise HTTPException(503, f"The hit table cannot be read: {exc}") from None


@router.get("/wall")
def wall() -> dict[str, Any]:
    return wall_points(_table())


@router.get("/clocks/{hit_id}")
def clocks(hit_id: str, window_ms: float = WINDOW_S * 1000) -> dict[str, Any]:
    if len(hit_id) > 96:
        raise HTTPException(404, "Unknown hit")
    if not math.isfinite(window_ms) or not 10 <= window_ms <= MAX_WINDOW_S * 1000:
        raise HTTPException(422, f"window_ms must be between 10 and {MAX_WINDOW_S * 1000:.0f}")
    table = _table()
    try:
        return three_clocks(table, hit_id, window_s=window_ms / 1000)
    except HitTableError as exc:
        raise HTTPException(404, str(exc)) from None
    except ClocksUnavailable as exc:
        raise HTTPException(404, f"No recording for this hit: {exc}") from None


__all__ = ["ClocksUnavailable", "router", "sound_lane", "frames_lane", "watch_lane", "three_clocks", "wall_points"]
