"""Find racket and wall sounds in one recording and turn them into flight times and ball speeds.

    python -m acoustic.run <clip.mov or sound.wav> --geometry <session.yaml> [--feed tap] [--json out.json]

Without --geometry the gaps are still printed. Speeds then need --assume-geometry, which
uses the plan's worked-example court positions, and every speed is labelled
ASSUMED GEOMETRY (never MEASURED). The labels and the speeds use the same geometry
(audit L6). Slowed-down slow-motion audio is refused.

--feed (tap, drop or none) says how the ball reached the player; without it, session.yaml's
feed for this clip is used (acoustic.geometry.feed_type).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from acoustic.audio import SlowedAudioError, assert_real_time, load_audio
from acoustic.events import events_to_dicts, feed_log, hits_from_events, label_events
from acoustic.flight import estimate_flight
from acoustic.geometry import ASSUMED, Geometry, feed_type, load_geometry
from acoustic.onsets import dip_near, onsets


# Event.info flags that keep a racket sound a hit but say it may not be a drive.
HIT_FLAGS = (("possible_feed", "possible feed"), ("not_swinging", "not swinging"))


def analyse(path: str | Path, geometry: Geometry | None = None, assumed: bool = False,
            watch_impacts: list[float] | None = None, feed: str | None = None,
            watch_turn_dps=None) -> dict:
    """watch_turn_dps: phone time -> the forearm's fastest turn nearby (sync.interp.turn_dps_at), once the
    watch clock is fitted; it labels a racket sound with the arm barely turning as not swinging."""
    audio = load_audio(path, check_slowed=False)
    ratio = assert_real_time(audio)
    found = onsets(audio)
    geo = geometry if geometry is not None else (ASSUMED if assumed else None)
    if feed is None and geometry is not None:
        feed = feed_type(geometry, path)
    events = label_events(found, watch_impacts=watch_impacts, audio=audio, geometry=geo, feed=feed,
                          watch_turn_dps=watch_turn_dps)
    hits = hits_from_events(events)
    label = "MEASURED" if geometry is not None else ("ASSUMED GEOMETRY" if assumed else None)
    rows = []
    for i, h in enumerate(hits):
        flags = [name for key, name in HIT_FLAGS if h.racket.info.get(key)]
        row: dict = {
            "hit": i + 1,
            "clean": not flags,  # a drive by the rules; a flagged hit needs a person or the watch
            "flags": flags,
            "t_racket_s": round(h.racket.t, 5),
            "t_racket_unc_ms": round(1000 * h.racket.onset.unc_s, 2),
            "racket_basis": h.racket.basis,
            "t_wall_s": None if h.wall is None else round(h.wall.t, 5),
            "t_wall_unc_ms": None if h.wall is None else round(1000 * h.wall.onset.unc_s, 2),
            "gap_ms": None if h.gap_s is None else round(1000 * h.gap_s, 2),
            "t_floor_s": None if h.floor is None else round(h.floor.t, 4),
            "notes": list(h.notes),
        }
        wall_unc_s = None if h.wall is None else h.wall.onset.unc_s
        if h.wall is not None:
            dip = dip_near(audio, h.wall.t)
            if dip is not None:
                row["dip"] = {k: (None if v is None else round(v, 5)) for k, v in dip.items()}
                if dip["t_after_s"] is not None:
                    # The sound may really start just after the dip: widen the uncertainty to cover it.
                    wall_unc_s = max(wall_unc_s, abs(dip["t_after_s"] - h.wall.t))
                    row["t_wall_unc_ms"] = round(1000 * wall_unc_s, 2)
                row["notes"].append(f"level dip {dip['depth_db']:.0f} dB next to the second sound: onset ambiguous")
        if geo is not None and h.wall is not None:
            try:
                est = estimate_flight(h.racket.t, h.wall.t, geo, h.racket.onset.unc_s, wall_unc_s)
                row.update(est.to_dict())
                row["label"] = label
            except ValueError as exc:
                row["notes"].append(f"no speed: {exc}")
        rows.append(row)
    gaps = [r["gap_ms"] for r in rows if r["gap_ms"] is not None]
    return {
        "source": str(path),
        "sample_rate_hz": audio.rate,
        "duration_s": round(audio.duration_s, 3),
        "high_vs_mid_db": round(ratio, 1),
        "feed_type": feed,
        "geometry": None if geo is None else {
            "label": label,
            "phone_xyz_m": geo.phone.round(3).tolist(),
            "contact_xyz_m": geo.contact.round(3).tolist(),
            "target_xyz_m": geo.target.round(3).tolist(),
            "sound_speed_mps": round(geo.c, 2),
        },
        "counts": {
            "onsets": len(events),
            **{lab: sum(e.label == lab for e in events) for lab in ("racket", "wall", "floor", "clap", "feed", "unknown")},
            "hits_with_wall": sum(h.wall is not None for h in hits),
            "clean_hits": sum(r["clean"] for r in rows),
            "possible_feeds": sum(bool(e.info.get("possible_feed")) for e in events),
            "not_fed": sum(bool(e.info.get("not_fed")) for e in events),
            "not_swinging": sum(bool(e.info.get("not_swinging")) for e in events),
        },
        "feeds": feed_log(events),
        "gap_ms_median": None if not gaps else round(float(np.median(gaps)), 2),
        "hits": rows,
        "events": events_to_dicts(events),
    }


def format_table(result: dict) -> str:
    lines = [
        f"{Path(result['source']).name}: {result['duration_s']} s at {result['sample_rate_hz']} Hz, "
        f"high/mid {result['high_vs_mid_db']} dB (real-time audio)",
        "counts: " + ", ".join(f"{k} {v}" for k, v in result["counts"].items()),
    ]
    geo = result["geometry"]
    if geo:
        lines.append(f"geometry: {geo['label']}, sound speed {geo['sound_speed_mps']} m/s")
    lines.append(f"{'hit':>4} {'racket s':>10} {'wall s':>10} {'gap ms':>8} {'flight ms':>10} {'speed km/h':>16}  flag")
    for r in result["hits"]:
        sp = ""
        if r.get("speed_launch_mps"):
            sp = f"{3.6 * r['speed_launch_mps']:.0f} +/- {3.6 * r['speed_launch_unc_mps']:.0f}"
        fl = f"{1000 * r['flight_time_s']:.1f}" if r.get("flight_time_s") else ""
        wall = "" if r["t_wall_s"] is None else f"{r['t_wall_s']:.4f}"
        gap = "" if r["gap_ms"] is None else f"{r['gap_ms']:.1f}"
        flag = ", ".join(r.get("flags") or [])
        lines.append(f"{r['hit']:>4} {r['t_racket_s']:>10.4f} {wall:>10} {gap:>8} {fl:>10} {sp:>16}  {flag}".rstrip())
    if result["gap_ms_median"] is not None:
        lines.append(f"median racket-to-wall gap: {result['gap_ms_median']} ms")
    lines.append(f"feed: {result.get('feed_type') or 'not given (judged like tap, nothing rejected as not fed)'}")
    if result.get("feeds"):
        n_feed = sum(r["label"] == "feed" for r in result["feeds"])
        n_maybe = sum(bool(r.get("possible_feed")) for r in result["feeds"])
        n_seq = sum(r.get("rule") == "feed sequence" and r["label"] in ("wall", "floor") for r in result["feeds"])
        n_unfed = sum(bool(r.get("not_fed")) for r in result["feeds"])
        lines.append(f"left out as feeds (the taps before a drive): {n_feed}; the fed ball's wall and floor "
                     f"sounds: {n_seq}; left out as not fed (no wall sound, no feed or bounce before it): {n_unfed}; "
                     f"kept but flagged as possible feeds: {n_maybe} (all listed under feeds in the JSON)")
    if geo and geo["label"] != "MEASURED":
        lines.append("Speeds use ASSUMED court positions, not tape-measured ones. They are not MEASURED.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m acoustic.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("path", help=".wav, or a phone clip (.mov / .mp4) whose sound is decoded at its own rate")
    ap.add_argument("--geometry", help="session.yaml with the phone, hitting spot and target positions")
    ap.add_argument("--assume-geometry", action="store_true",
                    help="no session.yaml: use the plan's example positions and label speeds ASSUMED GEOMETRY")
    ap.add_argument("--feed", choices=("tap", "drop", "none"),
                    help="how the ball reached the player (default: session.yaml's feed for this clip)")
    ap.add_argument("--json", help="write the full result here (default: print the table only)")
    args = ap.parse_args(argv)
    geometry = load_geometry(args.geometry) if args.geometry else None
    try:
        result = analyse(args.path, geometry, assumed=args.assume_geometry, feed=args.feed)
    except SlowedAudioError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(format_table(result))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
