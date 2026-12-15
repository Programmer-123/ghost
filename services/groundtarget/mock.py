"""A MOCK groundstroke session: session.yaml and a rallytrack-shaped JSON, all made up. Owner: aryan.

Three blocks, one clip each, a right-hander at the near end (the camera's end, as rallytrack films it) rallying
with a feeder at the far end:

- fh-cross: forehand cross-court, deep (past the service line);
- bh-line: backhand down the line, deep (the last 3 m);
- fh-short: forehand short angle.

Each rally is feeder, wearer, feeder, wearer, feeder, wearer. Every row has every column of rallytrack's table
(COLUMNS below, a copy of rallytrack/table.py's; tests/test_mock.py checks the copy against rallytrack's text) and
is labelled MOCK, as rallytrack labels its own mock. Sizes are ASSUMED for the mock only: one landing SD of about
1 to 5 cm across and 6 to 21 cm along in the far half, 1 to 6 cm in the near half (RALLYTRACK.md's ranges), 15% of
bounces not seen on both sides (bounce_method one_side or arc, their SD 1.6 times wider), 4% of the wearer's shots
into the net and 4% given to nobody.

Planted on purpose, in fh-cross only: when the wearer waited at least 0.60 s after the incoming ball bounced
(ball_time_s) the shot landed tightly round the zone's middle, and when they hurried it scattered about four
times as wide. Nothing else is planted. The seed is fixed, so the report says the same every run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from groundtarget import court as ct
from groundtarget import targets as tg

NAME = "mock-groundstrokes"
SEED = 20261215
RALLIES = {"fh-cross": 36, "bh-line": 14, "fh-short": 14}  # rallies per block
COLUMNS = (
    "shot_id", "rally_id", "shot_in_rally", "is_serve", "t_hit_s", "t_hit_sd_s", "hitter", "hit_end",
    "t_bounce_s", "t_bounce_sd_s", "t_bounce_video_s", "bounce_frame", "landing_x_m", "landing_y_m",
    "landing_sd_x_m", "landing_sd_y_m", "landing_unc_m", "landing_cov", "landing_cov_track", "landing_side_m",
    "landing_depth_m", "box", "in_out", "in_out_point", "close_call", "line_margin_m", "bounce_method",
    "gap_before_s", "gap_after_s", "sound_used", "watch_used", "sync_unc_ms", "label", "source", "why_predicted",
    "missing", "flags",
)
BLOCKS = {"fh-cross": {"stroke": "forehand", "aim": "cross", "length": "deep"},
          "bh-line": {"stroke": "backhand", "aim": "line", "length": "back"},
          "fh-short": {"stroke": "forehand", "aim": "cross", "length": "short"}}
HAND = "right"
BOUNCE_COLS = ("t_bounce_s", "t_bounce_sd_s", "t_bounce_video_s", "bounce_frame", "landing_x_m", "landing_y_m",
               "landing_sd_x_m", "landing_sd_y_m", "landing_unc_m", "landing_cov", "landing_cov_track",
               "in_out_point", "close_call", "line_margin_m", "bounce_method", "gap_before_s", "gap_after_s")


def _call(side: float, depth: float, sx: float, sy: float) -> tuple[str, float]:
    """rallytrack's call against the singles half beyond the net (2 SD), and the nearest line's margin."""
    ms = min(side - ct.SIDE_MIN_M, ct.SIDE_MAX_M - side)
    md = min(depth, ct.HALF_DEPTH_M - depth)
    if ms <= -2 * sx or md <= -2 * sy:
        call = "out"
    elif ms >= 2 * sx and md >= 2 * sy:
        call = "in"
    else:
        call = "unsure"
    return call, min(ms, md)


def _row(clip: str, ri: int, k: int, hitter: str, end: str, t_hit: float) -> dict[str, Any]:
    r: dict[str, Any] = {c: None for c in COLUMNS}
    r.update(shot_id=f"{clip}:r{ri}:s{k}", rally_id=ri, shot_in_rally=k, is_serve=False, t_hit_s=t_hit,
             t_hit_sd_s=0.002, hitter=hitter, hit_end=end, sound_used=True, watch_used=hitter == "wearer",
             sync_unc_ms=0.7, label="MOCK", why_predicted="", flags=[],
             missing={c: "not a serve" for c in ("landing_side_m", "landing_depth_m", "box")})
    if hitter == "unknown":
        r["missing"]["hitter"] = "no watch contact matched (MOCK)"
    return r


def _bounce(r: dict[str, Any], side: float, depth: float, far: bool, rng: np.random.Generator,
            t_bounce: float) -> None:
    """Fill a row's bounce columns for a landing at (side, depth) in the hitter's frame."""
    q = depth / ct.HALF_DEPTH_M
    if far:
        sx, sy = 0.01 + 0.04 * q, 0.06 + 0.15 * q
    else:
        sx, sy = 0.01 + 0.01 * q, 0.02 + 0.04 * q
    u = rng.random()
    method = "cusp" if u < 0.85 else "one_side" if u < 0.93 else "arc"
    if method != "cusp":
        sx, sy = 1.6 * sx, 1.6 * sy
    x, y = ct.from_frame(side, depth, r["hit_end"])
    call, margin = _call(side, depth, sx, sy)
    cov = [[sx * sx, 0.0], [0.0, sy * sy]]
    r.update(t_bounce_s=t_bounce, t_bounce_sd_s=0.004, t_bounce_video_s=t_bounce, bounce_frame=int(t_bounce * 60),
             landing_x_m=x, landing_y_m=y, landing_sd_x_m=sx, landing_sd_y_m=sy, landing_unc_m=math.hypot(sx, sy),
             landing_cov=cov, landing_cov_track=cov, in_out=call, in_out_point=call, close_call=call == "unsure",
             line_margin_m=margin, bounce_method=method, gap_before_s=0.02, gap_after_s=0.02 if method == "cusp"
             else None, source=f"MOCK: groundtarget.mock, bounce {method}")
    if method != "cusp":
        r["missing"]["gap_after_s"] = "no sample after the touch-down (MOCK)"


def _no_bounce(r: dict[str, Any]) -> None:
    r["in_out"] = "net"
    for c in BOUNCE_COLS:
        r["missing"][c] = "the ball stopped at the net"
    r["source"] = "no first bounce"


def rows(seed: int = SEED) -> list[dict[str, Any]]:
    """Every MOCK row, block by block (module doc)."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for clip, spec in BLOCKS.items():
        z = tg.parse_entry(clip, dict(spec), clip, HAND)
        mid_s, mid_d = z.middle
        t = 10.0
        for ri in range(RALLIES[clip]):
            for k in range(6):
                if k % 2 == 0:  # the feeder, from the far end, into the wearer's half
                    r = _row(clip, ri, k, "other", "far", t)
                    side = float(np.clip(rng.normal(0.0, 1.8), -3.9, 3.9))
                    from_base = float(rng.uniform(1.0, 6.0))
                    flight = float(rng.uniform(1.0, 1.4))
                    _bounce(r, -side, ct.HALF_DEPTH_M - from_base, False, rng, t + flight)
                    out.append(r)
                    t = t + flight + float(np.clip(rng.normal(0.60, 0.14), 0.30, 1.00))
                    continue
                who = "unknown" if rng.random() < 0.04 else "wearer"
                r = _row(clip, ri, k, who, "near", t)
                bt = t - out[-1]["t_bounce_s"]
                flight = float(rng.uniform(0.9, 1.3))
                if rng.random() < 0.04:
                    _no_bounce(r)
                    out.append(r)
                    t += 4.0
                    break
                scale = (0.45 if bt >= 0.60 else 1.9) if clip == "fh-cross" else 1.0
                spread = (1.3, 1.5) if z.length != "short" else (0.9, 1.1)
                side = mid_s + float(rng.normal(0.0, spread[0] * scale))
                depth = float(np.clip(mid_d + rng.normal(0.0, spread[1] * scale), 0.4, ct.HALF_DEPTH_M + 2.0))
                _bounce(r, side, depth, True, rng, t + flight)
                out.append(r)
                t = t + flight + float(rng.uniform(0.4, 0.8))
            t += 12.0
    return out


def session_yaml() -> str:
    lines = ["# MOCK: made up by python -m groundtarget mock", "mock: true", "groundstrokes:", f"  hand: {HAND}",
             "  rallytrack: rallytrack_mock.json", "  blocks:"]
    for b, spec in BLOCKS.items():
        lines.append(f"    {b}:")
        lines += [f"      {k}: {v}" for k, v in spec.items()]
    return "\n".join(lines) + "\n"


def payload(seed: int = SEED) -> dict[str, Any]:
    """The rallytrack-shaped JSON: what python -m rallytrack run writes, with made-up rows."""
    return {"report_only": True, "sport": "tennis", "label": "MOCK", "session_name": NAME,
            "provenance": {"made_by": "groundtarget.mock (not rallytrack)", "mock_seed": seed}, "rows": rows(seed)}


def write(folder: Path, seed: int = SEED) -> dict[str, Path]:
    """A new folder with session.yaml and rallytrack_mock.json (FileExistsError when the folder exists)."""
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=False)
    yml, js = folder / "session.yaml", folder / "rallytrack_mock.json"
    yml.write_text(session_yaml(), encoding="utf-8")
    js.write_text(json.dumps(payload(seed), indent=1) + "\n", encoding="utf-8")
    return {"session": yml, "rallytrack": js}


__all__ = ["BLOCKS", "COLUMNS", "HAND", "NAME", "SEED", "payload", "rows", "session_yaml", "write"]
