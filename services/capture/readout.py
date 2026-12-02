"""Rolling-shutter readout time, from a clip of a flickering light (audit M10).

The camera reads the sensor's rows one after another, so the last row of a frame is exposed
a few milliseconds after the first. Contact and the front-wall impact sit on different rows,
so C2's one-frame timing target has to allow for it: see row_delay_s().

Film a light that flickers at a steady rate with a short shutter (1/1000 s or faster): mains
lighting flickers at 100 Hz in the UK, and a strobe app on another phone works too. Each row's
brightness then rises and falls with the light, and the phase of that wave moves steadily
down the frame:

    phase(row) = phase(first row) + 2 pi f x (time that row is read after the first)

so the readout time is the phase change from the first row to the last, divided by 2 pi f.
The flicker frequency f comes from the clip itself, from each row's brightness over the
frame times read from the file (audit H3). Pass light_hz when it is known, which also
covers a light flickering faster than half the frame rate (its wave would otherwise be
mistaken for a slower one).

Rows and columns are both tried, so a clip that was turned sideways still works: the
direction whose phase moves in a straight line wins, and the other stays flat.

    cd services
    python -m capture.readout ../data/raw/bench/flicker.mov [--light-hz 100]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from capture.frames import frame_times_from_file

SIZE = 64  # frames are shrunk to SIZE x SIZE: the readout only needs the phase across the frame
SECONDS = 4.0
SEARCH_HZ = (20.0, None)  # None: up to half the frame rate
MIN_FIT_R2 = 0.95
MIN_DEPTH = 0.01  # the flicker must move brightness by at least 1% of its mean


class ReadoutError(ValueError):
    """No steady flicker in the clip to measure the readout with."""


def _frames(video: Path, seconds: float, size: int) -> np.ndarray:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is not installed (brew install ffmpeg)")
    cmd = [exe, "-v", "error", "-t", f"{seconds}", "-i", str(video), "-fps_mode", "passthrough",
           "-vf", f"scale={size}:{size}:flags=area,format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    n = len(raw) // (size * size)
    if n < 10:
        raise ReadoutError(f"{video.name}: only {n} frames decoded")
    return np.frombuffer(raw[: n * size * size], np.uint8).reshape(n, size, size).astype(float)


def _demod(profile: np.ndarray, t: np.ndarray, f: float) -> np.ndarray:
    """Complex amplitude of the wave at f in each column of profile (frames x positions)."""
    return (profile * np.exp(-2j * np.pi * f * t)[:, None]).sum(axis=0) * 2 / t.size


def _flicker_hz(profile: np.ndarray, t: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """(frequency, mean amplitude) of the strongest steady wave between lo and hi."""
    def power(fs: np.ndarray) -> np.ndarray:
        return np.array([float(np.abs(_demod(profile, t, f)).mean()) for f in fs])

    coarse = np.arange(lo, hi, 0.25)
    p = power(coarse)
    f0 = float(coarse[int(np.argmax(p))])
    fine = np.arange(f0 - 0.5, f0 + 0.5, 0.005)
    p = power(fine)
    k = int(np.argmax(p))
    return float(fine[k]), float(p[k])


def _phase_line(z: np.ndarray, f: float) -> dict:
    """Fit phase against position (0 = first row, 1 = last); readout = slope / (2 pi f)."""
    x = np.linspace(0.0, 1.0, z.size)
    phase = np.unwrap(np.angle(z))
    w = np.abs(z)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return {"readout_s": 0.0, "r2": 0.0, "phase_span_rad": 0.0}
    A = np.column_stack([np.ones_like(x), x]) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, phase * w, rcond=None)
    fit = coef[0] + coef[1] * x
    ss_res = float((w * (phase - fit) ** 2).sum())
    ss_tot = float((w * (phase - np.average(phase, weights=w)) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"readout_s": float(coef[1] / (2 * np.pi * f)), "r2": r2, "phase_span_rad": float(coef[1])}


def readout_time(video: str | Path, light_hz: float | None = None, seconds: float = SECONDS,
                 size: int = SIZE) -> dict:
    """The sensor's readout time across the frame, from a flickering light in the clip."""
    video = Path(video)
    frames = _frames(video, seconds, size)
    t = frame_times_from_file(video)
    t = t[t <= seconds + 1e-6][: frames.shape[0]]
    frames = frames[: t.size]
    mean = frames.mean(axis=0)
    if float(mean.mean()) < 5:
        raise ReadoutError(f"{video.name}: the frames are almost black")
    rel = frames / np.maximum(mean, 1.0) - 1.0  # each spot's brightness about its own mean
    rows, cols = rel.mean(axis=2), rel.mean(axis=1)  # frames x rows, frames x columns
    fps = (t.size - 1) / (t[-1] - t[0])
    if light_hz:
        lo, hi = 0.95 * light_hz, 1.05 * light_hz
    else:
        lo, hi = SEARCH_HZ[0], (SEARCH_HZ[1] or 0.5 * fps) - 0.5
    hz_r, amp_r = _flicker_hz(rows, t, lo, hi)
    hz_c, amp_c = _flicker_hz(cols, t, lo, hi)
    f_seen = hz_r if amp_r >= amp_c else hz_c
    f_true = float(light_hz) if light_hz and abs(f_seen - light_hz) > 0.05 * light_hz else f_seen
    waves = {name: _demod(prof, t, f_seen) for name, prof in (("rows", rows), ("columns", cols))}
    depth = max(float(np.abs(z).mean()) for z in waves.values())
    if depth < MIN_DEPTH:
        raise ReadoutError(f"{video.name}: no steady flicker (brightness moves by {100 * depth:.1f}%, "
                           f"needs {100 * MIN_DEPTH:.0f}%). Film a flickering light with a short shutter.")
    found = [{"direction": name, "depth": float(np.abs(z).mean()), **_phase_line(z, f_true)} for name, z in waves.items()]
    best = max(found, key=lambda d: abs(d["readout_s"]) * d["r2"])
    other = next(d for d in found if d is not best)
    order = ("top to bottom" if best["readout_s"] > 0 else "bottom to top") if best["direction"] == "rows" else \
        ("left to right" if best["readout_s"] > 0 else "right to left")
    return {
        "readout_ms": round(1000 * abs(best["readout_s"]), 3),
        "direction": f"{best['direction']}, {order}",
        "fit_r2": round(best["r2"], 4),
        "trusted": best["r2"] >= MIN_FIT_R2,
        "light_hz": round(f_true, 3),
        "flicker_depth": round(best["depth"], 4),
        "other_direction_ms": round(1000 * abs(other["readout_s"]), 3),
        "frames": int(t.size),
        "frame_rate": round(float(fps), 2),
        "frame_interval_ms": round(1000 / float(fps), 3),
        "share_of_frame_interval": round(abs(best["readout_s"]) * float(fps), 3),
    }


def row_delay_s(position: float, readout_s: float) -> float:
    """How much later than the first row a spot is read: position 0 = first row read, 1 = last."""
    return float(np.clip(position, 0.0, 1.0)) * readout_s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--light-hz", type=float, default=None, help="the light's flicker rate, if known (100 for UK mains)")
    args = ap.parse_args(argv)
    try:
        r = readout_time(args.clip, args.light_hz)
    except ReadoutError as exc:
        print(f"{args.clip.name}: {exc}")
        return 1
    print(f"{args.clip.name}: readout {r['readout_ms']:.2f} ms ({r['direction']}), "
          f"{100 * r['share_of_frame_interval']:.0f}% of the {r['frame_interval_ms']:.2f} ms frame interval; "
          f"light {r['light_hz']:.2f} Hz, phase fit r2 {r['fit_r2']:.3f}"
          + ("" if r["trusted"] else " (NOT trusted: the phase does not move in a straight line)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
