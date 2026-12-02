"""Synthetic clocks for the sync tests. MOCK data: never shown as a recording.

Two levels:

- event_times: just the times. The phone hears each moment after the sound's travel time,
  the watch logs it on its own clock (an offset and a drift) with timing noise, and both
  sides miss some events and add some false ones.
- watch_recording: a 100 Hz watch signal with a knock at each given watch time. A knock
  rises over rise_s (a raised cosine, so it is half-way up after rise_s / 2) and then
  rings down; a racket knock sits on a fast forearm turn, a clap on a slow one. Swings
  add a smooth acceleration bump that the knock detector has to ignore.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from wrist.impact import G
from wrist.load import Recording

EPOCH_NS = 1_796_000_000_000_000_000  # Sunday 29 Nov 2026, an arbitrary wall-clock start for MOCK exports


def event_times(n: int = 60, span_s: float = 600.0, offset_s: float = 12.345, drift_ppm: float = 30.0,
                watch_noise_s: float = 0.002, phone_noise_s: float = 0.0005, missing: float = 0.1,
                false: float = 0.1, sound_delay_s: float = 0.0117, start_s: float = 5.0, seed: int = 0) -> dict:
    """Phone onsets (audio clock, sound delay included) and watch event times, with the truth."""
    rng = np.random.default_rng(seed)
    gaps = rng.uniform(0.6, 1.4, n)
    true = start_s + np.concatenate([[0.0], np.cumsum(gaps[:-1])]) / gaps[:-1].sum() * span_s
    slope = 1.0 + drift_ppm * 1e-6
    heard = true + sound_delay_s + rng.normal(0, phone_noise_s, n)
    logged = offset_s + slope * true + rng.normal(0, watch_noise_s, n)
    keep_p = rng.random(n) >= missing
    keep_w = rng.random(n) >= missing
    keep_p[0] = keep_w[0] = keep_p[-1] = keep_w[-1] = True  # the span the test expects is really there
    n_false = max(1, int(round(false * n)))
    false_p = rng.uniform(start_s, start_s + span_s, n_false) + sound_delay_s
    false_w = offset_s + slope * rng.uniform(start_s, start_s + span_s, n_false)
    # Two decoys next to real events: a wall sound read as a racket, and a double knock on the watch.
    i, j = n // 3, 2 * n // 3
    decoy_p = heard[i] + 0.120
    decoy_w = logged[j] + 0.040
    phone = np.sort(np.concatenate([heard[keep_p], false_p, [decoy_p]]))
    watch = np.sort(np.concatenate([logged[keep_w], false_w, [decoy_w]]))
    return {"phone_onsets_s": phone, "watch_s": watch, "true_s": true, "offset_s": offset_s,
            "drift_ppm": drift_ppm, "sound_delay_s": sound_delay_s, "n_true": n,
            "n_paired_possible": int((keep_p & keep_w).sum())}


def knock(t: np.ndarray, t0: float, rise_s: float, decay_s: float) -> np.ndarray:
    """0 before t0, a raised-cosine rise to 1 at t0 + rise_s, then an exponential ring-down."""
    x = np.zeros_like(t)
    r = (t >= t0) & (t < t0 + rise_s)
    x[r] = 0.5 * (1.0 - np.cos(np.pi * (t[r] - t0) / rise_s))
    d = t >= t0 + rise_s
    x[d] = np.exp(-(t[d] - t0 - rise_s) / decay_s)
    return x


def watch_recording(knocks_s: list[float] | np.ndarray, kinds: list[str] | None = None, duration_s: float | None = None,
                    rate_hz: float = 100.0, rise_s: float = 0.015, decay_s: float = 0.015, height_g: float = 8.0,
                    noise_g: float = 0.02, seed: int = 0) -> Recording:
    """A MOCK watch recording (watch clock) with a knock starting at each time in knocks_s."""
    rng = np.random.default_rng(seed)
    knocks_s = np.asarray(knocks_s, float)
    kinds = kinds or ["swing"] * len(knocks_s)
    duration_s = duration_s or float(knocks_s.max() + 2.0)
    t = np.arange(0.0, duration_s, 1.0 / rate_hz)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = G  # gravity: the knock detector's running median removes it
    gyro = np.zeros((t.size, 3))
    for w, kind in zip(knocks_s, kinds):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (height_g * G) * knock(t, w, rise_s, decay_s)[:, None] * d
        turn = np.exp(-0.5 * ((t - w) / 0.08) ** 2)
        if kind == "swing":
            acc[:, 1] -= 3.0 * G * np.exp(-0.5 * ((t - w) / 0.12) ** 2)  # the swing's smooth pull
            gyro[:, 2] += np.radians(900.0) * turn
        else:
            gyro[:, 0] += np.radians(60.0) * turn
    acc += rng.normal(0, noise_g * G, acc.shape)
    gyro += rng.normal(0, np.radians(2.0), gyro.shape)
    return Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=rate_hz, orientation="none", mock=True,
                     source="synthetic watch (MOCK)")


def write_export(folder: Path, rec: Recording, start_unix_s: float | None = None) -> Path:
    """Write rec as a Sensor Logger style export folder (Accelerometer.csv, Gyroscope.csv, Metadata.csv)."""
    folder.mkdir(parents=True, exist_ok=True)
    start_ns = EPOCH_NS if start_unix_s is None else int(round(start_unix_s * 1e9))
    for name, v in (("Accelerometer", rec.acc), ("Gyroscope", rec.gyro)):
        with (folder / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "seconds_elapsed", "z", "y", "x"])
            for ti, (x, y, z) in zip(rec.t, v):
                w.writerow([start_ns + int(round(ti * 1e9)), f"{ti:.6f}", f"{z:.6f}", f"{y:.6f}", f"{x:.6f}"])
    (folder / "Metadata.csv").write_text("version,device name,mock\n1,SYNTHETIC watch (mock),true\n")
    return folder


def _swing_angle(t: np.ndarray, swings_s: np.ndarray, sweep_deg: float = 180.0, dur_s: float = 0.25) -> np.ndarray:
    """Forearm angle: each swing sweeps sweep_deg in a smooth S-curve centred on its time."""
    theta = np.zeros_like(t)
    for s in swings_s:
        theta += np.radians(sweep_deg) * expit((t - s) / (dur_s / 8.0))
    return theta


def forearm_pose(swings_s: list[float] | np.ndarray, duration_s: float, fps: float = 240.0, hand: str = "right",
                 jitter_m: float = 0.004, seed: int = 0) -> dict:
    """MOCK pose world landmarks: the forearm (elbow to wrist) swinging round at each swing time."""
    from sync.fallback import ELBOW, WRIST

    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, 1.0 / fps)
    theta = _swing_angle(t, np.asarray(swings_s, float))
    world = np.full((t.size, 33, 3), np.nan)
    elbow = np.array([0.2, -0.1, 0.0])
    world[:, ELBOW[hand]] = elbow + rng.normal(0, jitter_m, (t.size, 3))
    world[:, WRIST[hand]] = (elbow + 0.28 * np.column_stack([np.cos(theta), np.zeros_like(t), np.sin(theta)])
                             + rng.normal(0, jitter_m, (t.size, 3)))
    return {"fps": fps, "t": t, "img": np.full((t.size, 33, 3), np.nan), "world": world, "vis": np.ones((t.size, 33))}


def swing_gyro_recording(swings_watch_s: list[float] | np.ndarray, duration_s: float, rate_hz: float = 100.0,
                         seed: int = 0) -> Recording:
    """A MOCK watch recording of the same swings with no knocks: only the turning (plus some roll)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, 1.0 / rate_hz)
    theta = _swing_angle(t, np.asarray(swings_watch_s, float))
    gyro = np.zeros((t.size, 3))
    gyro[:, 2] = np.gradient(theta, t)
    gyro[:, 1] = 0.4 * np.gradient(theta, t) * np.sin(3 * theta)  # forearm roll the camera cannot see
    gyro += rng.normal(0, np.radians(3.0), gyro.shape)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = G
    acc += rng.normal(0, 0.02 * G, acc.shape)
    return Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=rate_hz, orientation="none", mock=True,
                     source="synthetic watch, shadow swings (MOCK)")


def clap_pose(meets_s: list[float] | np.ndarray, duration_s: float, fps: float = 240.0, speed_px_s: float = 1100.0,
              hold_s: float = 0.02, open_px: float = 320.0, jitter_px: float = 1.5, seed: int = 0) -> dict:
    """MOCK pose image landmarks: the palms close at speed_px_s, meet at each time, hold, then part."""
    from sync.clap_check import PALM

    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration_s, 1.0 / fps)
    gap = np.full(t.size, open_px)
    for m in np.asarray(meets_s, float):
        closing = speed_px_s * (m - t)  # reaches 0 at the meeting
        opening = speed_px_s * 0.6 * (t - m - hold_s)
        g = np.where(t < m, closing, np.where(t < m + hold_s, 0.0, opening))
        gap = np.minimum(gap, np.clip(g, 0.0, open_px) + 25.0)  # palms are never closer than their thickness
    img = np.full((t.size, 33, 3), np.nan)
    for i in PALM["left"]:
        img[:, i, 0] = 960 - gap / 2 + rng.normal(0, jitter_px, t.size)
        img[:, i, 1] = 600 + rng.normal(0, jitter_px, t.size)
        img[:, i, 2] = 0.0
    for i in PALM["right"]:
        img[:, i, 0] = 960 + gap / 2 + rng.normal(0, jitter_px, t.size)
        img[:, i, 1] = 600 + rng.normal(0, jitter_px, t.size)
        img[:, i, 2] = 0.0
    return {"fps": fps, "t": t, "img": img, "world": np.full((t.size, 33, 3), np.nan), "vis": np.ones((t.size, 33))}


def integrate_attitude(t: np.ndarray, gyro: np.ndarray, lag_s: float = 0.0) -> np.ndarray:
    """Unit quaternions (x, y, z, w) from body rotation rates, optionally lagging them by lag_s (a filter's delay)."""
    from scipy.spatial.transform import Rotation

    g = gyro if lag_s == 0.0 else np.column_stack([np.interp(t - lag_s, t, gyro[:, k]) for k in range(3)])
    rot = Rotation.identity()
    out = np.empty((t.size, 4))
    out[0] = rot.as_quat()
    for i in range(1, t.size):  # the mean rate over each step, so a step's turn belongs to its midpoint
        rot = rot * Rotation.from_rotvec(0.5 * (g[i - 1] + g[i]) * (t[i] - t[i - 1]))
        out[i] = rot.as_quat()
    return out


def write_watch_export(folder: Path, rec: Recording, start_unix_s: float | None = None, units: str = "g",
                       combined: bool = False, attitude_lag_s: float = 0.0, battery: tuple[float, float] | None = None,
                       phone_files: bool = False) -> Path:
    """Write rec as a Sensor Logger Apple Watch export: one WristMotion.csv (MOCK).

    rec.acc includes gravity on +z, as watch_recording() makes it; the file gets user
    acceleration and a gravity column, in g (Core Motion's unit) or m/s^2. combined=True
    writes the combined-CSV style (wristMotion_ prefixes, secondsElapsed, no Unix time).
    attitude_lag_s delays the quaternions behind the rotation rate. battery=(start, end)
    adds a WatchBattery.csv. phone_files=True also writes the phone's own Accelerometer.csv
    and Gyroscope.csv (all zeros), as when both devices log at once.
    """
    folder.mkdir(parents=True, exist_ok=True)
    start_ns = EPOCH_NS if start_unix_s is None else int(round(start_unix_s * 1e9))
    scale = 1.0 / G if units == "g" else 1.0
    gravity = np.zeros_like(rec.acc)
    gravity[:, 2] = -G
    user = rec.acc - np.array([0.0, 0.0, G])
    quat = integrate_attitude(rec.t, rec.gyro, attitude_lag_s)
    names = ["rotationRateX", "rotationRateY", "rotationRateZ", "gravityX", "gravityY", "gravityZ",
             "accelerationX", "accelerationY", "accelerationZ", "quaternionW", "quaternionX", "quaternionY", "quaternionZ"]
    if combined:
        header = ["secondsElapsed"] + [f"wristMotion_{n}" for n in names]
    else:
        header = ["time", "seconds_elapsed"] + names
    with (folder / "WristMotion.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, ti in enumerate(rec.t):
            vals = [*rec.gyro[i], *(gravity[i] * scale), *(user[i] * scale), quat[i, 3], *quat[i, :3]]
            row = [f"{v:.6f}" for v in vals]
            lead = [f"{ti:.6f}"] if combined else [start_ns + int(round(ti * 1e9)), f"{ti:.6f}"]
            w.writerow(lead + row)
    if battery is not None:
        with (folder / "WatchBattery.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "seconds_elapsed", "batteryLevel", "batteryState"])
            for ti, lv in ((rec.t[0], battery[0]), (rec.t[-1], battery[1])):
                w.writerow([start_ns + int(round(ti * 1e9)), f"{ti:.6f}", f"{lv:.2f}", "unplugged"])
    if phone_files:
        for name in ("Accelerometer", "Gyroscope"):
            with (folder / f"{name}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time", "seconds_elapsed", "z", "y", "x"])
                for ti in rec.t:
                    w.writerow([start_ns + int(round(ti * 1e9)), f"{ti:.6f}", "0", "0", "0"])
    (folder / "Metadata.csv").write_text("version,device name,platform,standardisation,mock\n"
                                         "3,SYNTHETIC Apple Watch (mock),ios,false,true\n")
    return folder
