"""Cut the watch's motion around one contact: 0.5 s before to 0.2 s after, 100 a second, with its flags. Owner: aryan.

A window is six channels on a fixed grid of 71 times, contact at sample 50: the rotation rate x, y, z (rad/s) and
the user acceleration x, y, z (g, gravity removed), all in the watch's own axes (x along the forearm). The values
are linearly interpolated from the recording at contact + grid, so the window lines up with contact more finely
than one sample. Each window keeps its flags: grid samples next to a recording sample at or above 98% of the
sensor's full scale (clipped), whether it touches a gap in the recording, and the sync's stated uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

PRE_S = 0.5
POST_S = 0.2
RATE_HZ = 100.0
N_SAMPLES = int(round((PRE_S + POST_S) * RATE_HZ)) + 1  # 71
CONTACT_INDEX = int(round(PRE_S * RATE_HZ))  # 50
GRID_S = (np.arange(N_SAMPLES) - CONTACT_INDEX) / RATE_HZ  # -0.50 .. +0.20 s
CHANNELS = ("gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z")
UNITS = ("rad/s", "rad/s", "rad/s", "g", "g", "g")
G = 9.80665  # m/s^2 in one g (wrist/watch_export.py)
GYRO_FULL_SCALE_DPS = 2000.0  # the watch's rotation-rate range
ACC_FULL_SCALE_G = 32.0  # assumed: the Series 4 accelerometer's stated range; no clipped real sample seen yet
CLIP_SHARE = 0.98  # a sample at or above this share of full scale counts as clipped


class WindowError(ValueError):
    """A recording or a contact time the window can't be cut from."""


@dataclass
class Window:
    """One hit's six channels around contact, and what to trust about them."""

    hit_id: str
    block: str
    data: np.ndarray  # (6, 71): CHANNELS on GRID_S; NaN when the window could not be cut
    clipped_samples: int  # grid samples next to a recording sample at or above 98% of full scale
    gap: bool  # the window touches a gap with no samples, or runs off the recording
    sync_unc_ms: float | None  # the clock mapping's stated uncertainty at this contact
    label: str  # "MEASURED" for a real recording, "MOCK" for the simulator
    reasons: list[str] = field(default_factory=list)
    clipped_gyro: int = 0  # of clipped_samples: those next to a rotation-rate reading at or above 98% of full scale
    clipped_acc: int = 0  # of clipped_samples: those next to an acceleration reading at or above 98% of full scale

    @property
    def clipped_fraction(self) -> float:
        return self.clipped_samples / N_SAMPLES

    @property
    def usable(self) -> bool:
        return not self.gap and bool(np.isfinite(self.data).all())


def clip_flags(gyro: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """(N,) True where any axis is at or above 98% of full scale: gyro (rad/s) or acc (m/s^2)."""
    over_gyro, over_acc = sensor_clip_flags(gyro, acc)
    return over_gyro | over_acc


def sensor_clip_flags(gyro: np.ndarray, acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,) and (N,): any gyro axis, and any acc axis, at or above 98% of its full scale."""
    over_gyro = np.abs(np.degrees(gyro)) >= CLIP_SHARE * GYRO_FULL_SCALE_DPS
    over_acc = np.abs(acc / G) >= CLIP_SHARE * ACC_FULL_SCALE_G
    return over_gyro.any(axis=1), over_acc.any(axis=1)


def cut(t: np.ndarray, gyro: np.ndarray, acc: np.ndarray, t_contact: float,
        gaps: Sequence[tuple[float, float]] = (), *, hit_id: str = "", block: str = "",
        sync_unc_ms: float | None = None, label: str = "MEASURED") -> Window:
    """The window around t_contact (the recording's clock) from times t (N,), gyro (N, 3) rad/s, acc (N, 3) m/s^2."""
    t = np.asarray(t, dtype=float)
    gyro = np.asarray(gyro, dtype=float)
    acc = np.asarray(acc, dtype=float)
    if t.ndim != 1 or t.size < 2 or gyro.shape != (t.size, 3) or acc.shape != (t.size, 3):
        raise WindowError(f"a recording needs times (N,) and gyro and acc (N, 3); got {t.shape}, {gyro.shape}, "
                          f"{acc.shape}")
    if not np.isfinite(t_contact):
        raise WindowError("the contact time is not a number")
    times = float(t_contact) + GRID_S
    reasons: list[str] = []
    gap = False
    if times[0] < t[0] or times[-1] > t[-1]:
        gap = True
        reasons.append(f"window {times[0]:.2f} to {times[-1]:.2f} s runs off the recording "
                       f"({t[0]:.2f} to {t[-1]:.2f} s)")
    for a, b in gaps:
        if a < times[-1] and b > times[0]:
            gap = True
            reasons.append(f"window touches a gap with no samples from {a:.2f} to {b:.2f} s")
            break
    if gap:
        return Window(hit_id, block, np.full((len(CHANNELS), N_SAMPLES), np.nan), 0, True, sync_unc_ms, label,
                      reasons)
    data = np.empty((len(CHANNELS), N_SAMPLES))
    for c in range(3):
        data[c] = np.interp(times, t, gyro[:, c])
        data[3 + c] = np.interp(times, t, acc[:, c]) / G
    flag_gyro, flag_acc = sensor_clip_flags(gyro, acc)
    hi = np.clip(np.searchsorted(t, times, side="right"), 0, t.size - 1)
    lo = np.clip(hi - 1, 0, t.size - 1)
    near_gyro, near_acc = flag_gyro[lo] | flag_gyro[hi], flag_acc[lo] | flag_acc[hi]
    clipped = int((near_gyro | near_acc).sum())
    if clipped:
        reasons.append(f"{clipped} of {N_SAMPLES} samples next to a clipped reading (at or above "
                       f"{CLIP_SHARE:.0%} of full scale)")
    return Window(hit_id, block, data, clipped, False, sync_unc_ms, label, reasons,
                  clipped_gyro=int(near_gyro.sum()), clipped_acc=int(near_acc.sum()))


@dataclass
class WindowSet:
    """The usable windows of one session, in hit order, with the rows left out and why."""

    session: str
    label: str  # "MEASURED" or "MOCK"
    windows: list[Window]
    left_out: list[dict[str, str]] = field(default_factory=list)

    @property
    def X(self) -> np.ndarray:
        """(windows, 6, 71)"""
        if not self.windows:
            return np.zeros((0, len(CHANNELS), N_SAMPLES))
        return np.stack([w.data for w in self.windows])

    @property
    def hit_ids(self) -> list[str]:
        return [w.hit_id for w in self.windows]

    @property
    def groups(self) -> np.ndarray:
        return np.array([w.block for w in self.windows])

    def flags(self) -> dict[str, float | int | None]:
        clipped = [w.clipped_samples for w in self.windows]
        unc = [w.sync_unc_ms for w in self.windows if w.sync_unc_ms is not None]
        return {"windows": len(self.windows), "left_out": len(self.left_out),
                "windows_with_clipping": int(sum(c > 0 for c in clipped)),
                "clipped_sample_fraction": float(np.mean(clipped) / N_SAMPLES) if clipped else None,
                "sync_unc_ms_median": float(np.median(unc)) if unc else None,
                "sync_unc_ms_max": float(np.max(unc)) if unc else None}


__all__ = ["ACC_FULL_SCALE_G", "CHANNELS", "CLIP_SHARE", "CONTACT_INDEX", "GRID_S", "GYRO_FULL_SCALE_DPS",
           "N_SAMPLES", "POST_S", "PRE_S", "RATE_HZ", "UNITS", "Window", "WindowError", "WindowSet", "clip_flags",
           "cut", "sensor_clip_flags"]
