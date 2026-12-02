"""Made-up hits and skeletons for the reference layer's tests. MOCK DATA."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from coach.hit_table import HIT_TABLE_COLUMNS
from reference.synth import mock_reference_rows, synthetic_swing
from reference.virtual_watch import virtual_watch
from sync.clocks import ClockFit
from wrist.load import Recording


def rows_with(n: int, seed: int = 0, player: str = "ref1", block: str = "REF-1", **columns: Any) -> list[dict[str, Any]]:
    """n clean, contract-complete rows; each keyword sets a column: a number, a list (one per row) or a function."""
    base = mock_reference_rows(max(n, 2), seed=seed)[:n]
    rng = np.random.default_rng(seed + 1000)
    out = []
    for i, r in enumerate(base):
        row = copy.deepcopy(r)
        row.update({"hit_id": f"{player}-{block}-{i + 1:02d}", "player_id": player, "block": block, "clean": True,
                    "src_wall_point": "auto"})
        for col, v in columns.items():
            if callable(v):
                row[col] = v(i, rng)
            elif isinstance(v, (list, tuple, np.ndarray)):
                row[col] = v[i]
            else:
                row[col] = v
        if row.get("wall_x_m") is None:
            row["wall_x_m"], row["wall_y_m"], row["miss_m"] = 0.9, 1.3, 0.5
        assert set(HIT_TABLE_COLUMNS) <= set(row)
        out.append(row)
    return out


def swings_for(rows: list[dict[str, Any]], **kwargs: Any) -> dict[str, dict]:
    """A made-up skeleton for each row, contact on its t_contact_s; kwargs go to synthetic_swing."""
    return {str(r["hit_id"]): synthetic_swing(t_contact_s=float(r["t_contact_s"]), seed=i, swing_id=str(r["hit_id"]),
                                              **kwargs)
            for i, r in enumerate(rows)}


def watch_from(swing: dict, shift_s: float = 0.0, offset_s: float = 4.25, drift_ppm: float = 20.0,
               rate_hz: float = 100.0, mock: bool = False) -> tuple[Recording, ClockFit]:
    """A watch recording of exactly what the virtual watch says, on its own clock, sampled at rate_hz."""
    vw = virtual_watch(swing, smooth_ms=0.0)
    fit = ClockFit(offset_s=offset_s, drift_ppm=drift_ppm, drift_fitted=True, x_mean=12.0, sxx=1.0, sigma_s=0.001, n=20)
    ok = np.isfinite(vw.gyro_dps).all(axis=1)
    phone_t = vw.t[ok] + shift_s
    watch_t = np.arange(fit.to_watch(phone_t[0]), fit.to_watch(phone_t[-1]), 1.0 / rate_hz)
    back = fit.to_phone(watch_t)
    gyro = np.stack([np.interp(back, phone_t, np.radians(vw.gyro_dps[ok, k])) for k in range(3)], axis=1)
    rec = Recording(t=watch_t, acc=np.zeros_like(gyro), gyro=gyro, quat=None, rate_hz=rate_hz, orientation="none",
                    mock=mock, source="test", device="watch")
    return rec, fit
