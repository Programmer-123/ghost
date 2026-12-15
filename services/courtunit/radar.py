"""`courtunit radar`: pair hand-typed radar gun readings with the measured launch speed, shot by shot. Owner: aryan.

The bar (ASSUMED, from the session plan): the measured launch speed is within 10% of the radar on 9 shots in 10,
over 50 or more paired shots -> PASS; fewer than 9 in 10 -> FAIL; fewer than 50 pairs -> NOT ENOUGH SHOTS.
The measured column is speed_launch_mps (measure/build.py ball_numbers: the launch speed with drag removed), the
nearest thing to what a radar gun reads near the racket. speed_wall_mps is the speed at the front wall, after drag,
and is always lower: pairing it is refused as NOT VALID, loudly.

A radar gun reads only the part of the speed along its beam: v cos(theta) for a gun theta degrees off the ball's
line. So a gun off-axis reads low, never high. When the ratio radar / measured is low on most shots, the angle that
would explain it, theta = arccos(median ratio), is reported. It is not used to correct the bar.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from courtunit.errors import InputError

LAUNCH = "speed_launch_mps"
WALL = "speed_wall_mps"
WITHIN = 0.10  # |measured / radar - 1| <= 10%. ASSUMED (session plan)
SHARE = 0.90  # on 9 shots in 10. ASSUMED
MIN_PAIRS = 50  # over 50 or more paired shots. ASSUMED
TO_MPS = {"mps": 1.0, "mph": 0.44704, "kmh": 1.0 / 3.6}
ID_NAMES = ("shot_id", "hit_id", "shot", "hit_no", "id")
LOW_RATIO = 0.97  # a median radar / measured under this, with 3 shots in 4 low, is "consistently low". ASSUMED
SHIFTS = (-3, -2, -1, 1, 2, 3)
TOL = 1e-9  # exactly 10% counts as within
PASS, FAIL, NOT_ENOUGH, NOT_VALID = "PASS", "FAIL", "NOT ENOUGH SHOTS", "NOT VALID"


@dataclass
class RadarResult:
    verdict: str
    n_pairs: int
    n_within: int
    share_within: float | None
    bar: str
    column: str
    units: str
    median_ratio: float | None
    implied_angle_deg: float | None
    notes: list[str]
    warnings: list[str]
    unmatched_radar_ids: list[str]
    pairs: list[dict]
    labels: dict = field(default_factory=dict)
    report_only: bool = True

    def to_dict(self) -> dict:
        return {"schema": "courtunit-radar-v1", **asdict(self)}


def _reading_column(radar: Any, units: str | None) -> tuple[str, str]:
    cols = [c for c in radar.columns if str(c).strip().lower().startswith("radar")]
    if not cols:
        raise InputError("the radar CSV needs a column named radar_mph, radar_kmh or radar_mps (or radar with "
                         f"--units); it has {list(radar.columns)}")
    if len(cols) > 1:
        raise InputError(f"the radar CSV has more than one reading column ({cols}): keep one")
    col = cols[0]
    name = str(col).strip().lower()
    found = next((u for u in ("mph", "kmh", "mps") if name.endswith(u) or name.endswith(u.replace("kmh", "kph"))),
                 None)
    if name.endswith("kph"):
        found = "kmh"
    if units and found and units != found:
        raise InputError(f"--units {units} disagrees with the column name {col!r}: fix one")
    u = units or found
    if u is None:
        raise InputError(f"the radar column {col!r} does not say its units: name it radar_mph, radar_kmh or "
                         "radar_mps, or give --units")
    return col, u


def _id_column(radar: Any) -> str:
    for c in radar.columns:
        if str(c).strip().lower() in ID_NAMES:
            return c
    raise InputError(f"the radar CSV needs a shot id column (one of {', '.join(ID_NAMES)}); it has "
                     f"{list(radar.columns)}")


def _key(v: Any) -> str:
    s = str(v).strip()
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
    except ValueError:
        pass
    return s


def _hit_lookup(hits: Any) -> dict[str, int]:
    """Every way a shot can be named -> its row: the hit_id, the hit number, and the hit_id's last number."""
    out: dict[str, int] = {}
    for i, row in enumerate(hits.to_dict("records")):
        hid = row.get("hit_id")
        if hid is not None and str(hid) != "nan":
            out.setdefault(str(hid).strip(), i)
            tail = str(hid).strip().rsplit("-", 1)[-1]
            if tail.isdigit():
                out.setdefault(str(int(tail)), i)
        no = row.get("hit_no")
        if no is not None and not (isinstance(no, float) and math.isnan(no)):
            out.setdefault(_key(no), i)
    return out


def _stats(meas: np.ndarray, rad: np.ndarray) -> tuple[int, int, float | None]:
    ok = np.isfinite(meas) & np.isfinite(rad) & (rad > 0)
    if not ok.any():
        return 0, 0, None
    within = np.abs(meas[ok] / rad[ok] - 1.0) <= WITHIN + TOL
    return int(ok.sum()), int(within.sum()), float(within.mean())


def pair(hits: Any, radar: Any, column: str = LAUNCH, units: str | None = None) -> RadarResult:
    """Pair the radar readings with the hit table's measured speed, shot by shot, and judge the bar."""
    warnings: list[str] = []
    notes: list[str] = []
    if column not in hits.columns:
        raise InputError(f"the hit table has no {column} column (it has {list(hits.columns)})")
    if column == WALL:
        warnings.append("WARNING: speed_wall_mps is the speed AT THE FRONT WALL, after air drag has slowed the ball. "
                        "A radar gun reads the ball near the racket. Pair speed_launch_mps instead (the default). "
                        "This result is NOT VALID.")
    elif column != LAUNCH:
        warnings.append(f"WARNING: {column} is not speed_launch_mps, the launch speed the radar bar is defined on. "
                        "This result is NOT VALID.")
    rcol, u = _reading_column(radar, units)
    idcol = _id_column(radar)
    if u not in TO_MPS:
        raise InputError(f"unknown units {u!r}: use mps, mph or kmh")
    lookup = _hit_lookup(hits)
    measured = hits[column].to_numpy(dtype=float)
    keys = [_key(v) for v in radar[idcol].tolist()]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        warnings.append(f"WARNING: shot ids typed more than once in the radar CSV, left out: {', '.join(dup)}")
    readings = []
    for k, v in zip(keys, radar[rcol].tolist()):
        try:
            readings.append(float(v) * TO_MPS[u])
        except (TypeError, ValueError):
            readings.append(float("nan"))
            notes.append(f"shot {k}: the radar value {v!r} is not a number, left out")
    pairs, unmatched = [], []
    rows_r, rad_r, m_ok, r_ok = [], [], [], []
    for k, r in zip(keys, readings):
        if k in dup:
            continue
        if k not in lookup:
            unmatched.append(k)
            continue
        i = lookup[k]
        m = measured[i]
        rows_r.append(i)
        rad_r.append(r)
        if not (np.isfinite(m) and np.isfinite(r) and r > 0):
            if not np.isfinite(m):
                notes.append(f"shot {k}: no measured {column} in the hit table, left out")
            continue
        m_ok.append(float(m))
        r_ok.append(r)
        pairs.append({"shot_id": k, "hit_id": str(hits["hit_id"].iloc[i]) if "hit_id" in hits.columns else k,
                      "radar_mps": round(r, 3), "measured_mps": round(float(m), 3),
                      "ratio_radar_over_measured": round(r / float(m), 4),
                      "within_10pct": bool(abs(float(m) / r - 1.0) <= WITHIN + TOL)})
    if unmatched:
        warnings.append(f"WARNING: {len(unmatched)} radar shot ids match no hit in the table, left out: "
                        f"{', '.join(unmatched[:12])}{' ...' if len(unmatched) > 12 else ''}")
    meas_arr = np.array(m_ok, float)
    rad_arr = np.array(r_ok, float)
    n, k_in, share = _stats(meas_arr, rad_arr)
    # misaligned ids: would the readings agree far better with every radar line moved by a few shots?
    if rows_r and share is not None and n >= 10:
        for s in SHIFTS:
            idx = np.array(rows_r) + s
            okk = (idx >= 0) & (idx < len(measured))
            n_s, _, sh_s = _stats(measured[idx[okk]], np.array(rad_r)[okk])
            if sh_s is not None and n_s >= 10 and sh_s >= share + 0.3:
                warnings.append(f"WARNING: the readings agree far better ({100 * sh_s:.0f}% within 10% against "
                                f"{100 * share:.0f}%) if every radar line is moved {abs(s)} shot(s) "
                                f"{'later' if s > 0 else 'earlier'}: a missed or an extra shot in the radar list? "
                                "Check the shot ids; nothing was shifted.")
                break
    med = float(np.median(rad_arr / meas_arr)) if n else None
    angle = None
    if med is not None and n >= 5:
        low = float(np.mean(rad_arr / meas_arr < 1.0))
        if med < LOW_RATIO and low >= 0.75:
            angle = float(np.degrees(np.arccos(min(1.0, med))))
            notes.append(f"The radar reads low on {100 * low:.0f}% of shots (median radar / measured {med:.3f}). A gun "
                         f"off the ball's line reads v cos(theta): that is a gun about {angle:.0f} deg off-axis. Aim "
                         "it along the ball's path (behind the striker, towards the front wall). Not corrected.")
        elif med > 1.0 / LOW_RATIO:
            notes.append(f"The radar reads HIGH (median radar / measured {med:.3f}). An off-axis gun cannot read high: "
                         "check the units and the shot ids.")
    if any(w.startswith("WARNING: speed_wall") or "NOT VALID" in w for w in warnings):
        verdict = NOT_VALID
    elif n < MIN_PAIRS:
        verdict = NOT_ENOUGH
    else:
        verdict = PASS if (share or 0.0) >= SHARE else FAIL
    mock = "mock" in hits.columns and bool(hits["mock"].fillna(False).astype(bool).any())
    labels = {"radar_mps": "MEASURED (radar gun, typed by hand)",
              "measured_mps": ("MOCK" if mock else "MEASURED") + f" ({column} from the hit table)",
              "implied_angle_deg": "PREDICTED (cos theta model)", "bar": "ASSUMED"}
    return RadarResult(verdict, n, k_in, None if share is None else round(share, 4),
                       f"within {100 * WITHIN:.0f}% on {100 * SHARE:.0f}% of shots, over >= {MIN_PAIRS} paired shots",
                       column, u, None if med is None else round(med, 4),
                       None if angle is None else round(angle, 1), notes, warnings, unmatched, pairs, labels)


def report_text(res: RadarResult) -> str:
    out = [f"courtunit radar: {res.column} against the radar gun ({res.units}) (report only)"]
    out += [f"!!! {w}" for w in res.warnings]
    share = "-" if res.share_within is None else f"{100 * res.share_within:.0f}%"
    out.append(f"Paired shots: {res.n_pairs}; within 10%: {res.n_within} ({share}) (MEASURED)")
    if res.median_ratio is not None:
        out.append(f"Median radar / measured: {res.median_ratio:.3f}")
    out.append(f"Bar: {res.bar} (ASSUMED)")
    out += [f"Note: {n}" for n in res.notes]
    out.append(f"VERDICT: {res.verdict}")
    return "\n".join(out)


def template(ids: list[str], units: str = "mph") -> str:
    """A radar CSV to fill in at the court: one row per shot id, the reading left blank."""
    if units not in TO_MPS:
        raise InputError(f"unknown units {units!r}: use mps, mph or kmh")
    lines = ["# courtunit radar sheet: type the radar gun's reading for each shot, in " + units + ".",
             "# Leave a reading blank if the gun showed nothing. Do not reorder or delete rows.",
             "# The shot ids must match the hit table's hit numbers (or hit_id).",
             f"shot_id,radar_{units},note"]
    lines += [f"{i}, ," for i in ids]
    return "\n".join(lines) + "\n"
