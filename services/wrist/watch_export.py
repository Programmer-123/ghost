"""Read an Apple Watch recording from Sensor Logger, beside the phone layout in load.py.

The phone layout (load.py) has one CSV per sensor: Accelerometer.csv, Gyroscope.csv and
Orientation.csv, each with its own time stamps. The watch's motion comes from Core Motion's
"device motion", which delivers every stream in the same sample, so Sensor Logger writes it
as one table:

    WristMotion.csv   time, seconds_elapsed,
                      rotationRateX/Y/Z     rad/s, watch axes
                      accelerationX/Y/Z     user acceleration (gravity removed)
                      gravityX/Y/Z
                      quaternionW/X/Y/Z     attitude

No export from aryan's watch has been seen yet, so names are matched loosely: case and any
"_", "-" or space are ignored, and so is a "wristMotion" prefix (Sensor Logger's combined CSV
writes wristMotion_rotationRateX and secondsElapsed). Watch files split like the phone's
(WatchAccelerometer.csv, WatchGyroscope.csv, WatchOrientation.csv) are read too. The bench
report lists every file and column it finds, so a layout this misses shows up there.

Units. Core Motion gives acceleration in g, and Sensor Logger may convert it to m/s^2. The
gravity columns decide: a median length near 1 means g, near 9.8 means m/s^2. Without them,
Metadata.csv's "standardisation" decides (true: m/s^2); otherwise g is assumed, and the
Recording's notes say so. Rotation rate is read as rad/s unless its values are too large for
that (over 60 rad/s, about 3,400 deg/s), when it is read as deg/s.

When one export holds both the phone's own sensors and the watch's, load_recording() takes
the watch, because the watch is what is strapped to the forearm. load_recording(path,
device="phone") keeps the phone's.

Check one export straight after recording it (from services/):

    python -m wrist.watch_export ../data/raw/sessions/2026-12-03-pilot/watch/2026-12-03_10-15-00.zip

It prints what the measuring step will read: watch or phone, the sample rate, how the units were
decided, whether the attitude is there, the clock times it covers and any gaps with no samples.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from wrist.load import LoadError, Recording, _continuous, _interp, _is_mock, _read_table, _Source, find_gaps

G = 9.80665
MOTION_STEMS = ("wristmotion", "watchmotion", "watchdevicemotion")
SPLIT_STEMS = {
    "acc": ("watchaccelerometer", "watchuseracceleration", "watchtotalacceleration"),
    "gyro": ("watchgyroscope", "watchrotationrate"),
    "orient": ("watchorientation", "watchattitude"),
}
PHONE_STEMS = ("accelerometer", "totalacceleration", "gyroscope", "orientation")
COLUMN_PREFIXES = ("wristmotion", "watchmotion", "watch")

GYRO_COLS = (("rotationratex", "rotationratey", "rotationratez"), ("gyrox", "gyroy", "gyroz"))
ACC_COLS = (("accelerationx", "accelerationy", "accelerationz"),
            ("useraccelerationx", "useraccelerationy", "useraccelerationz"), ("accx", "accy", "accz"))
GRAVITY_COLS = (("gravityx", "gravityy", "gravityz"),)
QUAT_COLS = (("quaternionx", "quaterniony", "quaternionz", "quaternionw"), ("qx", "qy", "qz", "qw"))
EULER_COLS = (("roll", "pitch", "yaw"), ("attituderoll", "attitudepitch", "attitudeyaw"))
XYZ = (("x", "y", "z"),)  # only in split files, where the file name says which sensor it is

MAX_RAD_S = 60.0


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def column_key(name: str) -> str:
    """A column name with case, punctuation and a wristMotion/watch prefix taken off."""
    k = _key(name)
    for p in COLUMN_PREFIXES:
        if k.startswith(p) and len(k) > len(p):
            return k[len(p):]
    return k


@dataclass
class Table:
    """One CSV of an export, with its columns keyed by column_key()."""

    name: str
    header: list[str]
    cols: dict[str, np.ndarray]
    t: np.ndarray  # seconds: seconds_elapsed when written, else Unix time (made relative by the caller)
    relative: bool  # True when t is seconds_elapsed
    start_unix_s: Optional[float]  # Unix time of t = 0 (relative) or None

    def pick(self, options: tuple[tuple[str, ...], ...]) -> Optional[np.ndarray]:
        for keys in options:
            if all(k in self.cols for k in keys):
                return np.column_stack([self.cols[k] for k in keys])
        return None


def _files(src: _Source) -> dict[str, str]:
    """Normalised stem -> the key _Source.read() knows the file by."""
    return {_key(stem): stem for stem in src.files}


def _display(src: _Source, stem: str) -> str:
    """The file's name as written in the export."""
    return Path(str(src.files[stem])).name


def _text(src: _Source, stem: str) -> str:
    key = src.files[stem]
    if src.zip is not None:
        return src.zip.read(key).decode("utf-8-sig")
    return Path(key).read_text(encoding="utf-8-sig")


def _table(src: _Source, stem: str) -> Table:
    text = _text(src, stem)
    header = next(csv.reader(io.StringIO(text)), [])
    raw = _read_table(text, f"{stem}.csv")
    cols = {column_key(k): v for k, v in raw.items()}
    unix = cols.get("time")
    elapsed = cols.get("secondselapsed")
    if unix is not None and np.nanmedian(unix) > 1e15:  # Unix nanoseconds
        unix = unix / 1e9
    elif unix is not None and np.nanmedian(unix) > 1e12:  # Unix milliseconds
        unix = unix / 1e3
    if elapsed is not None:
        start = float(np.median(unix - elapsed)) if unix is not None and np.nanmedian(unix) > 1e9 else None
        t, relative = elapsed, True
    elif unix is not None:
        t, relative, start = unix, False, None
    else:
        raise LoadError(f"{stem}.csv: no 'seconds_elapsed' or 'time' column (has {header})")
    order = np.argsort(t, kind="stable")
    keep = order[np.concatenate([[True], np.diff(t[order]) > 0])]  # sorted, repeated times dropped
    return Table(name=_display(src, stem), header=[h.strip() for h in header],
                 cols={k: v[keep] for k, v in cols.items()}, t=t[keep], relative=relative, start_unix_s=start)


def list_tables(path: str | Path) -> list[dict]:
    """Every CSV in the export: its name, columns as written and number of rows."""
    src = _Source(Path(path))
    out = []
    for stem in sorted(src.files, key=str.lower):
        text = _text(src, stem)
        rows = list(csv.reader(io.StringIO(text)))
        body = [r for r in rows[1:] if r and any(c.strip() for c in r)]
        out.append({"name": _display(src, stem), "columns": [h.strip() for h in rows[0]] if rows else [],
                    "rows": len(body)})
    return out


def read_table(path: str | Path, name: str) -> Table:
    """One CSV of the export by file name (case and punctuation ignored, .csv optional)."""
    src = _Source(Path(path))
    stems = _files(src)
    k = _key(Path(name).stem if name.lower().endswith(".csv") else name)
    if k not in stems:
        raise LoadError(f"{path}: no {name} in the export (has {sorted(src.files)})")
    return _table(src, stems[k])


def watch_layout(path: str | Path) -> Optional[str]:
    """'motion' (one WristMotion-style table), 'split' (Watch*.csv per sensor) or None (no watch files)."""
    stems = _files(_Source(Path(path)))
    if any(s in stems for s in MOTION_STEMS):
        return "motion"
    if any(s in stems for s in SPLIT_STEMS["acc"]) and any(s in stems for s in SPLIT_STEMS["gyro"]):
        return "split"
    return None


def sensor_layout(path: str | Path) -> Optional[str]:
    """What load_recording() would read: 'motion' or 'split' (the watch), 'phone' (Accelerometer.csv and
    Gyroscope.csv, a phone strapped to the forearm), or None (not a motion export)."""
    layout = watch_layout(path)
    if layout:
        return layout
    stems = _files(_Source(Path(path)))
    if any(s in stems for s in ("accelerometer", "totalacceleration")) and "gyroscope" in stems:
        return "phone"
    return None


def _unix_s(value: float) -> float:
    """Unix seconds from Sensor Logger's `time` (nanoseconds), or milliseconds, or seconds."""
    if value > 1e15:
        return value / 1e9
    if value > 1e12:
        return value / 1e3
    return value


def export_span_unix_s(path: str | Path) -> Optional[tuple[float, float]]:
    """(first, last) Unix time of the samples load_recording() uses, from the file's first and last rows.

    Reads two rows, not the whole table, so a session's exports can be told apart quickly. Uses
    `time` when the file has it, else Metadata.csv's "recording epoch time" plus seconds_elapsed
    (the combined CSV style). None when neither is there.
    """
    src = _Source(Path(path))
    stems = _files(src)
    order = [s for s in MOTION_STEMS + SPLIT_STEMS["acc"] + ("accelerometer", "totalacceleration") if s in stems]
    if not order:
        return None
    text = _text(src, stems[order[0]])
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    header = [column_key(h) for h in next(csv.reader([lines[0]]))]
    first, last = next(csv.reader([lines[1]])), next(csv.reader([lines[-1]]))

    def col(row: list[str], key: str) -> Optional[float]:
        try:
            return float(row[header.index(key)])
        except (ValueError, IndexError):
            return None

    if "time" in header:
        a, b = col(first, "time"), col(last, "time")
        if a is not None and b is not None and a > 1e9:
            return _unix_s(a), _unix_s(b)
    epoch = metadata(path).get("recording epoch time")
    key = "secondselapsed" if "secondselapsed" in header else None
    if epoch and key:
        try:
            e = _unix_s(float(epoch))
        except ValueError:
            return None
        a, b = col(first, key), col(last, key)
        if a is not None and b is not None:
            return e + a, e + b
    return None


def is_sensor_export(path: str | Path) -> bool:
    """A folder or .zip with a Sensor Logger phone or watch layout in it."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        return True
    if not path.is_dir():
        return False
    try:
        stems = _files(_Source(path))
    except (LoadError, OSError):
        return False
    return any(s in stems for s in MOTION_STEMS + SPLIT_STEMS["acc"] + PHONE_STEMS)


def metadata(path: str | Path) -> dict[str, str]:
    """Metadata.csv's first row as written (empty when there is none)."""
    src = _Source(Path(path))
    stem = _files(src).get("metadata")
    if stem is None:
        return {}
    for row in csv.DictReader(io.StringIO(_text(src, stem))):
        return {(k or "").strip(): (v or "").strip() for k, v in row.items()}
    return {}


def _metadata_flag(src: _Source, key: str) -> Optional[bool]:
    stem = _files(src).get("metadata")
    if stem is None:
        return None
    for row in csv.DictReader(io.StringIO(_text(src, stem))):
        for k, v in row.items():
            if _key(k or "") == _key(key):
                return str(v).strip().lower() in ("1", "true", "yes")
    return None


def _acc_scale(table: Table, src: _Source, default_g: bool) -> tuple[float, str]:
    """(factor to m/s^2, why). default_g: what to assume when nothing in the export says."""
    grav = table.pick(GRAVITY_COLS)
    if grav is not None:
        length = float(np.nanmedian(np.linalg.norm(grav, axis=1)))
        if 0.5 <= length <= 1.5:
            return G, f"acceleration in g (gravity columns' median length {length:.2f})"
        if 5.0 <= length <= 15.0:
            return 1.0, f"acceleration in m/s^2 (gravity columns' median length {length:.2f})"
    flag = _metadata_flag(src, "standardisation")
    if flag is True:
        return 1.0, "acceleration in m/s^2 (Metadata.csv standardisation is true)"
    if default_g:
        return G, "acceleration assumed in g (Core Motion's unit): no gravity columns or standardisation flag to check"
    return 1.0, "acceleration assumed in m/s^2 (as in the phone's files): no gravity columns or standardisation flag"


def _gyro_scale(gyro: np.ndarray) -> tuple[float, str]:
    top = float(np.nanmax(np.abs(gyro))) if gyro.size else 0.0
    if top > MAX_RAD_S:
        return float(np.pi / 180.0), f"rotation rate read as deg/s (largest value {top:.0f} is too big for rad/s)"
    return 1.0, "rotation rate in rad/s"


def _relative(tables: list[Table]) -> list[Table]:
    """Put tables that only have Unix time on one shared zero (the earliest sample)."""
    if all(tb.relative for tb in tables):
        return tables
    t0 = min(float(tb.t.min()) for tb in tables)
    out = []
    for tb in tables:
        if not tb.relative:
            tb = Table(tb.name, tb.header, tb.cols, tb.t - t0, True, t0)
        out.append(tb)
    return out


def _quat(table: Table) -> tuple[Optional[np.ndarray], str]:
    q = table.pick(QUAT_COLS)
    if q is not None:
        return q, "quaternion"
    rpy = table.pick(EULER_COLS)
    if rpy is not None:
        if np.nanmax(np.abs(rpy)) > 2 * np.pi + 0.1:
            rpy = np.radians(rpy)
        return Rotation.from_euler("ZXY", rpy[:, [2, 1, 0]]).as_quat(), "euler (assumed ZXY)"
    return None, "none"


@dataclass
class Stream:
    """One sensor stream as recorded (not resampled), in SI units."""

    file: str
    kind: str  # "acceleration", "rotation rate" or "attitude"
    t: np.ndarray  # seconds since the export's zero
    values: np.ndarray  # m/s^2 (N, 3), rad/s (N, 3) or unit quaternions x, y, z, w (N, 4)
    note: str = ""  # how the unit was decided, or "quaternion" / "euler (assumed ZXY)" for the attitude


def raw_streams(path: str | Path, device: str = "auto") -> tuple[str, list[Stream]]:
    """(device, streams): the export's acceleration, rotation rate and attitude as recorded.

    device "auto" takes the watch when the export has its files, as load_recording() does.
    """
    path = Path(path)
    src = _Source(path)
    stems = _files(src)
    layout = watch_layout(path) if device != "phone" else None
    if device == "watch" and layout is None:
        raise LoadError(f"{path}: no watch motion file (WristMotion.csv or WatchAccelerometer.csv) in the export")
    if layout == "motion":
        stem = next(stems[s] for s in MOTION_STEMS if s in stems)
        (tb,) = _relative([_table(src, stem)])
        acc, gyro = tb.pick(ACC_COLS), tb.pick(GYRO_COLS)
        if acc is None or gyro is None:
            raise LoadError(f"{tb.name}: needs acceleration and rotation-rate columns (has {tb.header})")
        a_scale, a_why = _acc_scale(tb, src, default_g=True)
        g_scale, g_why = _gyro_scale(gyro)
        out = [Stream(tb.name, "acceleration", tb.t, acc * a_scale, a_why),
               Stream(tb.name, "rotation rate", tb.t, gyro * g_scale, g_why)]
        q, how = _quat(tb)
        if q is not None:
            out.append(Stream(tb.name, "attitude", tb.t, q, how))
        return "watch", out
    if layout == "split":
        files = {k: next((stems[s] for s in SPLIT_STEMS[k] if s in stems), None) for k in ("acc", "gyro", "orient")}
    else:
        files = {"acc": next((stems[s] for s in ("accelerometer", "totalacceleration") if s in stems), None),
                 "gyro": stems.get("gyroscope"), "orient": stems.get("orientation")}
        if files["acc"] is None or files["gyro"] is None:
            raise LoadError(f"{path}: no accelerometer and gyroscope files in the export")
    keys = [k for k in ("acc", "gyro", "orient") if files[k]]
    tables = dict(zip(keys, _relative([_table(src, files[k]) for k in keys])))
    acc, gyro = tables["acc"].pick(ACC_COLS + XYZ), tables["gyro"].pick(GYRO_COLS + XYZ)
    if acc is None or gyro is None:
        raise LoadError(f"{tables['acc'].name}/{tables['gyro'].name}: no x, y, z columns")
    a_scale, a_why = _acc_scale(tables["acc"], src, default_g=False)
    if _key(tables["acc"].name).startswith(("watchtotal", "totalacceleration")):
        a_why += "; total acceleration (gravity left in): the knock detector's high-pass removes it"
    g_scale, g_why = _gyro_scale(gyro)
    out = [Stream(tables["acc"].name, "acceleration", tables["acc"].t, acc * a_scale, a_why),
           Stream(tables["gyro"].name, "rotation rate", tables["gyro"].t, gyro * g_scale, g_why)]
    if "orient" in tables:
        q, how = _quat(tables["orient"])
        if q is not None:
            out.append(Stream(tables["orient"].name, "attitude", tables["orient"].t, q, how))
    return ("watch" if layout == "split" else "phone"), out


def load_watch(path: str | Path) -> Recording:
    """The watch's acceleration (m/s^2, gravity removed), rotation rate (rad/s) and attitude on one time grid."""
    path = Path(path)
    _, streams = raw_streams(path, device="watch")
    by = {st.kind: st for st in streams}
    acc, gyro, att = by["acceleration"], by["rotation rate"], by.get("attitude")
    dt = float(np.median(np.diff(acc.t)))
    if not np.isfinite(dt) or dt <= 0:
        raise LoadError(f"{acc.file}: timestamps don't increase")
    rate = float(round(1.0 / dt))
    parts = [acc, gyro] + ([att] if att else [])
    start, end = max(float(st.t.min()) for st in parts), min(float(st.t.max()) for st in parts)
    if end - start < 1.0:
        raise LoadError(f"{path}: the watch streams overlap for less than a second")
    t = start + np.arange(int(np.floor((end - start) * rate)) + 1) / rate
    q = None
    if att is not None:
        q = _interp(t, att.t, _continuous(att.values))
        q = _continuous(q / np.linalg.norm(q, axis=1, keepdims=True))
    src = _Source(path)
    meta_stem = _files(src).get("metadata")
    names = " + ".join(dict.fromkeys(st.file for st in parts))
    return Recording(
        t=t, acc=_interp(t, acc.t, acc.values), gyro=_interp(t, gyro.t, gyro.values), quat=q, rate_hz=rate,
        orientation=att.note if att else "none", mock=_is_mock(_text(src, meta_stem) if meta_stem else None),
        source=f"{path} ({names})", device="watch", notes=(acc.note, gyro.note),
        gaps=find_gaps(acc.t, gyro.t),
    )


def start_unix_s(path: str | Path) -> Optional[float]:
    """Unix time of the export's zero (seconds_elapsed = 0) from the stream load_recording uses; None if unknown."""
    try:
        src = _Source(Path(path))
    except (LoadError, OSError, zipfile.BadZipFile):
        return None
    stems = _files(src)
    order = [s for s in MOTION_STEMS + SPLIT_STEMS["acc"] + ("accelerometer", "totalacceleration") if s in stems]
    for s in order:
        try:
            tb = _table(src, stems[s])
        except LoadError:
            continue
        if tb.start_unix_s is not None:
            return tb.start_unix_s
        if not tb.relative and tb.t.size and tb.t.min() > 1e9:
            return float(tb.t.min())
    return None


def describe(path: str | Path) -> str:
    """What load_recording() makes of an export, in a few plain lines (see the module docstring)."""
    from datetime import datetime, timezone

    from wrist.load import load_recording

    path = Path(path)
    layout = sensor_layout(path)
    if layout is None:
        return f"{path.name}: not a motion export (no WristMotion.csv, and no Accelerometer.csv with Gyroscope.csv)"
    rec = load_recording(path)
    span = export_span_unix_s(path)
    when = "unknown (no time column)" if span is None else (
        f"{datetime.fromtimestamp(span[0], timezone.utc):%Y-%m-%d %H:%M:%S} to "
        f"{datetime.fromtimestamp(span[1], timezone.utc):%H:%M:%S} UTC ({span[1] - span[0]:.0f} s)")
    lines = [f"{path.name}: {rec.device} sensors ({layout} layout){' MOCK' if rec.mock else ''}",
             f"  {rec.rate_hz:.0f} samples a second, {rec.t[-1] - rec.t[0]:.0f} s; recorded {when}",
             f"  attitude: {rec.orientation}"]
    lines += [f"  {n}" for n in rec.notes]
    if rec.gaps:
        lines.append(f"  {len(rec.gaps)} gap(s) with no samples: "
                     + ", ".join(f"{a:.1f}-{b:.1f} s ({b - a:.1f} s)" for a, b in rec.gaps)
                     + ". A hit in a gap gets no watch numbers.")
    else:
        lines.append("  no gaps")
    if rec.device == "phone":
        lines.append("  a phone's own sensors: the hit table gets no forearm roll from it (measure/watch.py)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m wrist.watch_export", description="Check Sensor Logger exports.")
    ap.add_argument("exports", nargs="+", help="export folders or .zip files")
    args = ap.parse_args(argv)
    bad = 0
    for e in args.exports:
        try:
            print(describe(e))
        except (LoadError, OSError, zipfile.BadZipFile, ValueError) as exc:
            print(f"{Path(e).name}: can't be read: {exc}")
            bad += 1
    return 1 if bad else 0


__all__ = ["Stream", "Table", "column_key", "export_span_unix_s", "is_sensor_export", "list_tables", "load_watch", "metadata",
           "raw_streams", "read_table", "sensor_layout", "start_unix_s", "watch_layout"]


if __name__ == "__main__":
    raise SystemExit(main())
