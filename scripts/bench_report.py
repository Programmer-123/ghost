"""Bench report: what do the watch and the phone really give? (Plan Prompt 2)

From inside services/, with the Python environment active:

    python ../scripts/bench_report.py [../data/raw/bench] [--distance-m 1.5] [--light-hz 100]

It looks at whatever is in the folder: phone clips (.mov, .mp4 or .m4v, with a GhostCapture
sidecar beside them if there is one) and Sensor Logger exports (folders or .zip files, in the
phone or the watch layout, see services/wrist/watch_export.py). It writes
docs/showcase/bench-report.md, with its plots in docs/showcase/img/bench-*.png:

  Watch  1 files and columns; 2 real sample rates and missing samples; 3 the largest turn
         rate and acceleration in the fast swings, and whether they flat-top; 4 orientation
         and clock times; 5 battery use
  Phone  6 the file's facts, and whether it is the original 240 fps file or a slowed render;
         7 the claps in the phone's sound and in the watch
  Both   8 a straight line from watch time to phone time through the claps

It adds three checks the audit asked for at the bench: how far the watch's attitude lags its
turn rate (H4), the camera's rolling-shutter readout when the light flickers (M10), and the
GhostCapture lines from Prompt 5 (240 fps, 48 kHz, complete sidecar). It ends with the yes or
no lines.

--distance-m is the distance from the phone to where you clapped (a bench.json in the folder
with {"distance_m": 1.5} works too). It takes the sound's travel time off the claps, so it
moves the offset only. --out writes the report somewhere else, with its plots in an img/
folder beside it. Nothing in data/ is changed. MOCK input makes the whole report MOCK.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from acoustic.audio import Audio, load_audio  # noqa: E402
from acoustic.events import label_events  # noqa: E402
from acoustic.onsets import bandpass, onsets  # noqa: E402
from acoustic.slowed import MIN_IMPACTS, SLOWED_THRESHOLD_DB, impact_high_vs_mid_db  # noqa: E402
from capture.check import inspect as inspect_clip  # noqa: E402
from capture.frames import frame_times_from_file, probe  # noqa: E402
from capture.readout import ReadoutError, readout_time  # noqa: E402
from capture.sidecar import frame_gaps, measured_fps, sidecar_for  # noqa: E402
from sync.clocks import SyncFitError, ends_pinned, fit_clocks  # noqa: E402
from sync.run import media_info, phone_start_unix_s  # noqa: E402
from sync.watch import export_start_unix_s, watch_events  # noqa: E402
from wrist.impact import G  # noqa: E402
from wrist.load import LoadError, Recording, load_recording  # noqa: E402
from wrist.stream_lag import attitude_lag  # noqa: E402
from wrist.sync import spike_signal  # noqa: E402
from wrist.watch_export import list_tables, metadata, raw_streams, read_table  # noqa: E402

BENCH = ROOT / "data" / "raw" / "bench"
OUT = ROOT / "docs" / "showcase" / "bench-report.md"
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v")
SWING_DPS = 360.0  # wrist.sync's swing line
SWING_MERGE_S = 0.3
FLAT_TOL = 0.003  # samples within 0.3% of the axis's largest value count as "at the top"
ORIGINAL_FPS = 200.0  # an original 240 fps file; a slowed render plays at about 30 fps
SOUND_M_S = 343.0
ORANGE, CYAN, GREY = "#FF8A3D", "#1BA9B5", "#888888"  # phone, watch, other (CYAN darkened for white paper)


def _fmt(x: float, nd: int = 0) -> str:
    """x to nd decimals, with no minus sign on a value that rounds to zero."""
    v = round(float(x), nd)
    return f"{(v if v != 0 else 0.0):.{nd}f}"


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# ---------- finding things ----------

def find_inputs(folder: Path) -> tuple[list[Path], list[Path]]:
    from wrist.watch_export import is_sensor_export

    if not folder.is_dir():
        return [], []
    clips = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES)
    exports = sorted(p for p in folder.iterdir() if is_sensor_export(p))
    return clips, exports


def bench_distance(folder: Path, given: float | None) -> float | None:
    if given is not None:
        return given
    meta = folder / "bench.json"
    if meta.is_file():
        try:
            return float(json.loads(meta.read_text(encoding="utf-8"))["distance_m"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return None


# ---------- watch ----------

def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    out, i, n = [], 0, mask.size
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def stream_rates(streams: list) -> list[dict[str, Any]]:
    """One entry per file: real rate from the median gap, and how many samples are missing."""
    out: dict[str, dict[str, Any]] = {}
    for st in streams:
        if st.file in out:
            out[st.file]["kinds"].append(st.kind)
            continue
        if st.t.size < 3:
            continue
        gaps = np.diff(st.t)
        med = float(np.median(gaps))
        missing = int(np.maximum(np.round(gaps / med) - 1, 0).sum())
        out[st.file] = {
            "file": st.file, "kinds": [st.kind], "samples": int(st.t.size), "duration_s": float(np.ptp(st.t)),
            "rate_hz": 1.0 / med, "median_gap_ms": 1000 * med, "p99_gap_ms": float(1000 * np.percentile(gaps, 99)),
            "max_gap_ms": float(1000 * gaps.max()), "missing": missing,
            "missing_pct": 100.0 * missing / (st.t.size + missing), "gaps_ms": 1000 * gaps,
        }
    return list(out.values())


def swings(t: np.ndarray, speed_dps: np.ndarray) -> list[dict[str, float]]:
    """Fast stretches (turn rate above 360 deg/s), merged when closer than 0.3 s."""
    found: list[list[int]] = []
    for start, length in runs(speed_dps >= SWING_DPS):
        a, b = start, start + length - 1
        if found and t[a] - t[found[-1][1]] < SWING_MERGE_S:
            found[-1][1] = b
        else:
            found.append([a, b])
    out = []
    for a, b in found:
        k = a + int(np.argmax(speed_dps[a:b + 1]))
        out.append({"t0": float(t[a]), "t1": float(t[b]), "t_peak": float(t[k]), "peak_dps": float(speed_dps[k])})
    return out


def flat_top(values: np.ndarray, unit: str) -> dict[str, Any]:
    """Does any axis sit at the same largest value for several samples, or in several swings? (a sensor limit)."""
    axes = []
    for k, name in enumerate("xyz"):
        a = np.abs(values[:, k])
        top = float(a.max())
        if top <= 0:
            axes.append({"axis": name, "top": 0.0, "abs_top": 0.0, "longest_run": 0, "times_at_top": 0, "flat": False})
            continue
        at_top = runs(a >= top * (1 - FLAT_TOL))
        tight = runs(a >= top * (1 - FLAT_TOL / 3))
        longest = max(length for _, length in at_top)
        flat = longest >= 3 or sum(length >= 2 for _, length in at_top) >= 2 or len(tight) >= 3
        i = int(np.argmax(a))
        axes.append({"axis": name, "top": float(values[i, k]), "abs_top": top, "longest_run": int(longest),
                     "times_at_top": len(at_top), "flat": bool(flat)})
    flat_axes = [a for a in axes if a["flat"]]
    worst = max(flat_axes or axes, key=lambda a: a["abs_top"])
    return {"flat": bool(flat_axes), "axis": worst["axis"], "value": worst["abs_top"], "unit": unit, "axes": axes,
            "longest_run": worst["longest_run"], "times_at_top": worst["times_at_top"]}


def clock_times(export: Path, file: str) -> dict[str, Any]:
    """Are the time stamps real clock times? From the file's Unix `time` against `seconds_elapsed`."""
    tb = read_table(export, file)
    out: dict[str, Any] = {"file": file, "unix": False}
    unix = tb.cols.get("time")
    if unix is None:
        out["why"] = "no `time` column, only seconds since the start"
        return out
    unix = unix / 1e9 if np.nanmedian(unix) > 1e15 else unix
    if np.nanmedian(unix) < 1e9:
        out["why"] = "the `time` column is not a Unix time"
        return out
    start = datetime.fromtimestamp(float(unix.min()), timezone.utc)
    out.update({"unix": True, "start_utc": start.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "plausible": 2024 <= start.year <= 2030})
    elapsed = tb.cols.get("secondselapsed")
    if elapsed is not None and elapsed.size == unix.size:
        d = unix - elapsed
        out["spread_ms"] = float(1000 * np.ptp(d))  # 0 when both columns come from one clock
    return out


def battery(export: Path) -> dict[str, Any] | None:
    for f in list_tables(export):
        cols = [c for c in f["columns"] if "battery" in c.lower() and "level" in c.lower()]
        if not cols:
            continue
        tb = read_table(export, f["name"])
        key = next((k for k in tb.cols if "battery" in k and "level" in k), None)
        if key is None or tb.cols[key].size < 2:
            continue
        lv = tb.cols[key]
        lv = lv * 100 if np.nanmax(lv) <= 1.0 else lv
        hours = float(np.ptp(tb.t)) / 3600.0
        used = float(lv[0] - lv[-1])
        return {"file": f["name"], "start_pct": float(lv[0]), "end_pct": float(lv[-1]), "used_pct": used,
                "per_hour_pct": used / hours if hours > 0 else None, "minutes": 60 * hours}
    meta = {k: v for k, v in metadata(export).items() if "battery" in k.lower()}
    return {"metadata": meta} if meta else None


def watch_section(export: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"export": export.name, "files": list_tables(export), "meta": metadata(export)}
    try:
        device, streams = raw_streams(export)
        rec = load_recording(export)
    except LoadError as exc:
        out["error"] = str(exc)
        return out
    out["device"], out["rec"], out["streams"] = device, rec, streams
    out["rates"] = stream_rates(streams)
    by = {st.kind: st for st in streams}
    gyro, acc = by["rotation rate"], by["acceleration"]
    speed = np.degrees(np.linalg.norm(gyro.values, axis=1))
    out["swings"] = swings(gyro.t, speed)
    out["gyro_flat"] = flat_top(np.degrees(gyro.values), "deg/s")
    out["acc_flat"] = flat_top(acc.values / G, "g")
    out["peak_turn_dps"] = float(speed.max())
    out["peak_acc_g"] = float(np.linalg.norm(acc.values, axis=1).max() / G)
    out["units"] = [gyro.note, acc.note]
    out["attitude"] = by["attitude"].note if "attitude" in by else None
    out["clock"] = clock_times(export, acc.file)
    out["battery"] = battery(export)
    out["lag"] = attitude_lag(rec)
    out["mock"] = bool(rec.mock)
    return out


# ---------- phone ----------

def phone_section(clip: Path, light_hz: float | None) -> dict[str, Any]:
    info = probe(clip)
    times = frame_times_from_file(clip)
    fps = measured_fps(times)
    out: dict[str, Any] = {"clip": clip.name, "path": clip, "probe": info, "frames": int(times.size), "fps_measured": fps,
                           "dropped": sum(g["missing"] for g in frame_gaps(times, fps)),
                           "sidecar": sidecar_for(clip).name if sidecar_for(clip) else None}
    out["app"] = inspect_clip(clip) if out["sidecar"] else None
    audio = load_audio(clip, check_slowed=False) if info["audio"] else None
    out["audio"] = audio
    if audio is not None:
        ratio, n = impact_high_vs_mid_db(audio)
        out["hi_mid_db"], out["sharp"] = (None if not np.isfinite(ratio) else ratio), n
        out["real_time"] = None if n < MIN_IMPACTS else bool(ratio >= SLOWED_THRESHOLD_DB)
        found = onsets(audio)
        events = label_events(found, audio=audio)
        out["claps"] = [e.t for e in events if e.label == "clap"]
        out["onsets"] = len(found)
    else:
        out.update({"hi_mid_db": None, "sharp": 0, "real_time": None, "claps": [], "onsets": 0})
    rate = (info["audio"] or {}).get("sample_rate_hz")
    out["original"] = bool(fps is not None and fps >= ORIGINAL_FPS)
    out["audio_ok"] = bool(rate in (44_100.0, 48_000.0) and out["real_time"] is True)
    try:
        out["readout"] = readout_time(clip, light_hz)
    except (ReadoutError, ValueError) as exc:
        out["readout"] = {"error": str(exc)}
    out["mock"] = "mock" in clip.name.lower() or (audio is not None and "mock" in audio.source.lower())
    return out


def how_we_can_tell(p: dict[str, Any]) -> str:
    fps = p["fps_measured"]
    v = p["probe"]["video"] or {}
    parts = [f"the frames are {1000 / fps:.2f} ms apart in the file's own time stamps ({fps:.1f} fps)" if fps else
             "the file has no frame times"]
    if p["original"]:
        parts.append("a slowed render would show about 30 fps and last 8 times longer")
    else:
        parts.append("an original slow-motion file would show 240 fps")
    if p["hi_mid_db"] is not None and p["sharp"] >= MIN_IMPACTS:
        verdict = "keep" if p["real_time"] else "have lost"
        parts.append(f"the {p['sharp']} sharpest sounds {verdict} their 5 to 7.5 kHz content "
                     f"({p['hi_mid_db']:.1f} dB against 1 to 3 kHz; real time sits near -10 to -17 dB, "
                     f"a slowed render below {SLOWED_THRESHOLD_DB:.0f} dB)")
    else:
        parts.append(f"only {p['sharp']} sharp sounds, too few to judge the sound's speed")
    if v.get("codec"):
        parts.append(f"the video is {v['codec']} {v.get('width')}x{v.get('height')}")
    return "; ".join(parts) + "."


# ---------- both ----------

def pick_pair(clips: list[dict[str, Any]], watches: list[dict[str, Any]]) -> tuple[dict | None, dict | None]:
    """The clip and watch export to line up: the clip with the most claps, and the export covering its start."""
    clips = [c for c in clips if c["claps"]]
    watches = [w for w in watches if "rec" in w]
    if not clips or not watches:
        return None, None
    clip = max(clips, key=lambda c: len(c["claps"]))
    if len(watches) == 1:
        return clip, watches[0]
    p_start, _ = phone_start_unix_s(clip["path"], media_info(clip["path"]))
    best = watches[0]
    if p_start is not None:
        for w in watches:
            s = export_start_unix_s(w["path"])
            if s is not None and s <= p_start <= s + w["rec"].t[-1]:
                best = w
    return clip, best


def clap_fit(clip_path: Path, clip: dict[str, Any], watch: dict[str, Any], distance_m: float | None) -> dict[str, Any]:
    rec: Recording = watch["rec"]
    delay = (distance_m or 0.0) / SOUND_M_S
    phone_t = np.array(clip["claps"]) - delay
    wev = watch_events(rec)
    watch_t = np.array([e.t for e in wev])
    p_start, p_basis = phone_start_unix_s(clip_path, media_info(clip_path))
    w_start = export_start_unix_s(watch["path"])
    guess = p_start - w_start if p_start is not None and w_start is not None else 0.0
    out: dict[str, Any] = {"delay_ms": 1000 * delay, "distance_m": distance_m, "phone_claps": int(phone_t.size),
                           "watch_knocks": int(watch_t.size), "guess_s": guess,
                           "guess_basis": f"{p_basis}; watch start {'known' if w_start else 'unknown'}"}
    result = None
    for window in ([3.0, None] if p_start is not None and w_start is not None else [None]):
        try:
            result = fit_clocks(phone_t, watch_t, guess=guess, window=window, fit_drift=True)
        except SyncFitError as exc:
            out["error"] = str(exc)
            continue
        out.pop("error", None)
        break
    if result is None:
        return out
    f = result["fit"]
    out.update({
        "offset_s": f.offset_s, "offset_mid_s": f.offset_mid_s, "t_mid_s": f.x_mean, "drift_ppm": f.drift_ppm,
        "drift_unc_ppm": f.drift_unc_ppm, "drift_fitted": f.drift_fitted, "rms_ms": result["rms_ms"],
        "worst_ms": result["worst_ms"], "pairs": result["pairs"], "dropped": result["dropped"], "n": f.n,
        "span_s": float(np.ptp(f.phone_s)), "pipeline_fits_drift": bool(
            (f.n >= 8 and np.ptp(f.phone_s) >= 60.0) or ends_pinned(f.phone_s)),
        "fit": f, "watch_events": wev,
    })
    if p_start is not None and w_start is not None:
        out["clocks_agree_ms"] = 1000 * (f.offset_s - guess)
    return out


# ---------- plots ----------

def plot_gaps(rates: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(rates), figsize=(4.2 * len(rates), 3.2), squeeze=False)
    for ax, r in zip(axes[0], rates):
        g = r["gaps_ms"]
        hi = max(3 * r["median_gap_ms"], float(np.percentile(g, 99.9)))
        ax.hist(np.clip(g, 0, hi), bins=60, color=CYAN, edgecolor="white", log=True)
        ax.axvline(r["median_gap_ms"], color="k", ls="--", lw=1)
        ax.set_title(f"{r['file']}: median {r['median_gap_ms']:.2f} ms", fontsize=9)
        ax.set_xlabel("gap between time stamps (ms)")
    axes[0][0].set_ylabel("count (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_swing(w: dict[str, Any], path: Path) -> None:
    by = {st.kind: st for st in w["streams"]}
    gyro, acc = by["rotation rate"], by["acceleration"]
    sw = max(w["swings"], key=lambda s: s["peak_dps"])
    t0 = sw["t_peak"]
    m = (gyro.t > t0 - 0.4) & (gyro.t < t0 + 0.4)
    ma = (acc.t > t0 - 0.4) & (acc.t < t0 + 0.4)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    deg = np.degrees(gyro.values[m])
    for k, (name, c) in enumerate(zip("xyz", (ORANGE, CYAN, GREY))):
        a1.plot(1000 * (gyro.t[m] - t0), deg[:, k], ".-", color=c, lw=1, ms=3, label=f"{name}")
    a1.plot(1000 * (gyro.t[m] - t0), np.linalg.norm(deg, axis=1), color="k", lw=1.2, label="|turn rate|")
    if w["gyro_flat"]["flat"]:
        a1.axhline(w["gyro_flat"]["value"], color="r", ls=":", lw=1, label="flat top")
        a1.axhline(-w["gyro_flat"]["value"], color="r", ls=":", lw=1)
    a1.set_ylabel("deg/s")
    a1.legend(fontsize=8, ncol=5)
    a1.set_title(f"Fastest swing ({sw['peak_dps']:.0f} deg/s), every sample shown", fontsize=10)
    a2.plot(1000 * (acc.t[ma] - t0), np.linalg.norm(acc.values[ma], axis=1) / G, ".-", color=CYAN, lw=1, ms=3)
    a2.set_ylabel("|acceleration| (g)")
    a2.set_xlabel("ms from the fastest sample")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_claps(clip: dict[str, Any], watch: dict[str, Any], fit: dict[str, Any], path: Path) -> None:
    audio: Audio = clip["audio"]
    rec: Recording = watch["rec"]
    band = bandpass(audio.samples, audio.rate)
    hop = int(audio.rate * 0.001)
    n = band.size // hop
    level = 10 * np.log10(np.mean(band[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    t_audio = (np.arange(n) + 0.5) * hop / audio.rate
    hp = spike_signal(rec) / G
    f = fit.get("fit")
    t_watch = f.to_phone(rec.t) if f is not None else rec.t
    claps = np.array(clip["claps"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=f is not None)
    a1.plot(t_audio, level - np.median(level), color=GREY, lw=0.6)
    for c in claps:
        a1.axvline(c, color=ORANGE, lw=1)
    a1.set_ylabel("sound, 1.5-7.5 kHz (dB)")
    a1.set_title(f"Phone: {claps.size} claps found (orange)", fontsize=10)
    a2.plot(t_watch, hp, color=GREY, lw=0.6)
    for e in fit.get("watch_events", []):
        a2.axvline(f.to_phone(e.t) if f is not None else e.t, color=CYAN, lw=1)
    a2.set_ylabel("watch knock (g)")
    a2.set_xlabel("phone seconds" if f is not None else "watch seconds (no fit)")
    a2.set_title("Watch: knocks found (cyan), placed on the phone's clock by the fit", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_fit(fit: dict[str, Any], path: Path) -> None:
    pairs = fit["pairs"]
    t = [p["phone_s"] for p in pairs]
    r = [p["residual_ms"] for p in pairs]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axhspan(-fit["rms_ms"], fit["rms_ms"], color=CYAN, alpha=0.15, label=f"rms {fit['rms_ms']:.1f} ms")
    ax.axhline(0, color="k", lw=0.8)
    ax.plot(t, r, "o", color=ORANGE)
    ax.set_xlabel("phone seconds (clap)")
    ax.set_ylabel("distance from the line (ms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------- the report ----------

def yes_no(ok: bool | None) -> str:
    return "yes" if ok else ("can't tell" if ok is None else "no")


def write_report(folder: Path, out: Path, distance_m: float | None, light_hz: float | None) -> dict[str, Any]:
    clips_paths, exports = find_inputs(folder)
    img = out.parent / "img"
    img.mkdir(parents=True, exist_ok=True)
    clips = [phone_section(c, light_hz) for c in clips_paths]
    watches = []
    for e in exports:
        w = watch_section(e)
        w["path"] = e
        watches.append(w)
    clip, watch = pick_pair(clips, watches)
    fit = clap_fit(clip["path"], clip, watch, distance_m) if clip and watch else None
    mock = any(c["mock"] for c in clips) or any(w.get("mock") for w in watches)
    L: list[str] = []
    w = watch or next((x for x in watches if "rec" in x), watches[0] if watches else None)
    p = clip or (clips[0] if clips else None)

    L += [f"# Bench report{' (MOCK)' if mock else ''}", ""]
    if mock:
        L += ["**MOCK: made from synthetic files, not a real recording.**", ""]
    L += [f"Made by `scripts/bench_report.py` from `{folder.name}/` on "
          f"{datetime.now(timezone.utc).strftime('%d %b %Y %H:%M')} UTC. "
          f"Clips: {', '.join(c['clip'] for c in clips) or 'none'}. "
          f"Sensor exports: {', '.join(x['export'] for x in watches) or 'none'}.", ""]

    # Watch
    L += ["## Watch", ""]
    if w is None:
        L += ["No Sensor Logger export in the folder.", ""]
    else:
        L += [f"### 1. Files and columns ({w['export']})", ""]
        for f in w["files"]:
            L.append(f"- `{f['name']}` ({_count(f['rows'], 'row')}): {', '.join(f['columns'])}")
        L.append("")
        if "error" in w:
            L += [f"It could not be read as a recording: {w['error']}", ""]
        else:
            layout = "the watch's own layout (services/wrist/watch_export.py reads it)" if w["device"] == "watch" \
                else "the phone layout (Accelerometer.csv, Gyroscope.csv), as services/wrist/load.py expects"
            L += [f"Read as {layout}. Units: {'; '.join(w['units'])}.", ""]
            if w["meta"]:
                L += ["Metadata: " + ", ".join(f"{k} = {v}" for k, v in w["meta"].items() if v) + ".", ""]
            L += ["### 2. Real sample rates", ""]
            L += ["| File | Streams | Samples | Median gap | Rate | 99th percentile gap | Longest gap | Missing |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in w["rates"]:
                L.append(f"| `{r['file']}` | {', '.join(r['kinds'])} | {r['samples']} | {r['median_gap_ms']:.2f} ms | "
                         f"{r['rate_hz']:.1f} Hz | {r['p99_gap_ms']:.2f} ms | {r['max_gap_ms']:.1f} ms | "
                         f"{r['missing']} ({r['missing_pct']:.2f}%) |")
            plot_gaps(w["rates"], img / "bench-gaps.png")
            L += ["", "Missing samples are gaps longer than 1.5 median gaps, counted in median gaps.", "",
                  "![Gaps between time stamps](img/bench-gaps.png)", ""]
            L += ["### 3. Fast swings: largest values, and flat tops", ""]
            g, a = w["gyro_flat"], w["acc_flat"]
            L += [f"{len(w['swings'])} fast stretches (turn rate above {SWING_DPS:.0f} deg/s). "
                  f"Largest turn rate {w['peak_turn_dps']:.0f} deg/s (length of the vector); largest acceleration "
                  f"{w['peak_acc_g']:.1f} g.", ""]
            for name, ft in (("Turn rate", g), ("Acceleration", a)):
                ax = ", ".join(f"{x['axis']} {x['abs_top']:.1f} {ft['unit']}" for x in ft["axes"])
                verdict = (f"flat-tops at {ft['value']:.1f} {ft['unit']} on the {ft['axis']} axis "
                           f"({_count(ft['longest_run'], 'sample')} in a row, {_count(ft['times_at_top'], 'time')} at the top)") \
                    if ft["flat"] else "no flat top: the largest values are single smooth peaks"
                L.append(f"- {name}: largest per axis {ax}. {verdict[0].upper() + verdict[1:]}.")
            L.append("")
            if w["swings"]:
                plot_swing(w, img / "bench-swing.png")
                L += ["![The fastest swing, zoomed in](img/bench-swing.png)", ""]
            L += ["### 4. Orientation and clock times", ""]
            L.append(f"- Orientation stream: {'yes, ' + w['attitude'] if w['attitude'] else 'none in the export'}.")
            c = w["clock"]
            if c["unix"]:
                spread = f" `time` minus `seconds_elapsed` varies by {c['spread_ms']:.2f} ms over the recording." \
                    if "spread_ms" in c else ""
                L.append(f"- Real clock times: yes. `{c['file']}` starts at {c['start_utc']} "
                         f"({'a plausible date' if c['plausible'] else 'NOT a plausible date'}).{spread}")
            else:
                L.append(f"- Real clock times: no ({c['why']}).")
            L += ["", "### 5. Battery", ""]
            b = w["battery"]
            if b is None:
                L += ["The export does not say.", ""]
            elif "metadata" in b:
                L += ["Metadata only: " + ", ".join(f"{k} = {v}" for k, v in b["metadata"].items()) + ".", ""]
            else:
                per_hour = f", about {b['per_hour_pct']:.0f} points an hour" if b["per_hour_pct"] is not None else ""
                L += [f"`{b['file']}`: {b['start_pct']:.0f}% to {b['end_pct']:.0f}% over {b['minutes']:.1f} minutes "
                      f"({b['used_pct']:.1f} points{per_hour}).", ""]
            L += ["### Attitude lag (audit H4)", ""]
            lag = w["lag"]
            if lag is None:
                L += ["Not measured: no attitude stream, or no fast swings.", ""]
            else:
                trust = "" if lag["trusted"] else " Not trusted: the two speeds disagree too much (r below 0.9)."
                L += [f"The attitude lags the turn rate by {lag['lag_ms']:.1f} ms (r = {lag['r']:.3f}, "
                      f"{lag['method']}). At the fastest swing ({lag['fastest_dps']:.0f} deg/s) that is "
                      f"{lag['roll_error_deg_at_fastest']:.1f} degrees of roll; at 1,500 deg/s, "
                      f"{lag['roll_error_deg_at_1500']:.1f} degrees.{trust}", ""]

    # Phone
    L += ["## Phone", ""]
    if not clips:
        L += ["No clip in the folder.", ""]
    else:
        L += ["### 6. The files", "",
              "| Clip | Container | Video | Frames | Duration | Frame rate (file / measured) | Dropped | Sound |",
              "|---|---|---|---|---|---|---|---|"]
        for c in clips:
            v, au = c["probe"]["video"] or {}, c["probe"]["audio"] or {}
            sound = f"{au.get('codec')} {au.get('sample_rate_hz', 0) or 0:.0f} Hz, {au.get('channels')} ch" if au else "none"
            fm = f"{c['fps_measured']:.2f}" if c["fps_measured"] else "n/a"
            L.append(f"| `{c['clip']}` | {c['probe']['container']} | {v.get('codec')} {v.get('width')}x{v.get('height')} | "
                     f"{c['frames']} | {c['probe'].get('duration_s') or 0:.2f} s | {v.get('avg_fps') or 0:.2f} / {fm} | "
                     f"{c['dropped']} | {sound} |")
        L.append("")
        for c in clips:
            kind = "the original high-frame-rate file" if c["original"] else "NOT an original 240 fps file"
            L.append(f"- `{c['clip']}` is {kind}: {how_we_can_tell(c)}")
            if c["app"]:
                lines = "; ".join(f"{k} {yes_no(ok)} ({why})" for k, (ok, why) in c["app"]["lines"].items())
                L.append(f"  - GhostCapture check: {lines}.")
                for prob in c["app"]["sidecar_problems"]:
                    L.append(f"  - Sidecar: {prob}")
            r = c["readout"]
            if "error" in r:
                L.append(f"  - Shutter readout (audit M10): not measured. {r['error']}")
            else:
                L.append(f"  - Shutter readout (audit M10): {r['readout_ms']:.2f} ms across the frame ({r['direction']}), "
                         f"{100 * r['share_of_frame_interval']:.0f}% of the {r['frame_interval_ms']:.2f} ms frame "
                         f"interval, from a {r['light_hz']:.1f} Hz flicker (phase fit r2 {r['fit_r2']:.3f}"
                         f"{'' if r['trusted'] else ', not trusted'}). Something at the bottom of the frame is "
                         f"seen that much later than something at the top.")
        L.append("")
        L += ["### 7. Claps", ""]
        for c in clips:
            L.append(f"- `{c['clip']}`: {_count(len(c['claps']), 'clap')} in the sound "
                     f"({', '.join(f'{t:.2f}' for t in c['claps']) or 'none'} s), out of {c['onsets']} sharp onsets.")
        if fit is not None:
            L.append(f"- Watch: {_count(fit['watch_knocks'], 'knock')} found in `{watch['export']}`.")
        L.append("")
        if fit is not None and "fit" in fit:
            plot_claps(clip, watch, fit, img / "bench-claps.png")
            L += ["![Claps in the phone's sound and the watch's acceleration](img/bench-claps.png)", ""]

    # Both
    L += ["## Both together", "", "### 8. Watch time to phone time through the claps", ""]
    if fit is None:
        L += ["Not done: it needs a clip with claps and a watch export.", ""]
    elif "fit" not in fit:
        L += [f"No fit: {fit.get('error')}.", ""]
    else:
        d = "" if fit["distance_m"] else " No distance was given, so the offset still holds the sound's travel time " \
                                         "(about 2.9 ms per metre)."
        drift_unc = f" +- {_fmt(fit['drift_unc_ppm'], 1)}" if fit["drift_unc_ppm"] is not None else ""
        L += [f"`{clip['clip']}` against `{watch['export']}`: {fit['n']} claps line up "
              f"({fit['phone_claps']} heard, {fit['watch_knocks']} watch knocks) over {fit['span_s']:.1f} s.", "",
              f"- Line: watch seconds = {fit['offset_s']:.4f} + (1 + drift) x phone seconds, with the sound's "
              f"travel time ({fit['delay_ms']:.2f} ms) taken off each clap.{d}",
              f"- Offset at the middle of the claps (phone {fit['t_mid_s']:.1f} s): {fit['offset_mid_s']:.4f} s.",
              f"- Drift: {_fmt(fit['drift_ppm'], 1)}{drift_unc} ppm "
              f"({'fitted' if fit['drift_fitted'] else 'held at 0: fewer than 4 claps'}). "
              f"The sync itself fits drift only with 8 events over 60 s or 3 at each end of 60 s or more: "
              f"{'it would here' if fit['pipeline_fits_drift'] else 'it would hold it here'}.",
              f"- Each clap's distance from the line: rms {fit['rms_ms']:.2f} ms, worst {fit['worst_ms']:.2f} ms.", ""]
        L += ["| Clap (phone s) | Watch s | From the line |", "|---|---|---|"]
        for pr in fit["pairs"]:
            L.append(f"| {pr['phone_s']:.3f} | {pr['watch_s']:.3f} | {pr['residual_ms']:+.2f} ms |")
        for dr in fit["dropped"]:
            L.append(f"| {dr['phone_s']:.3f} | {dr['watch_s']:.3f} | {dr['residual_ms']:+.2f} ms (left out) |")
        L.append("")
        if "clocks_agree_ms" in fit:
            L += [f"Before any fitting, the two devices' own clock times ({fit['guess_basis']}) put the watch "
                  f"{fit['clocks_agree_ms']:+.0f} ms from where the claps put it.", ""]
        plot_fit(fit, img / "bench-fit.png")
        L += ["![Each clap's distance from the line](img/bench-fit.png)", ""]

    # Yes or no
    L += ["## Yes or no", ""]
    rate = max((r["rate_hz"] for r in (w or {}).get("rates", [])), default=None) if w else None
    L.append(f"- Watch gives 50 or more samples a second: "
             f"{yes_no(rate >= 50 if rate is not None else None)}" + (f" ({rate:.1f} a second)" if rate else ""))
    gf = (w or {}).get("gyro_flat")
    L.append(f"- Watch rotation flat-tops in fast swings: "
             + (f"{yes_no(gf['flat'])} ({'at ' if gf['flat'] else 'largest '}{gf['value']:.0f} deg/s)" if gf else "can't tell"))
    L.append(f"- Phone clip is original 240 fps: {yes_no(p['original'] if p else None)}"
             + (f" ({p['fps_measured']:.1f} fps measured, `{p['clip']}`)" if p and p["fps_measured"] else ""))
    if p:
        au = p["probe"]["audio"] or {}
        L.append(f"- Phone audio is normal speed at 44.1 or 48 kHz: "
                 f"{yes_no(p['audio_ok'] if p['real_time'] is not None or not au else None)}"
                 + (f" ({au.get('sample_rate_hz', 0) or 0:.0f} Hz, {'real time' if p['real_time'] else 'slowed' if p['real_time'] is False else 'speed not checked'})" if au else " (no sound)"))
    else:
        L.append("- Phone audio is normal speed at 44.1 or 48 kHz: can't tell")
    L.append(f"- Claps line up after the fit: " + (f"worst error {fit['worst_ms']:.1f} ms (rms {fit['rms_ms']:.1f} ms, "
                                                   f"{fit['n']} claps)" if fit and "fit" in fit else "no fit"))
    for c in clips:
        if c["app"]:
            ok = all(c["app"]["lines"][k][0] for k in ("240 fps", "48 kHz raw sound", "complete sidecar"))
            L.append(f"- GhostCapture file `{c['clip']}` is 240 fps with 48 kHz raw sound and a complete sidecar: {yes_no(ok)}")
    if w and w.get("lag"):
        L.append(f"- Attitude lags the turn rate by under 3 ms: {yes_no(abs(w['lag']['lag_ms']) < 3.0)} "
                 f"({w['lag']['lag_ms']:.1f} ms)")
    readouts = sorted((c["readout"] for c in clips if "error" not in c["readout"]), key=lambda r: -r["fit_r2"])
    if readouts:
        r = readouts[0]
        L.append(f"- Shutter readout measured: yes ({r['readout_ms']:.2f} ms)" if r["trusted"] else
                 f"- Shutter readout measured: no (best try {r['readout_ms']:.2f} ms, but its phase is not a straight "
                 f"line: r2 {r['fit_r2']:.2f})")
    else:
        L.append("- Shutter readout measured: " + ("no (no clip with a steady flicker: film a flickering light)"
                                                   if clips else "can't tell"))
    L.append("")
    out.write_text("\n".join(L), encoding="utf-8")
    return {"clips": clips, "watches": watches, "fit": fit, "mock": mock, "lines": [x for x in L if x.startswith("- ")]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", nargs="?", type=Path, default=BENCH)
    ap.add_argument("--distance-m", type=float, default=None, help="phone to where you clapped, metres")
    ap.add_argument("--light-hz", type=float, default=None, help="the light's flicker rate, if known (100 for UK mains)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    clips, exports = find_inputs(args.folder)
    if not clips and not exports:
        print(f"Nothing to report: no clips or Sensor Logger exports in {args.folder}")
        return 1
    res = write_report(args.folder, args.out, bench_distance(args.folder, args.distance_m), args.light_hz)
    print(f"Wrote {args.out}" + (" (MOCK)" if res["mock"] else ""))
    start = next((i for i, x in enumerate(args.out.read_text(encoding="utf-8").splitlines()) if x == "## Yes or no"), None)
    if start is not None:
        print("\n".join(args.out.read_text(encoding="utf-8").splitlines()[start + 2:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
