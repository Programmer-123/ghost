"""Sync check and peak wrist acceleration for sessions whose watch export has only the accelerometer.

    cd services
    python ../scripts/watch_fault_check.py ../data/raw/sessions/<name> [../data/raw/sessions/<other>]
    python ../scripts/watch_fault_check.py <session> --no-write          # print only

For each clip in each session's phone/ folder, the watch export in its watch/ folder that overlaps it in
time is fitted to the clip's sounds (wrist/accel_check.py: watch impacts against sound onsets). The first
session's blocks are then compared on the peak wrist acceleration before each swing: a threshold halfway
between the first "normal" block's median and the first "fault" block's median, and how many swings of
every block fall below it. The threshold is set after looking at those two blocks, so only the other
blocks test it. Clips of a later session that share a watch recording with a clip of the first are also
lined up with each other directly, which checks both watch fits (the closure).

Writes the watch_fault_check key of docs/showcase/results.json, docs/showcase/watch-fault-check.md and
docs/showcase/img/watch-fault-check.png, and the per-swing table to
data/processed/sessions/<first session>/watch_fault_check.csv (data/ is never committed).
--acoustic DIR reads each clip's sound events from DIR/<clip stem>.json (acoustic.run --json output)
instead of finding them again.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from acoustic.geometry import load_geometry  # noqa: E402
from sync.clocks import fit_clocks  # noqa: E402
from sync.run import media_info, phone_start_unix_s  # noqa: E402
from wrist.accel_check import (  # noqa: E402
    PEAK_WINDOW_S,
    SWING_MIN_PEAK_G,
    find_impacts,
    load_accel,
    peak_before,
    sync_clip,
    threshold_rule,
)

RESULTS = ROOT / "docs" / "showcase" / "results.json"
REPORT = ROOT / "docs" / "showcase" / "watch-fault-check.md"
FIGURE = ROOT / "docs" / "showcase" / "img" / "watch-fault-check.png"
KEY = "watch_fault_check"
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v")
ORANGE = "#FF8A3D"  # what the player did


def _yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _exports(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".zip" or p.is_dir())


def _events(clip: Path, geometry, acoustic_dir: Path | None) -> list[dict[str, Any]]:
    if acoustic_dir is not None and (acoustic_dir / f"{clip.stem}.json").is_file():
        return json.loads((acoustic_dir / f"{clip.stem}.json").read_text())["events"]
    from acoustic.run import analyse

    return analyse(clip, geometry)["events"]


def check_session(folder: Path, acoustic_dir: Path | None) -> dict[str, Any]:
    raw = _yaml(folder / "session.yaml")
    geometry = load_geometry(folder / "session.yaml")
    d = geometry.distances()
    delay = d["d2_m"] / geometry.c
    blocks = raw.get("blocks") or {}
    watches = {}
    for exp in _exports(folder / "watch"):
        try:
            t, a = load_accel(exp)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  skipped {exp.name}: {exc}")
            continue
        imp = find_impacts(t, a)
        peaks = np.array([peak_before(t, a, x, imp.fs_hz) or 0.0 for x in imp.t])
        watches[exp.name] = {"t": t, "a": a, "impacts": imp, "peaks": peaks, "span": (float(t[0]), float(t[-1]))}
    clips = []
    for clip in sorted(p for p in (folder / "phone").iterdir() if p.suffix.lower() in CLIP_SUFFIXES):
        info = media_info(clip)
        start, basis = phone_start_unix_s(clip, info)
        if start is None:
            print(f"  skipped {clip.name}: no start time")
            continue
        end = start + float(info.get("duration_s") or 0.0)
        best, overlap = None, 0.0
        for name, w in watches.items():
            o = min(end, w["span"][1]) - max(start, w["span"][0])
            if o > overlap:
                best, overlap = name, o
        if best is None:
            print(f"  {clip.name}: no watch recording overlaps it")
            continue
        w = watches[best]
        events = _events(clip, geometry, acoustic_dir)
        onsets = [e["t"] for e in events]
        labels = [e["label"] for e in events]
        rel = w["impacts"].t - start
        swings_rel = rel[w["peaks"] > SWING_MIN_PEAK_G]
        s = sync_clip(onsets, labels, rel, delay, swings_rel_s=swings_rel)
        fit = s["fit"]
        clap_w = {round(c["t_watch_rel_s"], 4) for c in s["claps"]}
        paired = {round(p["t_watch_rel_s"], 4): p for p in s["pairs"]}
        swings = []
        duration = end - start
        for x, pk, jk in zip(rel, w["peaks"], w["impacts"].jerk_gps):
            t_clip = float(fit.to_phone(x)) + delay
            if not (0.0 <= t_clip <= duration) or round(float(x), 4) in clap_w or pk <= SWING_MIN_PEAK_G:
                continue
            p = paired.get(round(float(x), 4))
            swings.append({"t_on_clip_s": round(t_clip, 3), "peak_g": round(float(pk), 3), "jerk_gps": round(float(jk)),
                           "residual_ms": None if p is None else p["residual_ms"],
                           "sound_label": None if p is None else p["sound_label"]})
        clips.append({
            "session": folder.name, "clip": clip.stem, "block": blocks.get(clip.stem), "watch": best,
            "start_unix_s": start, "start_basis": basis, "duration_s": round(duration, 2),
            "sound_delay_ms": round(1000 * delay, 2), "watch_rate_hz": round(w["impacts"].fs_hz, 2),
            "impact_threshold_gps": round(w["impacts"].threshold_gps), "sync": s, "swings": swings,
            "onsets": np.asarray(onsets, float), "racket": np.array([x == "racket" for x in labels]), "delay_s": delay,
            "watch_on_clip_s": [round(w["span"][0] - start - fit.offset_s, 1), round(w["span"][1] - start - fit.offset_s, 1)],
        })
    return {"session": folder.name, "clips": clips, "geometry": {k: round(v, 2) for k, v in d.items()},
            "tape_unc_m": geometry.tape_unc_m}


def closure(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Line two clips of one watch recording up by their racket sounds, and compare with the two watch fits.

    Only racket sounds are used: the two microphones are at different distances from the front wall, so a
    wall sound and a racket sound reach them with different delays."""
    xa = a["onsets"][a["racket"]] - a["delay_s"]
    shift = b["start_unix_s"] - a["start_unix_s"]
    yb = b["onsets"][b["racket"]] - b["delay_s"] + shift
    r = fit_clocks(xa, yb, guess=0.0, window=3.0, fit_drift=False)
    xm = r["fit"].x_mean
    fa, fb = a["sync"]["fit"], b["sync"]["fit"]
    via = float(fb.to_phone(a["start_unix_s"] + float(fa.to_watch(xm)) - b["start_unix_s"])) + shift
    return {"clips": [a["clip"], b["clip"]], "pairs": len(r["pairs"]), "rms_ms": round(r["rms_ms"], 2),
            "worst_ms": round(r["worst_ms"], 2), "closure_ms": round(1000 * (float(r["fit"].to_watch(xm)) - via), 2)}


def _sync_entry(c: dict[str, Any]) -> dict[str, Any]:
    s, f = c["sync"], c["sync"]["fit"]
    return {
        "session": c["session"], "block": c["block"], "watch": c["watch"], "pairs": len(s["pairs"]),
        "rms_ms": round(s["rms_ms"], 2), "worst_ms": round(s["worst_ms"], 2),
        "drift_ppm": round(f.drift_ppm, 1), "drift_fitted": f.drift_fitted,
        "drift_unc_ppm": None if f.drift_unc_ppm is None else round(f.drift_unc_ppm, 1),
        "offset_mid_unc_ms": round(1000 * f.offset_mid_unc_s, 2),
        "claps": [{"t_sound_s": round(x["t_sound_s"], 2), "residual_ms": x["residual_ms"]} for x in s["claps"]],
        "unmatched_impacts": s["unmatched_impacts"], "dropped": s["dropped"],
        "watch_on_clip_s": c["watch_on_clip_s"], "watch_rate_hz": c["watch_rate_hz"],
        "sound_delay_ms": c["sound_delay_ms"], "start_basis": c["start_basis"],
    }


def build_entry(first: dict[str, Any], others: list[dict[str, Any]], normal: str | None, fault: str | None) -> dict[str, Any]:
    peaks: dict[str, list[float]] = {}
    for c in first["clips"]:
        if c["block"]:
            peaks.setdefault(c["block"], []).extend(s["peak_g"] for s in c["swings"])
    names = list(peaks)
    normal = normal or next((n for n in names if n.startswith("normal")), None)
    fault = fault or next((n for n in names if n.startswith("fault")), None)
    rule = threshold_rule(peaks, normal, fault)
    held = [n for n, b in rule["blocks"].items() if not b["set_on"]]
    normals = [n for n in names if n.startswith("normal")]
    faults = [n for n in names if n.startswith("fault")]
    fb = sum(rule["blocks"][n]["below"] for n in faults)
    fn = sum(rule["blocks"][n]["swings"] for n in faults)
    nb = sum(rule["blocks"][n]["below"] for n in normals)
    nn = sum(rule["blocks"][n]["swings"] for n in normals)
    hb = sum(rule["blocks"][n]["below"] for n in held)
    hn = sum(rule["blocks"][n]["swings"] for n in held)
    clips = first["clips"] + [c for o in others for c in o["clips"]]
    sync = {c["clip"]: _sync_entry(c) for c in clips}
    rms = [s["rms_ms"] for s in sync.values()]
    closures = []
    for o in others:
        for b in o["clips"]:
            for a in first["clips"]:
                if a["watch"] == b["watch"]:
                    closures.append(closure(a, b))
    date = first["session"][:10]
    result = (f"One practice session ({date}, one player, Apple Watch accelerometer only, not a blind trial): a "
              f"peak wrist acceleration threshold of {rule['threshold_g']:.1f} g, set halfway between the "
              f"{normal} and {fault} medians after looking at them, put {fb} of {fn} wrist-roll swings below it and "
              f"{nb} of {nn} normal swings; {hb} of {hn} swings below it in {', '.join(held)}, which it was not set on. "
              f"Watch impacts matched each clip's racket sounds to {min(rms):.1f} to {max(rms):.1f} ms rms.")
    return {
        "label": "MEASURED",
        "result": result,
        "session": first["session"],
        "other_sessions": [o["session"] for o in others],
        "blind": False,
        "post_hoc": True,
        "measure": f"the largest |a| in the {int(PEAK_WINDOW_S * 1000)} ms before each watch impact (accelerometer, not a roll angle)",
        "threshold_g": rule["threshold_g"],
        "normal_block": normal,
        "fault_block": fault,
        "held_out_blocks": held,
        "blocks": rule["blocks"],
        "fault_below": [fb, fn],
        "normal_below": [nb, nn],
        "held_out_below": [hb, hn],
        "sync": sync,
        "closure": closures,
        "geometry_estimated": {"tape_unc_m": first["tape_unc_m"], **first["geometry"]},
        "script": "scripts/watch_fault_check.py",
        "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def write_results(entry: dict[str, Any], path: Path = RESULTS) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data[KEY] = entry
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(first: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "block", "t_on_clip_s", "peak_g", "jerk_gps", "sync_residual_ms", "sound_label"])
        for c in first["clips"]:
            for s in c["swings"]:
                w.writerow([c["clip"], c["block"], s["t_on_clip_s"], s["peak_g"], s["jerk_gps"], s["residual_ms"], s["sound_label"]])


def write_figure(first: dict[str, Any], entry: dict[str, Any], others: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    order = [c for c in first["clips"] if c["block"]]
    x0 = 0
    for c in order:
        v = [s["peak_g"] for s in c["swings"]]
        fault = c["block"].startswith("fault")
        ax1.scatter(range(x0, x0 + len(v)), v, s=28, marker="x" if fault else "o",
                    facecolors=ORANGE if not fault else None, color=ORANGE, label=f"{c['block']} ({c['clip']})")
        ax1.text(x0 + len(v) / 2, 41, c["block"], ha="center", fontsize=9)
        x0 += len(v) + 3
    ax1.axhline(entry["threshold_g"], color="0.35", ls="--", lw=1)
    ax1.text(0, entry["threshold_g"] + 0.8, f"threshold {entry['threshold_g']:.1f} g (set on {entry['normal_block']} and "
             f"{entry['fault_block']})", fontsize=8, color="0.3")
    ax1.set_ylim(0, 44)
    ax1.set_xticks([])
    ax1.set_xlabel("swings in order")
    ax1.set_ylabel(f"peak wrist |a| in the {int(PEAK_WINDOW_S * 1000)} ms before impact (g)")
    ax1.set_title("Peak wrist acceleration, MEASURED (accelerometer, not a roll angle)", fontsize=10)
    clips = first["clips"] + [c for o in others for c in o["clips"]]
    for i, c in enumerate(clips):
        r = [p["residual_ms"] for p in c["sync"]["pairs"]]
        ax2.scatter(r, [i] * len(r), s=16, color=ORANGE, alpha=0.8)
        for k in c["sync"]["claps"]:
            ax2.scatter([k["residual_ms"]], [i], s=60, marker="*", color="0.25")
    ax2.set_yticks(range(len(clips)), [f"{c['clip']} ({c['block']})" for c in clips], fontsize=8)
    ax2.axvline(0, color="0.6", lw=0.8)
    ax2.set_xlabel("watch impact minus racket sound after the fit (ms)\nstar = clap, checked but not fitted")
    ax2.set_title("Sync residual per clip, MEASURED", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(entry: dict[str, Any], path: Path, figure: Path) -> None:
    b = entry["blocks"]
    lines = [
        "# Watch fault check: one practice session",
        "",
        "_Written by `scripts/watch_fault_check.py` from the session's clips and Sensor Logger watch exports. "
        "Edit the script, not this file._",
        "",
        f"Session `{entry['session']}`" + (f" (and `{'`, `'.join(entry['other_sessions'])}`)" if entry["other_sessions"] else "")
        + ". One player, one practice session, not a blind trial. The player knew which block was which.",
        "",
        "## What was measured",
        "",
        f"The watch export holds only the accelerometer, so the forearm's roll is not measured. Each swing's number is "
        f"{entry['measure']}. MEASURED.",
        "",
        "| Block | Swings | Median | Range | Below the threshold | Threshold set on it |",
        "|---|---|---|---|---|---|",
    ]
    for name, x in b.items():
        lines.append(f"| {name} | {x['swings']} | {x['median_g']:.1f} g | {x['min_g']:.1f} to {x['max_g']:.1f} g | "
                     f"{x['below']} of {x['swings']} | {'yes' if x['set_on'] else 'no'} |")
    lines += [
        "",
        f"The threshold, {entry['threshold_g']:.1f} g, is halfway between the {entry['normal_block']} and "
        f"{entry['fault_block']} medians. It was chosen after looking at those two blocks, so their counts are post hoc. "
        f"Only {', '.join(entry['held_out_blocks'])} tests it.",
        "",
        f"![Peak wrist acceleration per swing and sync residual per clip](img/{figure.name})",
        "",
        "## Sync",
        "",
        "Each watch impact is matched to a sound onset in the clip after the clock fit (`wrist/accel_check.py`, "
        "`sync/clocks.py`). Claps are left out of the fit and checked against it afterwards.",
        "",
        "| Clip | Block | Pairs | rms | Worst | Drift | Claps (residual) |",
        "|---|---|---|---|---|---|---|",
    ]
    for clip, s in entry["sync"].items():
        claps = ", ".join(f"{c['residual_ms']:+.1f} ms at {c['t_sound_s']:.1f} s" for c in s["claps"]) or "none"
        drift = f"{s['drift_ppm']:+.0f} ppm" + (f" (± {s['drift_unc_ppm']:.0f})" if s["drift_unc_ppm"] is not None else "")
        lines.append(f"| {clip} | {s['block']} | {s['pairs']} | {s['rms_ms']:.1f} ms | {s['worst_ms']:.1f} ms | {drift} | {claps} |")
    rate = statistics.median(s["watch_rate_hz"] for s in entry["sync"].values())
    lines += ["", f"The watch samples at {rate:.1f} Hz, so one sample is {1000 / rate:.0f} ms; a residual can't get much "
              f"below a third of that."]
    for c in entry["closure"]:
        lines += ["", f"{c['clips'][0]} and {c['clips'][1]} share a watch recording. Lined up by their own sounds they agree "
                  f"to {c['rms_ms']:.1f} ms rms over {c['pairs']} pairs, and the offset between them differs from the one "
                  f"the two watch fits give by {c['closure_ms']:+.1f} ms."]
    g = entry["geometry_estimated"]
    lines += [
        "",
        "## Limits",
        "",
        "- One player, one session, the player knew the blocks. A fault played on purpose may not look like one that turns up by itself.",
        "- The threshold was chosen after looking at the data. Only the block it was not set on tests it.",
        "- Acceleration, not roll: with no gyroscope, the forearm's roll and roll rate are not measured.",
        f"- The positions are ESTIMATED (tape uncertainty {g['tape_unc_m']} m). They move each clip's sound delay, "
        "which shifts all of a clip's pairs together and so never changes a residual.",
        "- The watch's rated range is ±32 g. No axis sits flat at the limit, but a single sample near it can't be ruled clipped; "
        "clipping would only lower the normal swings' peaks.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions", nargs="+", help="raw session folders; the first one's blocks are compared")
    ap.add_argument("--normal", help="normal block (default: the first named normal...)")
    ap.add_argument("--fault", help="fault block (default: the first named fault...)")
    ap.add_argument("--acoustic", help="folder of acoustic.run --json outputs named <clip stem>.json")
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)
    acoustic_dir = Path(args.acoustic) if args.acoustic else None
    checked = [check_session(Path(s).resolve(), acoustic_dir) for s in args.sessions]
    first, others = checked[0], checked[1:]
    entry = build_entry(first, others, args.normal, args.fault)
    print(entry["result"])
    for clip, s in entry["sync"].items():
        print(f"  {clip} ({s['block']}): {s['pairs']} pairs, rms {s['rms_ms']:.1f} ms, worst {s['worst_ms']:.1f} ms, "
              f"claps {[c['residual_ms'] for c in s['claps']]}, unmatched {s['unmatched_impacts']}")
    for c in entry["closure"]:
        print(f"  closure {c}")
    for name, b in entry["blocks"].items():
        print(f"  {name}: {b}")
    if args.no_write:
        return 0
    write_results(entry)
    write_figure(first, entry, others, FIGURE)
    write_report(entry, REPORT, FIGURE)
    out = ROOT / "data" / "processed" / "sessions" / first["session"] / "watch_fault_check.csv"
    write_csv(first, out)
    print(f"wrote {RESULTS.relative_to(ROOT)} ({KEY}), {REPORT.relative_to(ROOT)}, {FIGURE.relative_to(ROOT)}, {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
