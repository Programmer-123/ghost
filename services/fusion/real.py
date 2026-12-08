"""The checks that need no ground truth, for real swings: R1 to R4. Owner: aryan.

    R1  bone lengths: how much each wobbles from frame to frame in the raw joints; the fused ones do not
    R2  held-out gyro: fuse with the camera alone, then set the forearm's turn rate across its own axis against
        the watch's gyro, which the fit never saw; the same for the raw joints' finite differences. The bar
        (fusion wins in at least 80% of hits) was registered before any court data existed; on 4 Dec, still before
        any, it was amended to need at least 10 hits with a result for a verdict
    R3  the wrist path's jerk (mean squared third difference), raw against fused
    R4  the standard deviations the estimator states for elbow angle and wrist speed at contact

The small functions take arrays and are also run on simulated swings (fusion/checks.py), where the gyro is MOCK.
run() is what `python -m fusion.validate --real` calls; it reads files through fusion/io.py only.

Labels: a line that only reads the recorded joints or the gyro keeps the inputs' label (MEASURED). A line that
reads the fused estimate is the estimator's output for a real swing, so it is PREDICTED. Made-up inputs make
every line MOCK. A line that carries no number about a swing (a check that did not run, a run time) has no label.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fusion import noise, readoff
from fusion.checks import Check
from fusion.config import ARM, BONES, MEASURED, MOCK, SOLVED, FusionConfig, FusionError, WatchWindow, fused_label
from fusion.config import nominal_mounting
from fusion.core import FusionResult, fuse
from fusion.sources.gyro import gaps

PRO_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "pro_shape"
R2_BAR = 0.80  # pre-registered for court data: fused beats raw in at least this share of hits
R2_MIN_HITS = 10  # below this many hits with a result, R2a gives no verdict (REPORT, and validate exits 3)
R2_FIRST_LOOK = 20  # from R2_MIN_HITS to here, the line says the verdict is a first look (the verdict stands)
UNLABELLED = ""  # a line that carries no number about a swing (a check that did not run, a run time)


def bone_variation(joints: np.ndarray) -> np.ndarray:
    """(12,) each bone's coefficient of variation across frames (sd / mean), from joints (K, 33, 3); NaN-aware."""
    out = np.full(len(BONES), np.nan)
    for i, (a, b) in enumerate(BONES):
        length = np.linalg.norm(joints[:, a] - joints[:, b], axis=1)
        length = length[np.isfinite(length)]
        if len(length) >= 3 and length.mean() > 0:
            out[i] = float(length.std() / length.mean())
    return out


def third_differences(times: np.ndarray, path: np.ndarray) -> np.ndarray:
    """|p[k+3] - 3 p[k+2] + 3 p[k+1] - p[k]|^2 (m^2) for every four frames in a row that are evenly spaced (their
    gaps within 2% of each other); NaN where a point is missing. path: (K, 3)."""
    gap = np.diff(times)
    even = (np.abs(gap[1:-1] - gap[:-2]) <= 0.02 * gap[:-2]) & (np.abs(gap[2:] - gap[:-2]) <= 0.02 * gap[:-2])
    d3 = path[3:] - 3.0 * path[2:-1] + 3.0 * path[1:-2] - path[:-3]
    return np.where(even, np.sum(d3 * d3, axis=1), np.nan)


def wrist_jerk(times: np.ndarray, raw: np.ndarray, fused: np.ndarray, hand: str) -> tuple[float, float]:
    """(raw, fused) mean squared third difference of the racket wrist's path (m^2), over the same frames."""
    wrist = ARM[hand]["wr"]
    a, b = third_differences(times, raw[:, wrist]), third_differences(times, fused[:, wrist])
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return float("nan"), float("nan")
    return float(a[both].mean()), float(b[both].mean())


def held_out_gyro(times: np.ndarray, raw: np.ndarray, result: FusionResult, watch: WatchWindow, hand: str,
                  config: FusionConfig = FusionConfig()) -> dict[str, float] | None:
    """Check R2 for one swing fused WITHOUT the watch: how well the forearm's turn rate across its own axis agrees
    with the gyro's, for the fused joints and for the raw joints' finite differences.

    Compared on the frames of the full-rate stretch that the gyro covers and does not clip on. The gyro's rate
    across the forearm uses the watch's nominal mounting. None when fewer than 5 frames can be compared."""
    solved = list(SOLVED)
    el, wr = ARM[hand]["el"], ARM[hand]["wr"]
    run = noise.dense_run(times)
    k = np.arange(run.start + 1, run.stop - 1)
    if len(k) < 5:
        return None
    mount = nominal_mounting(hand) if watch.mounting is None else np.asarray(watch.mounting, dtype=float)
    axis = mount.T @ np.array([1.0, 0.0, 0.0])  # the forearm's long axis in the watch's own axes
    g = np.stack([np.interp(times[k], watch.t, watch.gyro[:, c]) for c in range(3)], axis=1)
    across = g - (g @ axis)[:, None] * axis
    gyro_rate = np.degrees(np.linalg.norm(across, axis=1))
    info = gaps(times, watch, config)
    clear = info.usable[k - 1] & info.usable[k]
    fused_rate = readoff.forearm_cross_rate_dps(result.joints[k][:, solved], result.velocities[k][:, solved], hand)
    d = raw[:, wr] - raw[:, el]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    raw_rate = np.degrees(np.linalg.norm(u[k + 1] - u[k - 1], axis=1) / (times[k + 1] - times[k - 1]))
    ok = clear & np.isfinite(raw_rate) & np.isfinite(fused_rate)
    if ok.sum() < 5:
        return None

    def agree(rate: np.ndarray) -> tuple[float, float]:
        diff = rate[ok] - gyro_rate[ok]
        spread = np.std(rate[ok]) * np.std(gyro_rate[ok])
        product = (rate[ok] - rate[ok].mean()) * (gyro_rate[ok] - gyro_rate[ok].mean())
        corr = float(np.mean(product) / spread) if spread > 0 else float("nan")
        return float(np.sqrt(np.mean(diff * diff))), corr

    (fused_rms, fused_corr), (raw_rms, raw_corr) = agree(fused_rate), agree(raw_rate)
    return {"fused_rms_dps": fused_rms, "raw_rms_dps": raw_rms, "fused_corr": fused_corr, "raw_corr": raw_corr,
            "frames": float(ok.sum())}


def _report(id_: str, words: str, value: float | str, label: str) -> Check:
    return Check(id_, words, value, "none", "REPORT", label)


def share_range(wins: int, hits: int, z: float = 1.96) -> tuple[float, float]:
    """The range a share seen as `wins` out of `hits` is known to (Wilson's 95% interval, hits taken as
    independent). Hits of one session share a player and a camera, so the true range is wider still."""
    if hits <= 0 or not 0 <= wins <= hits:
        raise FusionError(f"a share needs hits > 0 and 0 <= wins <= hits, not {wins} of {hits}")
    p, shrink = wins / hits, 1.0 + z * z / hits
    centre = (p + z * z / (2.0 * hits)) / shrink
    half = z * math.sqrt(p * (1.0 - p) / hits + z * z / (4.0 * hits * hits)) / shrink
    return max(0.0, centre - half), min(1.0, centre + half)


def held_out_lines(held: Sequence[Mapping[str, float]], label: str, of_hits: int | None = None) -> list[Check]:
    """Check R2's lines from each hit's held_out_gyro(): the registered share against its bar (R2a), the medians
    behind it (R2b to R2e) and the range that share is known to on this many hits (R2f). The raw joints' lines
    keep `label`; the lines that read the fused forearm are fused_label(label). of_hits: how many hits were
    tried (default len(held)); R2a says how many of them had a usable watch window.

    With fewer than R2_MIN_HITS hits, R2a states the share but gives no verdict (REPORT): a handful of hits can
    pass or fail the bar by luck."""
    if not held:
        raise FusionError("check R2 needs at least one hit with a watch window")
    hits = len(held)
    tried = hits if of_hits is None else of_hits
    if tried < hits:
        raise FusionError(f"of_hits ({tried}) cannot be fewer than the hits with a result ({hits})")
    wins = sum(h["fused_rms_dps"] < h["raw_rms_dps"] for h in held)
    share = wins / hits
    low, high = share_range(wins, hits)
    windows = f"; {hits} of {tried} hits had a usable watch window"
    if hits < R2_MIN_HITS:
        out = [Check("R2a", f"held-out gyro: share of {hits} hits where the camera-only fused forearm agrees with "
                     f"the gyro better than the raw joints do{windows}; too few for a verdict (needs "
                     f"{R2_MIN_HITS}), see R2f", share, f">= {R2_BAR:g} on >= {R2_MIN_HITS} hits", "REPORT",
                     fused_label(label))]
    else:
        few = f" (a first look on {hits} hits, see R2f)" if hits < R2_FIRST_LOOK else ""
        out = [Check("R2a", f"held-out gyro: share of {hits} hits where the camera-only fused forearm agrees with "
                     f"the gyro better than the raw joints do{windows}{few}", share, f">= {R2_BAR:g}",
                     "PASS" if share >= R2_BAR else "FAIL", fused_label(label))]
    for id_, key, words in (("R2b", "fused_rms_dps", "fused against gyro, root mean square (deg/s), median hit"),
                            ("R2c", "raw_rms_dps", "raw joints against gyro, root mean square (deg/s), median hit"),
                            ("R2d", "fused_corr", "fused against gyro, correlation, median hit"),
                            ("R2e", "raw_corr", "raw joints against gyro, correlation, median hit")):
        out.append(_report(id_, f"held-out gyro: {words}", float(np.nanmedian([h[key] for h in held])),
                           fused_label(label) if key.startswith("fused") else label))
    out.append(_report("R2f", f"held-out gyro: {wins} of {hits} hits pin the share down to between {low:.2f} and "
                       f"{high:.2f} (95% range, hits taken as independent)", "see words", fused_label(label)))
    return out


def run(paths: Sequence[str] | None, session: str | None = None, processed: str | None = None, pro: int = 0,
        pro_dir: str | None = None, config: FusionConfig = FusionConfig(), raw: str | None = None
        ) -> tuple[list[Check], dict[str, Any]]:
    """Checks R1 to R4 on swing files, a session's hits (with their watch windows) and professional swing windows.

    processed and raw are the folders that hold the session folders (default: the repo's data/processed/sessions
    and data/raw/sessions)."""
    from fusion import io

    swings: list[tuple[io.SwingArrays, WatchWindow | None]] = [(io.load_swing_json(p), None) for p in (paths or [])]
    tried: list[tuple[int, str, str]] = []  # (index in swings, hit id, why it has no watch window or "")
    if session:
        for row, swing in io.load_session_hits(session, processed, raw):
            window, why = io.watch_window_or_reason(session, row, times=swing.times, processed=processed, raw=raw)
            tried.append((len(swings), str(row.get("hit_id")), why))
            swings.append((swing, window))
    if pro:
        swings += [(s, None) for s in io.load_pro_windows(pro_dir or PRO_DIR, pro)]
    if not swings:
        raise FusionError("nothing to check: give swing .json paths, --session NAME or --pro N")
    label = MOCK if any(s.label == MOCK or (w is not None and w.mock) for s, w in swings) else MEASURED
    est = fused_label(label)  # the label of every line that reads the fused estimate
    rows: list[dict[str, Any]] = []
    for swing, watch in swings:
        hand = swing.hand or "R"
        started = time.perf_counter()
        result = fuse(swing.times, swing.joints, swing.visibility, None, hand, config, label=swing.label)
        seconds = time.perf_counter() - started
        t = swing.t_contact if swing.t_contact is not None else float(swing.times[len(swing.times) // 2])
        off = result.read_off(t)
        raw_jerk, fused_jerk = wrist_jerk(swing.times, swing.joints, result.joints, hand)
        rows.append({
            "source": swing.source, "frames": len(swing.times), "hand": hand, "hand_given": swing.hand is not None,
            "raw_cv": float(np.nanmedian(bone_variation(swing.joints))),
            "fused_cv": float(np.nanmax(bone_variation(result.joints))),
            "raw_jerk": raw_jerk, "fused_jerk": fused_jerk,
            "elbow": off["elbow_angle_deg"][:2], "speed": off["wrist_speed_mps"][:2],
            "noise": result.diagnostics["noise"], "converged": result.diagnostics["converged"], "seconds": seconds,
            "held_out": held_out_gyro(swing.times, swing.joints, result, watch, hand, config) if watch else None,
        })
    n = len(rows)
    out = [
        _report("R1a", f"raw bone lengths: wobble across frames, sd / mean, median bone, median of {n} swings",
                float(np.median([r["raw_cv"] for r in rows])), label),
        Check("R1b", "fused bone lengths: the same wobble, worst bone of any swing", max(r["fused_cv"] for r in rows),
              "<= 1e-06", "PASS" if max(r["fused_cv"] for r in rows) <= 1e-6 else "FAIL", est),
        _report("R3a", "wrist path, raw: mean squared third difference (m^2), median of swings",
                float(np.nanmedian([r["raw_jerk"] for r in rows])), label),
        _report("R3b", "wrist path, fused: the same", float(np.nanmedian([r["fused_jerk"] for r in rows])), est),
        _report("R3c", "wrist path: fused / raw, median of swings",
                float(np.nanmedian([r["fused_jerk"] / r["raw_jerk"] for r in rows if r["raw_jerk"] > 0] or [np.nan])),
                est),
        _report("R4a", "stated sd of the elbow angle at contact (deg), median of swings",
                float(np.median([r["elbow"][1] for r in rows])), est),
        _report("R4b", "stated sd of the wrist speed at contact (m/s), median of swings",
                float(np.median([r["speed"][1] for r in rows])), est),
    ]
    for i, r in enumerate(rows):
        words = (f"{Path(r['source']).name}: elbow {r['elbow'][0]:.1f} +- {r['elbow'][1]:.1f} deg, wrist "
                 f"{r['speed'][0]:.2f} +- {r['speed'][1]:.2f} m/s ({r['frames']} frames, hand {r['hand']}"
                 f"{'' if r['hand_given'] else ' assumed'})")
        out.append(_report(f"R4.{i + 1}", words, "see words", est))
    held = [r["held_out"] for r in rows if r["held_out"] is not None]
    notes: list[str] = []
    if session:  # the court test was asked for: say how many hits it could use, and why each other one dropped out
        m = len(tried)
        reasons = [(hit, why or "a watch window, but fewer than 5 full-rate frames the gyro covers without "
                    "clipping") for i, hit, why in tried if rows[i]["held_out"] is None]
        windows = sum(1 for _, _, why in tried if not why)
        if held:
            out += held_out_lines(held, label, of_hits=m)
            status = "verdict" if len(held) >= R2_MIN_HITS else "too_few"
        else:
            out.append(_report("R2", f"held-out gyro: NOT RUN: 0 of {m} hits had a usable watch window "
                               f"({windows} had a window at all)", "NOT RUN", UNLABELLED))
            status = "not_run"
        if status != "verdict":
            notes.append(f"R2 NOT RUN: 0 of {m} hits had a usable watch window" if status == "not_run" else
                         f"R2 NO VERDICT: {len(held)} of {m} hits had a usable watch window; a verdict needs "
                         f"{R2_MIN_HITS}")
        notes += [f"  {hit}: {why}" for hit, why in reasons]
    else:
        status = "no_session"
        out.append(_report("R2", "held-out gyro: no swing here has a watch window, so this check did not run",
                           "not run", UNLABELLED))
    out += [
        _report("R5a", "noise found across the image (m), median of swings",
                float(np.median([r["noise"]["sd_plane_m"] for r in rows])), est),
        _report("R5b", "white noise found along the depth axis (m), median of swings",
                float(np.median([r["noise"]["sd_depth_m"] for r in rows])), est),
        _report("R5c", "share of swings where the wandering depth error was kept",
                float(np.mean([r["noise"]["depth_bias_sd_m"] > 0 for r in rows])), est),
        _report("R5d", "share of swings whose solve converged", float(np.mean([r["converged"] for r in rows])), est),
        _report("R5e", "seconds for one swing, median", float(np.median([r["seconds"] for r in rows])), UNLABELLED),
    ]
    extra = {"swings": [{k: v for k, v in r.items() if k not in ("noise",)} for r in rows], "inputs_label": label,
             "r2_status": status, "r2_hits": len(held), "r2_hits_tried": len(tried), "notes": notes}
    return out, extra


__all__ = ["R2_BAR", "R2_FIRST_LOOK", "R2_MIN_HITS", "UNLABELLED", "bone_variation", "fused_label", "held_out_gyro",
           "held_out_lines", "run", "share_range", "third_differences", "wrist_jerk"]
