"""Checks for the second-camera clock tie: known answers on made-up takes, and the bars on a real recording.

Owner: aryan.

    python -m secondcam.validate --synthetic [--n 20] [--json PATH]
    python -m secondcam.validate --real <folder or two clips> [the options of secondcam.hometest] [--json PATH]

--synthetic makes takes with a planted start gap, drift, wrong device clock and unequal distances
(secondcam.synth, MOCK) and asks: does the tie find what was planted, does it refuse what it should refuse,
and is a PASS ever wrong? --real runs secondcam.hometest on a recording and prints its bars the same way.

One line per check: its id, what it checks, the value, the bar, and PASS, FAIL or REPORT (no bar). Exit 1 if any
check fails. Every synthetic number is MOCK. Report only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from secondcam import synth
from secondcam.hometest import (EVENT_KINDS, MIN_KEPT_SHARE, MIN_MATCHED, PASS_RMS_MS, WATCH_PASS_RMS_MS,
                                HomeTestError, picture_check, run, tie)

OFFSET_BAR_MS = 0.3  # how close the tie must come to the planted clock difference
DRIFT_BAR_PPM = 5.0
SHARE_BAR = 0.95
PASS_WRONG_MS = 0.5  # a take that PASSES may not be further than this from the truth
PICTURE_BAR_MS = 1.0


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    verdict: str  # PASS, FAIL or REPORT
    label: str = "MOCK"


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _p95(values: list[float]) -> float:
    return float(np.percentile(np.abs(values), 95)) if values else float("nan")


def random_take(rng: np.random.Generator, seconds: float = 16.0, **over: Any) -> synth.Take:
    """A take with everything drawn at random: when the second device started, its drift, its clock, the distances."""
    claps = synth.clap_times(seconds, rng=rng, gap_s=float(rng.uniform(0.38, 0.55)), gap_jitter_s=0.03)
    planted = {"start_b": float(rng.uniform(0.3, 2.5)), "drift_ppm": float(rng.uniform(-30.0, 30.0)),
               "clock_error_b_s": float(rng.uniform(-0.2, 0.2)), "da_m": float(rng.uniform(1.0, 4.0)),
               "db_m": float(rng.uniform(1.0, 4.0))}
    planted.update(over)
    return synth.take(seed=int(rng.integers(1_000_000)), seconds=seconds, claps=claps, **planted)


def _tied(k: synth.Take) -> tuple[dict[str, Any], float | None]:
    """The tie with both distances given, and how far its clock difference is from the planted one (ms)."""
    a, b = synth.clips(k)
    t = tie(a, b, k.da_m, k.db_m)
    err = 1000.0 * (t["offset_mid_s"] - k.offset_at(t["t_mid_s"])) if t["ok"] else None
    return t, err


def hard_room(rng: np.random.Generator) -> synth.Room:
    """Two to four echoes within 12 ms, a microphone 12 dB quieter and duller, and more noise."""
    echoes = [(float(rng.uniform(0.0015, 0.012)), float(rng.uniform(0.3, 0.9))) for _ in range(int(rng.integers(2, 5)))]
    return synth.Room(echoes=echoes, level=0.25, lowpass_hz=float(rng.uniform(4000.0, 6000.0)), noise=0.001)


def synthetic(n: int = 20, seed: int = 0) -> list[Check]:
    rng = np.random.default_rng(seed)
    checks: list[Check] = []
    passed_errors: list[float] = []  # the error of every take that PASSED, for H8

    def note(t: dict[str, Any], err: float | None) -> None:
        if t["passed"] and err is not None:
            passed_errors.append(err)

    # H1 to H3: long takes, claps about 70 s apart, so the drift is fitted.
    errs, drift_errs, n_pass = [], [], 0
    for _ in range(n):
        k = random_take(rng, seconds=80.0)
        t, err = _tied(k)
        note(t, err)
        n_pass += bool(t["passed"])
        if err is not None:
            errs.append(err)
            if t["drift_fitted"]:
                drift_errs.append(t["drift_ppm"] - k.drift_ppm)
    checks.append(Check("H1", "the clock difference is found (claps 70 s apart, distances given)",
                        f"95% within {_p95(errs):.3f} ms ({len(errs)} of {n} tied)", f"<= {OFFSET_BAR_MS} ms, all tied",
                        _verdict(len(errs) == n and _p95(errs) <= OFFSET_BAR_MS)))
    checks.append(Check("H2", "the drift between the two clocks is found",
                        f"95% within {_p95(drift_errs):.2f} ppm ({len(drift_errs)} of {n} fitted)",
                        f"<= {DRIFT_BAR_PPM:g} ppm, all fitted",
                        _verdict(len(drift_errs) == n and _p95(drift_errs) <= DRIFT_BAR_PPM)))
    checks.append(Check("H3", "a clean take passes", f"{n_pass} of {n}", f">= {SHARE_BAR:.0%}",
                        _verdict(n_pass >= SHARE_BAR * n)))

    # H4: short takes. The drift cannot be fitted and is held at zero.
    errs, n_pass = [], 0
    for _ in range(n):
        t, err = _tied(random_take(rng, seconds=16.0))
        note(t, err)
        n_pass += bool(t["passed"])
        errs += [] if err is None else [err]
    checks.append(Check("H4", "a short take (claps 7 s apart, drift held at zero) still ties",
                        f"{n_pass} of {n} pass, 95% within {_p95(errs):.3f} ms",
                        f">= {SHARE_BAR:.0%} pass, <= {OFFSET_BAR_MS} ms",
                        _verdict(n_pass >= SHARE_BAR * n and _p95(errs) <= OFFSET_BAR_MS)))

    # H5: one clap is timed 2 to 6 ms late on the second device (an echo picked instead of the clap).
    errs, n_left = [], 0
    for _ in range(n):
        late = {int(rng.integers(6)): float(rng.uniform(0.002, 0.006))}
        t, err = _tied(random_take(rng, late_b=late))
        note(t, err)
        errs += [] if err is None else [err]
        n_left += bool(t["ok"] and len(t["left_out"]) == 1 and 1.5 < abs(t["left_out"][0]["residual_ms"]) < 6.5)
    checks.append(Check("H5", "an echo picked on one device is left out, and the tie stays right",
                        f"{n_left} of {n} left out, 95% within {_p95(errs):.3f} ms",
                        f">= {SHARE_BAR:.0%} left out, <= {OFFSET_BAR_MS} ms",
                        _verdict(n_left >= SHARE_BAR * n and len(errs) == n and _p95(errs) <= OFFSET_BAR_MS)))

    # H6: the phone's clip from one take with the second device's clip from another. They share no claps.
    takes = [random_take(rng) for _ in range(n)]
    false_pass = 0
    for i, k in enumerate(takes):
        a, _ = synth.clips(k)
        _, b = synth.clips(takes[(i + 1) % n])
        false_pass += bool(tie(a, b, k.da_m, k.db_m)["passed"])
    checks.append(Check("H6", "two recordings of different claps never pass", f"{false_pass} of {n} passed", "0",
                        _verdict(false_pass == 0)))

    # H7: the second device's own clock is badly wrong: half within 3 s, half by 5 to 60 s.
    errs, n_pass = [], 0
    for i in range(n):
        wrong = float(rng.uniform(0.5, 2.5) if i % 2 == 0 else rng.uniform(5.0, 60.0)) * float(rng.choice([-1.0, 1.0]))
        t, err = _tied(random_take(rng, clock_error_b_s=wrong))
        note(t, err)
        n_pass += bool(t["passed"])
        errs += [] if err is None else [err]
    checks.append(Check("H7", "a second device whose own clock is 0.5 to 60 s wrong still ties",
                        f"{n_pass} of {n} pass, 95% within {_p95(errs):.3f} ms",
                        f">= {SHARE_BAR:.0%} pass, <= {OFFSET_BAR_MS} ms",
                        _verdict(n_pass >= SHARE_BAR * n and _p95(errs) <= OFFSET_BAR_MS)))

    # H9: a hard room on the second device. No bar on how often it passes: H8 asks that a pass is never wrong.
    errs, n_pass = [], 0
    for _ in range(n):
        t, err = _tied(random_take(rng, room=hard_room(rng)))
        note(t, err)
        n_pass += bool(t["passed"])
        errs += [] if err is None else [err]
    hard = Check("H9", "a hard room on the second device (echoes, 12 dB quieter, duller, noisier)",
                 f"{n_pass} of {n} pass, {len(errs)} tied, 95% within {_p95(errs):.3f} ms", "none", "REPORT")

    worst = max((abs(e) for e in passed_errors), default=float("nan"))
    wrong = sum(abs(e) > PASS_WRONG_MS for e in passed_errors)
    checks.append(Check("H8", "a take that PASSES is never far from the truth (every take of H1, H4, H5, H7 and H9)",
                        f"{wrong} of {len(passed_errors)} passes off by more than {PASS_WRONG_MS} ms, "
                        f"worst {worst:.3f} ms",
                        "0", _verdict(wrong == 0 and len(passed_errors) > 0)))
    checks.append(hard)

    # H10: the picture check against a second camera that stamps its frames 0, 2 or 3 frames late.
    close, flagged, total = 0, 0, 0
    for lag in (0, 2, 3):
        for _ in range(max(2, n // 3)):
            k = random_take(rng)
            a, b = synth.clips(k)
            t = tie(a, b, k.da_m, k.db_m)
            p = picture_check(a, b, t, k.da_m, k.db_m, synth.pose_fn(k, second_late_s=lag / 240.0,
                                                                     seed=int(rng.integers(1_000_000))))
            total += 1
            if p["ok"]:
                close += abs(p["pictures_minus_sound_ms"] - 1000.0 * lag / 240.0) <= PICTURE_BAR_MS
                flagged += p["agrees"] == (lag == 0)
    checks.append(Check("H10", "the picture check finds frames stamped 0, 2 or 3 frames late, and flags the late ones",
                        f"{close} of {total} within {PICTURE_BAR_MS:g} ms, {flagged} of {total} flagged rightly",
                        "all", _verdict(close == total and flagged == total)))

    # H11: how finely the picture check times a take when the pose is as noisy as sync.synth's default (1.5 px).
    errs = []
    for _ in range(n):
        k = random_take(rng)
        a, b = synth.clips(k)
        p = picture_check(a, b, tie(a, b, k.da_m, k.db_m), k.da_m, k.db_m,
                          synth.pose_fn(k, jitter_px=1.5, seed=int(rng.integers(1_000_000))))
        errs += [p["pictures_minus_sound_ms"]] if p["ok"] else []
    checks.append(Check("H11", "the picture check with 1.5 px of pose jitter: its error on one take of 6 claps",
                        f"sd {float(np.std(errs)):.2f} ms, 95% within {_p95(errs):.2f} ms ({len(errs)} takes)",
                        "none", "REPORT"))
    # H12: the stated exception to H8. The second device hears mostly an echo: 8 times louder than the claps
    # themselves and 6 ms later, as when something stands between the hands and its microphone. Every clap is then
    # timed at the echo, the spread stays small and the sound tie passes, 6 ms late. The pictures are what catch it.
    late, n_pass, flagged = [], 0, 0
    for _ in range(n):
        k = random_take(rng, room=synth.Room(echoes=[(0.006, 8.0)], level=0.5, noise=0.0005))
        a, b = synth.clips(k)
        t = tie(a, b, k.da_m, k.db_m)
        if not t["ok"]:
            continue
        n_pass += bool(t["passed"])
        late.append(1000.0 * (t["offset_mid_s"] - k.offset_at(t["t_mid_s"])))
        p = picture_check(a, b, t, k.da_m, k.db_m, synth.pose_fn(k, jitter_px=1.5, seed=int(rng.integers(1_000_000))))
        flagged += bool(p["ok"] and not p["agrees"])
    checks.append(Check("H12", "a device that hears an echo 8 times louder than the claps, 6 ms later: the sound tie "
                               "is fooled, and the picture check catches it",
                        f"sound tie late by {float(np.median(late)) if late else float('nan'):.1f} ms with {n_pass} of "
                        f"{n} passing; picture check flags {flagged} of {n}", f">= {SHARE_BAR:.0%} flagged",
                        _verdict(flagged >= SHARE_BAR * n)))
    return sorted(checks, key=lambda c: int(c.id[1:]))


def real(report: dict[str, Any]) -> list[Check]:
    """The bars of secondcam.hometest on one recording, as check lines. report is hometest.run's record."""
    label = report["label"]
    checks: list[Check] = []
    if not report["pairs"]:
        return [Check("R1", "the two cameras' sound clocks tie", "no pair of recordings overlaps in time",
                      f"rms <= {PASS_RMS_MS:g} ms", "FAIL", label)]
    t = report["pairs"][-1]
    if not t["ok"]:
        return [Check("R1", "the two cameras' sound clocks tie", t["why"], f"rms <= {PASS_RMS_MS:g} ms", "FAIL", label)]
    n_out = len(t["left_out"])
    checks.append(Check("R1", f"the two cameras' sound clocks tie (using {t['used']})",
                        f"rms {t['rms_ms']:.2f} ms, worst {t['worst_ms']:.2f} ms", f"rms <= {PASS_RMS_MS:g} ms",
                        _verdict(t["rms_ms"] <= PASS_RMS_MS), label))
    checks.append(Check("R2", "enough matched sounds stay on the line", f"{t['matched']} kept, {n_out} left out",
                        f">= {MIN_MATCHED} kept and >= two thirds of those matched",
                        _verdict(t["matched"] >= MIN_MATCHED
                                 and t["matched"] >= MIN_KEPT_SHARE * (t["matched"] + n_out)),
                        label))
    checks.append(Check("R3", "only one way of lining the sounds up", "yes" if t["sure"] else "no", "yes",
                        _verdict(t["sure"]), label))
    drift = f"{t['drift_ppm']:.1f} ppm" if t["drift_fitted"] else "not measured (claps under 60 s apart)"
    checks.append(Check("R4", "drift between the two clocks", drift, "none", "REPORT", label))
    if "own_clocks_off_ms" in t:
        checks.append(Check("R5", "the devices' own clock times against the sound", f"{t['own_clocks_off_ms']:+.0f} ms",
                            "none", "REPORT", label))
    if report["watch"]:
        w = report["watch"][-1]
        if w["ok"]:
            checks.append(Check("R6", "the watch against the phone (claim C3's target)",
                                f"rms {w['rms_ms']:.2f} ms, {w['matched']} matched",
                                f"rms <= {WATCH_PASS_RMS_MS:g} ms, >= {MIN_MATCHED} matched", _verdict(w["passed"]),
                                str(w["label"])))
        else:
            checks.append(Check("R6", "the watch against the phone (claim C3's target)", w["why"],
                                f"rms <= {WATCH_PASS_RMS_MS:g} ms", "FAIL", label))
    else:
        checks.append(Check("R6", "the watch against the phone", "no watch files beside the phone's clip", "none",
                            "REPORT", label))
    p = t.get("pictures")
    if p is not None:
        if not p["ok"]:
            checks.append(Check("R7", "the two cameras' pictures against the sound tie", p["why"], "none", "REPORT",
                                label))
        elif p["sound_travel_taken_out"]:
            checks.append(Check("R7", "the two cameras' pictures against the sound tie",
                                f"{p['pictures_minus_sound_ms']:+.1f} ms "
                                f"({p['pictures_minus_sound_frames']:+.2f} frames), "
                                f"{p['seen_by_both']} claps", "within one frame (report only)", "REPORT", label))
        else:
            checks.append(Check("R7", "the extra sound path the pictures imply (no distances given)",
                                f"phone further by {p['phone_further_by_m']:+.1f} m, {p['seen_by_both']} claps", "none",
                                "REPORT", label))
    return checks


def format_checks(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"{c.id:<4}{c.verdict:<7}{c.what}")
        lines.append(f"           {c.label}: {c.value}   (bar: {c.bar})")
    failed = [c.id for c in checks if c.verdict == "FAIL"]
    lines.append(f"{len(checks)} checks, {len(failed)} failed" + (": " + ", ".join(failed) if failed else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="known answers on made-up takes (MOCK)")
    mode.add_argument("--real", nargs="+", metavar="PATH", help="a folder with both devices' clips, or two clips")
    ap.add_argument("--n", type=int, default=20, help="made-up takes per check (default 20)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main-distance-m", type=float)
    ap.add_argument("--second-distance-m", type=float)
    ap.add_argument("--watch-distance-m", type=float)
    ap.add_argument("--events", choices=EVENT_KINDS, default="auto")
    ap.add_argument("--video-check", action="store_true")
    ap.add_argument("--main-device", default="iPhone")
    ap.add_argument("--json", help="also write the checks here as JSON")
    args = ap.parse_args(argv)
    if args.synthetic:
        if args.n < 4:
            ap.error("--n must be at least 4")
        checks = synthetic(args.n, args.seed)
    else:
        if (args.main_distance_m is None) != (args.second_distance_m is None):
            ap.error("give both --main-distance-m and --second-distance-m, or neither")
        watch_distance = args.watch_distance_m if args.watch_distance_m is not None else args.main_distance_m
        try:
            checks = real(run(args.real, args.main_distance_m, args.second_distance_m, watch_distance,
                              args.main_device, args.events, args.video_check))
        except HomeTestError as exc:
            print(f"Could not run the checks: {exc}", file=sys.stderr)
            return 2
    print(format_checks(checks))
    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"report_only": True, "checks": [asdict(c) for c in checks]}, indent=1) + "\n",
                       encoding="utf-8")
        print(f"Wrote {out}")
    return 1 if any(c.verdict == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
