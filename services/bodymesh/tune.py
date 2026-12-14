"""Choose the smoother's noise sizes and the swap test's threshold on development seeds only. Owner: aryan.

    python -m bodymesh.tune [--clips N]

Development seeds are DEV_SEEDS (50,000 and up); validate uses 0 to 999,999 plus 1,000,000 per seed set, so no
validate clip is ever tuned on. The rule, fixed before any validate run:
1. Settings: one change at a time from the starting values (refine.Settings at the time of the first tune), over
   the grid GRID, in its order. Keep the value with the lowest median 3D joint error (hip-centred, all frames,
   MOCK main world) among the values whose median elbow error at contact is at most 5 degrees; when none is,
   the value with the lowest elbow error. (M1 and M4 are the two bars a setting can trade between.)
2. Swap threshold: the smallest value in TAUS that flags no clean dev mesh frame, and of those, the one that
   catches the most swapped dev mesh frames.
3. The MediaPipe-style baseline's noise: fusion's brief sizes (1.5 cm across the image, 6 cm in depth, first-order
   Markov 0.9 per 240 fps frame) times one factor k, found by bisection so that its median bone wobble (sd / mean,
   median bone, median of the dev clips) is FUSION.md's measured 5.06% on raw pose output (check R1a there).
It prints the table; the chosen values are copied by hand into refine.Settings (and the doc says so). Every
number it prints is MOCK.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from bodymesh.compare import joint_errors
from bodymesh.refine import SETTINGS, Settings, refine
from bodymesh.sim import WORLD, make_clip

DEV_SEEDS = range(50_000, 50_000 + 1000)
GRID: dict[str, tuple[float, ...]] = {
    "smooth_huber": (0.0, 1.0, 2.0, 3.0),
    "acc_sd_arm": (150.0, 300.0, 600.0, 1200.0),
    "acc_sd_body": (40.0, 100.0),
    "mesh_sd_depth": (0.04, 0.06, 0.10),
    "sd_2d_px": (3.0, 5.0, 8.0),
}
# The starting values the first tune ran from (refine.Settings before it). The tuned values are in refine.Settings.
START = replace(SETTINGS, sd_2d_px=5.0, mesh_sd_depth=0.06, acc_sd_arm=150.0, acc_sd_body=40.0, smooth_huber=2.0,
                swap_tau=0.05)
TAUS: tuple[float, ...] = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15)


def score(settings: Settings, clips: list) -> tuple[float, float]:
    """(median 3D error over every frame and joint, median |elbow error at contact| in degrees) on dev clips."""
    from bodymesh.compare import angle_table

    errs, elbow = [], []
    for s in clips:
        r = refine(s.clip, settings)
        errs.append(joint_errors(r.X, s.truth).ravel())
        elbow.append(abs(angle_table(r.X)["right elbow"][s.contact] - angle_table(s.truth)["right elbow"][s.contact]))
    return float(np.median(np.concatenate(errs))), float(np.median(elbow))


def tune_settings(n: int, log=print) -> Settings:
    clips = [make_clip(seed, WORLD) for seed in list(DEV_SEEDS)[:n]]
    best = START
    base, base_elbow = score(best, clips)
    log(f"start: median error {base * 1000:.1f} mm, elbow {base_elbow:.1f} deg (MOCK, {n} dev clips)")
    for name, values in GRID.items():
        results = []
        for v in values:
            trial = replace(best, **{name: v})
            e, el = (base, base_elbow) if v == getattr(best, name) else score(trial, clips)
            results.append((e, el, v))
            log(f"  {name} = {v:g}: median error {e * 1000:.1f} mm, elbow {el:.1f} deg")
        ok = [x for x in results if x[1] <= 5.0]
        e, el, v = min(ok) if ok else min(results, key=lambda x: (x[1], x[0]))
        best, base, base_elbow = replace(best, **{name: v}), e, el
        log(f"  keep {name} = {v:g}")
    return best


def tune_tau(settings: Settings, n: int, log=print) -> float:
    swapped, clean = [], []
    for seed in list(DEV_SEEDS)[:n]:
        s = make_clip(seed, WORLD)
        r = refine(s.clip, settings, detect=False)
        for m in range(len(s.planted)):
            for g in range(s.planted.shape[1]):
                (swapped if s.planted[m, g] else clean).append(r.scores[m, g])
    swapped_a, clean_a = np.array(swapped), np.array(clean)
    log(f"swap test on {n} dev clips: {len(swapped_a)} swapped and {len(clean_a)} clean (frame, group) pairs")
    ok = []
    for tau in TAUS:
        caught = float(np.mean(swapped_a > tau)) if len(swapped_a) else 0.0
        false = float(np.mean(clean_a > tau)) if len(clean_a) else 0.0
        log(f"  tau {tau:.2f} m: caught {caught:.1%}, false {false:.2%}")
        if false == 0.0:
            ok.append((-caught, tau))
    return min(ok)[1] if ok else max(TAUS)


REPO_WOBBLE = 0.05062  # docs/frontier/FUSION.md section 3.3, R1a: raw pose output, 20 professional windows


def calibrate_mp(n: int = 20, log=print) -> float:
    """The factor k on fusion's brief noise sizes that gives the measured median bone wobble (step 3)."""
    from bodymesh.compare import bone_spread

    def wobble(k: float) -> float:
        w = replace(WORLD, mp_sd_plane=0.015 * k, mp_sd_depth=0.06 * k)
        return float(np.median([np.nanmedian(bone_spread(make_clip(seed, w).mp)) for seed in list(DEV_SEEDS)[:n]]))

    lo, hi = 0.1, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if wobble(mid) < REPO_WOBBLE else (lo, mid)
    k = 0.5 * (lo + hi)
    log(f"MediaPipe-style noise factor k = {k:.3f}: {0.015 * k * 100:.2f} cm across, {0.06 * k * 100:.2f} cm depth, "
        f"median bone wobble {wobble(k):.2%} (the repo's measured {REPO_WOBBLE:.2%})")
    return k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bodymesh.tune", description=__doc__.splitlines()[0])
    ap.add_argument("--clips", type=int, default=12, help="dev clips for the settings grid (default 12)")
    ap.add_argument("--tau-clips", type=int, default=40, help="dev clips for the swap threshold (default 40)")
    args = ap.parse_args(argv)
    calibrate_mp()
    best = tune_settings(args.clips)
    tau = tune_tau(best, args.tau_clips)
    chosen = ", ".join(f"{k} = {getattr(best, k):g}" for k in GRID)
    print(f"chosen (MOCK dev seeds): {chosen}, swap_tau = {tau:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
