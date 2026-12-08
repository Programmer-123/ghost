"""Check synthview's pass bars V1 to V5 on MOCK renders, or run the pre-registered court test C1. Owner: aryan.

    python -m synthview.validate --synthetic [--seed-set N] [--json [PATH]]
    python -m synthview.validate --synthetic --smoke        # a tiny run that prints SMOKE only, never a verdict
    python -m synthview.validate --real [--session NAME ...] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN. A PASS
within 10% of its bar is printed MARGINAL (how that reads for each bar is printed in the header). --synthetic
exits 1 if any check fails, else 0. --real exits 0 (C1 PASS), 1 (C1 FAIL), 2 (input error) or 3 (NOT RUN: no
data session, no clip, or fewer than 20 hits compared); it never exits 0 after comparing nothing, and every path
prints "N of M hits compared". Everything --synthetic prints is MOCK and uses the STAND-IN encoder; --real prints
PREDICTED contact frames against the sound's MEASURED contact_frame. All output is report only. The plan (looks,
seeds, clip counts, head settings, baseline, mismatch world) was fixed in settings.py, heads.py and baseline.py
before this file existed; docs/frontier/SYNTHVIEW.md copies the numbers it prints.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from synthview import MEASURED, MOCK, PREDICTED, REPORT_ONLY, STAND_IN
from synthview import io as sio
from synthview.baseline import blob_baseline
from synthview.camera import CameraError
from synthview.encoder import ContractError, FeatureSet, fake_real_encode, standin_encode
from synthview.heads import HEADS, ContactHead, HeadError, WristHead
from synthview.encoder import CHANNELS, GRID, WORK
from synthview.render import SUB_PER_EXPOSURE, Clip, render_clip
from synthview.scene import WRIST_SLOT
from synthview.settings import (FIXED, HELD_OUT, MISMATCH, PLAN, TRAIN, LookRanges, Plan, RenderSettings, describe,
                                seeds)

SERVICES = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
TAG = f"[{MOCK}, {STAND_IN}]"
ASSUMED_TAG = "(renderer settings ASSUMED)"
MIN_COURT_HITS = 20
SMOKE_PLAN = Plan(n_train=12, n_calib=4, n_test=6, n_heldout=4, n_fixed_train=12, n_fixed_test=4, n_mismatch=4)
MARGINAL_RULE = ("MARGINAL = a PASS within 10% of its bar: V1 above 0.45 px; V2 below 99%; V3a above 5.4 px; "
                 "V3b below 22%; V4 above 9 points; V5c above 22.5 s. V5a, V5b and V5d are yes/no and never MARGINAL")


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, FAIL, REPORT, NOT RUN or SMOKE
    marginal: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        res = self.result + (" (MARGINAL)" if self.marginal else "")
        return f"{self.id:<5} {res:<16} {self.what}\n{'':<22}value: {self.value}   bar: {self.bar}"


def _verdict(ok: bool, marginal: bool) -> tuple[str, bool]:
    return ("PASS", marginal) if ok else ("FAIL", False)


# ---- rendering and encoding a group of clips ----------------------------------------------------------------

@dataclass
class Item:
    seed: int
    fs: FeatureSet
    contact: int
    wrist: np.ndarray
    prev_wrist: np.ndarray
    baseline: np.ndarray
    v1_err: float
    fake: FeatureSet | None = None
    joints2d: np.ndarray | None = None  # (n, 12, 2) TRUE 2D joints, for the oracle row P5 only (never the heads)
    ball2d: np.ndarray | None = None  # (n, 2) TRUE 2D ball track, for P5 only


def make_item(clip: Clip, fake: bool = False) -> Item:
    tr = clip.truth
    c = tr.contact_frame
    prev = tr.joints2d[c - 1, WRIST_SLOT]
    base = blob_baseline(clip.frames[c - 1], clip.frames[c], prev)
    cam = clip.scene.camera
    J = tr.joints3d.reshape(-1, 3)
    ref, _ = cv2.projectPoints(J, cam.rvec(), np.asarray(cam.t, np.float64), cam.K, cam.dist)
    v1 = float(np.max(np.abs(ref.reshape(-1, 2) - tr.joints2d.reshape(-1, 2))))
    try:
        ball2d: np.ndarray | None = cam.project(clip.scene.ball(tr.frame_times))
    except CameraError:
        ball2d = None
    return Item(seed=clip.seed, fs=standin_encode(clip.frames), contact=c, wrist=tr.wrist2d.copy(),
                prev_wrist=prev.copy(), baseline=base, v1_err=v1,
                fake=fake_real_encode(clip.frames) if fake else None, joints2d=tr.joints2d.copy(), ball2d=ball2d)


def group(seed_list: tuple[int, ...], look: LookRanges, render: RenderSettings, log: Callable[[str], None],
          name: str, n_fake: int = 0) -> list[Item]:
    t0 = time.perf_counter()
    out = []
    for i, s in enumerate(seed_list):
        out.append(make_item(render_clip(s, look, render), fake=i < n_fake))
    log(f"  rendered and encoded {len(out)} {name} clips ({look.name} look) in {time.perf_counter() - t0:.0f} s")
    return out


@dataclass
class Scores:
    t1_err: np.ndarray  # predicted minus true contact frame
    t2_err: np.ndarray  # px, at the true contact frame
    t2_e2e: np.ndarray  # px, at T1's predicted frame
    base_err: np.ndarray
    prev_err: np.ndarray

    @property
    def rate(self) -> float:
        return float(np.mean(np.abs(self.t1_err) <= 2))


def score(items: list[Item], t1: ContactHead, t2: WristHead) -> Scores:
    e1, e2, e3, eb, ep = [], [], [], [], []
    for it in items:
        f = t1.predict(it.fs)
        e1.append(f - it.contact)
        e2.append(float(np.linalg.norm(t2.predict(it.fs, it.contact) - it.wrist)))
        e3.append(float(np.linalg.norm(t2.predict(it.fs, f) - it.wrist)))
        eb.append(float(np.linalg.norm(it.baseline - it.wrist)))
        ep.append(float(np.linalg.norm(it.prev_wrist - it.wrist)))
    return Scores(np.array(e1), np.array(e2), np.array(e3), np.array(eb), np.array(ep))


def fit_heads(items: list[Item]) -> tuple[ContactHead, WristHead]:
    t1 = ContactHead(HEADS).fit([it.fs for it in items], [it.contact for it in items])
    t2 = WristHead(HEADS).fit([it.fs for it in items], [it.contact for it in items], [it.wrist for it in items])
    return t1, t2


# ---- the synthetic checks -------------------------------------------------------------------------------------

def v5_imports() -> tuple[bool, str]:
    """Import every synthview module in a fresh interpreter; list any torch module that got loaded."""
    mods = sorted(f"synthview.{p.stem}" for p in PACKAGE.glob("*.py") if p.stem not in ("__init__", "__main__"))
    code = ("import sys, importlib\nimport synthview\n" + "".join(f"importlib.import_module({m!r})\n" for m in mods)
            + "print(','.join(sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))))")
    r = subprocess.run([sys.executable, "-c", code], cwd=SERVICES, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode != 0:
        return False, f"the import itself failed: {r.stderr.strip().splitlines()[-1:]}"
    loaded = r.stdout.strip()
    return loaded == "", (f"{len(mods)} modules imported, torch modules loaded: {loaded or 'none'}")


def v5_tests() -> tuple[float, str, bool]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "pytest", "synthview", "-q", "-p", "no:cacheprovider"], cwd=SERVICES,
                       capture_output=True, text=True, timeout=600, env=env)
    dt = time.perf_counter() - t0
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    return dt, last, r.returncode == 0


def v5_committed() -> tuple[bool | None, str]:
    """Files git tracks or sees in the package and the doc that are not .py or .md."""
    try:
        r = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--",
                            "services/synthview", "docs/frontier/SYNTHVIEW.md"], cwd=SERVICES.parent,
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"git could not list files: {exc}"
    if r.returncode != 0:
        return None, "git could not list files"
    files = [f for f in r.stdout.splitlines() if f.strip()]
    bad = [f for f in files if not f.endswith((".py", ".md"))]
    on_disk = [str(p.relative_to(SERVICES.parent)) for p in PACKAGE.rglob("*") if p.is_file()
               and p.suffix not in (".py", ".md") and "__pycache__" not in p.parts]
    bad = sorted(set(bad) | set(on_disk))
    return not bad, f"{len(files)} files tracked or untracked; not .py or .md: {', '.join(bad) or 'none'}"


def score_rows(test: list[Item], held: list[Item], fixed_test: list[Item], mism: list[Item], t1: ContactHead,
               t2: WristHead, f1: ContactHead, f2: WristHead, render: RenderSettings) -> list[Check]:
    """Rows V1 to M1 from scored groups (factored out of synthetic() after the review, so a fast test runs them)."""
    checks: list[Check] = []
    S = score(test, t1, t2)
    SH = score(held, t1, t2)
    SM = score(mism, t1, t2)
    SFi = score(fixed_test, f1, f2)
    SFh = score(held, f1, f2)

    # V1: the renderer's 2D truth against cv2.projectPoints.
    v1 = max(it.v1_err for it in test)
    n_pts = len(test) * render.n_frames * 12
    r, m = _verdict(v1 <= 0.5, v1 > 0.45)
    checks.append(Check("V1", f"{TAG} renderer's 2D joint truth against cv2.projectPoints on the same 3D joints and "
                              f"camera (k1 distortion included), worst of {n_pts} points in {len(test)} test clips. "
                              "Close to true by construction: both implement the same pinhole and radial model, so "
                              "it checks conventions, not whether the model fits an iPhone",
                        f"{v1:.2e} px", "at most 0.5 px", r, m, {"worst_px": v1, "points": n_pts}))
    # V2: T1 contact frame.
    rate = S.rate
    r, m = _verdict(rate >= 0.90, rate < 0.99)
    checks.append(Check("V2", f"{TAG} T1 contact frame within 2 frames (8.3 ms at 240 fps) on held-out clips from the "
                              f"training looks {ASSUMED_TAG}",
                        f"{int(np.sum(np.abs(S.t1_err) <= 2))} of {len(test)} = {100 * rate:.1f}%; mean abs error "
                        f"{np.mean(np.abs(S.t1_err)):.2f} frames", "at least 90%", r, m,
                        {"rate": rate, "n": len(test), "mae_frames": float(np.mean(np.abs(S.t1_err))),
                         "errors": S.t1_err.tolist()}))
    mid = np.array([it.contact for it in test])
    mid_rate = float(np.mean(np.abs(mid - (render.contact_lo + render.contact_hi) // 2) <= 2))
    checks.append(Check("V2r", f"{TAG} naive comparison for V2: always guess the middle of the contact range "
                               f"(frame {(render.contact_lo + render.contact_hi) // 2})",
                        f"{100 * mid_rate:.1f}% within 2 frames", "none", "REPORT"))
    hist = {int(e): int(n) for e, n in zip(*np.unique(np.clip(S.t1_err, -9, 9), return_counts=True))}
    checks.append(Check("V2e", f"{TAG} T1 errors on the V2 clips, predicted minus true frame (clipped to +-9)",
                        ", ".join(f"{e:+d}: {n}" for e, n in hist.items()), "none", "REPORT"))
    # V3: T2 wrist point.
    med, bmed, pmed = float(np.median(S.t2_err)), float(np.median(S.base_err)), float(np.median(S.prev_err))
    r, m = _verdict(med <= 6.0, med > 5.4)
    checks.append(Check("V3a", f"{TAG} T2 median wrist error at the true contact frame, held-out clips, 640x360 "
                               f"{ASSUMED_TAG}",
                        f"{med:.2f} px = {100 * med / render.width:.2f}% of the frame width (p90 "
                        f"{np.percentile(S.t2_err, 90):.1f} px)", "at most 6 px", r, m,
                        {"median_px": med, "share_of_width": med / render.width}))
    gain = (bmed - med) / bmed if bmed > 0 else float("nan")
    r, m = _verdict(bool(gain >= 0.20), bool(gain < 0.22))
    checks.append(Check("V3b", f"{TAG} T2 against the naive baseline stated before the first run (baseline.py: the "
                               "difference-weighted centroid of the moving blob nearest the TRUE previous wrist point)",
                        f"T2 {med:.2f} px vs baseline {bmed:.2f} px: {100 * gain:.1f}% below",
                        "at least 20% below", r, m, {"baseline_median_px": bmed, "gain": gain}))
    checks.append(Check("V3r", f"{TAG} carrying the TRUE previous wrist point forward one frame (the truth the "
                               "baseline is given; the heads never see it)",
                        f"median {pmed:.2f} px", "none", "REPORT"))
    checks.append(Check("V3c", f"{TAG} T2 at T1's predicted frame instead of the true one (end to end)",
                        f"median {np.median(S.t2_e2e):.2f} px", "none", "REPORT"))
    # V4: domain gap.
    drop = 100 * (rate - SH.rate)
    r, m = _verdict(drop <= 10.0, drop > 9.0)
    checks.append(Check("V4", f"{TAG} domain gap: the head trained on randomized looks, on the held-out look "
                              "(blue-grey floor, dim cool light, camera 1.9 to 2.1 m high, none seen in training) "
                              f"{ASSUMED_TAG}",
                        f"V2 rate {100 * rate:.1f}% -> {100 * SH.rate:.1f}% on {len(held)} held-out-look clips: "
                        f"drop {drop:.1f} points", "drop at most 10 points", r, m,
                        {"heldout_rate": SH.rate, "drop_points": drop}))
    checks.append(Check("V4w", f"{TAG} T2 on the held-out look (randomized-look head)",
                        f"median {np.median(SH.t2_err):.2f} px (V3a {med:.2f} px)", "none", "REPORT"))
    fdrop = 100 * (SFi.rate - SFh.rate)
    checks.append(Check("V4f", f"{TAG} the same drop for a head trained on one fixed look (every look setting at the "
                               "middle of the training range)",
                        f"{100 * SFi.rate:.1f}% on its own look ({len(fixed_test)} clips) -> {100 * SFh.rate:.1f}% on "
                        f"the held-out look: drop {fdrop:.1f} points; T2 median {np.median(SFi.t2_err):.2f} -> "
                        f"{np.median(SFh.t2_err):.2f} px", "none", "REPORT",
                        details={"own_rate": SFi.rate, "heldout_rate": SFh.rate, "drop_points": fdrop}))
    # The mismatch world, registered before results.
    checks.append(Check("M1", f"{TAG} mismatch world registered before results: exposure 1/240 s, twice the top of "
                              "the ASSUMED range (randomized-look head)",
                        f"V2 rate {100 * SM.rate:.1f}% (vs {100 * rate:.1f}%); T2 median {np.median(SM.t2_err):.2f} px "
                        f"(vs {med:.2f} px)", "none", "REPORT",
                        details={"rate": SM.rate, "t2_median_px": float(np.median(SM.t2_err))}))
    return checks


def k1_row(calib: list[Item], test: list[Item], t1: ContactHead, t2: WristHead) -> Check:
    S, SC = score(test, t1, t2), score(calib, t1, t2)
    # Calibration: split-conformal radii from the calibration clips, coverage on the test clips.
    r1 = float(np.quantile(np.abs(SC.t1_err), min(1.0, np.ceil(0.9 * (len(calib) + 1)) / len(calib)),
                           method="higher"))
    r2 = float(np.quantile(SC.t2_err, min(1.0, np.ceil(0.9 * (len(calib) + 1)) / len(calib)), method="higher"))
    return Check("K1", f"{TAG} 90% split-conformal radii fitted on {len(calib)} calibration clips, coverage on "
                       "the test clips",
                 f"T1 +-{r1:.0f} frames covers {100 * np.mean(np.abs(S.t1_err) <= r1):.1f}%; T2 {r2:.1f} px "
                 f"covers {100 * np.mean(S.t2_err <= r2):.1f}%", "none", "REPORT")


def exit_code(checks: list[Check], smoke: bool) -> int:
    """--synthetic's exit code: 0 for smoke (no verdict), else 1 when any row FAILs, else 0."""
    return 0 if smoke else (1 if any(c.result == "FAIL" for c in checks) else 0)


def synthetic(plan: Plan, k: int, smoke: bool, log: Callable[[str], None]) -> list[Check]:
    render = RenderSettings()
    sd = seeds(k, plan)
    g = sd.groups
    checks: list[Check] = []
    log(f"seed set {k}: " + ", ".join(f"{n} {v[0]}..{v[-1]}" for n, v in g.items()))
    train = group(g["train"], TRAIN, render, log, "training", n_fake=24)
    calib = group(g["calib"], TRAIN, render, log, "calibration")
    t1, t2 = fit_heads(train)
    fixed_train = group(g["fixed_train"], FIXED, render, log, "fixed-look training")
    f1, f2 = fit_heads(fixed_train)
    fakes = [it for it in train if it.fake is not None]
    for it in fixed_train:
        it.fs = None  # type: ignore[assignment]  # free memory: the fixed-look heads are fitted
    test = group(g["test"], TRAIN, render, log, "test")
    held = group(g["heldout"], HELD_OUT, render, log, "held-out look")
    fixed_test = group(g["fixed_test"], FIXED, render, log, "fixed-look test")
    mism = group(g["mismatch"], MISMATCH, render, log, "mismatch")
    checks += score_rows(test, held, fixed_test, mism, t1, t2, f1, f2, render)
    rate = float(next(c for c in checks if c.id == "V2").details["rate"])
    # Added after the results were seen (set 0's first run): rows that show why V2 and V4 fail. No verdict uses them.
    if not smoke:
        checks += _posthoc(train, test, t1, t2, rate, k, render, log)
        checks.append(oracle_row(train, test))
    checks.append(k1_row(calib, test, t1, t2))
    # V5: contract and import.
    ok, txt = v5_imports()
    checks.append(Check("V5a", "importing synthview never imports torch (fresh interpreter, every module). Close to "
                               "true by construction: no module imports torch at its top",
                        txt, "no torch module", "PASS" if ok else "FAIL"))
    ok_b, txt_b = _v5_contract(fakes, train)
    checks.append(Check("V5b", "the STAND-IN and a fake 'real' encoder (random fixed features, grid 9x16 x 24 "
                               "channels) go through the same head code, which refuses to mix them",
                        txt_b, "both run; mixing refused", "PASS" if ok_b else "FAIL"))
    if smoke:
        checks.append(Check("V5c", "package tests on one thread", "not run in smoke mode", "at most 25 s", "NOT RUN"))
    else:
        dt, last, passed = v5_tests()
        r, m = _verdict(passed and dt <= 25.0, dt > 22.5)
        checks.append(Check("V5c", "package tests on one thread (python -m pytest synthview, in a fresh process)",
                            f"{last}; {dt:.1f} s wall", "all pass, at most 25 s", r, m))
    ok_d, txt_d = v5_committed()
    checks.append(Check("V5d", "no features, renders, weights or model files in the package or the doc",
                        txt_d, "only .py and .md", "NOT RUN" if ok_d is None else ("PASS" if ok_d else "FAIL")))
    if smoke:
        for c in checks:
            c.result, c.marginal = "SMOKE", False
    return checks


POSTHOC_BASE = 800000  # seeds for the rows added after the results were seen; apart from every other group
POSTHOC_N = 40
POSTHOC_LOOKS = (
    replace(TRAIN, name="held-out floor only", floor_hue=HELD_OUT.floor_hue, floor_sat=HELD_OUT.floor_sat),
    replace(TRAIN, name="held-out light only", light_gain=HELD_OUT.light_gain, light_warmth=HELD_OUT.light_warmth),
    replace(TRAIN, name="held-out camera height only", cam_height_m=HELD_OUT.cam_height_m),
)


def _posthoc(train: list[Item], test: list[Item], t1: ContactHead, t2: WristHead, rate: float, k: int,
             render: RenderSettings, log: Callable[[str], None]) -> list[Check]:
    """REPORT rows added after set 0's first run was seen. They change no verdict."""
    tag = f"{TAG} ADDED AFTER THE RESULTS WERE SEEN:"
    out = []
    inside = float(np.mean([abs(t1.predict(it.fs) - it.contact) <= 2 for it in train]))
    first = train[:len(train) // 2]
    half = ContactHead(HEADS).fit([it.fs for it in first], [it.contact for it in first])
    half_rate = float(np.mean([abs(half.predict(it.fs) - it.contact) <= 2 for it in test]))
    out.append(Check("P1", f"{tag} why V2 fails: T1 on its own training clips, and T1 fitted on half of them",
                     f"{100 * inside:.1f}% within 2 frames on its {len(train)} training clips; fitted on "
                     f"{len(first)}, {100 * half_rate:.1f}% on the test clips (fitted on all: {100 * rate:.1f}%)",
                     "none", "REPORT", details={"train_rate": inside, "half_data_rate": half_rate}))
    for j, look in enumerate(POSTHOC_LOOKS):
        seeds_j = tuple(POSTHOC_BASE + 10000 * k + 1000 * j + i for i in range(POSTHOC_N))
        items = group(seeds_j, look, render, log, look.name)
        sc = score(items, t1, t2)
        out.append(Check(f"P{2 + j}", f"{tag} why V4 fails: one held-out factor at a time ({look.name}), "
                         "randomized-look head",
                         f"V2 rate {100 * sc.rate:.1f}% on {len(items)} clips (drop {100 * (rate - sc.rate):.1f} "
                         f"points); T2 median {np.median(sc.t2_err):.2f} px", "none", "REPORT",
                         details={"rate": sc.rate, "t2_median_px": float(np.median(sc.t2_err))}))
    return out


ORACLE_WINDOW = 8  # P5's window, +-8 frames: the review's best window for the joints-only logistic oracle
ORACLE_C = 0.1


def _joint_feats(J: np.ndarray) -> np.ndarray:
    v = np.vstack([np.zeros((1,) + J.shape[1:]), np.diff(J, axis=0)])
    return np.concatenate([J.reshape(len(J), -1), v.reshape(len(J), -1), np.linalg.norm(v, axis=-1)], axis=1)


def _ball_feats(J: np.ndarray, B: np.ndarray) -> np.ndarray:
    v = np.vstack([np.zeros((1, 2)), np.diff(B, axis=0)])
    return np.concatenate([_joint_feats(J), B, v, B - J[:, WRIST_SLOT]], axis=1)


def _oracle_rate(train: list[np.ndarray], c_train: list[int], test: list[np.ndarray], c_test: list[int]) -> float:
    from sklearn.linear_model import LogisticRegression

    from synthview.heads import _window

    K = np.arange(len(train[0]))
    Ztr = [_window(f, ORACLE_WINDOW) for f in train]
    A = np.vstack(Ztr)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    y = np.concatenate([(K == c).astype(int) for c in c_train])
    clf = LogisticRegression(C=ORACLE_C, class_weight="balanced", max_iter=4000).fit((A - mu) / sd, y)
    preds = [int(np.argmax(clf.decision_function((_window(f, ORACLE_WINDOW) - mu) / sd))) for f in test]
    return float(np.mean([abs(p - c) <= 2 for p, c in zip(preds, c_test)]))


def oracle_rates(train: list[Item], test: list[Item]) -> tuple[float, float]:
    """V2's rate for a logistic head given the TRUE 2D joints (no pixels), and given the TRUE joints plus the TRUE 2D
    ball track. Added after the review: it shows what on these renders fixes the contact frame at all."""
    ct, cs = [it.contact for it in train], [it.contact for it in test]
    joints = _oracle_rate([_joint_feats(it.joints2d) for it in train], ct,  # type: ignore[arg-type]
                          [_joint_feats(it.joints2d) for it in test], cs)  # type: ignore[arg-type]
    if any(it.ball2d is None for it in train + test):
        return joints, float("nan")
    ball = _oracle_rate([_ball_feats(it.joints2d, it.ball2d) for it in train], ct,  # type: ignore[arg-type]
                        [_ball_feats(it.joints2d, it.ball2d) for it in test], cs)  # type: ignore[arg-type]
    return joints, ball


def oracle_row(train: list[Item], test: list[Item]) -> Check:
    rj, rb = oracle_rates(train, test)
    return Check("P5", f"{TAG} ADDED AFTER THE RESULTS WERE SEEN (added after the review, synthview_review.md): "
                       "oracle, what fixes the contact frame on these renders: a logistic head given TRUE 2D data, no "
                       f"pixels, +-{ORACLE_WINDOW} frames, trained on the {len(train)} training clips",
                 f"TRUE 2D joints only: {100 * rj:.1f}% within 2 frames; TRUE joints plus the TRUE 2D ball track: "
                 f"{100 * rb:.1f}% (the same {len(test)} test clips as V2)", "none", "REPORT",
                 details={"joints_rate": rj, "joints_ball_rate": rb})


def _v5_contract(fakes: list[Item], train: list[Item]) -> tuple[bool, str]:
    if len(fakes) < 12:
        return False, f"only {len(fakes)} clips with fake features"
    fit, test = fakes[:-6], fakes[-6:]
    try:
        h1 = ContactHead(HEADS).fit([it.fake for it in fit], [it.contact for it in fit])  # type: ignore[misc]
        h2 = WristHead(HEADS).fit([it.fake for it in fit], [it.contact for it in fit],  # type: ignore[misc]
                                  [it.wrist for it in fit])
        frames = [h1.predict(it.fake) for it in test]  # type: ignore[arg-type]
        pts = [h2.predict(it.fake, it.contact) for it in test]  # type: ignore[arg-type]
    except (HeadError, ContractError, ValueError) as exc:
        return False, f"the fake encoder's features failed in the head code: {exc}"
    n_frames = len(test[0].fake.features)  # type: ignore[union-attr]
    shapes_ok = all(0 <= f < n_frames for f in frames) and all(p.shape == (2,) for p in pts)
    refused = 0
    for head, call in ((h1, lambda: h1.predict(train[0].fs)), (h2, lambda: h2.predict(train[0].fs, 5))):
        try:
            call()
        except HeadError:
            refused += 1
    dims = (test[0].fake.features.shape[1], train[0].fs.features.shape[1])  # type: ignore[union-attr]
    return shapes_ok and refused == 2, (f"fake dims {dims[0]} and STAND-IN dims {dims[1]} both fitted and predicted "
                                        f"({len(fit)} clips to fit, {len(test)} to predict); STAND-IN features fed to "
                                        f"the fake-trained heads refused {refused} of 2 times")


# ---- the court test ----------------------------------------------------------------------------------------

COURT_WHAT = (f"C1 court test: the {STAND_IN} head's contact frame ({PREDICTED}) against the sound's contact_frame "
              f"({MEASURED}) on clean forehand drives of data sessions")
COURT_BAR = "at least 90% within 2 frames, with at least 20 hits compared"


def _int(x: Any) -> int | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return int(v) if np.isfinite(v) and v == int(v) else None


def _fps(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def court_rows(name: str, sessions_dir: Path, raw_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The session's clean forehand drives of its own player, and the session.yaml facts used."""
    import re

    from coach.hits import is_reference_block

    rows = sio.read_hits(name, sessions_dir)
    here = os.path.lexists(sio.check_base(raw_dir, "raw sessions folder") / name)
    info = sio.read_session_yaml(name, raw_dir) if here else {}
    player = str(info.get("player") or "player1")
    hand = str(info.get("hand") or "right")
    trial_block = re.compile(r"T\d{2}", re.IGNORECASE)
    keep = [r for r in rows if str(r.get("player_id")) == player and not is_reference_block(r.get("block"))
            and not trial_block.fullmatch(str(r.get("block")).strip()) and r.get("event") == "drive"
            and r.get("clean") is True]
    return keep, {"player": player, "hand": hand}


@dataclass
class Window:
    """One clean drive's 32-frame window: the sound's contact frame (MEASURED) sits at `place`."""
    session: str
    hit_id: str
    clip: Path
    start: int
    place: int
    fps: float
    left: bool

    @property
    def frames(self) -> list[int]:
        return list(range(self.start, self.start + RenderSettings().n_frames))


FPS_TOLERANCE = 0.05  # added after the review: a hit filmed off the renders' 240 fps by more than 5% is skipped


def unique_names(names: list[str]) -> list[str]:
    """The session names in their first order, each once (a repeated --session would count its hits twice)."""
    return list(dict.fromkeys(names))


def court_windows(names: list[str], sessions_dir: Path, raw_dir: Path) -> tuple[list[Window], list[str], int]:
    """Every usable window of the named data sessions, the reasons the others were skipped, and how many rows."""
    names = unique_names(names)
    for n in names:
        sio.check_session_name(n)
    sio.check_base(sessions_dir)
    sio.check_base(raw_dir, "raw sessions folder")
    render = RenderSettings()
    todo: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for n in names:
        rows, info = court_rows(n, sessions_dir, raw_dir)
        todo += [(n, r, info) for r in rows]
    windows, skipped = [], []
    counts: dict[Path, int] = {}
    for n, row, info in todo:
        hid = str(row.get("hit_id"))
        cf, fps = _int(row.get("contact_frame")), _fps(row.get("fps_real"))
        if cf is None or fps is None:
            skipped.append(f"{hid}: no contact_frame or fps_real")
            continue
        if abs(fps - render.fps) > FPS_TOLERANCE * render.fps:
            skipped.append(f"{hid}: fps_real {fps:g} is more than 5% off the renders' {render.fps:g} fps")
            continue
        start, place = sio.window_start(hid, cf, render.contact_lo, render.contact_hi)
        if start < 0:
            skipped.append(f"{hid}: contact too near the clip's start")
            continue
        path = sio.clip_if_here(n, row.get("clip"), raw_dir)
        if path is None:
            skipped.append(f"{hid}: no clip {row.get('clip')!r} on this machine")
            continue
        if path not in counts:
            counts[path] = sio.clip_frame_count(path)  # exit 2 for a clip that can't be opened or reads 0 frames
        if start + render.n_frames > counts[path]:
            skipped.append(f"{hid}: contact too near the clip's end")
            continue
        windows.append(Window(n, hid, path, start, place, fps, info["hand"] == "left"))
    return windows, skipped, len(todo)


def court_frames(windows: list[Window]) -> Iterator[tuple[int, np.ndarray]]:
    """(index into windows, frames) for every window: one in-order pass per clip (io.read_windows, never a seek),
    frames shrunk to 640x360 and mirrored for a left-hander (the heads learned right-handers)."""
    render = RenderSettings()
    by_clip: dict[Path, list[int]] = {}
    for k, w in enumerate(windows):
        by_clip.setdefault(w.clip, []).append(k)
    for clip, ks in by_clip.items():
        by_start: dict[int, list[int]] = {}
        for k in ks:
            by_start.setdefault(windows[k].start, []).append(k)
        for start, frames in sio.read_windows(clip, list(by_start), render.n_frames, (render.width, render.height)):
            for k in by_start[start]:
                yield k, (frames[:, :, ::-1].copy() if windows[k].left else frames)


C2_WHAT = ("C2 court test with a real encoder ({model}, NOT CHECKED model calls): its head's contact frame "
           f"({PREDICTED}) against the sound's contact_frame ({MEASURED}), the same hits and windows as C1")


def _court_score(gaps: list[tuple[int, float]]) -> tuple[float, float]:
    g = np.array([a for a, _ in gaps])
    return float(np.mean(np.abs(g) <= 2)), float(np.median([abs(a) * b for a, b in gaps]))


def _plain_dir(d: Path) -> None:
    """Refuse a feature folder that is a symlink or resolves anywhere but its own written place."""
    if os.path.lexists(d) and (d.is_symlink() or d.resolve() != d or "trials" in str(d).casefold()):
        raise sio.SynthviewInputError(f"refusing feature folder {d}: a symlink, or it resolves elsewhere")


def _c2_rows(windows: list[Window], train: list[Item], m: int, root: Path) -> list[Check]:
    """One C2 row per real encoder with features in the package's own folder, else one NOT RUN row."""
    from synthview.run_encoder import MODELS

    feats = sio.own_folder(root) / "features"
    _plain_dir(sio.own_folder(root))
    _plain_dir(feats)
    rows = []
    for model in sorted(MODELS):
        synth, court = feats / model / "synthetic", feats / model / "court"
        for d in (feats / model, synth, court):
            _plain_dir(d)
        if not (os.path.lexists(synth) or os.path.lexists(court)):
            continue
        what = C2_WHAT.format(model=model)
        have = [it for it in train if os.path.lexists(synth / f"{it.seed}.npy")]
        if len(have) < len(train):
            rows.append(Check("C2", what, f"0 of {m} hits compared: {len(have)} of {len(train)} MOCK training clips "
                              f"have {model} features in {synth}", COURT_BAR, "NOT RUN"))
            continue
        t1 = ContactHead(HEADS).fit([sio.read_features(synth, str(it.seed), root) for it in train],
                                    [it.contact for it in train])
        gaps, off = [], 0
        for w in windows:
            folder = court / w.session
            _plain_dir(folder)
            if not os.path.lexists(folder / f"{w.hit_id}.npy"):
                continue
            fs = sio.read_features(folder, w.hit_id, root)
            if list(fs.meta.get("frames", [])) != w.frames:
                off += 1  # written for another window: never compared
                continue
            gaps.append((t1.predict(fs) - w.place, 1000.0 / w.fps))
        if len(gaps) < MIN_COURT_HITS:
            rows.append(Check("C2", what, f"{len(gaps)} of {m} hits compared (fewer than {MIN_COURT_HITS}); "
                              f"{off} feature files for another window", COURT_BAR, "NOT RUN"))
            continue
        share, med = _court_score(gaps)
        rows.append(Check("C2", what, f"{len(gaps)} of {m} hits compared: {100 * share:.1f}% within 2 frames; median "
                          f"absolute gap {med:.1f} ms", COURT_BAR, "PASS" if share >= 0.90 else "FAIL",
                          details={"model": model, "share": share, "median_abs_gap_ms": med, "compared": len(gaps),
                                   "of": m}))
    if not rows:
        rows.append(Check("C2", "C2 court test with a real encoder's features", f"no real encoder features in {feats}",
                          COURT_BAR, "NOT RUN"))
    return rows


class CourtStopped(Exception):
    """C2 failed on its input after C1 had finished; carries C1's rows so they are printed, not dropped."""

    def __init__(self, rows: list[Check], cause: Exception) -> None:
        super().__init__(str(cause))
        self.rows, self.cause = rows, cause


def real(sessions: list[str] | None, sessions_dir: Path, raw_dir: Path, log: Callable[[str], None],
         counts: dict[str, int], n_train: int = PLAN.n_train, root: Path = sio.REPO_ROOT) -> list[Check]:
    names = unique_names(sessions) if sessions else sio.data_sessions(sessions_dir)
    for n in names:
        sio.check_session_name(n)
    if not names:
        return [Check("C1", COURT_WHAT, "0 of 0 hits compared: no data session with a hit table in "
                      f"{sessions_dir}", COURT_BAR, "NOT RUN")]
    windows, skipped, m = court_windows(names, sessions_dir, raw_dir)
    counts["of"] = m
    if not m:
        return [Check("C1", COURT_WHAT, f"0 of 0 hits compared: no clean forehand drive in {', '.join(names)}",
                      COURT_BAR, "NOT RUN")]
    render = RenderSettings()
    # every window is read and encoded before any training, so a damaged clip stops the run early
    encoded = {k: standin_encode(frames, windows[k].frames) for k, frames in court_frames(windows)}
    ready = [(w, encoded[k]) for k, w in enumerate(windows)]
    if len(ready) < MIN_COURT_HITS:
        return [Check("C1", COURT_WHAT, f"{len(ready)} of {m} hits compared (fewer than {MIN_COURT_HITS}); skipped: "
                      f"{'; '.join(skipped[:3]) or 'none'}", COURT_BAR, "NOT RUN")]
    log(f"  training the {STAND_IN} T1 head on seed set 0's first {n_train} MOCK training clips")
    train = group(seeds(0).groups["train"][:n_train], TRAIN, render, log, "training")
    t1, _ = fit_heads(train)
    gaps = [(t1.predict(fs) - w.place, 1000.0 / w.fps) for w, fs in ready]
    mids = [(render.contact_lo + render.contact_hi) // 2 - w.place for w, _ in ready]
    counts["compared"] = len(gaps)
    share, med = _court_score(gaps)
    out = [Check("C1", COURT_WHAT, f"{len(gaps)} of {m} hits compared: {100 * share:.1f}% within 2 frames; median "
                 f"absolute gap {med:.1f} ms", COURT_BAR, "PASS" if share >= 0.90 else "FAIL",
                 details={"share": share, "median_abs_gap_ms": med, "compared": len(gaps), "of": m})]
    out.append(Check("C1r", "the same hits, always guessing the window's middle frame (what C1 must beat to mean "
                     "anything)", f"{100 * np.mean(np.abs(np.array(mids)) <= 2):.1f}% within 2 frames", "none",
                     "REPORT"))
    try:
        return out + _c2_rows(windows, train, m, root)
    except (sio.SynthviewInputError, ContractError, HeadError, ValueError, OSError, KeyError, TypeError,
            IndexError) as exc:
        raise CourtStopped(out, exc) from exc


# ---- the command ---------------------------------------------------------------------------------------------

class _ArgError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """argparse that hands its errors back to main, so --real can still print its "N of M" line."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _ArgError(message)


def main(argv: list[str] | None = None) -> int:
    cv2.setNumThreads(1)
    ap = _Parser(description="Check synthview's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="V1 to V5 on MOCK renders")
    mode.add_argument("--real", action="store_true", help="the court test C1 on data sessions")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the registered run; 1 and up re-draw")
    ap.add_argument("--smoke", action="store_true", help="--synthetic: a tiny run that prints SMOKE only")
    ap.add_argument("--session", action="append", default=None, help="--real: a data session (repeatable)")
    ap.add_argument("--sessions-dir", default=None, help="--real: processed sessions folder (default the repo's)")
    ap.add_argument("--raw-dir", default=None, help="--real: raw sessions folder (default the repo's)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help="also write the table as JSON (default folder data/processed/frontier/synthview/)")
    try:
        args = ap.parse_args(argv)
    except _ArgError as exc:
        ap.print_usage(sys.stderr)
        print(f"input error: {exc}")
        if "--real" in (sys.argv[1:] if argv is None else argv):
            print("0 of 0 hits compared; exit 2 (input error)")
        return 2
    t0 = time.perf_counter()
    counts = {"compared": 0, "of": 0}
    out_path: Path | None = None
    try:
        if args.json is not None:
            stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
            kind = f"synthetic_set{args.seed_set}" + ("_smoke" if args.smoke else "") if args.synthetic else "real"
            out_path = sio.check_out_path(args.json or (sio.OWN / f"{kind}_{stamp}.json"))
    except sio.SynthviewInputError as exc:
        print(f"input error: {exc}")
        if args.real:
            print("0 of 0 hits compared; exit 2 (input error)")
        return 2
    log = print
    if args.synthetic:
        plan = SMOKE_PLAN if args.smoke else PLAN
        print(f"synthview validate --synthetic, seed set {args.seed_set}{' (SMOKE: no verdict)' if args.smoke else ''}"
              f". Every number below is {MOCK}, from the {STAND_IN} encoder: it says nothing about a real encoder's "
              "accuracy. Report only.")
        print("Render settings and look ranges (each with its source; ASSUMED where nothing in the repo measures it):")
        for line in describe():
            print("  S  " + line)
        print(f"Motion blur: {SUB_PER_EXPOSURE:.0f} moments drawn per second of exposure (at least 2), averaged")
        print(f"{STAND_IN} encoder: frames shrunk to {WORK[0]}x{WORK[1]}, {GRID[1]} x {GRID[0]} cells, {CHANNELS} "
              "channels per cell")
        print(f"Head settings (chosen on development seeds 900000 to 900199 by devtune.py): {asdict(HEADS)}")
        print(f"Clip counts: {asdict(plan)}")
        print(MARGINAL_RULE)
        try:
            checks = synthetic(plan, args.seed_set, args.smoke, log)
        except ValueError as exc:
            print(f"input error: {exc}")
            return 2
        code = exit_code(checks, args.smoke)
    else:
        sdir = Path(args.sessions_dir) if args.sessions_dir else sio.PROCESSED_SESSIONS
        rdir = Path(args.raw_dir) if args.raw_dir else sio.RAW_SESSIONS
        print(f"synthview validate --real: C1, the pre-registered court test. Contact frames from the {STAND_IN} head "
              f"are {PREDICTED}; the sound's contact_frame is {MEASURED}. Report only.")
        try:
            sio.check_base(sdir)
            sio.check_base(rdir, "raw sessions folder")
            if args.sessions_dir and not sdir.is_dir():
                raise sio.SynthviewInputError(f"no sessions folder at {sdir}")
            checks = real(args.session, sdir, rdir, log, counts)
        except CourtStopped as exc:  # C1 finished, then reading a real encoder's features failed
            for c in exc.rows:
                print(c.line())
            print(f"input error in C2: {type(exc.cause).__name__}: {exc.cause}")
            print(f"{counts['compared']} of {counts['of']} hits compared; exit 2 (input error; the C1 rows above "
                  "finished, C2 stopped)")
            return 2
        except (sio.SynthviewInputError, ContractError, HeadError, ValueError, OSError, KeyError, TypeError,
                IndexError, cv2.error) as exc:
            print(f"input error: {type(exc).__name__}: {exc}")
            print(f"{counts['compared']} of {counts['of']} hits compared; exit 2 (input error)")
            return 2
        code = 3 if checks[0].result == "NOT RUN" else (1 if any(c.result == "FAIL" for c in checks) else 0)
    for c in checks:
        print(c.line())
    n = {r: sum(c.result == r for c in checks) for r in ("PASS", "FAIL", "REPORT", "NOT RUN", "SMOKE")}
    marg = [c.id for c in checks if c.marginal]
    failed = [c.id for c in checks if c.result == "FAIL"]
    runtime = time.perf_counter() - t0
    summary = (f"{n['PASS']} PASS ({len(marg)} MARGINAL{': ' + ', '.join(marg) if marg else ''}), {n['FAIL']} FAIL"
               f"{' (' + ', '.join(failed) + ')' if failed else ''}, {n['REPORT']} REPORT, {n['NOT RUN']} NOT RUN"
               + (f", {n['SMOKE']} SMOKE" if n["SMOKE"] else "") + f" in {runtime:.0f} s; exit {code}")
    if args.real:
        summary = f"{counts['compared']} of {counts['of']} hits compared; " + summary
    print(summary)
    if out_path is not None:
        rows = []
        for c in checks:
            d = asdict(c)
            if c.result == "NOT RUN":
                d["details"] = {}
            rows.append(d)
        label = f"{MOCK} ({STAND_IN})" if args.synthetic else f"{PREDICTED} vs {MEASURED}"
        try:
            sio.write_json_new(out_path, {"report_only": REPORT_ONLY, "label": label, "mode":
                                          "synthetic" if args.synthetic else "real", "seed_set": args.seed_set,
                                          "smoke": bool(args.smoke), "exit_code": code, "summary": summary,
                                          "checks": rows, "heads": asdict(HEADS)})
        except sio.SynthviewInputError as exc:
            print(f"input error: {exc}; the table was not written")
            return 2
        print(f"table written to {out_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
