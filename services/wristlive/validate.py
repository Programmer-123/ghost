"""Check wristlive's bars L1 to L6 on MOCK streams, or run the finder and predictor on real sessions. Owner: aryan.

    python -m wristlive.validate --synthetic [--seed-set N] [--json [PATH]]
    python -m wristlive.validate --real [--session NAME ...] [--sessions-dir DIR] [--raw-dir DIR] [--json [PATH]]

One line per check: id, what it checks, the value, the bar, and PASS, MARGINAL (a pass within 10% of its bar),
FAIL, REPORT, NOT RUN or SMOKE. --synthetic exits 1 if any check fails. Every number it prints is MOCK, and every
planted size it rests on is marked ASSUMED. --real has no pass bar (the spec makes it report only, PREDICTED):
it exits 0 when at least one hit was compared, 3 (NOT RUN) when none was, and 2 when an input could not be read.
The plan (plan.py) was committed before the first validate run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wristlive import finder as fd
from wristlive import golden, modelfile, quant, stream, worlds
from wristlive import io as lio
from wristlive import plan as pl
from wristlive.plan import Plan
from wristnet.predictor import WristModel
from wristnet.windows import CONTACT_INDEX, G, N_SAMPLES, POST_S, PRE_S, RATE_HZ, cut

LABEL = "MOCK"
F32 = np.float32
SERVICES = Path(__file__).resolve().parents[1]
REACH_BEFORE_S = PRE_S + 1.0 / RATE_HZ  # added after the review: a window reaches 0.5 s back (one sample margin)
REACH_AFTER_S = POST_S + 1.0 / RATE_HZ  # and 0.2 s on, so a fire or a hit whose window touches a gap is left out
JITTER_MS = 2.5  # L3d, added after the first set 0 results were seen: about the finder's 95th percentile error


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, MARGINAL, FAIL, REPORT, NOT RUN or SMOKE
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        """One line of at most 120 characters, or two when the value is long: the check, then its value."""
        one = f"{self.id:<5} {self.what:<60} {self.value:>28}  {self.bar:>14}  {self.result}"
        if len(one) <= 120:
            return one
        return f"{self.id:<5} {self.what}\n{'':<6}{self.value}  [bar {self.bar or 'none'}]  {self.result}"


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _fire_time(t: np.ndarray, f: fd.Fire) -> float:
    """A fire's contact on the recording's clock: its position in samples, read through the time grid."""
    return float(np.interp(f.contact_ms / 10.0, np.arange(t.size), t))


def _camera_rows(t: np.ndarray, rows32: np.ndarray, t_contact: float) -> tuple[np.ndarray, np.float32] | None:
    """The 72 float32 rows and fraction for a window at t_contact on an even grid, through a ring buffer."""
    pos = (t_contact - t[0]) * worlds.RATE_HZ
    i0 = int(np.floor(pos))
    frac = F32(pos - i0)
    if frac >= F32(1.0):
        i0, frac = i0 + 1, F32(0.0)
    first, count = stream.contact_rows(i0)
    if first - 10 < 0 or first + count > rows32.shape[0]:
        return None
    buf = stream.RingBuffer()
    buf.count = first - 10  # the samples before this stretch do not reach the window, so they are not fed
    for n in range(first - 10, first + count):  # as the watch fills its buffer, sample by sample
        buf.push(rows32[n])
    return buf.rows(first, count), frac


def _fire_rows(rows32: np.ndarray, f: fd.Fire) -> tuple[np.ndarray, np.float32] | None:
    first, count = stream.contact_rows(f.index)
    if first < 0 or first + count > rows32.shape[0]:
        return None
    return rows32[first:first + count], f.fraction


@dataclass
class StreamRun:
    stream: worlds.Stream
    fires: list[fd.Fire]
    match: fd.Match


def _run_finder(s: worlds.Stream) -> StreamRun:
    fires = fd.find(s.gyro, s.acc_g)
    ft = np.array([_fire_time(s.t, f) for f in fires])
    return StreamRun(stream=s, fires=fires, match=fd.match(ft, np.array([e.t_s for e in s.hits]), pl.TOLERANCE_MS))


def _false_by_kind(run: StreamRun) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in run.match.spare:
        t = _fire_time(run.stream.t, run.fires[i])
        near = min(run.stream.events, key=lambda e: abs(e.t_s - t))
        k = near.kind if abs(near.t_s - t) < worlds.SLOT_S / 2 else "quiet"
        out[k] = out.get(k, 0) + 1
    return out


@dataclass
class PairRun:
    """One train stream and one test stream: the model, and what it predicts on the test hits."""

    doc: dict[str, Any]
    m32: modelfile.Model32
    y: np.ndarray  # test targets (planted wall height)
    p64_cam: np.ndarray  # wristnet's float64 batch at camera timing, every test hit
    found: list[int]  # test hits the finder found
    p32_fin: np.ndarray  # float32 streaming at finder timing, found hits
    p64_fin: np.ndarray  # float64 batch at finder timing, found hits
    p64_jit: np.ndarray  # float64 batch at camera timing plus a random +-2.5 ms, found hits (added after results)
    p64_shuf: np.ndarray  # float64 batch at camera timing plus the finder's errors shuffled (added after results)
    err_ms: np.ndarray  # the finder's timing error for each found hit (added after results)
    counts_cam: np.ndarray  # float32 counts at camera timing, every test hit (for the int8 report)
    l1: list[tuple[float, float, int]]  # (p32 streaming at camera timing, p64 batch, features that differ)
    l1_windows: np.ndarray  # the float32 windows of L1
    hs: dict[str, np.ndarray]  # hand speed: y, p64_cam (found), p32_fin (found)


def _features_differ(m32: modelfile.Model32, model: WristModel, win32: np.ndarray, win64: np.ndarray) -> int:
    c32 = stream.counts(m32, win32[None])[0]
    c64 = np.rint(model.features(win64[None])[0] * stream.lengths(m32)).astype(np.int64)
    return int((c32 != c64).sum())


def _pair(train: StreamRun, test: StreamRun, plan: Plan, l1_quota: int) -> PairRun:
    s_tr, s_te = train.stream, test.stream
    X_tr = np.stack([s_tr.window(e, e.t_s).data for e in s_tr.hits])
    y_tr = worlds.planted_wall(s_tr, plan.l3_share, np.random.default_rng([s_tr.seed, 21]))
    model = WristModel.fit(X_tr, y_tr, s_tr.groups, target=plan.l3_target, num_features=plan.num_features)
    doc = json.loads(json.dumps(modelfile.export(model, fd.rule(), label=LABEL)))
    m32 = modelfile.load(doc)
    y = worlds.planted_wall(s_te, plan.l3_share, np.random.default_rng([s_te.seed, 21]))
    X_cam = np.stack([s_te.window(e, e.t_s).data for e in s_te.hits])
    p64_cam = model.predict(X_cam)
    rows32 = np.hstack([s_te.gyro, s_te.acc_g]).astype(F32)
    cam_wins, l1 = [], []
    l1_wins = []
    for h, e in enumerate(s_te.hits):
        got = _camera_rows(s_te.t, rows32, e.t_s)
        if got is None:
            raise worlds.WorldError("a camera-timed window ran off the MOCK stream")
        win = stream.window(*got)
        cam_wins.append(win)
        if len(l1) < l1_quota:
            l1_wins.append(win)
            l1.append((0.0, float(p64_cam[h]), _features_differ(m32, model, win, X_cam[h])))
    counts_cam = stream.counts(m32, np.stack(cam_wins))
    if l1:
        p32_l1 = stream.predict_from_counts(m32, counts_cam[:len(l1)])
        l1 = [(float(p32_l1[i]), b, c) for i, (_, b, c) in enumerate(l1)]
    found, fin_wins, fin64 = [], [], []
    matched = _matched_fires(test)
    for h in sorted(matched):
        f = matched[h]
        got = _fire_rows(rows32, f)
        if got is None:
            continue
        found.append(h)
        fin_wins.append(stream.window(*got))
        fin64.append(s_te.window(s_te.hits[h], _fire_time(s_te.t, f)).data)
    p32_fin = stream.predict(m32, np.stack(fin_wins)) if fin_wins else np.zeros(0, F32)
    p64_fin = model.predict(np.stack(fin64)) if fin64 else np.zeros(0)
    jit = np.random.default_rng([s_te.seed, 31]).uniform(-JITTER_MS, JITTER_MS, len(found)) / 1000.0
    p64_jit = model.predict(np.stack([s_te.window(s_te.hits[h], s_te.hits[h].t_s + d).data
                                      for h, d in zip(found, jit)])) if found else np.zeros(0)
    errs = dict(test.match.found)
    err_ms = np.array([errs[h] for h in found], dtype=float)
    shuf = np.random.default_rng([s_te.seed, 32]).permutation(err_ms) / 1000.0
    p64_shuf = model.predict(np.stack([s_te.window(s_te.hits[h], s_te.hits[h].t_s + d).data
                                       for h, d in zip(found, shuf)])) if found else np.zeros(0)
    hs_y = s_tr.target("hand_speed_mps")
    hs_model = WristModel.fit(X_tr, hs_y, s_tr.groups, target=plan.l3_report_target, num_features=plan.num_features)
    hs_doc = json.loads(json.dumps(modelfile.export(hs_model, label=LABEL)))
    hs_m32 = modelfile.load(hs_doc)
    hs = {"y": s_te.target("hand_speed_mps")[found], "cam": hs_model.predict(X_cam[found]) if found else np.zeros(0),
          "fin": stream.predict(hs_m32, np.stack(fin_wins)) if fin_wins else np.zeros(0)}
    return PairRun(doc=doc, m32=m32, y=y, p64_cam=p64_cam, found=found, p32_fin=p32_fin, p64_fin=p64_fin,
                   p64_jit=p64_jit, p64_shuf=p64_shuf, err_ms=err_ms, counts_cam=counts_cam, l1=l1,
                   l1_windows=np.stack(l1_wins) if l1_wins else np.zeros((0, 6, 71)),
                   hs=hs)


def _matched_fires(run: StreamRun) -> dict[int, fd.Fire]:
    """Hit index -> its fire, from the match (the fire whose time is the hit's time plus its error)."""
    ft = np.array([_fire_time(run.stream.t, f) for f in run.fires])
    spare = np.zeros(ft.size, dtype=bool)
    spare[run.match.spare] = True
    out = {}
    for h, err in run.match.found:
        gap = np.abs(ft - (run.stream.hits[h].t_s + err / 1000.0))
        gap[spare] = np.inf
        out[h] = run.fires[int(np.argmin(gap))]
    return out


def _block_bootstrap(y: np.ndarray, cam: np.ndarray, fin: np.ndarray, blocks: np.ndarray, rng: np.random.Generator,
                     draws: int = 2000) -> tuple[float, float, float, int]:
    """Added after the review: L3's relative drop over test blocks drawn with replacement (a block is one test
    stream's block of hits, so hits that share a block stay together). 2.5% and 97.5% points, and the share of
    draws whose drop is over L3's bar."""
    names = np.unique(blocks)
    idx = [np.flatnonzero(blocks == b) for b in names]
    ds = []
    for _ in range(draws):
        pick = np.concatenate([idx[k] for k in rng.integers(0, names.size, names.size)])
        rc = _r2(y[pick], cam[pick])
        ds.append((rc - _r2(y[pick], fin[pick])) / rc if rc > 0 else np.nan)
    d = np.array(ds)
    return (float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975)), float(np.nanmean(d > pl.L3_MAX_DROP)),
            int(names.size))


def _gate_maxima(runs: list[StreamRun]) -> dict[str, tuple[float, float]]:
    """Added after the review: the largest turn rate and sharpness inside each kind of planted non-hit, against
    the finder's gates (what makes L2b hold by construction)."""
    reach = {"walk": None, "pickup": 1.0, "practice": 1.0}
    out = {k: (0.0, 0.0) for k in reach}
    for r in runs:
        s = r.stream
        turn = np.sqrt(fd.turn(s.gyro.astype(F32)).astype(float))
        sharp = np.sqrt(fd.sharpness(s.acc_g.astype(F32)).astype(float))
        for e in s.non_hits:
            half = reach[e.kind] if reach[e.kind] is not None else s.world.walk_s / 2.0 + 0.5
            sel = (s.t >= e.t_s - half) & (s.t <= e.t_s + half)
            if sel.any():
                a, b = out[e.kind]
                out[e.kind] = (max(a, float(turn[sel].max())), max(b, float(sharp[sel].max())))
    return out


def _sync_definition(runs: list[StreamRun]) -> dict[str, Any]:
    """Added after the review: how a court session's contact would be defined. sync times each watch knock at the
    half-height crossing of its rise (sync/watch.py), and the hit table's contact on the watch clock is the camera's
    contact carried through a robust clock line fitted to those knock times (sync/clocks.py: median intercept), so it
    sits about the median knock-time offset away from true contact. On MOCK streams: that offset; the finder against
    true contact plus the offset (the line, the camera's own timing error left out), raw and with the median error
    removed; and the finder against each knock's own sync time (no line), raw and with the median removed."""
    from sync.watch import watch_events
    from wrist.load import Recording

    off, fe = [], []
    for r in runs:
        s = r.stream
        rec = Recording(t=s.t, acc=s.acc_g * G, gyro=s.gyro, quat=None, rate_hz=worlds.RATE_HZ, orientation="none",
                        mock=True, source="MOCK stream", device="watch")
        ev = np.array([e.t for e in watch_events(rec, kinds=("swing",))])
        ft = np.array([_fire_time(s.t, f) for f in r.fires])
        for h in s.hits:
            if not ev.size or not ft.size:
                continue
            i, j = int(np.argmin(np.abs(ev - h.t_s))), int(np.argmin(np.abs(ft - h.t_s)))
            if abs(ev[i] - h.t_s) <= pl.TOLERANCE_MS / 1000.0 and abs(ft[j] - h.t_s) <= pl.TOLERANCE_MS / 1000.0:
                off.append(1000.0 * (ev[i] - h.t_s))
                fe.append(1000.0 * (ft[j] - h.t_s))
    o, f = np.array(off), np.array(fe)
    c = float(np.median(o)) if o.size else float("nan")
    line = _offset_shares(f - c)
    knock = _offset_shares(f - o)
    return {"hits": int(o.size), "offset_ms": c, "offset_sd_ms": float(o.std()) if o.size else float("nan"),
            "line_raw": line[0], "line_corrected": line[1], "knock_raw": knock[0], "knock_corrected": knock[1],
            "finder_minus_knock_median_ms": knock[2]}


def _verdict(result: str, smoke: bool) -> str:
    return "SMOKE" if smoke and result in ("PASS", "MARGINAL", "FAIL") else result


def synthetic_checks(plan: Plan, smoke: bool = False, log: Callable[[str], None] = print) -> list[Check]:
    checks: list[Check] = []
    v = lambda r: _verdict(r, smoke)  # noqa: E731
    main_world = replace(worlds.MAIN, hits_per_block=plan.hits_per_block)
    soft_world = replace(worlds.SOFT, hits_per_block=plan.hits_per_block)
    t0 = time.perf_counter()
    runs = [_run_finder(worlds.simulate_stream(seed, main_world)) for seed in plan.streams]
    log(f"  {len(runs)} MOCK streams simulated and searched in {time.perf_counter() - t0:.0f} s")

    # ---- L2: the contact finder --------------------------------------------------------------------------------
    n_hits = sum(len(r.stream.hits) for r in runs)
    errs = np.concatenate([r.match.errors_ms() for r in runs]) if n_hits else np.zeros(0)
    within = int((np.abs(errs) <= pl.L2_WITHIN_MS).sum())
    share = within / n_hits
    non = sum(len(r.stream.non_hits) for r in runs)
    false = sum(len(r.match.spare) for r in runs)
    kinds: dict[str, int] = {}
    for r in runs:
        for k, c in _false_by_kind(r).items():
            kinds[k] = kinds.get(k, 0) + c
    per_kind = {k: sum(1 for r in runs for e in r.stream.non_hits if e.kind == k) for k in ("practice", "walk",
                                                                                         "pickup")}
    rate = false / non if non else float("nan")
    checks.append(Check("L2", "finder within 10 ms of true contact (MOCK; by construction, its template is the planted "
                        "knock, A1)",
                        f"{share:.2%} ({within} of {n_hits})", ">= 95%", v(pl.at_least(share, pl.L2_SHARE)),
                        {"within": within, "hits": n_hits, "found": int(errs.size)}))
    wm = runs[0].stream.world if runs else worlds.MAIN
    checks.append(Check("L2b", f"  false fires per non-hit; by construction: walk, pick-up turns about "
                        f"{wm.walk_gyro_rad_s[1]:g}, {wm.pickup_gyro_rad_s[1]:g} < {fd.TURN_RAD_S:g} rad/s gate, "
                        "practice: no knock",
                        f"{false} in {non} ({rate:.3f})", "<= 0.010", v(pl.at_most(rate, pl.L2_FALSE_RATE)),
                        {"false_fires": false, "non_hits": non, "by_nearest_event": kinds, "planted": per_kind}))
    checks.append(Check("L2c", "  hits found at all (within 100 ms); timing error median, 95th pct of |error|",
                        f"{errs.size} of {n_hits}; {np.median(errs):+.2f}, {np.quantile(np.abs(errs), .95):.2f} ms"
                        if errs.size else f"0 of {n_hits}", "", "REPORT"))
    checks.append(Check("L2d", "  false fires by nearest event: practice / walk / pickup / hit / quiet",
                        " / ".join(str(kinds.get(k, 0)) for k in ("practice", "walk", "pickup", "hit", "quiet")),
                        "", "REPORT", {"planted": per_kind}))
    gm = _gate_maxima(runs)
    checks.append(Check("L2e", f"  added after the review: largest turn (rad/s), sharpness (g) in walks / pick-ups / "
                        f"practice; gates {fd.TURN_RAD_S:g}, {fd.SHARP_G:g}",
                        " / ".join(f"{gm[k][0]:.2f}, {gm[k][1]:.2f}" for k in ("walk", "pickup", "practice")), "",
                        "REPORT", {k: {"turn_rad_s": a, "sharp_g": b} for k, (a, b) in gm.items()}))
    sd = _sync_definition(runs)
    checks.append(Check("L2s", "  added after the review: sync knock time - contact, median; finder within 10 ms of "
                        "contact + it, raw; less median",
                        f"{sd['offset_ms']:+.1f} ms; {sd['line_raw']:.1%}, {sd['line_corrected']:.1%} ({sd['hits']} "
                        "hits)" if sd["hits"] else "no sync knock matched", "", "REPORT", sd))
    checks.append(Check("L2t", "  added after the review: finder within 10 ms of each knock's sync time, raw; less "
                        "median; knock time sd",
                        f"{sd['knock_raw']:.1%}, {sd['knock_corrected']:.1%}; sd {sd['offset_sd_ms']:.1f} ms"
                        if sd["hits"] else "no sync knock matched", "", "REPORT"))

    # ---- the pairs: L1, L3, L5, int8 ---------------------------------------------------------------------------
    t1 = time.perf_counter()
    pairs: list[PairRun] = []
    quota = plan.l1_windows // plan.pairs
    for i in range(plan.pairs):
        pairs.append(_pair(runs[2 * i], runs[2 * i + 1], plan, quota + (1 if i < plan.l1_windows % plan.pairs else 0)))
    log(f"  {len(pairs)} train/test pairs fitted and scored in {time.perf_counter() - t1:.0f} s")
    l1 = np.array([x for p in pairs for x in p.l1])
    rel = np.abs(l1[:, 0] - l1[:, 1]) / np.abs(l1[:, 1])
    med, worst = float(np.median(rel)), float(rel.max())
    l1_res = pl.at_most(med, pl.L1_MEDIAN_REL)
    worst_res = pl.at_most(worst, pl.L1_MAX_REL)
    order = ["FAIL", "MARGINAL", "PASS"]
    l1_all = min(l1_res, worst_res, key=order.index)
    checks.append(Check("L1", f"float32 streaming = wristnet float64 batch, {len(rel)} MOCK windows (relative)",
                        f"median {med:.1e}, worst {worst:.1e}", "<= 1e-4, 1e-3", v(l1_all),
                        {"median": med, "worst": worst, "windows": int(len(rel))}))
    flips = l1[:, 2]
    checks.append(Check("L1f", "  windows where a float32 output crossed a bias (a feature moved by 1/n)",
                        f"{int((flips > 0).sum())} of {len(flips)}; most {int(flips.max())} features", "",
                        "REPORT"))
    checks.append(Check("L1n", "  the reference it is checked against is wristnet's own code (not this package)",
                        "wristnet.predictor", "", "REPORT"))
    y = np.concatenate([p.y[p.found] for p in pairs])
    cam = np.concatenate([p.p64_cam[p.found] for p in pairs])
    fin = np.concatenate([p.p32_fin for p in pairs])
    fin64 = np.concatenate([p.p64_fin for p in pairs])
    r2c, r2f, r2f64 = _r2(y, cam), _r2(y, fin), _r2(y, fin64)
    drop = (r2c - r2f) / r2c if r2c > 0 else float("nan")
    l3 = pl.at_most(drop, pl.L3_MAX_DROP) if r2c > 0 else "FAIL"
    l3_value = f"{drop:+.1%} ({r2c:+.3f} to {r2f:+.3f})" if r2c > 0 else \
        f"undefined: camera R2 {r2c:+.3f} <= 0"
    checks.append(Check("L3", "held-out R2 drop, on-watch path vs camera timing (planted link ASSUMED)", l3_value,
                        "<= 20%", v(l3),
                        {"r2_camera": r2c, "r2_finder": r2f, "hits": int(y.size), "target": plan.l3_target}))
    tested = sum(len(p.y) for p in pairs)
    checks.append(Check("L3n", "  test hits scored (found by the finder) of all test hits; planted share (ASSUMED)",
                        f"{y.size} of {tested}; {plan.l3_share:.2f}", "", "REPORT"))
    checks.append(Check("L3c", "  the same hits, finder timing but wristnet's float64 batch: R2",
                        f"{r2f64:+.3f} (drop {(r2c - r2f64) / r2c:+.1%})" if r2c > 0 else f"{r2f64:+.3f}", "",
                        "REPORT"))
    tau = np.array([r.stream.hits[h].truth["tau_ms"] for r in runs for h, _ in r.match.found])
    err = np.concatenate([r.match.errors_ms() for r in runs])
    r_tau = float(np.corrcoef(err, tau)[0, 1]) if err.size > 2 else float("nan")
    slope = float(np.polyfit(tau, err, 1)[0]) if err.size > 2 else float("nan")
    checks.append(Check("L3e", "  added after results: finder error against planted roll timing: r; ms per ms",
                        f"{r_tau:+.2f}; {slope:+.3f}", "", "REPORT"))
    jit = np.concatenate([p.p64_jit for p in pairs])
    r2j = _r2(y, jit)
    checks.append(Check("L3d", "  added after results: camera timing + random +-2.5 ms, float64 batch: R2",
                        f"{r2j:+.3f} (drop {(r2c - r2j) / r2c:+.1%})" if r2c > 0 else f"{r2j:+.3f}", "",
                        "REPORT"))
    shf = np.concatenate([p.p64_shuf for p in pairs])
    r2s = _r2(y, shf)
    checks.append(Check("L3f", "  added after results: camera timing + the finder's own errors shuffled, float64: R2",
                        f"{r2s:+.3f} (drop {(r2c - r2s) / r2c:+.1%})" if r2c > 0 else f"{r2s:+.3f}", "",
                        "REPORT"))
    ok = np.abs(np.concatenate([p.err_ms for p in pairs])) <= 10.0
    r2c_ok, r2f_ok = _r2(y[ok], cam[ok]), _r2(y[ok], fin64[ok])
    checks.append(Check("L3g", "  added after results: only hits the finder timed within 10 ms: R2 camera, finder",
                        f"{r2c_ok:+.3f}, {r2f_ok:+.3f} ({int(ok.sum())} of {ok.size} hits)", "", "REPORT"))
    blocks = np.concatenate([[f"{i}-{b}" for b in runs[2 * i + 1].stream.groups[p.found]]
                             for i, p in enumerate(pairs)])
    lo, hi, over, n_blocks = _block_bootstrap(y, cam, fin, blocks, np.random.default_rng([plan.streams[0], 41]))
    checks.append(Check("L3i", f"  added after the review: L3 drop, block-bootstrap 95% interval ({n_blocks} blocks, "
                        "2000 draws); draws over 20%",
                        f"{lo:+.1%} to {hi:+.1%}; {over:.0%}" if r2c > 0 else "undefined", "", "REPORT",
                        {"low": lo, "high": hi, "share_over_bar": over, "blocks": n_blocks}))
    hy = np.concatenate([p.hs["y"] for p in pairs])
    hc = np.concatenate([p.hs["cam"] for p in pairs])
    hf = np.concatenate([p.hs["fin"] for p in pairs])
    h_c, h_f = _r2(hy, hc), _r2(hy, hf)
    checks.append(Check("L3b", "  camera hand speed (wristnet's W9 link, simulator-made): R2 camera, finder",
                        f"{h_c:+.3f}, {h_f:+.3f} (drop {(h_c - h_f) / h_c:+.1%})", "", "REPORT"))

    # ---- L4: budgets ----------------------------------------------------------------------------------------------
    m32 = pairs[0].m32
    bud = stream.budget(m32, fd.rule_bytes())
    weights = bud.weight_bytes + bud.finder_bytes
    l4 = min(pl.at_most(weights, pl.BUDGET_WEIGHT_BYTES), pl.at_most(bud.macs, pl.BUDGET_MACS), key=order.index)
    checks.append(Check("L4", "weights (model + finder tables) and multiply-adds per prediction (budgets ASSUMED)",
                        f"{weights:,} B; {bud.macs:,}", "<= 262,144; 2e6", v(l4), asdict(bud)))
    checks.append(Check("L4a", "  multiply-adds: window / channel sums / convolution / ridge",
                        f"{bud.window_macs:,} / {bud.channel_adds:,} / {bud.conv_macs:,} / {bud.ridge_macs:,}", "",
                        "REPORT"))
    checks.append(Check("L4b", "  not multiply-adds: comparisons / divisions / subtractions; all operations",
                        f"{bud.comparisons:,} / {bud.divisions:,} / {bud.subtractions:,}; {bud.all_ops:,}", "",
                        "REPORT"))
    checks.append(Check("L4c", "  bytes: model weights / finder tables / ring buffer / scratch while predicting",
                        f"{bud.weight_bytes:,} / {bud.finder_bytes:,} / {bud.buffer_bytes:,} / {bud.scratch_bytes:,}",
                        "", "REPORT"))

    # ---- L5: the model file round trip ------------------------------------------------------------------------------
    doc = pairs[0].doc
    text = json.dumps(doc)
    again = modelfile.load(json.loads(text))
    direct = modelfile.load(modelfile.export(modelfile.to_wristnet(doc), fd.rule(), label=LABEL))
    wins = pairs[0].l1_windows
    p_a, p_b, p_c = (stream.predict(m, wins) for m in (pairs[0].m32, again, direct))
    same = bool(np.array_equal(p_a.view(np.uint32), p_b.view(np.uint32))
                and np.array_equal(p_a.view(np.uint32), p_c.view(np.uint32)))
    checks.append(Check("L5", "JSON export, import: bit-identical float32 predictions (by construction: lossless)",
                        f"{same} ({len(wins)} windows)", "True", v("PASS" if same else "FAIL")))
    w64 = modelfile.to_wristnet(doc)
    X_l1 = np.stack([pairs[0].l1_windows[i].astype(np.float64) for i in range(len(wins))])
    same64 = bool(np.array_equal(w64.predict(X_l1), modelfile.to_wristnet(json.loads(text)).predict(X_l1)))
    checks.append(Check("L5b", "  imported back into wristnet's float64 model, twice: identical predictions",
                        str(same64), "", "REPORT"))

    # ---- int8 (REPORT) --------------------------------------------------------------------------------------------
    i8_r2, f32_r2, diffs, sizes = [], [], [], []
    for p in pairs:
        q = quant.quantise(p.m32, p.doc)
        pq = quant.predict(q, p.counts_cam)
        pf = stream.predict_from_counts(p.m32, p.counts_cam)
        i8_r2.append(_r2(p.y, pq))
        f32_r2.append(_r2(p.y, pf))
        diffs.append(np.abs(pq.astype(float) - pf.astype(float)))
        sizes.append(q.weight_bytes())
        folded = q.folded_float32_bytes()
    dd = np.concatenate(diffs)
    checks.append(Check("I8", "int8 weights: bytes; held-out R2 float32 to int8 (camera timing); worst change",
                        f"{sizes[0]:,} B; {np.mean(f32_r2):+.3f} to {np.mean(i8_r2):+.3f}; {dd.max() * 100:.2f} cm",
                        "", "REPORT"))
    checks.append(Check("I8b", "  added after the review: bytes, scaling folded in, float32 weights; I8's R2 is a "
                        "mean over pairs", f"{folded:,} B; {len(pairs)} pairs", "",
                        "REPORT"))

    # ---- the mismatch world (registered before results) ----------------------------------------------------------
    t2 = time.perf_counter()
    s_found, s_within, s_hits, s_false, s_non, s_weak = 0, 0, 0, 0, 0, 0
    sy, sc, sf = [], [], []
    for i in range(plan.soft_pairs):
        run = _run_finder(worlds.simulate_stream(plan.streams[2 * i + 1], soft_world))
        e = run.match.errors_ms()
        s_found += e.size
        s_within += int((np.abs(e) <= pl.L2_WITHIN_MS).sum())
        s_hits += len(run.stream.hits)
        s_false += len(run.match.spare)
        s_non += len(run.stream.non_hits)
        sh = fd.sharpness(run.stream.acc_g.astype(F32))
        thr = F32(fd.SHARP_G) * F32(fd.SHARP_G)
        for ev in run.stream.hits:
            k = int(round((ev.t_s - run.stream.t[0]) * worlds.RATE_HZ))
            s_weak += int(sh[max(0, k - 5):k + 6].max() < thr)
        p = pairs[i]
        model = modelfile.to_wristnet(p.doc)
        rows32 = np.hstack([run.stream.gyro, run.stream.acc_g]).astype(F32)
        y_s = worlds.planted_wall(run.stream, plan.l3_share, np.random.default_rng([run.stream.seed, 21]))
        fires = _matched_fires(run)
        hs = sorted(fires)
        if hs:
            sy.append(y_s[hs])
            sc.append(model.predict(np.stack([run.stream.window(run.stream.hits[h], run.stream.hits[h].t_s).data
                                              for h in hs])))
            sf.append(stream.predict(p.m32, np.stack([stream.window(*_fire_rows(rows32, fires[h])) for h in hs])))
    log(f"  mismatch world searched and scored in {time.perf_counter() - t2:.0f} s")
    checks.append(Check("M1", "mismatch (registered): soft, slow knocks (ASSUMED 2.5-5 g, 25/30 ms): within 10 ms",
                        f"{s_within / s_hits:.1%} ({s_found} of {s_hits} found)", "", "REPORT"))
    checks.append(Check("M1b", "  mismatch: false fires per planted non-hit movement",
                        f"{s_false} in {s_non}", "", "REPORT"))
    checks.append(Check("M1d", "  added after results: mismatch hits never 2 g sharp within 50 ms of contact",
                        f"{s_weak} of {s_hits}", "", "REPORT"))
    if sy:
        yy, cc, ff = np.concatenate(sy), np.concatenate(sc), np.concatenate(sf)
        a, b = _r2(yy, cc), _r2(yy, ff)
        checks.append(Check("M1c", "  mismatch: held-out R2 camera timing to on-watch path, on the hits found",
                            f"{a:+.3f} to {b:+.3f} (drop {(a - b) / a:+.1%})" if a > 0 else f"{a:+.3f} to {b:+.3f}",
                            "", "REPORT"))

    # ---- golden vectors -----------------------------------------------------------------------------------------
    t3 = time.perf_counter()
    gdoc, gold = golden.make(plan.golden_vectors, plan.num_features, plan.hits_per_block)
    gdoc2, gold2 = golden.make(plan.golden_vectors, plan.num_features, plan.hits_per_block)
    same_bytes = json.dumps(gdoc) == json.dumps(gdoc2) and json.dumps(gold) == json.dumps(gold2)
    ok_plain = None
    if gold["vectors"]:  # every vector since the review (it checked only the first before)
        ok_plain = True
        for vec in gold["vectors"]:
            cnt, pred = golden.plain_predict(gdoc, golden.from_bits(vec["window_bits"], (6, 71)))
            bits = int(np.array([pred], dtype=F32).view(np.uint32)[0])
            ok_plain = ok_plain and cnt == vec["counts"] and bits == vec["prediction_bits"]
    sf_ = fd.Streaming(Q=np.asarray(gdoc["finder"]["basis"], dtype=np.float64).astype(F32))
    g32 = golden.from_bits(gold["gyro_bits"], (gold["samples"], 3))
    a32 = golden.from_bits(gold["acc_bits"], (gold["samples"], 3))
    streamed = [f for f in (sf_.push(g32[n], a32[n]) for n in range(gold["samples"])) if f is not None]
    ok_stream = [(f.j, f.shift_ms) for f in streamed] == [(f["j"], f["shift_ms"]) for f in gold["fires"]]
    checks.append(Check("G1", f"golden vectors: same bytes twice (this machine); plain loops equal on all "
                        f"{len(gold['vectors'])}; per-sample finder = batch", f"{same_bytes}; {ok_plain}; {ok_stream}",
                        "", "REPORT",
                        {"vectors": len(gold["vectors"]), "fires": len(gold["fires"])}))
    log(f"  golden vectors made and checked in {time.perf_counter() - t3:.0f} s")

    # ---- L6: the package's tests ----------------------------------------------------------------------------------
    if plan.run_tests:
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
        t4 = time.perf_counter()
        done = subprocess.run([sys.executable, "-m", "pytest", "wristlive", "-q", "-p", "no:cacheprovider"],
                              cwd=SERVICES, env=env, capture_output=True, text=True, timeout=600, check=False)
        secs = time.perf_counter() - t4
        last = (done.stdout.strip().splitlines() or ["(no output)"])[-1]
        res = pl.at_most(secs, pl.L6_SECONDS) if done.returncode == 0 else "FAIL"
        checks.append(Check("L6", "package tests on one thread (wall time of the child process)",
                            f"{secs:.1f} s ({last[:20]})", "< 25 s", v(res), {"last_line": last}))
    else:
        checks.append(Check("L6", "package tests on one thread", "not run in this plan", "< 25 s", "NOT RUN"))

    # ---- what the worlds assume ------------------------------------------------------------------------------------
    w = main_world
    checks += [
        Check("A1", "hit knock at contact (ASSUMED, wristnet's and sync/synth.py's; no source): height, rise, decay",
              f"{w.knock_g[0]:g}-{w.knock_g[1]:g} g, {w.knock_rise_s * 1000:g}/{w.knock_decay_s * 1000:g} ms", "",
              "REPORT"),
        Check("A2", "practice swings (ASSUMED, no source): wristnet's own swing draw, no knock; per stream",
              f"{w.practice}; 0 g", "", "REPORT"),
        Check("A3", "walking (ASSUMED, no source): cadence, arm turn, sway, heel knock at the wrist; bouts per stream",
              f"{w.walk_cadence_hz[0]:g}-{w.walk_cadence_hz[1]:g}/s, {w.walk_gyro_rad_s[0]:g}-"
              f"{w.walk_gyro_rad_s[1]:g} rad/s, {w.walk_acc_g[0]:g}-{w.walk_acc_g[1]:g} g, {w.heel_g[0]:g}-"
              f"{w.heel_g[1]:g} g; {w.walks}", "", "REPORT"),
        Check("A4", "pick-up (ASSUMED, no source): wrist turn, its spread, tap on the floor or ball; per stream",
              f"{w.pickup_gyro_rad_s[0]:g}-{w.pickup_gyro_rad_s[1]:g} rad/s, {w.pickup_width_s:g} s, "
              f"{w.pickup_tap_g[0]:g}-{w.pickup_tap_g[1]:g} g; {w.pickups}", "", "REPORT"),
        Check("A5", "Series 4 budgets (ASSUMED, plan.py says what they rest on); measured in L4",
              "256 KB; 2,000,000", "", "REPORT"),
        Check("D1", "finder rule settled on development seeds (never used here); validate streams",
              f"{pl.DEV_SEEDS[0]}-{pl.DEV_SEEDS[-1]}; {plan.streams[0]}-{plan.streams[-1]}", "", "REPORT"),
    ]
    return checks


# ---- --real ------------------------------------------------------------------------------------------------------

def _spans_gap(t: float, gaps: tuple[tuple[float, float], ...]) -> bool:
    """Does the window around t (0.5 s before, 0.2 s after, one sample of margin) touch a gap in the samples?"""
    return any(a - REACH_AFTER_S <= t <= b + REACH_BEFORE_S for a, b in gaps)


def real_checks(sessions: list[str], base: Path | None, raw_base: Path | None, json_out: dict[str, Any],
                log: Callable[[str], None] = print) -> tuple[list[Check], int, str]:
    """Report only, PREDICTED (MOCK when an input is MOCK). Returns the rows, the exit code (0 when at least one
    hit was compared, 3 when none was) and the run's label. InputError -> 2."""
    for given, what in ((base, "--sessions-dir"), (raw_base, "--raw-dir")):
        if given is not None and not Path(given).is_dir():
            raise lio.InputError(f"the folder given with {what}, {given}, does not exist")
    names = list(sessions) if sessions else lio.data_sessions(base)
    for n in names:
        lio.check_name(n)
    what = "contact finder over each whole watch recording, against the hit table's contacts"
    if not names:
        msg = ("NOT RUN: no data session with a hit table in data/processed/sessions, so 0 of 0 hits were found or "
               "compared. Once a session is built: python -m wristlive.validate --real --json")
        return [Check("R1", what, "0 of 0 hits found", "", "NOT RUN", {"message": msg})], 3, "NOT RUN"
    found_total, m_total = 0, 0
    errs: list[float] = []
    false_between = 0
    in_gaps = 0
    diffs: list[float] = []
    rel_cam: list[float] = []
    sessions_out = []
    labels = set()
    for name in names:
        data = lio.read_session(name, base, raw_base)
        labels.add(data.label)
        info: dict[str, Any] = {"session": name, "label": data.label, "rows": data.rows, "left_out": data.left_out,
                                "clips": []}
        cam_X, cam_y, cam_g, per_hit = [], [], [], []
        for clip in data.clips:
            fires = [f for f in fd.find(clip.gyro, clip.acc_g)]
            times = np.array([_fire_time(clip.t, f) for f in fires])
            keep = np.array([not _spans_gap(t, clip.gaps) for t in times], dtype=bool)
            in_gaps += int((~keep).sum()) if times.size else 0
            fires = [f for f, k in zip(fires, keep) if k] if times.size else []
            times = times[keep] if times.size else times
            usable = [i for i, tw in enumerate(clip.t_watch) if clip.t[0] + 0.6 <= tw <= clip.t[-1] - 0.3
                      and not _spans_gap(tw, clip.gaps)]
            tw_used = np.array([clip.t_watch[i] for i in usable])
            m = fd.match(times, tw_used, pl.TOLERANCE_MS)
            m_total += len(usable)
            found_total += len(m.found)
            errs += [e for _, e in m.found]
            if tw_used.size:
                lo, hi = tw_used.min() - 2.0, tw_used.max() + 2.0
                false_between += sum(1 for i in m.spare if lo <= times[i] <= hi)
            info["clips"].append({"clip": clip.clip, "rate_hz": clip.rate_hz, "fires": len(fires),
                                  "hits_compared": len(usable), "found": len(m.found)})
            rows32 = np.hstack([clip.gyro, clip.acc_g]).astype(F32)
            for k, (h, err) in enumerate(m.found):
                i = usable[h]
                row = clip.rows[i]
                w = cut(clip.t, clip.gyro, clip.acc_g * G, clip.t_watch[i], clip.gaps, hit_id=str(row.get("hit_id")),
                        block=str(row.get("block")), label=data.label)
                f = min(fires, key=lambda f: abs(_fire_time(clip.t, f) - (clip.t_watch[i] + err / 1000.0)))
                fr, cr = _fire_rows(rows32, f), _camera_rows(clip.t, rows32, clip.t_watch[i])
                yv = row.get("wall_y_m")
                if w.usable and fr is not None and cr is not None and isinstance(yv, (int, float)) and np.isfinite(yv):
                    cam_X.append(w.data)
                    cam_y.append(float(yv))
                    cam_g.append(str(row.get("block")))
                    per_hit.append((stream.window(*fr), stream.window(*cr)))
        model = None
        if len(cam_X) >= 10 and len(set(cam_g)) >= 2:
            try:
                model = WristModel.fit(np.stack(cam_X), np.array(cam_y), np.array(cam_g))
            except ValueError as exc:  # wristnet's RidgeError or MiniRocketError: say so, compare no predictions
                info["model"] = {"hits": len(cam_X), "why": f"wristnet could not fit: {exc}"}
        if model is not None:
            m32 = modelfile.load(json.loads(json.dumps(modelfile.export(model, label=data.label))))
            p64 = model.predict(np.stack(cam_X))
            p_fin = stream.predict(m32, np.stack([a for a, _ in per_hit]))
            p_cam = stream.predict(m32, np.stack([b for _, b in per_hit]))
            diffs += np.abs(p_fin.astype(float) - p64).tolist()
            rel_cam += (np.abs(p_cam.astype(float) - p64) / np.abs(p64)).tolist()
            info["model"] = {"hits": len(cam_X), "in_sample": True}
        elif "model" not in info:
            info["model"] = {"hits": len(cam_X), "why": "fewer than 10 found hits with a wall height, or one block"}
        sessions_out.append(info)
    json_out["sessions"] = sessions_out
    label = "MOCK" if "MOCK" in labels else "PREDICTED"
    hits_txt = f"{found_total} of {m_total} hits found"
    if m_total == 0:
        why = sorted({d["why"] for s in sessions_out for d in s["left_out"]})[:3]
        msg = ("NOT RUN: no hit had a watch recording around its contact, so nothing was compared. "
               + "; ".join(f"{s['session']}: {len(s['left_out'])} of {s['rows']} hits left out" for s in sessions_out)
               + (f". Reasons: {'; '.join(why)}" if why else ""))
        return [Check("R1", what, hits_txt, "", "NOT RUN", {"message": msg})], 3, "NOT RUN"
    e = np.array(errs)
    shares = _offset_shares(e)
    checks = [Check("R1", what + f" [{label}]", hits_txt, "", "REPORT"),
              Check("R2", f"  timing error, finder minus camera: median; 95th pct of |error| [{label}]",
                    f"{np.median(e):+.1f}; {np.quantile(np.abs(e), .95):.1f} ms" if e.size else "none found", "",
                    "REPORT"),
              Check("R2b", f"  added after the review: within 10 ms raw; of error minus its median; median [{label}]",
                    f"{shares[0]:.1%}; {shares[1]:.1%}; {shares[2]:+.1f} ms" if e.size else "none found", "",
                    "REPORT", {"within_raw": shares[0], "within_offset_removed": shares[1],
                               "median_ms": shares[2]}),
              Check("R3", f"  fires matched to no hit, between the first and last hit; fires in gaps dropped "
                    f"[{label}]", f"{false_between}; {in_gaps}", "", "REPORT"),
              Check("R4", f"  on-watch path (finder, float32) vs wristnet batch (camera, float64): median |diff| "
                    f"[{label}]", f"{np.median(diffs) * 100:.2f} cm ({len(diffs)} hits, in sample)" if diffs else
                    "no model (see JSON)", "", "REPORT"),
              Check("R5", f"  float32 streaming at camera timing vs wristnet batch: median relative [{label}]",
                    f"{np.median(rel_cam):.1e}" if rel_cam else "no model", "", "REPORT")]
    return checks, 0, label


def _offset_shares(err_ms: np.ndarray) -> tuple[float, float, float]:
    """Share within 10 ms of the raw error, share within 10 ms of the error minus its median, and the median."""
    if err_ms.size == 0:
        return float("nan"), float("nan"), float("nan")
    med = float(np.median(err_ms))
    return (float(np.mean(np.abs(err_ms) <= pl.L2_WITHIN_MS)),
            float(np.mean(np.abs(err_ms - med) <= pl.L2_WITHIN_MS)), med)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wristlive.validate",
                                 description="Check wristlive's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK checks L1 to L6")
    mode.add_argument("--real", action="store_true", help="the finder and predictor on real sessions (PREDICTED)")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the verdict; 1 and up re-run")
    ap.add_argument("--smoke", action="store_true", help="--synthetic: a tiny plan whose rows print SMOKE only")
    ap.add_argument("--session", action="append", default=[], help="--real: a data session (default: every one)")
    ap.add_argument("--sessions-dir", type=Path, default=None, help="--real: where the processed sessions are")
    ap.add_argument("--raw-dir", type=Path, default=None, help="--real: where the raw sessions are")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table as JSON (default: a new file in {lio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    out: Path | None = None
    try:
        if args.json is not None:
            name = (f"validate-synthetic-set{args.seed_set}{'-smoke' if args.smoke else ''}" if args.synthetic
                    else "validate-real")
            out = lio.check_new(Path(args.json) if args.json else
                                lio.new_folder(None, name).with_suffix(".json"))
    except lio.WriteError as exc:
        print(f"Can't validate: {exc}", file=sys.stderr)
        print(f"wristlive validate --{'synthetic' if args.synthetic else 'real'}: the JSON path was refused before "
              "the run; 0 of 0 hits found or compared; exit 2")
        return 2
    started = time.perf_counter()
    extra: dict[str, Any] = {}
    plan: Plan | None = None
    try:
        if args.synthetic:
            plan = pl.smoke() if args.smoke else pl.seed_set(args.seed_set)
            checks = synthetic_checks(plan, smoke=args.smoke, log=_progress)
            code = 1 if any(c.result == "FAIL" for c in checks) else 0
            label = LABEL
            head = (f"every number is MOCK; seed set {args.seed_set}" + (" (the verdict)" if args.seed_set == 0
                                                                         else " (a re-run on fresh seeds)"))
            if args.smoke:
                head = "SMOKE: a tiny plan for tests, no verdict; every number is MOCK"
        else:
            checks, code, label = real_checks(args.session, args.sessions_dir, args.raw_dir, extra, log=_progress)
            head = f"every number is {label}" if code == 0 else "NOT RUN: nothing compared"
    except (lio.InputError, fd.FinderError, modelfile.ModelError) as exc:
        print(f"Can't validate: {exc}. 0 hits were compared.", file=sys.stderr)
        print(f"wristlive validate --{'synthetic' if args.synthetic else 'real'}: an input could not be read; "
              "0 of 0 hits found or compared; exit 2")
        return 2
    runtime = time.perf_counter() - started
    print(f"wristlive validate --{'synthetic' if args.synthetic else 'real'}: {head}; report only")
    if args.synthetic:
        print("MARGINAL = a pass within 10% of its bar: for an at-most bar, a value of at least 0.9 x the bar;\nfor a "
              "share bar, a miss of at least 90% of the allowed miss (for L2's 95%: a pass below 95.5%)")
    print(f"{'id':<5} {'what':<60} {'value':>28}  {'bar':>14}  result")
    for c in checks:
        print(c.line())
    for c in checks:
        if c.details.get("message"):
            print(textwrap.fill(c.details["message"], 120))
    n = {r: sum(c.result == r for c in checks) for r in ("PASS", "MARGINAL", "FAIL", "REPORT", "NOT RUN", "SMOKE")}
    print(f"{n['PASS'] + n['MARGINAL']} PASS ({n['MARGINAL']} MARGINAL), {n['FAIL']} FAIL, {n['REPORT']} REPORT, "
          f"{n['NOT RUN']} NOT RUN" + (f", {n['SMOKE']} SMOKE" if n["SMOKE"] else "")
          + f" in {runtime:.0f} s; exit {code}")
    if out is not None:
        payload = {"report": "wristlive validate", "label": label, "report_only": True,
                   "mode": "synthetic" if args.synthetic else "real", "exit_code": code,
                   "runtime_s": round(runtime, 1), "plan": None if plan is None else asdict(plan), **extra,
                   "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                               "label": label, "details": c.details,
                               **({"not_a_result": True} if c.result == "NOT RUN" else {})} for c in checks]}
        try:
            print(f"wrote {lio.write_new(out, payload)}")
        except lio.WriteError as exc:
            print(f"Can't write the JSON: {exc}", file=sys.stderr)
            r1 = next((c.value for c in checks if c.id == "R1"), "0 of 0 hits found")
            print(f"the JSON could not be written, so the run is not kept: {r1}; exit 2")
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
