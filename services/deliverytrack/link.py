"""Pieces of ball track and the delivery chain. Owner: aryan.

Copied from services/rallytrack/link.py (pieces, split_kinks, meet and chains unchanged; a test compares them with
that file's text), because rallytrack's isolation test forbids importing it. What rallytrack calls a rally chain is
here one delivery's chain: kept chains less than GATES["rally_gap_s"] apart are one chain, and deliveries in the MOCK
are at least 5 s apart.

1. Pieces. A seed is three candidates in consecutive seen frames (one skip allowed) whose second difference fits a
   ball and whose speed is inside the limits. A seed grows both ways: predict with a quadratic through the last 5
   points, take the nearest candidate inside a gate that grows with speed and with frames missed, stop at a break of
   more than 4 SDs. That break is a kink (the pitch, the bat), and a new piece starts there.
2. Dropped: pieces under 4 samples at 60 fps or sharing half their candidates with a better one.
3. The chain: a dynamic programme over pieces in time order; a step from piece a to piece b is allowed when b starts
   within 0.35 s after a ends and their extensions meet in the picture inside the gap. accept() says whether a chain
   is this pitch's ball (run.py: its lowest point maps onto this pitch, not the next net's).

Every gate is in seconds or metres, turned into frames and pixels here; rallytrack's values except min_samples_s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# linking gates (tuned on development seeds only, then frozen; printed by validate)
GATES = {
    "accel_max_mps2": 140.0,  # bound on |second difference| (gravity, drag and lift at top speed)
    "speed_min_px": 0.4,  # a candidate that does not move is not a flying ball (px per seen frame)
    "sd_px": 0.6,  # prediction SD: this ...
    "sd_per_px": 0.035,  # ... plus this times the speed in px per seen frame
    "break_sd": 4.0,  # a residual over this many SDs ends a piece (a kink) ...
    "kink_x": 8.0,  # ... when the nearest candidate is within this many gates; farther ones are other things
    "kink_rms_px": 1.2,  # a piece is split where one quadratic across misses by this RMS ...
    "kink_per_px": 0.05,  # ... plus this times the speed in px per seen frame (a near ball's track is not a parabola)
    "kink_ratio": 3.0,  # ... and by this many times two quadratics, one each side
    "miss_s": 4.0 / 60.0,  # at most this long with no candidate inside a piece
    "min_samples_s": 4.0 / 60.0,  # pieces shorter than this are dropped (cricket: 4 at 60 fps; rallytrack's 5/60.
    # Set on development seeds: the track between the pitch and the batter is short, and a 4-sample piece after
    # the pitch, one of whose candidates the incoming piece took, was dropped)
    "join_gap_s": 0.35,  # ASSUMED: a hit can hide the ball for several frames
    "join_px": 8.0,  # extensions meet inside this (plus the prediction SD grown over the gap)
    "rally_gap_s": 2.5,  # ASSUMED
    "rally_min_samples": 20,
}
FIT_N = 5


@dataclass
class Piece:
    idx: np.ndarray  # candidate indices, time order
    t: np.ndarray
    uv: np.ndarray

    @property
    def t0(self) -> float:
        return float(self.t[0])

    @property
    def t1(self) -> float:
        return float(self.t[-1])

    def __len__(self) -> int:
        return len(self.idx)


@dataclass
class Chain:
    pieces: list[Piece]
    support: int
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def t0(self) -> float:
        return self.pieces[0].t0

    @property
    def t1(self) -> float:
        return self.pieces[-1].t1


def _quad(t: np.ndarray, y: np.ndarray, t_eval: np.ndarray | float) -> np.ndarray:
    """Quadratic (or lower when few points) through (t, y), evaluated at t_eval; y (n, 2)."""
    n = len(t)
    deg = min(2, n - 1)
    tc = t - t[-1]
    A = np.vander(tc, deg + 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    te = np.atleast_1d(np.asarray(t_eval, float)) - t[-1]
    return np.vander(te, deg + 1) @ coef


class _Index:
    """Candidates by seen frame."""

    def __init__(self, f: np.ndarray, u: np.ndarray, v: np.ndarray, stamps: np.ndarray):
        self.f, self.u, self.v = f, u, v
        self.stamps = stamps
        order = np.argsort(f, kind="stable")
        self.order = order
        self.fs = f[order]
        self.nf = len(stamps)

    def at(self, k: int) -> np.ndarray:
        if k < 0 or k >= self.nf:
            return np.zeros(0, int)
        lo = np.searchsorted(self.fs, k, "left")
        hi = np.searchsorted(self.fs, k, "right")
        return self.order[lo:hi]


def _grow(ix: _Index, seed: list[int], fdt: float, ppm: np.ndarray, forward: bool, used: np.ndarray | None
          ) -> list[int]:
    g = GATES
    chain = list(seed)
    miss_max = max(1, int(round(g["miss_s"] / fdt)))
    step = 1 if forward else -1
    while True:
        last = chain[-FIT_N:] if forward else chain[:FIT_N]
        tt = ix.stamps[ix.f[last]]
        yy = np.column_stack([ix.u[last], ix.v[last]])
        k0 = int(ix.f[chain[-1] if forward else chain[0]])
        speed = float(np.hypot(*(yy[-1] - yy[0]))) / max(len(last) - 1, 1) if forward else \
            float(np.hypot(*(yy[0] - yy[-1]))) / max(len(last) - 1, 1)
        took = None
        for miss in range(1, miss_max + 1):
            k = k0 + step * miss
            if k < 0 or k >= ix.nf:
                break
            cands = ix.at(k)
            if not len(cands):
                continue
            pred = _quad(tt, yy, ix.stamps[k])[0]
            sd = (g["sd_px"] + g["sd_per_px"] * speed) * (1.0 + 0.5 * (miss - 1))
            d = np.hypot(ix.u[cands] - pred[0], ix.v[cands] - pred[1])
            j = int(np.argmin(d))
            if d[j] <= g["break_sd"] * sd:
                took = int(cands[j])
                break
            if d[j] <= g["kink_x"] * g["break_sd"] * sd:
                break  # the ball is there but off the prediction: a kink ends the piece
        if took is None:
            return chain
        if forward:
            chain.append(took)
        else:
            chain.insert(0, took)


def split_kinks(ix: _Index, p: list[int], half: int = 6) -> list[list[int]]:
    """Split a piece where two quadratics (one each side) fit far better than one across: a kink the greedy growth
    bridged (a hit at the far end, where the picture moves a few pixels a frame)."""
    g = GATES
    if len(p) < 2 * 4 + 1:
        return [p]
    t = ix.stamps[ix.f[p]]
    y = np.column_stack([ix.u[p], ix.v[p]])
    best, best_k = 0.0, -1
    for k in range(4, len(p) - 3):
        a0, b1 = max(0, k - half), min(len(p), k + half)
        if k - a0 < 4 or b1 - k < 4:
            continue
        tt, yy = t[a0:b1], y[a0:b1]
        A = np.vander(tt - tt.mean(), 3)
        r1 = yy - A @ np.linalg.lstsq(A, yy, rcond=None)[0]
        one = float(np.sqrt(np.mean(r1 ** 2)))
        two = []
        for lo, hi in ((a0, k), (k, b1)):
            ts, ys = t[lo:hi], y[lo:hi]
            B = np.vander(ts - ts.mean(), 3)
            two.append(ys - B @ np.linalg.lstsq(B, ys, rcond=None)[0])
        tw = float(np.sqrt(np.mean(np.vstack(two) ** 2)))
        ratio = one / max(tw, g["sd_px"] * 0.5)
        speed = float(np.hypot(*(yy[-1] - yy[0]))) / max(len(yy) - 1, 1)
        if one > g["kink_rms_px"] + g["kink_per_px"] * speed and ratio > g["kink_ratio"] and ratio > best:
            best, best_k = ratio, k
    if best_k < 0:
        return [p]
    return split_kinks(ix, p[:best_k], half) + split_kinks(ix, p[best_k:], half)


def _seed_ok(ix: _Index, a: int, b: int, c: int, fdt: float, ppm: float) -> bool:
    g = GATES
    t = ix.stamps[ix.f[[a, b, c]]]
    p = np.column_stack([ix.u[[a, b, c]], ix.v[[a, b, c]]])
    d1 = (p[1] - p[0]) / (t[1] - t[0])
    d2 = (p[2] - p[1]) / (t[2] - t[1])
    acc = np.hypot(*(d2 - d1)) / (0.5 * (t[2] - t[0]))
    speed = np.hypot(*(0.5 * (d1 + d2))) * fdt
    acc_max = g["accel_max_mps2"] * 3.0 * ppm + 2.0 * g["sd_px"] / fdt ** 2 * 2.0
    top = 75.0 * fdt * 3.0 * ppm + 3.0
    return bool(acc <= acc_max and g["speed_min_px"] <= speed <= top)


def pieces(f: np.ndarray, u: np.ndarray, v: np.ndarray, stamps: np.ndarray, ppm_at: np.ndarray) -> list[Piece]:
    """Pieces from candidates (seen frame index f, pixel u, v). ppm_at: px per metre of a ball on the court under
    each candidate (for the gravity and speed bounds)."""
    if not len(f):
        return []
    fdt = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 1 / 60
    ix = _Index(f, u, v, stamps)
    ppm_at = np.nan_to_num(ppm_at, nan=float(np.nanmedian(ppm_at)) if np.isfinite(ppm_at).any() else 50.0)
    used = np.zeros(len(f), bool)
    out: list[list[int]] = []
    for k in range(ix.nf):
        for a in ix.at(k):
            if used[a]:
                continue
            best = None
            for kb in (k + 1, k + 2):
                for b in ix.at(kb):
                    for kc in ((kb + 1, kb + 2) if kb == k + 1 else (kb + 1,)):
                        for c in ix.at(kc):
                            if _seed_ok(ix, int(a), int(b), int(c), fdt, float(ppm_at[a])):
                                r = abs(kc - k)
                                if best is None or r < best[0]:
                                    best = (r, [int(a), int(b), int(c)])
            if best is None:
                continue
            ch = _grow(ix, best[1], fdt, ppm_at, True, used)
            ch = _grow(ix, ch, fdt, ppm_at, False, used)
            used[ch] = True
            out.append(ch)
    min_n = max(3, int(round(GATES["min_samples_s"] / fdt)))
    split: list[list[int]] = []
    for p in out:
        split += split_kinks(ix, sorted(p, key=lambda q: ix.f[q]))
    out = [p for p in split if len(p) >= min_n]
    out.sort(key=len, reverse=True)
    kept: list[list[int]] = []
    owner = np.full(len(f), -1)
    for p in out:
        shared = int((owner[p] >= 0).sum())
        if shared * 2 >= len(p):
            continue
        p = [q for q in p if owner[q] < 0]
        if len(p) < min_n:
            continue
        owner[p] = len(kept)
        kept.append(p)
    res = []
    for p in kept:
        p = sorted(p, key=lambda q: ix.f[q])
        idx = np.asarray(p, int)
        res.append(Piece(idx, stamps[f[idx]], np.column_stack([u[idx], v[idx]])))
    res.sort(key=lambda P: P.t0)
    return res


def meet(a: Piece, b: Piece) -> tuple[bool, float]:
    """Whether a's forward extension and b's backward extension meet in the picture inside the gap, and the gap."""
    g = GATES
    gap = b.t0 - a.t1
    if gap < -1e-9 or gap > g["join_gap_s"]:
        return False, gap
    na, nb = min(FIT_N, len(a)), min(FIT_N, len(b))
    fdt = float(np.median(np.diff(a.t))) if len(a) > 1 else 1 / 60
    ts = np.linspace(a.t1 - 2 * fdt, b.t0 + 2 * fdt, max(2, int((gap + 4 * fdt) / 0.004) + 2))
    pa = _quad(a.t[-na:], a.uv[-na:], ts)
    pb = _quad(b.t[:nb], b.uv[:nb], ts)
    d = np.hypot(*(pa - pb).T)
    sa = float(np.hypot(*(a.uv[-1] - a.uv[-na]))) / max(na - 1, 1)
    tol = g["join_px"] + (g["sd_px"] + g["sd_per_px"] * sa) * gap * 60.0
    return bool(d.min() <= tol), gap


def chains(ps: list[Piece], accept: Callable[[Chain], bool] | None = None) -> tuple[list[Chain], dict[str, int]]:
    """Rally chains: a dynamic programme over pieces, best first; a chain is kept when accept() says it is this
    court's ball and it does not overlap a kept one in time. Kept chains less than 2.5 s apart are one rally."""
    remaining = set(range(len(ps)))
    kept: list[list[int]] = []
    rejected = 0
    taken_spans: list[tuple[float, float]] = []
    edges = {i: [j for j in range(len(ps)) if j != i and meet(ps[j], ps[i])[0]] for i in range(len(ps))}
    while remaining:
        order = sorted(remaining, key=lambda i: ps[i].t0)
        best = {i: len(ps[i]) for i in order}
        prev = {i: -1 for i in order}
        for i in order:
            for j in edges[i]:
                if j in remaining and ps[j].t1 <= ps[i].t0 + 1e-9 and best[j] + len(ps[i]) > best[i]:
                    best[i] = best[j] + len(ps[i])
                    prev[i] = j
        end = max(order, key=lambda i: best[i])
        if best[end] < GATES["rally_min_samples"]:
            break
        seq = [end]
        while prev[seq[-1]] >= 0:
            seq.append(prev[seq[-1]])
        seq.reverse()
        remaining -= set(seq)
        t0, t1 = ps[seq[0]].t0, ps[seq[-1]].t1
        if any(not (t1 < a or t0 > b) for a, b in taken_spans):
            continue
        if accept is not None and not accept(Chain([ps[i] for i in seq], best[end])):
            rejected += 1
            continue
        kept.append(seq)
        taken_spans.append((t0, t1))
    kept.sort(key=lambda q: ps[q[0]].t0)
    rallies: list[list[int]] = []
    for q in kept:
        if rallies and ps[q[0]].t0 - ps[rallies[-1][-1]].t1 <= GATES["rally_gap_s"]:
            rallies[-1] += q
        else:
            rallies.append(list(q))
    out = [Chain([ps[i] for i in q], int(sum(len(ps[i]) for i in q))) for q in rallies]
    used = {i for q in kept for i in q}
    dropped = {"pieces": int(len(ps) - len(used)),
               "samples": int(sum(len(p) for i, p in enumerate(ps) if i not in used)),
               "chains_not_this_court": rejected}
    return out, dropped
