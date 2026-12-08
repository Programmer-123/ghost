"""The on-watch contact finder: when did the racket meet the ball, from the watch's own motion only. Owner: aryan.

A fixed rule in float32, settled on development seeds 900000 to 900009 (kept apart from every validate seed)
before any validate result existed. It reads the rotation rate (rad/s) and the user acceleration (g) on the even
100-a-second grid, and nothing else: no camera, no sound, no clock sync.

 1. Sharpness at sample m: e = (a[m+1] - a[m]) - (a[m] - a[m-1]) per axis, sharp2 = (ex*ex + ey*ey) + ez*ez. A
    racket's knock bends the acceleration sharply within one or two samples; the swing's own pull, a step's heel
    strike felt through the arm and a slow bend do not, or not as hard.
 2. Turn at sample m: turn2 = (gx*gx + gy*gy) + gz*gz.
 3. Sample j is a contact when all hold:
    - sharp2[j] >= SHARP_G^2 (2 g);
    - sharp2[j] is the largest in j-5..j+5 (strictly larger than every earlier one, at least every later one);
    - the largest turn2 in j-5..j+5 is >= TURN_RAD_S^2 (8 rad/s, 458 deg/s): the arm is mid-swing;
    - at least REFRACTORY samples (1.0 s) since the last contact: one swing, one contact.
 4. Timing, to a millisecond step: the 13 samples a[j-6..j+6] are fitted, axis by axis, with a smooth swing
    (1, t, t^2) plus a knock starting at j + s ms, for each s = -40..+20. The knock is sync/synth.py's shape:
    a raised-cosine rise over 15 ms, then a 15 ms ring-down. For each s, r = y - Q (Q^T y) with Q the float32
    orthonormal basis of those four columns (exported in the model file), and the residual is the sum of r*r over
    the three axes. The smallest residual wins (the first on a tie). Contact = 10 j + s in milliseconds of the
    sample grid (sample j is at 10 j ms).
 The decision for sample j is made when sample j + 6 arrives: 60 ms after it.

The float32 order of operations a port follows (written down after the review; the code has not changed). Every
step is one float32 operation, with no fused multiply-add and no reordering of sums. Thresholds are compared with
the float32 product F(2) * F(2) and F(8) * F(8). In step 4, for each shift s (index 0..60) and Q[s] of 13 x 4:

    res[s] = 0
    for axis a in x, y, z:
        q[k] = 0 for k = 0..3; then for i = 0..12: q[k] = q[k] + Q[s][i][k] * y[i][a]   (k = 0..3)
        for i = 0..12: fit = 0; then for k = 0..3: fit = fit + Q[s][i][k] * q[k]
                       r = y[i][a] - fit; res[s] = res[s] + r * r

 The winner is the s with the smallest res[s]; on an exact tie, the earliest s (np.argmin). A port that sums in
 another order can flip the winner near a tie; the golden vectors' list of fires would show it.

The template knows the simulator's own knock shape, so L2 is favoured by it. The registered mismatch world (SOFT:
softer, slower knocks) shows what happens when the real knock is not that shape. All of this is MOCK until a
court session exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sync.synth import knock

F32 = np.float32
SHARP_G = 2.0
TURN_RAD_S = 8.0
PEAK_HALF = 5  # sharpness must be the largest within this many samples either side
REFRACTORY = 100  # samples (1.0 s at 100 a second)
FIT_HALF = 6  # the timing fit reads samples j-6 .. j+6
SHIFTS_MS = tuple(range(-40, 21))  # knock start relative to sample j, in ms
TEMPLATE_RISE_S = 0.015
TEMPLATE_DECAY_S = 0.015
RATE_HZ = 100.0
LATENCY = FIT_HALF  # samples after j before the decision


class FinderError(ValueError):
    """Samples the finder can't read."""


def basis() -> np.ndarray:
    """(61, 13, 4) float32: for each shift, an orthonormal basis of (1, t, t^2, knock starting at the shift)."""
    tt = (np.arange(2 * FIT_HALF + 1) - FIT_HALF) / RATE_HZ
    out = np.empty((len(SHIFTS_MS), tt.size, 4))
    for i, s in enumerate(SHIFTS_MS):
        A = np.column_stack([np.ones_like(tt), tt, tt ** 2, knock(tt, s / 1000.0, TEMPLATE_RISE_S, TEMPLATE_DECAY_S)])
        q, _ = np.linalg.qr(A)
        out[i] = q
    return out.astype(F32)


def rule(Q: np.ndarray | None = None) -> dict[str, Any]:
    """The finder's rule as plain JSON for the model file (a port reads Q from here rather than recomputing it)."""
    Q = basis() if Q is None else Q
    return {"sharp_g": SHARP_G, "turn_rad_s": TURN_RAD_S, "peak_half": PEAK_HALF, "refractory": REFRACTORY,
            "fit_half": FIT_HALF, "shifts_ms": list(SHIFTS_MS), "template_rise_s": TEMPLATE_RISE_S,
            "template_decay_s": TEMPLATE_DECAY_S, "rate_hz": RATE_HZ,
            "basis": [[[float(v) for v in row] for row in q] for q in Q.astype(np.float64)]}


def rule_bytes(Q: np.ndarray | None = None) -> int:
    """Bytes of the finder's constant tables on the watch: the float32 basis plus the few thresholds."""
    Q = basis() if Q is None else Q
    return int(Q.size * 4 + 4 * 8)


@dataclass
class Fire:
    """One detected contact: sample j, the winning shift, and the contact in ms of the sample grid."""

    j: int
    shift_ms: int
    contact_ms: int  # 10 j + shift_ms
    sharp2: float
    turn2: float

    @property
    def index(self) -> int:
        """The buffer sample the window's contact follows (contact_ms // 10)."""
        return self.contact_ms // 10

    @property
    def fraction(self) -> np.float32:
        """How far past that sample contact lies, as the float32 the window step uses: Float(ms mod 10) / 10."""
        return F32(self.contact_ms % 10) / F32(10.0)


def _check(gyro: np.ndarray, acc_g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(gyro, dtype=np.float64)
    a = np.asarray(acc_g, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 3 or a.shape != g.shape:
        raise FinderError(f"need rotation rate and acceleration as (N, 3) each, not {g.shape} and {a.shape}")
    if not (np.isfinite(g).all() and np.isfinite(a).all()):
        raise FinderError("the recording holds NaN or infinity: cut out the gap first")
    return g.astype(F32), a.astype(F32)


def sharpness(acc32: np.ndarray) -> np.ndarray:
    """(N,) float32 sharp2 (step 1); 0 at the first and last sample."""
    out = np.zeros(acc32.shape[0], dtype=F32)
    e = (acc32[2:] - acc32[1:-1]) - (acc32[1:-1] - acc32[:-2])
    out[1:-1] = (e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]) + e[:, 2] * e[:, 2]
    return out


def turn(gyro32: np.ndarray) -> np.ndarray:
    """(N,) float32 turn2 (step 2)."""
    return (gyro32[:, 0] * gyro32[:, 0] + gyro32[:, 1] * gyro32[:, 1]) + gyro32[:, 2] * gyro32[:, 2]


def residuals(y: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """(61,) float32 residual of the 13 x 3 samples y for every shift (step 4), in the stated order."""
    y = np.asarray(y, dtype=F32)
    res = np.zeros(Q.shape[0], dtype=F32)
    for ax in range(3):
        q = np.zeros((Q.shape[0], 4), dtype=F32)
        for i in range(Q.shape[1]):
            q = q + Q[:, i, :] * y[i, ax]
        for i in range(Q.shape[1]):
            fit = np.zeros(Q.shape[0], dtype=F32)
            for k in range(4):
                fit = fit + Q[:, i, k] * q[:, k]
            r = y[i, ax] - fit
            res = res + r * r
    return res


def _timing(acc32: np.ndarray, j: int, Q: np.ndarray) -> int:
    res = residuals(acc32[j - FIT_HALF:j + FIT_HALF + 1], Q)
    return SHIFTS_MS[int(np.argmin(res))]


def find(gyro: np.ndarray, acc_g: np.ndarray, Q: np.ndarray | None = None) -> list[Fire]:
    """Every contact in a whole recording (the batch form; Streaming gives the same fires sample by sample)."""
    g32, a32 = _check(gyro, acc_g)
    Q = basis() if Q is None else Q
    n = a32.shape[0]
    sh, tu = sharpness(a32), turn(g32)
    thr_s, thr_t = F32(SHARP_G) * F32(SHARP_G), F32(TURN_RAD_S) * F32(TURN_RAD_S)
    fires: list[Fire] = []
    last = -10 ** 9
    lo = max(PEAK_HALF, FIT_HALF, 1)
    for j in np.flatnonzero(sh >= thr_s):
        j = int(j)
        if j < lo or j + FIT_HALF > n - 1:
            continue
        left, right = sh[j - PEAK_HALF:j], sh[j + 1:j + PEAK_HALF + 1]
        if not ((sh[j] > left).all() and (sh[j] >= right).all()):
            continue
        t_max = tu[j - PEAK_HALF:j + PEAK_HALF + 1].max()
        if t_max < thr_t or j - last < REFRACTORY:
            continue
        s = _timing(a32, j, Q)
        fires.append(Fire(j=j, shift_ms=s, contact_ms=10 * j + s, sharp2=float(sh[j]), turn2=float(t_max)))
        last = j
    return fires


@dataclass
class Streaming:
    """The same rule, one sample at a time, as the watch would run it. push() returns a Fire when one is decided."""

    Q: np.ndarray = field(default_factory=basis)
    history: int = 2 * FIT_HALF + 2 * PEAK_HALF + 4
    _acc: list[np.ndarray] = field(default_factory=list)
    _gyro: list[np.ndarray] = field(default_factory=list)
    _n: int = 0
    _last: int = -10 ** 9

    def push(self, gyro: np.ndarray, acc_g: np.ndarray) -> Fire | None:
        g32 = np.asarray(gyro, dtype=np.float64).astype(F32)
        a32 = np.asarray(acc_g, dtype=np.float64).astype(F32)
        self._gyro.append(g32)
        self._acc.append(a32)
        if len(self._acc) > self.history:
            self._acc.pop(0)
            self._gyro.pop(0)
        self._n += 1
        j = self._n - 1 - LATENCY  # the sample decided now
        if j < max(PEAK_HALF, FIT_HALF, 1):
            return None
        first = self._n - len(self._acc)  # sample number of the oldest kept row
        A = np.stack(self._acc)
        G = np.stack(self._gyro)

        def sharp_at(m: int) -> np.float32:
            i = m - first
            e = (A[i + 1] - A[i]) - (A[i] - A[i - 1])
            return (e[0] * e[0] + e[1] * e[1]) + e[2] * e[2]

        def turn_at(m: int) -> np.float32:
            g = G[m - first]
            return (g[0] * g[0] + g[1] * g[1]) + g[2] * g[2]

        sj = sharp_at(j)
        if sj < F32(SHARP_G) * F32(SHARP_G):
            return None
        if not all(sj > sharp_at(m) for m in range(j - PEAK_HALF, j)):
            return None
        if not all(sj >= sharp_at(m) for m in range(j + 1, j + PEAK_HALF + 1)):
            return None
        t_max = max(turn_at(m) for m in range(j - PEAK_HALF, j + PEAK_HALF + 1))
        if t_max < F32(TURN_RAD_S) * F32(TURN_RAD_S) or j - self._last < REFRACTORY:
            return None
        res = residuals(A[j - FIT_HALF - first:j + FIT_HALF + 1 - first], self.Q)
        s = SHIFTS_MS[int(np.argmin(res))]
        self._last = j
        return Fire(j=j, shift_ms=s, contact_ms=10 * j + s, sharp2=float(sj), turn2=float(t_max))


@dataclass
class Match:
    """Fires set against true (or camera) contacts: the hits found, their timing errors, and the fires left over."""

    found: list[tuple[int, float]]  # (hit index, fire contact - true contact in ms)
    missed: list[int]
    spare: list[int]  # indices of fires matched to no hit
    tolerance_ms: float

    def errors_ms(self) -> np.ndarray:
        return np.array([e for _, e in self.found])


def match(fire_times_s: np.ndarray, hit_times_s: np.ndarray, tolerance_ms: float = 100.0) -> Match:
    """Pair each hit with the nearest unused fire within the tolerance, in time order (one fire per hit)."""
    fires = np.asarray(fire_times_s, dtype=float)
    hits = np.asarray(hit_times_s, dtype=float)
    used = np.zeros(fires.size, dtype=bool)
    found, missed = [], []
    for h, th in enumerate(hits):
        if fires.size:
            d = np.abs(fires - th)
            d[used] = np.inf
            i = int(np.argmin(d))
            if d[i] * 1000.0 <= tolerance_ms:
                used[i] = True
                found.append((h, float((fires[i] - th) * 1000.0)))
                continue
        missed.append(h)
    return Match(found=found, missed=missed, spare=[int(i) for i in np.flatnonzero(~used)], tolerance_ms=tolerance_ms)


__all__ = ["FIT_HALF", "Fire", "FinderError", "LATENCY", "Match", "PEAK_HALF", "REFRACTORY", "SHARP_G", "SHIFTS_MS",
           "Streaming", "TEMPLATE_DECAY_S", "TEMPLATE_RISE_S", "TURN_RAD_S", "basis", "find", "match", "residuals",
           "rule", "rule_bytes", "sharpness", "turn"]
