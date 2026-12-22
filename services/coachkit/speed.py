"""Launch speed from one radar reading, with its own error bar, or "no read" and why. Owner: aryan.

1. Cut the reading into short pieces (19 ms for tennis, 6 ms for golf) and measure the power at every speed in each.
2. Try every plausible ball: launch speed, hit instant and how far its line passes from the box. Each says which
   speed the radar should see in each piece. Score how much better the reading fits that ball than plain noise. One
   loud piece (the racket) can only add so much, so a ball must show up again and again, slowing as drag says.
3. Around the winner, take the exact speed in each piece and fit launch speed, hit instant, start distance, line
   offset and drag together. The box sees only the part of the speed along its own line of sight, so this fit is what
   removes the angle error. Its error bar carries the things the radar cannot know (drag, where the ball was hit).

It answers only when the score, the number of pieces and the error bar all pass; a wrong number is worse than none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import core
from .parts import DRAG_SD, Ball, Radar, Stand

SCORE_MIN = 16.0  # set on dev seeds: see COACHKIT.md
SUPPORT_MIN = 0.60  # share of the pieces that should show the ball and do
PIECES_MIN = 4
SEEN_MIN = 3.5  # a piece shows the ball when it is this many times the noise
RACKET_MIN = 16.0  # before the hit, anything this many times the noise is the racket or the arm
CHI_MAX = 4.0  # a worse fit than this is not one ball slowing down
SD_MAX = 0.020  # a relative SD above this is "no read"
PIECE_LO, PIECE_HI = -3.0, 4.0  # what one piece can take off or add to the score
OFFSETS_M = (0.1, 0.4, 0.8, 1.2)
SHIFTS_S = (-0.010, 0.0, 0.010)
TRIG_SD = 0.008  # how far the trigger may be from the hit (s)


@dataclass(frozen=True)
class Reading:
    """What the box says about one shot. `speed` is None on a no read, and `why` says why."""

    speed: float | None  # m/s at launch
    sd: float | None  # one standard deviation, m/s
    why: str
    score: float
    support: float
    pieces: int
    snr_db: float | None
    raw_peak: float | None  # the fastest line-of-sight speed on the track: what a plain speed gun would show
    track_t: tuple[float, ...] = ()
    track_v: tuple[float, ...] = ()

    @property
    def ok(self) -> bool:
        return self.speed is not None


def _balance(z: np.ndarray) -> np.ndarray:
    """Remove the mirror image a slightly unequal I and Q pair leaves (Gram-Schmidt on the quick part of the signal)."""
    d = np.diff(z)
    ii, qq, iq = float(np.mean(d.real ** 2)), float(np.mean(d.imag ** 2)), float(np.mean(d.real * d.imag))
    if ii <= 0 or qq <= 0:
        return z
    lean = iq / ii
    left = qq - lean * iq
    if left <= 0.25 * qq:  # not a quarter turn apart at all: a cable fault, not a small error
        return z
    return z.real + 1j * (z.imag - lean * z.real) * math.sqrt(ii / left)


def _spectra(iq: np.ndarray, radar: Radar, outbound: int,
             win_s: float, th: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(centre times, outbound speeds, power over noise [piece, speed], speed step)."""
    z = np.asarray(iq, complex)
    z = _balance(z - z.mean())
    if outbound > 0:
        z = np.conj(z)  # from here on outbound is always the negative side
    size = int(round(win_s * radar.fs_hz))
    hop = size // 2
    nfft = 4 * int(2 ** math.ceil(math.log2(size)))
    starts = np.arange(0, len(z) - size + 1, hop)
    if len(starts) < 6:
        raise core.KitError(f"a reading of {len(z)} samples is too short to use")
    w = np.hanning(size)
    seg = z[starts[:, None] + np.arange(size)]
    seg = (seg - seg.mean(axis=1, keepdims=True)) * w
    p = np.abs(np.fft.fft(seg, nfft, axis=1)) ** 2
    half = nfft // 2
    out, inb = p[:, -1:-half:-1], p[:, 1:half]  # bin k = speed k * dv, away from and towards the box
    dv = radar.fs_hz / nfft * radar.lam / 2.0
    v = np.arange(1, half) * dv
    fast = v > 0.3 * v[-1]
    noise = float(np.median(inb[:, fast])) / math.log(2.0)
    if not noise > 0:
        raise core.KitError("the reading is empty (all samples the same): check the radar's cable and power")
    t = (starts + 0.5 * size) / radar.fs_hz
    before = t < th - 0.012
    steady = np.median(out[before], axis=0) / math.log(2.0) if before.sum() >= 3 else np.zeros(len(v))
    floor = np.where(steady > 4.0 * noise, steady, noise)  # a tone that was there before the hit is not a ball
    return t, v, out / floor, dv


def _los(v0: np.ndarray, kd: float, off: np.ndarray, d0: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(speed along the line of sight, range) s seconds after the hit."""
    g = 1.0 + kd * v0 * s
    along = d0 + np.log(g) / kd
    r = np.sqrt(along * along + off * off)
    return v0 / g * along / r, r


def read(iq: np.ndarray, radar: Radar, ball: Ball, stand: Stand, outbound: int = -1, reach_m: float | None = None,
         late_s: float = 0.0, win_s: float | None = None, debug: dict | None = None) -> Reading:
    """The launch speed in one reading. `reach_m`: the ball meets a net this far past the hitting place. `late_s`: how
    long after the hit the trigger fires (the sound has to travel)."""
    win_s = win_s or ball.win_s
    th = radar.pre / radar.fs_hz - late_s
    t, v, p, dv = _spectra(iq, radar, outbound, win_s, th)
    kd, d0 = ball.k_drag, stand.behind_m
    vs = np.arange(ball.slowest_mps, min(ball.fastest_mps, 0.97 * radar.top_speed), 0.25)
    offs, shifts = np.array(OFFSETS_M), np.array(SHIFTS_S)
    vv, oo, sh = (a.ravel() for a in np.meshgrid(vs, offs, shifts, indexing="ij"))
    s = t[None, :] - (th + sh[:, None])
    use = s > 0.5 * win_s
    los, r = _los(vv[:, None], kd, oo[:, None], np.array(d0), np.where(use, s, win_s))
    if reach_m is not None:
        use &= (r - d0) < reach_m - 0.5 * win_s * los
    k = np.clip(np.round(los / dv).astype(int) - 1, 1, p.shape[1] - 2)
    rows = np.arange(len(t))[None, :]
    pk = np.maximum(np.maximum(p[rows, k - 1], p[rows, k]), p[rows, k + 1])
    off_beam = np.degrees(np.arcsin(np.clip(oo[:, None] / r, 0, 1)))
    shape = core.undb(-40.0 * np.log10(r / d0) - np.minimum(24.0 * (off_beam / radar.az_deg) ** 2, 40.0))
    best = None
    loud = np.where(use, np.log(np.maximum(pk, 1.0)), 0.0).sum(axis=1)
    for level in core.undb(np.arange(3.0, 40.0, 3.0)):
        sk = np.maximum(level * shape, 1e-3)
        one = np.clip((pk - 0.5) * sk / (1.0 + sk) - np.log1p(sk), PIECE_LO, PIECE_HI)
        llr = np.where(use, one, 0.0).sum(axis=1)
        top = float(llr.max())
        # many tracks tie on a strong ball: of those, take the one that sits on the loudest line, and of the
        # strengths that tie, the strongest
        i = int(np.argmax(np.where(llr > top - 1.5, loud, -np.inf)))
        if best is None or top > best[0] + 1.5 or (top > best[0] - 1.5 and loud[i] >= loud[best[1]]):
            best = (max(top, best[0] if best else top), i, float(level))
    score, i, level = best
    should = level * shape[i]
    expect = use[i] & (should > 2.0)
    seen = expect & (pk[i] > np.maximum(SEEN_MIN, 0.03 * should))
    pieces = int(seen.sum())
    support = pieces / max(float(np.exp(-SEEN_MIN / (1.0 + should[expect])).sum()), 1.0)  # seen over how many to expect
    snr = float(core.db(np.median(pk[i][seen]))) if pieces else None

    def no(why: str) -> Reading:
        return Reading(None, None, why, score, support, pieces, snr, None)

    if score < SCORE_MIN or pieces < PIECES_MIN:
        return no("no ball seen")
    if support < SUPPORT_MIN:
        return no("something fast was seen but not for long enough to be the ball")
    idx = np.nonzero(seen)[0]
    si = t[idx] - th
    x = np.array([vv[i], stand.offset_m, d0, sh[i], 0.0])
    guess = los[i][idx]
    lobe = int(round(p.shape[1] * 2.0 / (win_s * radar.fs_hz))) + 1  # half the width of one line in the spectrum
    for reach in (lobe, 2):
        # the exact speed in each piece, from a parabola through the peak nearest the guess; then the fit; then again
        near = np.clip(np.round(guess / dv).astype(int) - 1 + np.arange(-reach, reach + 1)[:, None], 1, p.shape[1] - 2)
        peak = near[np.argmax(p[idx, near], axis=0), np.arange(len(idx))]
        a, b, c = (np.log(p[idx, peak + j] + 1e-9) for j in (-1, 0, 1))
        curve = np.minimum(a - 2 * b + c, -1e-6)
        vm = v[peak] + np.clip(0.5 * (a - c) / curve, -0.5, 0.5) * dv
        sdv = np.sqrt((0.55 / win_s * radar.lam / 2.0 / np.sqrt(np.maximum(np.exp(b), 1.0))) ** 2 + 0.06 ** 2)

        def resid(q: np.ndarray, vm: np.ndarray = vm, sdv: np.ndarray = sdv) -> np.ndarray:
            v0, off, along, shift, ln_k = q
            los_k, _ = _los(np.array(v0), kd * math.exp(ln_k), np.array(off), np.array(along),
                            np.maximum(si - shift, 1e-4))
            usual = [(off - stand.offset_m) / stand.offset_sd, (along - d0) / stand.along_sd, shift / TRIG_SD,
                     ln_k / DRAG_SD]
            return np.concatenate([(los_k - vm) / sdv, usual])

        fit = least_squares(resid, x, loss="soft_l1", f_scale=2.0, x_scale=[1.0, 0.3, 0.3, 0.005, 0.1],
                            bounds=([5.0, 0.0, 0.2, -0.04, -0.6], [120.0, 3.0, 8.0, 0.04, 0.6]))
        x = fit.x
        guess, _ = _los(np.array(x[0]), kd * math.exp(x[4]), np.array(x[1]), np.array(x[2]),
                        np.maximum(si - x[3], 1e-4))
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac)
    except np.linalg.LinAlgError:
        return no("the track was too short to fit")
    m = len(idx)
    chi = float(np.sum(resid(fit.x)[:m] ** 2)) / max(m - 1, 1)
    v0 = float(fit.x[0])
    sd = float(math.sqrt(max(cov[0, 0], 0.0) * max(1.0, chi)))
    if debug is not None:
        debug.update(x=fit.x, chi=chi, grid=(vv[i], oo[i], sh[i]), level=level, idx=idx, vm=vm, sdv=sdv)
    if chi > CHI_MAX:
        return no("something fast was seen but it did not slow down like a ball")
    swing = p[(t > th - 0.045) & (t < th - 0.5 * win_s)] > RACKET_MIN
    racket = float(v[np.nonzero(swing.any(axis=0))[0].max()]) if swing.any() else 0.0
    if racket < 0.9 * v[-1] and v0 < racket:  # a struck ball leaves faster than the racket came in
        return no("something fast was seen but it was no faster than the racket")
    if sd > SD_MAX * v0:
        return no("the ball was seen but its speed is not certain enough")
    if not ball.slowest_mps <= v0 <= ball.fastest_mps:
        return no("the fitted speed is outside what this ball can do")
    return Reading(v0, sd, "", score, support, pieces, snr, float(vm.max()), tuple(float(x) for x in t[idx]),
                   tuple(float(x) for x in vm))
