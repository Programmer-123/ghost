"""MOCK players for ghostgen v2's checks: many made-up players with planted shared and personal structure. Owner: aryan.

Everything here is MOCK. Every setting below was CHOSEN BY HAND (ASSUMED) and is printed by the checks.

A MOCK swing is drawn straight in v1's weights (basis.py), around v1's planted middle forehand (synthetic.py: mu,
and B, its three kinematic knobs reach, height and tempo, each one standard deviation):

    structured (VS1, VS3)   player mean  mu + B a_i + P_i0 g_i       a_i ~ N(0, BETWEEN^2 I3), g_i ~ N(0, 1)
                            swing        mean_i + B z + P_i y         z ~ N(0, WITHIN^2 I3),   y ~ N(0, I2)
    none (VS2)              swing        mu + e,  e independent per weight (no shared direction, players
                                         identical; the per-weight variances are unequal, so PCA may keep a few)
    nothing shared (VS4)    player mean  mu + Q_i0 (a far-off mean of its own); swing mean_i + Q_i y, y ~ N(0, I3):
                                         each player has its own directions and nothing in common
    identical (VS4)         swing        mu + B z, z ~ N(0, I3), the same for every player

P_i and Q_i are a player's own directions: random smooth whole-body changes (each point and axis moved by a curve
drawn on the 5 smoothest bumps only), scaled to a set size. The swing is then drawn on 240 Hz frames thinned as
measure.build thins a hit (every frame near contact, every 4th outside), with pose noise on every coordinate of
every frame, and fitted back to weights by v1's ridge fit, as a real swing is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ghostgen import body, evaluate
from ghostgen import synthetic as syn
from ghostgen.basis import Basis
from ghostgen.model import swing_features
from ghostgen.v2 import Swing

PLAYERS = 10  # ASSUMED
SWINGS = 20  # ASSUMED: swings a player
NOISE_M = 0.01  # ASSUMED: pose noise a coordinate a frame (v1's planted 5 mm doubled: phones are noisier)
BETWEEN = 1.0  # ASSUMED: spread of players' means along the shared knobs, in knob standard deviations
WITHIN = 0.7  # ASSUMED: spread of one player's swings along the shared knobs
PERSONAL_M = 0.02  # ASSUMED: size (rms over points, axes and the window) of each personal direction
PERSONAL_MEAN_M = 0.02  # ASSUMED: size of a player's own mean offset along a direction of their own
NONE_M = 0.03  # ASSUMED: rms size of the independent per-weight spread in the no-structure players
FAR_M = 0.10  # ASSUMED: size of a far-off player mean in the nothing-shared players
OWN_M = 0.04  # ASSUMED: size of each own direction in the nothing-shared players
SMOOTH = 5  # bumps (smoothest first) a random direction is drawn on
SCENARIOS = ("structured", "none", "nothing", "identical")


@dataclass(frozen=True)
class Settings:
    players: int = PLAYERS
    swings: int = SWINGS
    noise_m: float = NOISE_M


def settings_text(s: Settings = Settings()) -> str:
    return (f"{s.players} players x {s.swings} swings; pose noise {1000 * s.noise_m:g} mm; structured: between "
            f"{BETWEEN:g} and within {WITHIN:g} knob sd, 2 personal directions of {100 * PERSONAL_M:g} cm and a "
            f"personal mean offset of {100 * PERSONAL_MEAN_M:g} cm; none: {100 * NONE_M:g} cm of independent "
            f"per-weight spread; nothing shared: means {100 * FAR_M:g} cm apart, 3 own directions of {100 * OWN_M:g} "
            "cm; identical: the 3 knobs, 1 sd")


def smooth_direction(rng: np.random.Generator, basis: Basis, size_m: float, torso_m: float = syn.TORSO_M) -> np.ndarray:
    """A random smooth whole-body change, as a weight vector, of rms size size_m over points, axes and window."""
    w = np.zeros((body.N_PTS, 3, basis.k))
    w[:, :, :SMOOTH] = rng.normal(size=(body.N_PTS, 3, SMOOTH))
    w = w.reshape(-1)
    rms = np.linalg.norm(w) / np.sqrt(body.N_PTS * 3)  # the bumps are orthonormal over the window
    return w * (size_m / torso_m) / rms


def _weights(scenario: str, rng: np.random.Generator, pl: syn.Planted, s: Settings) -> list[tuple[str, np.ndarray]]:
    basis = pl.basis
    d = len(pl.mu)
    out: list[tuple[str, np.ndarray]] = []
    if scenario == "none":
        decay = np.tile(np.exp(-0.25 * np.arange(basis.k)), body.N_PTS * 3)
        scale = (NONE_M / syn.TORSO_M) * decay / (np.linalg.norm(decay) / np.sqrt(body.N_PTS * 3))
    for p in range(s.players):
        name = f"mock-p{p + 1:02d}"
        if scenario == "structured":
            own = [smooth_direction(rng, basis, PERSONAL_M) for _ in range(2)]
            mean = pl.mu + pl.B @ rng.normal(0.0, BETWEEN, 3) + smooth_direction(rng, basis, PERSONAL_MEAN_M) * \
                rng.normal()
            for _ in range(s.swings):
                y = rng.normal(size=2)
                out.append((name, mean + pl.B @ rng.normal(0.0, WITHIN, 3) + own[0] * y[0] + own[1] * y[1]))
        elif scenario == "none":
            for _ in range(s.swings):
                out.append((name, pl.mu + scale * rng.normal(size=d)))
        elif scenario == "nothing":
            mean = pl.mu + smooth_direction(rng, basis, FAR_M)
            own = [smooth_direction(rng, basis, OWN_M) for _ in range(3)]
            for _ in range(s.swings):
                y = rng.normal(size=3)
                out.append((name, mean + sum(o * v for o, v in zip(own, y))))
        elif scenario == "identical":
            for _ in range(s.swings):
                out.append((name, pl.mu + pl.B @ rng.normal(size=3)))
        else:
            raise ValueError(f"no MOCK scenario {scenario!r}: choose from {', '.join(SCENARIOS)}")
    return out


def players(scenario: str, seed: int, pl: syn.Planted | None = None, s: Settings = Settings()) -> list[Swing]:
    """MOCK swings of many players (each player its own clip), ready for v2.run_half. The same seed gives the
    same swings."""
    pl = pl or syn.planted()
    basis = pl.basis
    rng = np.random.default_rng(seed)
    out: list[Swing] = []
    for n, (name, w_true) in enumerate(_weights(scenario, rng, pl, s)):
        t, t_hit = syn.frame_times(rng, True, basis)
        tau = t - t_hit
        pts = body.rebuild(basis, w_true, tau) + rng.normal(0.0, s.noise_m / pl.torso_m, (len(tau), body.N_PTS, 3))
        w = basis.fit(tau, pts.reshape(len(tau), -1)).T.reshape(-1)
        feats = swing_features(basis, w, pl.torso_m, pl.hand, None)
        if not np.isfinite(feats).all():
            continue
        it = evaluate.Item(f"{name}-{n:04d}", w, tau, pts, pl.torso_m, feats[: len(evaluate.NAMES)])
        out.append(Swing(it, name, name, feats))
    return out
