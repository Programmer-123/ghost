"""Exact derivatives of the wall point, checked, in physical units, ranked, with error bars. Owner: aryan.

    jacobian        d(wall height, wall side, ball speed) / d(every input) by complex step: one complex copy of
                    the swing per input, all flown at once. Exact to rounding: no step size to choose.
    jacobian_fd     the same by central differences, the check G1 uses. Its step is shrunk (up to three times,
                    by 10 each time) until both sides of every pair reach the wall on the same flight step as the
                    swing itself; an input that still straddles a step is reported, never hidden.
    in_units        the Jacobian in cm (or m/s) per degree, per deg/s and per ms.
    ranked          inputs in degrees (the hinge angles at contact and the two face angles) ordered by how many
                    cm of wall height (or side) one degree moves; peaks ordered by cm per ms. This rule was
                    fixed before any check was run.
    delta_sd        the delta method: Cov(out) = J Cov(x) J^T.
    monte_carlo_sd  the check of it: the swing redrawn from Cov(x) and flown, the sd of what comes out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gradphys import chain
from gradphys.chain import OUTPUTS, World

H_CS = 1e-30  # the complex step: far below rounding, so the derivative is exact to the last digit
FD_REL = 1e-6  # the central difference's step, as a share of max(1, |input|)
FD_SHRINKS = 3
DISAGREE = 0.25  # G2: a swing whose delta-method sd and Monte Carlo sd differ by more than this is flagged
M_TO_CM = 100.0


def jacobian(world: World, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(outputs (3,), J (3, inputs)) at swing x, by complex step."""
    x = np.asarray(x, float)
    n = len(x)
    Xc = np.repeat(x[None].astype(complex), n + 1, axis=0)
    Xc[1:] += 1j * H_CS * np.eye(n)
    out = chain.outputs(world, Xc)
    return out[0].real, (out[1:].imag / H_CS).T


def jacobian_fd(world: World, x: np.ndarray, rel: float = FD_REL) -> tuple[np.ndarray, dict[str, object]]:
    """(J (3, inputs), info) by central differences that stay on one flight step. info["shrunk"] counts the
    inputs whose step had to be shrunk, info["straddled"] lists those that never stayed on one step."""
    x = np.asarray(x, float)
    n = len(x)
    base = int(chain.crossing(world, x[None])[0])
    h = rel * np.maximum(1.0, np.abs(x))
    J = np.full((3, n), np.nan)
    todo = np.arange(n)
    shrunk: list[int] = []
    for attempt in range(FD_SHRINKS + 1):
        E = np.eye(n)[todo] * h[todo, None]
        Xp, Xm = x[None] + E, x[None] - E
        both = np.vstack([Xp, Xm])
        steps = chain.crossing(world, both)
        ok = (steps[:len(todo)] == base) & (steps[len(todo):] == base)
        out = chain.outputs(world, both)
        d = (out[:len(todo)] - out[len(todo):]) / (2.0 * h[todo, None])
        J[:, todo[ok]] = d[ok].T
        if attempt > 0:
            shrunk += [int(i) for i in todo[ok]]
        todo = todo[~ok]
        if not len(todo):
            break
        h[todo] /= 10.0
    return J, {"shrunk": len(shrunk), "straddled": [int(i) for i in todo], "base_step": base}


def relative_error(J: np.ndarray, J_ref: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(3,) for each output: max over inputs of |J - J_ref| * scale / max over inputs of |J_ref| * scale. With
    scale = each input's sd, this is the error against the row's largest one-sd effect. Inputs whose reference
    is NaN (a straddled pair) are left out."""
    a, b = J * scale, J_ref * scale
    keep = np.isfinite(b)
    err = np.where(keep, np.abs(a - b), 0.0).max(axis=1)
    top = np.where(keep, np.abs(b), 0.0).max(axis=1)
    return err / top


def in_units(J: np.ndarray) -> np.ndarray:
    """The Jacobian with wall height and side in cm (ball speed stays m/s), per each input's own unit."""
    U = J.copy()
    U[0] *= M_TO_CM
    U[1] *= M_TO_CM
    return U


def degree_inputs(world: World) -> list[int]:
    """The inputs measured in degrees: hinge angles at contact and the two face angles."""
    return [i for i, nm in enumerate(world.names()) if nm.startswith(("angle.", "face."))]


def peak_inputs(world: World) -> list[int]:
    return [i for i, nm in enumerate(world.names()) if nm.startswith("peak.")]


def ranked(world: World, J: np.ndarray, output: int = 0, kind: str = "degree") -> list[tuple[str, float]]:
    """[(input name, value in cm per unit (or m/s per unit for ball speed))] ordered by size, largest first."""
    U = in_units(J)[output]
    idx = degree_inputs(world) if kind == "degree" else peak_inputs(world)
    names = world.names()
    order = sorted(idx, key=lambda i: (-abs(U[i]), i))
    return [(names[i], float(U[i])) for i in order]


def delta_cov(J: np.ndarray, cov_x: np.ndarray) -> np.ndarray:
    """(3, 3) the delta method's covariance of the outputs."""
    return J @ cov_x @ J.T


def delta_sd(J: np.ndarray, cov_x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(np.diag(delta_cov(J, cov_x)), 0.0, None))


def monte_carlo_sd(world: World, x: np.ndarray, cov_x: np.ndarray, draws: int, seed: int
                   ) -> tuple[np.ndarray, int]:
    """(sd of each output over `draws` redraws of the swing from N(x, cov_x), redraws whose ball missed the
    wall). Seeded."""
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(np.asarray(x, float), cov_x, size=draws, method="cholesky")
    out = chain.outputs(world, X)
    ok = np.all(np.isfinite(out), axis=1)
    return np.std(out[ok], axis=0, ddof=1), int((~ok).sum())


@dataclass(frozen=True)
class SwingSens:
    """One swing's sensitivities and error bars."""

    outputs: np.ndarray  # (3,) wall height m, wall side m, ball speed m/s
    J: np.ndarray  # (3, inputs) native units: m (or m/s) per deg, per deg/s, per ms
    sd_delta: np.ndarray  # (3,)
    names: tuple[str, ...]

    def per_unit(self) -> np.ndarray:
        return in_units(self.J)


def swing_sens(world: World, x: np.ndarray, cov_x: np.ndarray) -> SwingSens:
    """Everything the report needs for one swing: the outputs, the exact Jacobian and the delta-method sd."""
    out, J = jacobian(world, x)
    return SwingSens(outputs=out, J=J, sd_delta=delta_sd(J, cov_x), names=tuple(world.names()))


def mirror_difference(J_right: np.ndarray, J_left: np.ndarray, scale: np.ndarray) -> float:
    """G5: the largest difference between a swing's sensitivities and its mirror image's, with the side row's
    sign flipped (face.side means "towards the forehand wall" in both worlds), relative to each row's largest
    one-sd effect."""
    flip = J_left.copy()
    flip[1] *= -1.0
    return float(relative_error(flip, J_right, scale).max())


__all__ = ["DISAGREE", "FD_REL", "H_CS", "SwingSens", "degree_inputs", "delta_cov", "delta_sd", "in_units",
           "jacobian", "jacobian_fd", "mirror_difference", "monte_carlo_sd", "peak_inputs", "ranked",
           "relative_error", "swing_sens"]
