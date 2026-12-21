"""How much radar a ball sends back: exact scattering from a layered sphere, and the material guesses. Owner: aryan.

`rcs` is the textbook layered sphere series (Bohren and Huffman's recurrence form) for the part sent straight back.
It was compared with the public miepython package on four uniform spheres and agreed to 6 digits; the tests keep the
check values. A ball here is a perfect sphere of uniform layers. The layer thicknesses and material constants are
ASSUMED ranges from general rubber, felt and ionomer figures, not measurements of any ball, so `draw` gives a
spread and the output is PREDICTED. A tennis ball's 3 mm rubber wall is about half a wavelength thick inside the
rubber at 24 GHz, so the front and back of the wall nearly cancel: that is why it can be 10 to 20 dB dimmer than a
metal ball of its size, and why the number swings with small changes in the wall.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from . import core


def _rb(n: int, z: complex) -> tuple[complex, complex, complex, complex]:
    """Riccati-Bessel psi, psi', chi, chi' at z."""
    j, jp = spherical_jn(n, z), spherical_jn(n, z, True)
    y, yp = spherical_yn(n, z), spherical_yn(n, z, True)
    return z * j, j + z * jp, -z * y, -(y + z * yp)


def rcs(radii: list[float], eps: list[complex], f_hz: float) -> float:
    """Radar cross section (m^2) seen by a radar looking at the ball.

    `radii`: outer radius of each layer, innermost first. `eps`: relative permittivity of each layer, written
    e' - j e'' with e'' at least 0 for a material that absorbs."""
    if len(radii) != len(eps) or any(b <= a for a, b in zip(radii, radii[1:])) or radii[0] <= 0:
        raise core.KitError("rcs: give one permittivity per layer and radii that grow outwards")
    if any(complex(e).imag > 0 for e in eps):
        raise core.KitError("rcs: write a lossy material as e' - j e'' (a positive imaginary part would amplify)")
    k = 2.0 * math.pi * f_hz / core.C0
    m = np.sqrt(np.conj(np.asarray(eps, complex)))
    x = k * radii[-1]
    total = 0.0 + 0.0j
    for n in range(1, int(x + 4.0 * x ** (1.0 / 3.0) + 8) + 1):
        ab = []
        for electric in (True, False):
            p, pp, c, cp = _rb(n, m[0] * k * radii[0])
            d = pp / p
            q = d / m[0] if electric else d * m[0]
            for j in range(1, len(radii)):
                d = q * m[j] if electric else q / m[j]
                p, pp, c, cp = _rb(n, m[j] * k * radii[j - 1])
                t = -(pp - d * p) / (cp - d * c)
                p, pp, c, cp = _rb(n, m[j] * k * radii[j])
                d = (pp + t * cp) / (p + t * c)
                q = d / m[j] if electric else d * m[j]
            p, pp, c, cp = _rb(n, x + 0j)
            ab.append((pp - q * p) / ((pp - 1j * cp) - q * (p - 1j * c)))
        total += (-1) ** n * (2 * n + 1) * (ab[0] - ab[1])
    if not np.isfinite(total):
        raise core.KitError("rcs: these layers are too lossy (like metal) for this sum")
    return float((core.C0 / f_hz) ** 2 / (4.0 * math.pi) * abs(total) ** 2)


def draw(ball: str, f_hz: float, rng: np.random.Generator) -> float:
    """One guess (dBsm) at a ball's radar cross section: every size and material constant drawn from its ASSUMED
    range."""
    u = rng.uniform
    if ball == "tennis":  # air, rubber wall, felt
        t, rc = u(3.0e-3, 3.6e-3), u(29.3e-3, 30.5e-3)
        rad, eps = [rc - t, rc, u(32.7e-3, 34.3e-3)], [1.0, u(2.6, 4.2) * (1 - 1j * u(0.01, 0.05)),
                                                      u(1.2, 1.6) * (1 - 0.01j)]
    elif ball == "golf":  # solid rubber core, thin cover
        rad, eps = [19.5e-3, 21.35e-3], [u(2.3, 3.2) * (1 - 1j * u(0.005, 0.02)), u(2.2, 2.8) * (1 - 0.005j)]
    elif ball == "squash":  # air, thick black rubber
        t = u(3.5e-3, 5.0e-3)
        rad, eps = [20.0e-3 - t, 20.0e-3], [1.0, u(3.0, 9.0) * (1 - 1j * u(0.02, 0.20))]
    else:
        raise core.KitError(f"no material guess for a {ball!r} ball; use tennis, golf or squash")
    return float(core.db(rcs(rad, eps, f_hz)))


def spread(ball: str, f_hz: float, n: int = 200, seed: int = 1) -> tuple[float, float, float]:
    """(10%, 50%, 90%) of `draw`, in dBsm. PREDICTED from ASSUMED materials."""
    rng = np.random.default_rng(seed)
    v = [draw(ball, f_hz, rng) for _ in range(n)]
    p = np.percentile(v, [10, 50, 90])
    return float(p[0]), float(p[1]), float(p[2])
