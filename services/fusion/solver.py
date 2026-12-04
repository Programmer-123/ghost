"""The solver: Gauss-Newton with Levenberg-Marquardt damping on the factors' normal equations. Owner: aryan.

Every factor gives residuals r (m, d), their Jacobians and a noise model. With whitened residuals e = W r and
the loss rho (a square, or Huber's: a square that turns linear past `huber` standard deviations), the solver
minimises

    cost(x) = sum over factors and residuals of rho(|e|)

by repeatedly solving H step = -J^T w e. The first step uses the safe matrix H = J^T w J, where w is 1 or, past
the Huber point, huber / |e|: it can only overestimate the curvature. Later steps use the cost's true second
derivative (Newton's method): past the Huber point a residual keeps weight huber / |e| across its own direction
and none along it, and a factor that gives its own `curvature` (the bone factor, whose residual bends) adds
it. A step that does not lower the cost is shortened along its own line, and damping (Levenberg-Marquardt) is
the last resort. Rotations move on their manifold (R <- R Exp(step)). The matrix is banded with a small dense
border (fusion/linalg.py), so one step on a 110-frame swing costs a few hundredths of a second.

At the answer the same matrix H is the inverse covariance of the Laplace approximation, and is kept factorised
in the Solution so that read-offs can ask for the covariance of a few numbers without inverting it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fusion import so3
from fusion.config import FusionError
from fusion.layout import Factor, Layout, State
from fusion.linalg import BorderedBand, NotPositiveDefinite

DIFF_H = 1e-6  # the step of the central differences behind a numerical Jacobian


@dataclass
class _Item:
    """One factor, with everything about it that does not change from step to step."""

    factor: Factor
    gidx: list[np.ndarray]  # per slot: (m, dim) places in the solver's vector
    kinds: list[str]
    dims: list[int]
    grad_idx: np.ndarray  # all slots' places, flattened
    pairs: list[tuple[str, int, int, np.ndarray, tuple[np.ndarray, np.ndarray] | None]]
    static: bool  # linear with no robust loss: its part of the matrix is added once
    sd: np.ndarray | None = None  # (m, d) or broadcastable
    W: np.ndarray | None = None  # (m, d, d) or (d, d)
    Jw: list[np.ndarray] | None = None  # the whitened Jacobians of a linear factor, kept


@dataclass
class Evaluation:
    """The cost, its gradient and the matrix of the normal equations at one state."""

    cost: float
    g: np.ndarray  # (n,)
    ab: np.ndarray  # (u + 1, nb) lower band
    B: np.ndarray  # (nb, ns)
    C: np.ndarray  # (ns, ns)
    norms: dict[str, np.ndarray] = field(default_factory=dict)  # factor name -> whitened residual lengths (m,)


@dataclass
class Solution:
    """What solve() returns: the state at the minimum and the factorised matrix there."""

    state: State
    cost: float
    iterations: int
    converged: bool
    system: BorderedBand  # the Laplace approximation's inverse covariance, factorised
    norms: dict[str, np.ndarray]  # factor name -> whitened residual lengths at the answer
    numerical: tuple[str, ...]  # the factors whose Jacobians were taken by differences


def numerical_jacobian(factor: Factor, values: list[np.ndarray], kinds: list[str], dims: list[int]) -> list[np.ndarray]:
    """Central differences of a factor's residual in every slot: one (m, d, dim) array per slot."""
    out = []
    for s, v in enumerate(values):
        cols = []
        for c in range(dims[s]):
            if kinds[s] == "so3":
                step = np.zeros(3)
                step[c] = DIFF_H
                plus, minus = v @ so3.exp(step), v @ so3.exp(-step)
            else:
                plus, minus = v.copy(), v.copy()
                plus[:, c] += DIFF_H
                minus[:, c] -= DIFF_H
            hi = factor.residual(*values[:s], plus, *values[s + 1:])
            lo = factor.residual(*values[:s], minus, *values[s + 1:])
            cols.append((np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)) / (2.0 * DIFF_H))
        out.append(np.stack(cols, axis=-1))
    return out


class Problem:
    """A layout and its factors, compiled into index arrays so that each evaluation is a few array operations."""

    def __init__(self, layout: Layout, factors: list[Factor]) -> None:
        self.layout = layout
        self.factors = [f for f in factors if f.size > 0]
        self.items: list[_Item] = []
        self.u = 0
        self._compile()
        self._static: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # ---- set-up ----------------------------------------------------------------------------------------------

    def _compile(self) -> None:
        lay = self.layout
        nb, ns = lay.nb, lay.ns
        prepared = []
        for f in self.factors:
            if len(f.blocks) != len(f.elements) or any(len(e) != f.size for e in f.elements):
                raise FusionError(f"factor {f.name!r} needs one list of elements per block, all the same length")
            gidx = [lay.index(b, e) for b, e in zip(f.blocks, f.elements)]
            shared = [lay.is_shared(b) for b in f.blocks]
            band = [g for g, s in zip(gidx, shared) if not s]
            if band:
                low = np.min([g[:, 0] for g in band], axis=0)
                high = np.max([g[:, -1] for g in band], axis=0)
                self.u = max(self.u, int(np.max(high - low)))
            prepared.append((f, gidx, shared))
        u1 = self.u + 1
        for f, gidx, shared in prepared:
            pairs: list[tuple[str, int, int, np.ndarray, tuple[np.ndarray, np.ndarray] | None]] = []
            for a in range(len(gidx)):
                for b in range(a, len(gidx)):
                    i, j = gidx[a][:, :, None], gidx[b][:, None, :]
                    i, j = np.broadcast_arrays(i, j)
                    if a != b and np.any(i == j):
                        raise FusionError(f"factor {f.name!r} uses the same unknown in two slots of one residual")
                    if not shared[a] and not shared[b]:
                        if a == b:
                            ta, tb = np.tril_indices(gidx[a].shape[1])
                            ii, jj = gidx[a][:, ta], gidx[a][:, tb]
                            pairs.append(("band", a, b, ((ii - jj) + jj * u1).ravel(), (ta, tb)))
                        else:
                            hi, lo = np.maximum(i, j), np.minimum(i, j)
                            pairs.append(("band", a, b, ((hi - lo) + lo * u1).ravel(), None))
                    elif shared[a] and shared[b]:
                        pairs.append(("C", a, b, ((i - nb) * ns + (j - nb)).ravel(), None))
                        if a != b:
                            pairs.append(("C", a, b, ((j - nb) * ns + (i - nb)).ravel(), None))
                    elif shared[b]:
                        pairs.append(("B", a, b, (i * ns + (j - nb)).ravel(), None))
                    else:
                        pairs.append(("B", a, b, (j * ns + (i - nb)).ravel(), None))
            kinds = [lay.spec(b).kind for b in f.blocks]
            dims = [lay.spec(b).dim for b in f.blocks]
            item = _Item(factor=f, gidx=gidx, kinds=kinds, dims=dims,
                         grad_idx=np.concatenate([g.ravel() for g in gidx]), pairs=pairs,
                         static=bool(f.linear and f.huber is None))
            if f.sqrt_info is not None:
                W = np.asarray(f.sqrt_info, dtype=float)
                item.W = np.broadcast_to(W, (f.size,) + W.shape[-2:])
            else:
                item.sd = np.asarray(f.sd, dtype=float)
            self.items.append(item)
        dynamic = [it for it in self.items if not it.static]
        self._lin = {kind: np.concatenate([p[3] for it in dynamic for p in it.pairs if p[0] == kind] or
                                          [np.zeros(0, dtype=np.int64)]) for kind in ("band", "B", "C")}

    # ---- one evaluation --------------------------------------------------------------------------------------

    def _whitened(self, item: _Item, state: State, need_jacobian: bool
                  ) -> tuple[np.ndarray, list[np.ndarray] | None, list[np.ndarray]]:
        f = item.factor
        values = [state[b][e] for b, e in zip(f.blocks, f.elements)]
        r = np.asarray(f.residual(*values), dtype=float)
        if r.ndim != 2 or r.shape[0] != f.size:
            raise FusionError(f"factor {f.name!r} must return residuals of shape ({f.size}, d), not {r.shape}")
        rw = r / item.sd if item.W is None else np.einsum("mij,mj->mi", item.W, r)
        if not need_jacobian:
            return rw, None, values
        if item.Jw is not None:
            return rw, item.Jw, values
        J = f.jacobian(*values) if f.jacobian is not None else numerical_jacobian(f, values, item.kinds, item.dims)
        if item.W is None:
            sd = np.broadcast_to(item.sd, r.shape)
            Jw = [np.asarray(j, dtype=float) / sd[:, :, None] for j in J]
        else:
            Jw = [item.W @ np.asarray(j, dtype=float) for j in J]
        if f.linear:
            item.Jw = Jw
        return rw, Jw, values

    @staticmethod
    def _pair_values(item: _Item, Jw: list[np.ndarray], bend: dict[tuple[int, int], np.ndarray] | None = None
                     ) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"band": [], "B": [], "C": []}
        for kind, a, b, _, tri in item.pairs:
            V = np.einsum("mda,mdb->mab", Jw[a], Jw[b])
            if bend is not None and (a, b) in bend:
                V = V + bend[(a, b)]
            out[kind].append(V[:, tri[0], tri[1]].ravel() if tri is not None else V.ravel())
        return out

    def _accumulate(self, lin: dict[str, np.ndarray], vals: dict[str, list[np.ndarray]]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lay, u1 = self.layout, self.u + 1
        sizes = {"band": u1 * lay.nb, "B": lay.nb * lay.ns, "C": lay.ns * lay.ns}
        out = {}
        for kind, size in sizes.items():
            v = np.concatenate(vals[kind]) if vals[kind] else np.zeros(0)
            out[kind] = np.bincount(lin[kind], weights=v, minlength=size) if size else np.zeros(0)
        return (out["band"].reshape((u1, lay.nb), order="F"), out["B"].reshape((lay.nb, lay.ns)),
                out["C"].reshape((lay.ns, lay.ns)))

    def evaluate(self, state: State, exact: bool = False, matrix: bool = True) -> Evaluation:
        """The cost, gradient and (when `matrix`) the normal equations' matrix at a state.

        exact=False gives the safe matrix: Huber residuals weighted huber / |e|, and of a factor's own curvature
        only the part that cannot make the matrix indefinite. exact=True gives the cost's true second derivative
        as far as the factors can say it: the Huber loss's true curvature and every factor's own curvature in
        full. That one is used for the later steps and for the covariance at the answer."""
        lay = self.layout
        cost = 0.0
        g = np.zeros(lay.n)
        norms: dict[str, np.ndarray] = {}
        vals: dict[str, list[np.ndarray]] = {"band": [], "B": [], "C": []}
        first = self._static is None
        static_vals: dict[str, list[np.ndarray]] = {"band": [], "B": [], "C": []}
        static_lin: dict[str, list[np.ndarray]] = {"band": [], "B": [], "C": []}
        for item in self.items:
            f = item.factor
            rw, Jw, values = self._whitened(item, state, matrix)
            if f.huber is not None:
                e = np.linalg.norm(rw, axis=1)
                norms[f.name] = e
                k = float(f.huber)
                over = e > k
                cost += float(np.sum(np.where(over, k * e - 0.5 * k * k, 0.5 * e * e)))
                if matrix:
                    w = np.where(over, k / np.where(over, e, 1.0), 1.0)
                    grad = [np.einsum("mdt,md->mt", j, rw * w[:, None]) for j in Jw]
                    if exact and np.any(over):  # no curvature along the residual's own direction
                        unit = rw[over] / e[over, None]
                        Jw = [j.copy() for j in Jw]
                        for j in Jw:
                            j[over] -= unit[:, :, None] * np.einsum("md,mdt->mt", unit, j[over])[:, None, :]
                    Jw = [j * np.sqrt(w)[:, None, None] for j in Jw]
            else:
                cost += 0.5 * float(np.sum(rw * rw))
                if matrix:
                    grad = [np.einsum("mdt,md->mt", j, rw) for j in Jw]
            if not matrix:
                continue
            g += np.bincount(item.grad_idx, weights=np.concatenate([x.ravel() for x in grad]), minlength=lay.n)
            if item.static:
                if first:
                    pv = self._pair_values(item, Jw)
                    for kind in pv:
                        static_vals[kind] += pv[kind]
                        static_lin[kind] += [p[3] for p in item.pairs if p[0] == kind]
            else:
                bend = None
                if f.curvature is not None and item.W is None and f.huber is None:
                    weight = rw / item.sd  # d(cost) / d(residual)
                    bend = f.curvature(*values, weight if exact else np.maximum(weight, 0.0))
                pv = self._pair_values(item, Jw, bend)
                for kind in pv:
                    vals[kind] += pv[kind]
        if not matrix:
            return Evaluation(cost=cost, g=g, ab=np.zeros((0, 0)), B=np.zeros((0, 0)), C=np.zeros((0, 0)), norms=norms)
        if first:
            lin = {kind: np.concatenate(static_lin[kind] or [np.zeros(0, dtype=np.int64)]) for kind in static_lin}
            self._static = self._accumulate(lin, static_vals)
        ab, B, C = self._accumulate(self._lin, vals)
        return Evaluation(cost=cost, g=g, ab=ab + self._static[0], B=B + self._static[1], C=C + self._static[2],
                          norms=norms)


def _damped(ev: Evaluation, lam: float) -> BorderedBand:
    if lam <= 0.0:
        return BorderedBand(ev.ab, ev.B, ev.C)
    ab, C = ev.ab.copy(), ev.C.copy()
    ab[0] *= 1.0 + lam
    C[np.diag_indices_from(C)] *= 1.0 + lam
    return BorderedBand(ab, ev.B, C)


def solve(problem: Problem, start: State, max_iterations: int = 40, cost_tol: float = 1e-7,
          switch_tol: float = 1e-3, eager: bool = True) -> Solution:
    """Minimise the problem's cost from `start`.

    Each iteration solves the normal equations for a step. The first uses the safe Huber weights (huber / |e|,
    which can only overestimate the curvature); later ones the loss's true curvature (Newton's method for this
    loss), which converges in two or three. A step that does not lower the cost by at least a tenth of what the
    quadratic model promised is shortened along its own line (the parabola through the cost at both ends and
    the slope at the start gives the new length); only if four lengths fail is damping added. It stops when
    the model says the next step would lower the cost by less than cost_tol of it; that last step is still taken.

    eager=False keeps the safe weights until a step changes the cost by less than switch_tol (slower; the tests
    compare the default against it)."""
    lay = problem.layout
    state = start
    ev = problem.evaluate(state)
    if not np.isfinite(ev.cost):
        raise FusionError("the cost is not a number at the starting state; a factor returned NaN or infinity")
    lam, iterations, converged, newton, trusted = 0.0, 0, False, False, eager
    laplace_system: BorderedBand | None = None
    while iterations < max_iterations:
        try:
            system = _damped(ev, lam)
        except NotPositiveDefinite:
            if newton:
                newton, trusted, ev = False, False, problem.evaluate(state)
                continue
            lam = max(10.0 * lam, 1e-6)
            if lam > 1e12:
                raise FusionError("the normal equations stay singular however much damping is added: some unknown "
                                  "is touched by no factor") from None
            continue
        iterations += 1
        step = system.solve(-ev.g)
        predicted = -0.5 * float(ev.g @ step)  # the fall in cost the quadratic model expects from the whole step
        floor = cost_tol * ev.cost + 1e-12
        if lam == 0.0 and 0.0 <= predicted <= floor and (newton or not trusted):
            state = lay.retract(state, step)
            converged = True
            if newton:
                laplace_system = system
            break
        length, accepted = 1.0, None
        for _ in range(4):
            candidate = lay.retract(state, length * step)
            ev2 = problem.evaluate(candidate, exact=trusted)
            decrease = ev.cost - ev2.cost
            promised = predicted * length * (2.0 - length)
            if np.isfinite(ev2.cost) and (decrease >= 0.1 * promised or (promised <= floor and decrease >= -floor)):
                accepted = (candidate, ev2, decrease)
                break
            curve = (ev2.cost - ev.cost) + 2.0 * predicted * length if np.isfinite(ev2.cost) else 0.0
            best = predicted * length * length / curve if curve > 0.0 else 0.5 * length
            length = float(np.clip(best, 0.1 * length, 0.6 * length))
        if accepted is not None:
            state, ev, decrease = accepted
            lam = lam / 10.0 if lam > 1e-9 else 0.0
            if trusted:
                newton = True
            elif decrease <= switch_tol * ev.cost:
                newton, trusted, ev = True, True, problem.evaluate(state, exact=True)
        else:
            if newton or trusted:
                newton, trusted, ev = False, False, problem.evaluate(state)
            lam = max(10.0 * lam, 1e-4)
            if lam > 1e12:
                break
    if laplace_system is None:
        final = problem.evaluate(state, exact=True)
        try:
            laplace_system = BorderedBand(final.ab, final.B, final.C)
        except NotPositiveDefinite:  # not at a clean minimum: fall back to the matrix that is always definite
            final = problem.evaluate(state)
            laplace_system = BorderedBand(final.ab, final.B, final.C)
    return Solution(state=state, cost=ev.cost, iterations=iterations, converged=converged, system=laplace_system,
                    norms=ev.norms, numerical=tuple(it.factor.name for it in problem.items if it.factor.numerical))


__all__ = ["DIFF_H", "Evaluation", "Problem", "Solution", "numerical_jacobian", "solve"]
