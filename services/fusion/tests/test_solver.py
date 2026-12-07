"""fusion.solver: a small problem against plain least squares, and the swing problem's derivatives. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from fusion import so3, synth
from fusion.config import FusionError
from fusion.layout import BlockSpec, Factor, Layout
from fusion.linalg import dense
from fusion.solver import Problem, numerical_jacobian, solve
from fusion.tests.helpers import swing_problem

K = 6


def small_problem(numerical: bool = False, huber: float | None = None, outlier: bool = False
                  ) -> tuple[Layout, list[Factor], np.ndarray]:
    """Six 2-vectors x_k, each seen once and tied to its neighbours, and one shared number s that every x_k[0]
    is near. Linear, so plain least squares gives the exact answer."""
    y = np.random.default_rng(0).normal(size=(K, 2))
    if outlier:
        y[3] += 25.0
    frames = np.arange(K)
    eye = np.broadcast_to(np.eye(2), (K, 2, 2))
    first = np.broadcast_to(np.array([[1.0, 0.0]]), (K, 1, 2))
    zero = np.zeros(K, dtype=np.int64)
    layout = Layout(np.arange(K) * 0.1,
                    [BlockSpec("x", np.zeros((K, 2)), per_frame=1), BlockSpec("s", np.zeros((1, 1)))])
    factors = [
        Factor("seen", ("x",), (frames,), residual=lambda x: x - y, jacobian=None if numerical else (lambda x: (eye,)),
               sd=0.5, huber=huber, linear=not numerical),
        Factor("smooth", ("x", "x"), (frames[:-1], frames[1:]), residual=lambda a, b: b - a,
               jacobian=lambda a, b: (-eye[:-1], eye[:-1]), sd=0.3, linear=True),
        Factor("level", ("x", "s"), (frames, zero), residual=lambda x, s: x[:, :1] - s,
               jacobian=lambda x, s: (first, -np.ones((K, 1, 1))), sd=0.2, linear=True),
        Factor("level_prior", ("s",), (zero[:1],), residual=lambda s: s - 0.3,
               jacobian=lambda s: (np.ones((1, 1, 1)),), sd=1.0, linear=True),
    ]
    return layout, factors, y


def least_squares(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(the answer, its covariance, half the sum of squares there) for small_problem, by plain linear algebra."""
    n = 2 * K + 1
    rows, rhs = [], []
    for k in range(K):
        for c in range(2):
            row = np.zeros(n)
            row[2 * k + c] = 1.0 / 0.5
            rows.append(row)
            rhs.append(y[k, c] / 0.5)
    for k in range(K - 1):
        for c in range(2):
            row = np.zeros(n)
            row[2 * k + c], row[2 * k + 2 + c] = -1.0 / 0.3, 1.0 / 0.3
            rows.append(row)
            rhs.append(0.0)
    for k in range(K):
        row = np.zeros(n)
        row[2 * k], row[-1] = 1.0 / 0.2, -1.0 / 0.2
        rows.append(row)
        rhs.append(0.0)
    row = np.zeros(n)
    row[-1] = 1.0
    rows.append(row)
    rhs.append(0.3)
    J, b = np.array(rows), np.array(rhs)
    H = J.T @ J
    x = np.linalg.solve(H, J.T @ b)
    return x, np.linalg.inv(H), 0.5 * float(np.sum((J @ x - b) ** 2))


def test_a_linear_problem_gives_the_least_squares_answer_and_covariance() -> None:
    layout, factors, y = small_problem()
    solution = solve(Problem(layout, factors), layout.start())
    x, cov, cost = least_squares(y)
    assert solution.converged and solution.iterations <= 3
    assert np.allclose(solution.state["x"].ravel(), x[:-1], atol=1e-10)
    assert np.isclose(solution.state["s"][0, 0], x[-1], atol=1e-10)
    assert np.isclose(solution.cost, cost, rtol=1e-9)
    G = np.eye(2 * K + 1)
    assert np.allclose(solution.system.covariance(G[:-1], G[-1:], 0), cov, atol=1e-10)
    assert solution.numerical == ()


def test_a_factor_with_no_jacobian_is_differenced_and_flagged() -> None:
    layout, factors, y = small_problem(numerical=True)
    solution = solve(Problem(layout, factors), layout.start())
    assert solution.numerical == ("seen",)
    assert np.allclose(solution.state["x"].ravel(), least_squares(y)[0][:-1], atol=1e-7)


def test_huber_holds_an_outlier_back() -> None:
    clean = solve(Problem(*small_problem()[:2]), small_problem()[0].start()).state["x"]
    layout, factors, _ = small_problem(outlier=True)
    plain = solve(Problem(layout, factors), layout.start()).state["x"]
    layout, factors, _ = small_problem(outlier=True, huber=2.5)
    robust = solve(Problem(layout, factors), layout.start())
    assert robust.converged
    assert np.linalg.norm(robust.state["x"][3] - clean[3]) < 0.25 * np.linalg.norm(plain[3] - clean[3])
    assert robust.norms["seen"][3] > 2.5  # the outlier is still seen as one at the answer


def test_the_careful_schedule_reaches_the_same_answer() -> None:
    layout, factors, _ = small_problem(outlier=True, huber=2.5)
    eager = solve(Problem(layout, factors), layout.start())
    careful = solve(Problem(layout, factors), layout.start(), eager=False)
    assert careful.converged
    assert np.allclose(eager.state["x"], careful.state["x"], atol=1e-5)
    assert np.isclose(eager.cost, careful.cost, rtol=1e-8)


@pytest.mark.parametrize("analytic", [True, False])
def test_rotations_are_solved_on_their_manifold(analytic: bool) -> None:
    rng = np.random.default_rng(1)
    truth = so3.exp(rng.normal(size=(4, 3)))
    a = rng.normal(size=(5, 3))
    frame = np.repeat(np.arange(4), 5)
    seen_a = np.tile(a, (4, 1))
    seen_b = np.einsum("mij,mj->mi", truth[frame], seen_a)
    layout = Layout(np.arange(4.0), [BlockSpec("R", np.broadcast_to(np.eye(3), (4, 3, 3)).copy(), kind="so3",
                                               per_frame=1)])
    jacobian = (lambda R: (-R @ so3.hat(seen_a),)) if analytic else None
    factor = Factor("vectors", ("R",), (frame,), residual=lambda R: np.einsum("mij,mj->mi", R, seen_a) - seen_b,
                    jacobian=jacobian, sd=0.01)
    solution = solve(Problem(layout, [factor]), layout.start())
    assert solution.converged
    assert np.allclose(solution.state["R"], truth, atol=1e-7)
    assert np.allclose(solution.state["R"] @ np.swapaxes(solution.state["R"], -1, -2), np.eye(3), atol=1e-12)


def test_an_unknown_no_factor_touches_is_reported() -> None:
    layout = Layout(np.arange(3.0), [BlockSpec("x", np.zeros((3, 1)), per_frame=1)])
    factor = Factor("seen", ("x",), (np.array([0, 1]),), residual=lambda x: x - 1.0,
                    jacobian=lambda x: (np.ones((2, 1, 1)),), sd=1.0, linear=True)
    with pytest.raises(FusionError, match="touched by no factor"):
        solve(Problem(layout, [factor]), layout.start())


def test_layout_refuses_blocks_it_cannot_place() -> None:
    with pytest.raises(FusionError, match="own name"):
        Layout(np.arange(3.0), [BlockSpec("x", np.zeros((3, 1)), per_frame=1), BlockSpec("x", np.zeros((1, 1)))])
    with pytest.raises(FusionError, match="elements in each"):
        Layout(np.arange(3.0), [BlockSpec("x", np.zeros((4, 1)), per_frame=1)])
    layout = Layout(np.arange(3.0), [BlockSpec("x", np.zeros((3, 1)), per_frame=1)])
    with pytest.raises(FusionError, match="no block"):
        layout.index("y", np.array([0]))
    with pytest.raises(FusionError, match="asked for element"):
        layout.index("x", np.array([3]))


# ---- the swing problem ------------------------------------------------------------------------------------------

def clipping_seed() -> int:
    """The first simulated swing whose gyro clips, so that the weak turn prior is among the factors."""
    return next(seed for seed in range(15) if synth.make_swing(seed).clipped)


@pytest.mark.parametrize("estimate_offset", [False, True])
def test_every_shipped_jacobian_matches_differences(estimate_offset: bool) -> None:
    layout, factors, state = swing_problem(clipping_seed(), estimate_offset=estimate_offset)
    checked = set()
    for factor in factors:
        assert factor.jacobian is not None, f"{factor.name} has no written-out Jacobian"
        values = [state[b][e] for b, e in zip(factor.blocks, factor.elements)]
        kinds = [layout.spec(b).kind for b in factor.blocks]
        dims = [layout.spec(b).dim for b in factor.blocks]
        numeric = numerical_jacobian(factor, values, kinds, dims)
        for slot, (written, differenced) in enumerate(zip(factor.jacobian(*values), numeric)):
            scale = max(1.0, float(np.abs(differenced).max()))
            assert np.allclose(np.broadcast_to(written, differenced.shape), differenced, atol=2e-5 * scale), \
                f"{factor.name}, slot {slot} ({factor.blocks[slot]})"
        checked.add(factor.name)
    expected = {"camera", "depth_bias_walk", "depth_bias_start", "bones", "bone_prior", "hip_centre", "motion",
                "forearm_axis", "gyro", "turn_prior", "mount_prior", "gyro_bias_prior", "points3d", "range"}
    assert expected | ({"offset_prior"} if estimate_offset else set()) == checked


def test_the_bone_factor_curvature_is_its_second_derivative() -> None:
    layout, factors, state = swing_problem(gyro=False, extras=False, frames=slice(40, 46))
    bones = next(f for f in factors if f.name == "bones")
    pa, pb, L = (state[b][e] for b, e in zip(bones.blocks, bones.elements))
    weight = np.random.default_rng(2).uniform(0.5, 2.0, size=(len(pa), 1))
    bend = bones.curvature(pa, pb, L, weight)
    h = 1e-6
    numeric = np.zeros((len(pa), 3, 3))
    for c in range(3):
        step = np.zeros(3)
        step[c] = h
        ahead, behind = bones.jacobian(pa + step, pb, L)[0], bones.jacobian(pa - step, pb, L)[0]
        numeric[:, :, c] = (ahead - behind)[:, 0, :] / (2 * h)
    numeric *= weight[:, :, None]
    assert np.allclose(bend[(0, 0)], numeric, atol=1e-5 * np.abs(numeric).max())
    assert np.allclose(bend[(0, 1)], -numeric, atol=1e-5 * np.abs(numeric).max())
    assert np.allclose(bend[(1, 1)], numeric, atol=1e-5 * np.abs(numeric).max())


def test_the_gradient_and_the_exact_matrix_are_the_cost_derivatives() -> None:
    """Camera, bones and motion on 14 frames: every factor is linear or gives its own curvature, so the exact
    matrix must be the cost's true second derivative, and the safe one can only be larger."""
    layout, factors, state = swing_problem(gyro=False, extras=False, frames=slice(40, 54))
    problem = Problem(layout, factors)
    exact = problem.evaluate(state, exact=True)
    H = dense(exact.ab, exact.B, exact.C)
    rng = np.random.default_rng(3)
    h = 1e-6
    for _ in range(3):
        d = rng.normal(size=layout.n)
        plus = problem.evaluate(layout.retract(state, h * d), exact=True)
        minus = problem.evaluate(layout.retract(state, -h * d), exact=True)
        slope = (plus.cost - minus.cost) / (2 * h)
        assert np.isclose(slope, exact.g @ d, rtol=1e-5, atol=1e-6 * abs(slope))
        bend = (plus.g - minus.g) / (2 * h)
        assert np.allclose(bend, H @ d, atol=1e-5 * np.abs(bend).max())
    safe = problem.evaluate(state)
    assert np.isclose(safe.cost, exact.cost) and np.allclose(safe.g, exact.g)
    gap = np.linalg.eigvalsh(dense(safe.ab, safe.B, safe.C) - H)
    assert gap.min() > -1e-9 * np.abs(H).max()
