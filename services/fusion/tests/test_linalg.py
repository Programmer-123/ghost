"""fusion.linalg: the bordered banded solver against the same matrix written out in full. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from fusion.linalg import BorderedBand, NotPositiveDefinite, dense


def system(seed: int, n: int = 60, u: int = 7, k: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A random positive-definite [[A, B], [B^T, C]] with A banded: (lower band, B, C, the whole matrix)."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1.0, 1.0, size=(n, n))
    A = 0.5 * (A + A.T)
    i, j = np.indices((n, n))
    A[np.abs(i - j) > u] = 0.0
    A[np.diag_indices(n)] = np.abs(A).sum(axis=1) + 1.0  # its diagonal outweighs each row: positive definite
    B = rng.normal(size=(n, k))
    S = rng.normal(size=(k, k))
    C = B.T @ np.linalg.solve(A, B) + S @ S.T + np.eye(k)
    ab = np.zeros((u + 1, n))
    for d in range(u + 1):
        ab[d, :n - d] = np.diag(A, -d)
    H = np.block([[A, B], [B.T, C]]) if k else A
    return ab, B, C, H


def test_dense_writes_the_same_matrix_out() -> None:
    ab, B, C, H = system(0)
    assert np.allclose(dense(ab, B, C), H)


@pytest.mark.parametrize("k", [0, 4])
def test_solve_matches_a_dense_solve(k: int) -> None:
    ab, B, C, H = system(1, k=k)
    rhs = np.random.default_rng(2).normal(size=len(H))
    assert np.allclose(BorderedBand(ab, B, C).solve(rhs), np.linalg.solve(H, rhs), atol=1e-9)


@pytest.mark.parametrize("first, rows", [(0, 14), (21, 14), (46, 14), (53, 7)])
def test_covariance_matches_the_dense_inverse(first: int, rows: int) -> None:
    ab, B, C, H = system(3)
    rng = np.random.default_rng(4)
    Gx, Gs = rng.normal(size=(rows, 5)), rng.normal(size=(4, 5))
    G = np.zeros((len(H), 5))
    G[first:first + rows] = Gx
    G[60:] = Gs
    assert np.allclose(BorderedBand(ab, B, C).covariance(Gx, Gs, first), G.T @ np.linalg.solve(H, G), atol=1e-10)


def test_covariance_of_the_border_alone() -> None:
    ab, B, C, H = system(5)
    Gs = np.eye(4)
    got = BorderedBand(ab, B, C).covariance(np.zeros((0, 4)), Gs, 60)
    assert np.allclose(got, np.linalg.inv(H)[60:, 60:], atol=1e-10)


def test_covariance_with_no_border() -> None:
    ab, B, C, H = system(6, k=0)
    Gx = np.random.default_rng(7).normal(size=(10, 3))
    G = np.zeros((60, 3))
    G[30:40] = Gx
    assert np.allclose(BorderedBand(ab, B, C).covariance(Gx, np.zeros((0, 3)), 30), G.T @ np.linalg.solve(H, G))


@pytest.mark.parametrize("k", [0, 4])
def test_log_det(k: int) -> None:
    ab, B, C, H = system(8, k=k)
    assert np.isclose(BorderedBand(ab, B, C).log_det(), np.linalg.slogdet(H)[1])


def test_a_matrix_with_no_information_in_one_direction_is_refused() -> None:
    ab, B, C, _ = system(9)
    bad = ab.copy()
    bad[0, 10] = -1.0
    with pytest.raises(NotPositiveDefinite):
        BorderedBand(bad, B, C)
    with pytest.raises(NotPositiveDefinite):
        BorderedBand(ab, B, C - 100.0 * np.eye(4))
