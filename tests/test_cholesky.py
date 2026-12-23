import numpy as np
import pytest
import scipy.linalg
from hypothesis import given, settings
from hypothesis import strategies as st

from ill_conditioned_regression.cholesky import cholesky_factor, cholesky_solve


def random_spd(n: int, seed: int) -> np.ndarray:
    """Matrice SDP bien conditionnée : X^T X + n I."""

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n, n))

    return X.T @ X + n * np.eye(n)


def test_factorisation_reconstructs_matrix() -> None:
    A = np.array([[4.0, 2.0, 2.0], [2.0, 5.0, 3.0], [2.0, 3.0, 6.0]])

    L = cholesky_factor(A)

    np.testing.assert_allclose(L @ L.T, A, atol=1e-12)
    np.testing.assert_allclose(L, np.tril(L))
    assert np.all(np.diag(L) > 0)


def test_matches_numpy_cholesky() -> None:
    """Le facteur est unique : il doit coïncider avec celui de NumPy."""

    for n in range(1, 16):
        A = random_spd(n, seed=n)

        np.testing.assert_allclose(cholesky_factor(A), np.linalg.cholesky(A), atol=1e-10)


def test_matches_scipy_cho_solve() -> None:
    rng = np.random.default_rng(7)

    for n in range(1, 16):
        A = random_spd(n, seed=100 + n)
        b = rng.normal(size=n)

        expected = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A), b)

        np.testing.assert_allclose(cholesky_solve(A, b), expected, rtol=1e-10)


def test_covariance_matrix() -> None:
    """Cas statistique : une matrice de covariance empirique est SDP."""

    rng = np.random.default_rng(3)
    data = rng.normal(size=(500, 4))
    covariance = np.cov(data, rowvar=False)

    L = cholesky_factor(covariance)

    np.testing.assert_allclose(L @ L.T, covariance, atol=1e-12)


def test_not_positive_definite_is_rejected() -> None:
    """[[1, 2], [2, 1]] est symétrique mais a une valeur propre négative (-1)."""

    with pytest.raises(np.linalg.LinAlgError):
        cholesky_factor([[1.0, 2.0], [2.0, 1.0]])


def test_singular_is_rejected() -> None:
    """Semi-définie positive mais singulière : pas de factorisation."""

    with pytest.raises(np.linalg.LinAlgError):
        cholesky_factor([[1.0, 1.0], [1.0, 1.0]])


def test_non_symmetric_is_rejected() -> None:
    with pytest.raises(ValueError):
        cholesky_factor([[2.0, 1.0], [0.0, 2.0]])


def test_invalid_shapes_are_rejected() -> None:
    with pytest.raises(ValueError):
        cholesky_factor([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError):
        cholesky_solve(np.eye(2), [1.0, 2.0, 3.0])


@given(n=st.integers(min_value=1, max_value=12), seed=st.integers(0, 10_000))
@settings(max_examples=100)
def test_small_residual(n: int, seed: int) -> None:
    A = random_spd(n, seed)
    b = np.random.default_rng(seed + 1).normal(size=n)

    x = cholesky_solve(A, b)

    assert np.linalg.norm(A @ x - b) <= 1e-12 * np.linalg.norm(A) * np.linalg.norm(x) * n
