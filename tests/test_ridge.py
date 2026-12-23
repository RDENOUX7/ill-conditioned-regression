import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ill_conditioned_regression.ridge import (
    filter_factors,
    ridge_loocv,
    ridge_path,
    ridge_svd,
)


def problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    return rng.normal(size=(40, 6)), rng.normal(size=40)


def test_lambda_zero_gives_least_squares() -> None:
    A, b = problem()

    np.testing.assert_allclose(
        ridge_svd(A, b, 0.0), np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-10
    )


def test_matches_regularized_normal_equations() -> None:
    """La formule SVD résout bien (A^T A + λ I) x = A^T b."""

    A, b = problem(seed=1)
    lam = 2.5

    expected = np.linalg.solve(A.T @ A + lam * np.eye(6), A.T @ b)

    np.testing.assert_allclose(ridge_svd(A, b, lam), expected, rtol=1e-10)


def test_matches_augmented_least_squares() -> None:
    """
    Ridge = moindres carrés ordinaires sur le système augmenté
    [A ; √λ I] x ≈ [b ; 0].
    """

    A, b = problem(seed=2)
    lam = 0.7

    A_augmented = np.vstack([A, np.sqrt(lam) * np.eye(6)])
    b_augmented = np.concatenate([b, np.zeros(6)])
    expected = np.linalg.lstsq(A_augmented, b_augmented, rcond=None)[0]

    np.testing.assert_allclose(ridge_svd(A, b, lam), expected, rtol=1e-10)


def test_filter_factors() -> None:
    sigma = np.array([10.0, 1.0, 0.1])

    np.testing.assert_allclose(filter_factors(sigma, 0.0), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(filter_factors(sigma, 1.0), [100 / 101, 0.5, 0.01 / 1.01])


def test_ridge_path_matches_individual_solutions() -> None:
    A, b = problem(seed=3)
    lambdas = [0.0, 0.1, 1.0, 10.0]

    path = ridge_path(A, b, lambdas)

    for row, lam in zip(path, lambdas, strict=True):
        np.testing.assert_allclose(row, ridge_svd(A, b, lam), rtol=1e-12)


def test_large_lambda_shrinks_to_zero() -> None:
    A, b = problem(seed=4)

    assert np.linalg.norm(ridge_svd(A, b, 1e12)) < 1e-9


def test_negative_lambda_is_rejected() -> None:
    A, b = problem()

    with pytest.raises(ValueError):
        ridge_svd(A, b, -1.0)

    with pytest.raises(ValueError):
        filter_factors([1.0], -1.0)


def test_rank_deficient_matrix_is_solvable_with_positive_lambda() -> None:
    """Avec λ > 0, Ridge est défini même si les colonnes sont liées."""

    A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    b = np.array([1.0, 2.0, 3.0])

    x = ridge_svd(A, b, 1e-3)

    assert np.all(np.isfinite(x))
    np.testing.assert_allclose(A @ x, b, atol=1e-3)


@given(seed=st.integers(0, 10_000), lam1=st.floats(0.0, 100.0), lam2=st.floats(0.0, 100.0))
@settings(max_examples=100)
def test_coefficient_norm_decreases_with_lambda(seed: int, lam1: float, lam2: float) -> None:
    """Propriété : plus λ est grand, plus la norme de la solution est petite."""

    A, b = problem(seed)
    small, large = sorted((lam1, lam2))

    assert np.linalg.norm(ridge_svd(A, b, large)) <= np.linalg.norm(ridge_svd(A, b, small)) + 1e-12


def test_loocv_matches_brute_force() -> None:
    """La formule r_i / (1 - H_ii) donne exactement l'erreur obtenue en
    retirant réellement chaque observation et en réajustant le modèle."""

    A, b = problem(seed=5)
    lambdas = np.array([0.0, 0.01, 1.0, 50.0])

    brute_force = []
    for lam in lambdas:
        squared_errors = []
        for i in range(A.shape[0]):
            keep = np.arange(A.shape[0]) != i
            x = ridge_svd(A[keep], b[keep], float(lam))
            squared_errors.append((b[i] - A[i] @ x) ** 2)
        brute_force.append(np.mean(squared_errors))

    np.testing.assert_allclose(ridge_loocv(A, b, lambdas), brute_force, rtol=1e-8)
