import numpy as np
import pytest

from ill_conditioned_regression.least_squares import (
    METHODS,
    pseudo_inverse,
    solve_normal_cholesky,
    solve_qr,
    vandermonde,
)


def well_conditioned_problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(50, 5))
    b = rng.normal(size=50)

    return A, b


@pytest.mark.parametrize("name", list(METHODS))
def test_methods_agree_on_well_conditioned_problem(name: str) -> None:
    """Sur un problème bien conditionné, les cinq méthodes coïncident."""

    A, b = well_conditioned_problem()
    reference = np.linalg.lstsq(A, b, rcond=None)[0]

    np.testing.assert_allclose(METHODS[name](A, b), reference, rtol=1e-10)


@pytest.mark.parametrize("name", list(METHODS))
def test_residual_is_orthogonal_to_columns(name: str) -> None:
    """Condition d'optimalité : A^T (b - A x) = 0."""

    A, b = well_conditioned_problem(seed=1)
    x = METHODS[name](A, b)

    np.testing.assert_allclose(A.T @ (b - A @ x), np.zeros(5), atol=1e-10)


@pytest.mark.parametrize("name", list(METHODS))
def test_exact_data_is_recovered(name: str) -> None:
    """Sans bruit (b = A c), toutes les méthodes retrouvent c."""

    rng = np.random.default_rng(2)
    A = rng.normal(size=(30, 4))
    c = np.array([1.0, -2.0, 0.5, 3.0])

    np.testing.assert_allclose(METHODS[name](A, A @ c), c, rtol=1e-10)


def test_vandermonde() -> None:
    V = vandermonde([1.0, 2.0, 3.0], degree=2)

    np.testing.assert_array_equal(V, [[1, 1, 1], [1, 2, 4], [1, 3, 9]])


def test_pseudo_inverse_matches_numpy() -> None:
    A, _ = well_conditioned_problem(seed=3)

    np.testing.assert_allclose(pseudo_inverse(A), np.linalg.pinv(A), atol=1e-12)


def test_pseudo_inverse_of_rank_deficient_matrix() -> None:
    """Propriété de Moore-Penrose A A⁺ A = A, même si A n'est pas de rang plein."""

    A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    A_plus = pseudo_inverse(A)

    np.testing.assert_allclose(A @ A_plus @ A, A, atol=1e-12)


def test_cholesky_fails_on_rank_deficient_matrix() -> None:
    """Si les colonnes sont liées, A^T A n'est pas définie positive."""

    A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])

    with pytest.raises(np.linalg.LinAlgError):
        solve_normal_cholesky(A, [1.0, 2.0, 3.0])


def test_underdetermined_system_is_rejected() -> None:
    with pytest.raises(ValueError):
        solve_qr(np.ones((2, 3)), [1.0, 2.0])
