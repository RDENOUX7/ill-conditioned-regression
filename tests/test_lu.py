import numpy as np
import pytest
import scipy.linalg
from hypothesis import given, settings
from hypothesis import strategies as st

from ill_conditioned_regression.lu import (
    back_substitution,
    forward_substitution,
    lu_factor,
    lu_solve,
)


def test_factorisation_reconstructs_matrix() -> None:
    """A[perm] = L @ U, avec L triangulaire inférieure à diagonale unité."""

    A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])

    perm, L, U = lu_factor(A)

    np.testing.assert_allclose(A[perm], L @ U, atol=1e-12)
    np.testing.assert_allclose(L, np.tril(L))
    np.testing.assert_allclose(np.diag(L), np.ones(3))
    np.testing.assert_allclose(U, np.triu(U))


def test_partial_pivoting_bounds_multipliers() -> None:
    """Avec le pivot partiel, tous les multiplicateurs vérifient |l_ij| <= 1."""

    rng = np.random.default_rng(0)
    A = rng.normal(size=(8, 8))

    _, L, _ = lu_factor(A)

    assert np.all(np.abs(L) <= 1.0 + 1e-15)


def test_matches_scipy_lu_solve() -> None:
    """Même solution que scipy.linalg.lu_solve sur des matrices aléatoires."""

    rng = np.random.default_rng(42)

    for n in range(1, 21):
        A = rng.normal(size=(n, n))
        b = rng.normal(size=n)

        expected = scipy.linalg.lu_solve(scipy.linalg.lu_factor(A), b)

        np.testing.assert_allclose(lu_solve(A, b), expected, rtol=1e-8, atol=1e-10)


def test_pivoting_is_necessary() -> None:
    """
    Sans pivotage, un pivot minuscule détruit la solution.

    Pour A = [[1e-20, 1], [1, 1]] et b = [1, 2], la solution exacte vaut
    environ x = (1, 1). Sans échange de lignes, le multiplicateur 1e20
    fait disparaître l'information de la deuxième ligne.
    """

    A = np.array([[1e-20, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])

    with_pivoting = lu_solve(A, b, pivoting=True)
    without_pivoting = lu_solve(A, b, pivoting=False)

    np.testing.assert_allclose(with_pivoting, [1.0, 1.0], atol=1e-12)
    assert abs(without_pivoting[0] - 1.0) > 0.5


def test_substitutions() -> None:
    """Les substitutions résolvent bien les systèmes triangulaires."""

    L = np.array([[2.0, 0.0], [3.0, 1.0]])
    U = np.array([[2.0, 3.0], [0.0, 1.0]])
    b = np.array([4.0, 7.0])

    np.testing.assert_allclose(L @ forward_substitution(L, b), b)
    np.testing.assert_allclose(U @ back_substitution(U, b), b)


def test_singular_matrix_is_rejected() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        lu_factor([[1.0, 2.0], [2.0, 4.0]])


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        lu_factor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with pytest.raises(ValueError):
        lu_solve(np.eye(3), [1.0, 2.0])


def test_input_is_not_modified() -> None:
    A = np.array([[0.0, 1.0], [1.0, 1.0]])
    copy = A.copy()

    lu_factor(A)

    np.testing.assert_array_equal(A, copy)


@given(n=st.integers(min_value=1, max_value=12), seed=st.integers(0, 10_000))
@settings(max_examples=100)
def test_small_residual(n: int, seed: int) -> None:
    """Propriété : le résidu relatif ||Ax - b|| / ||b|| reste de l'ordre de epsilon."""

    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n)) + n * np.eye(n)  # bien conditionnée
    b = rng.normal(size=n)

    x = lu_solve(A, b)

    assert np.linalg.norm(A @ x - b) <= 1e-12 * np.linalg.norm(b) * n
