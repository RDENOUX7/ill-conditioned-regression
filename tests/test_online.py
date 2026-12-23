import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ill_conditioned_regression.online import (
    OnlineRidge,
    sherman_morrison_update,
    weighted_least_squares,
)
from ill_conditioned_regression.ridge import ridge_svd


def test_sherman_morrison_formula() -> None:
    """(M + a a^T)⁻¹ calculée par la formule = inverse directe."""

    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 4))
    M = X.T @ X + np.eye(4)
    a = rng.normal(size=4)

    updated = sherman_morrison_update(np.linalg.inv(M), a)

    np.testing.assert_allclose(updated, np.linalg.inv(M + np.outer(a, a)), rtol=1e-12)


def test_online_equals_batch_after_each_observation() -> None:
    """Critère du projet : égalité avec la solution recalculée, à 1e-10 près."""

    rng = np.random.default_rng(1)
    A = rng.normal(size=(200, 5))
    y = A @ np.array([1.0, -2.0, 0.5, 3.0, 0.0]) + rng.normal(0, 0.1, 200)
    lam = 1e-3

    model = OnlineRidge(n_features=5, lam=lam)

    for t in range(200):
        online = model.update(A[t], float(y[t]))
        batch = ridge_svd(A[: t + 1], y[: t + 1], lam)

        assert np.linalg.norm(online - batch) <= 1e-10 * max(np.linalg.norm(batch), 1.0)


def test_weighted_update_matches_weighted_ridge() -> None:
    rng = np.random.default_rng(2)
    A = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    w = rng.uniform(0.1, 5.0, size=50)
    lam = 0.5

    model = OnlineRidge(n_features=3, lam=lam)
    for a, target, weight in zip(A, y, w, strict=True):
        model.update(a, float(target), float(weight))

    W = np.diag(w)
    expected = np.linalg.solve(A.T @ W @ A + lam * np.eye(3), A.T @ W @ y)

    np.testing.assert_allclose(model.coefficients, expected, rtol=1e-10)


def test_weighted_least_squares() -> None:
    """Poids égaux = moindres carrés ordinaires ; sinon, équations normales pondérées."""

    rng = np.random.default_rng(3)
    A = rng.normal(size=(40, 4))
    b = rng.normal(size=40)

    np.testing.assert_allclose(
        weighted_least_squares(A, b, np.ones(40)),
        np.linalg.lstsq(A, b, rcond=None)[0],
        rtol=1e-10,
    )

    w = rng.uniform(0.5, 2.0, size=40)
    expected = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * b))

    np.testing.assert_allclose(weighted_least_squares(A, b, w), expected, rtol=1e-10)


def test_weights_reduce_influence_of_noisy_points() -> None:
    """Un point aberrant avec un poids faible ne déforme presque plus la droite."""

    x = np.linspace(0, 1, 20)
    A = np.column_stack([np.ones(20), x])
    b = 2 + 3 * x
    b[10] += 50.0  # point aberrant

    weights = np.ones(20)
    weights[10] = 1e-6

    unweighted = weighted_least_squares(A, b, np.ones(20))
    weighted = weighted_least_squares(A, b, weights)

    assert np.linalg.norm(weighted - [2, 3]) < 1e-3
    assert np.linalg.norm(unweighted - [2, 3]) > 1.0


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        OnlineRidge(n_features=3, lam=0.0)

    model = OnlineRidge(n_features=3, lam=1.0)

    with pytest.raises(ValueError):
        model.update([1.0, 2.0], 1.0)

    with pytest.raises(ValueError):
        weighted_least_squares(np.ones((3, 2)), np.ones(3), [1.0, -1.0, 1.0])


@given(seed=st.integers(0, 10_000), n=st.integers(1, 6))
@settings(max_examples=50)
def test_online_equals_batch_property(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(30, n))
    y = rng.normal(size=30)

    model = OnlineRidge(n_features=n, lam=0.1)
    for a, target in zip(A, y, strict=True):
        model.update(a, float(target))

    np.testing.assert_allclose(model.coefficients, ridge_svd(A, y, 0.1), rtol=1e-9, atol=1e-12)
