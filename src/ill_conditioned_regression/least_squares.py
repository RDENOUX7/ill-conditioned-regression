"""Cinq façons de résoudre le problème des moindres carrés min ||A x - b||.

Toutes donnent la même solution en arithmétique exacte, mais pas en
virgule flottante :

- équations normales : A^T A x = A^T b, résolues par LU.
  Rapide, mais forme A^T A, dont le conditionnement vaut κ(A)².
- équations normales par Cholesky : même système, A^T A étant SDP.
  Deux fois moins cher, mais échoue dès que A^T A n'est plus
  numériquement définie positive.
- QR : A = QR, puis R x = Q^T b. Travaille directement avec κ(A).
- SVD : A = U Σ V^T, puis x = V Σ⁻¹ U^T b. La plus coûteuse, la plus
  robuste, et elle montre la contribution de chaque valeur singulière.
- np.linalg.lstsq : la référence de NumPy (SVD de LAPACK).
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ill_conditioned_regression.cholesky import cholesky_solve
from ill_conditioned_regression.lu import (
    back_substitution,
    lu_factor,
    lu_solve_factored,
)

FloatArray = NDArray[np.float64]


def _check_system(A: ArrayLike, b: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Vérifie un problème surdéterminé : A de taille m x n avec m >= n."""

    A_array = np.asarray(A, dtype=np.float64)
    b_array = np.asarray(b, dtype=np.float64)

    if A_array.ndim != 2 or A_array.size == 0:
        raise ValueError("A doit être une matrice non vide.")

    if A_array.shape[0] < A_array.shape[1]:
        raise ValueError("Il faut au moins autant d'observations que d'inconnues.")

    if b_array.ndim != 1 or b_array.shape[0] != A_array.shape[0]:
        raise ValueError("b doit être un vecteur de taille m.")

    return A_array, b_array


def vandermonde(x: ArrayLike, degree: int) -> FloatArray:
    """Matrice de Vandermonde : colonnes 1, x, x², ..., x^degree."""

    points = np.asarray(x, dtype=np.float64)

    if points.ndim != 1 or degree < 0:
        raise ValueError("x doit être un vecteur et degree un entier positif.")

    return np.vander(points, degree + 1, increasing=True)


def solve_normal_equations(A: ArrayLike, b: ArrayLike) -> FloatArray:
    """
    Résout A^T A x = A^T b par LU avec pivot partiel.

    Le seuil de singularité est mis à zéro (tol=0.0) : on veut observer
    l'erreur grandir quand A^T A devient mal conditionnée, pas un refus.
    """

    A_array, b_array = _check_system(A, b)
    perm, L, U = lu_factor(A_array.T @ A_array, tol=0.0)

    return lu_solve_factored(perm, L, U, A_array.T @ b_array)


def solve_normal_cholesky(A: ArrayLike, b: ArrayLike) -> FloatArray:
    """Résout A^T A x = A^T b par Cholesky (peut lever LinAlgError)."""

    A_array, b_array = _check_system(A, b)

    return cholesky_solve(A_array.T @ A_array, A_array.T @ b_array)


def solve_qr(A: ArrayLike, b: ArrayLike) -> FloatArray:
    """Résout R x = Q^T b, avec A = QR (Householder, forme réduite)."""

    A_array, b_array = _check_system(A, b)
    Q, R = np.linalg.qr(A_array, mode="reduced")

    return back_substitution(R, Q.T @ b_array)


def solve_svd(A: ArrayLike, b: ArrayLike) -> FloatArray:
    """x = sum_i (u_i^T b / sigma_i) v_i, sur toutes les valeurs singulières."""

    A_array, b_array = _check_system(A, b)
    U, sigma, Vt = np.linalg.svd(A_array, full_matrices=False)

    if np.any(sigma == 0.0):
        raise np.linalg.LinAlgError("A n'est pas de rang plein.")

    return Vt.T @ ((U.T @ b_array) / sigma)


def solve_lstsq(A: ArrayLike, b: ArrayLike) -> FloatArray:
    """Référence : numpy.linalg.lstsq."""

    A_array, b_array = _check_system(A, b)
    solution, *_ = np.linalg.lstsq(A_array, b_array, rcond=None)

    return solution


def pseudo_inverse(A: ArrayLike, rcond: float = 1e-15) -> FloatArray:
    """
    Pseudo-inverse de Moore-Penrose A⁺ = V Σ⁺ U^T.

    Les valeurs singulières inférieures à rcond * sigma_max sont traitées
    comme nulles : leur inverse est remplacé par 0 au lieu d'exploser.
    """

    A_array = np.asarray(A, dtype=np.float64)
    U, sigma, Vt = np.linalg.svd(A_array, full_matrices=False)

    inverse_sigma = np.zeros_like(sigma)
    keep = sigma > rcond * sigma[0]
    inverse_sigma[keep] = 1.0 / sigma[keep]

    return (Vt.T * inverse_sigma) @ U.T


METHODS: dict[str, Callable[[ArrayLike, ArrayLike], FloatArray]] = {
    "Équations normales (LU)": solve_normal_equations,
    "Équations normales (Cholesky)": solve_normal_cholesky,
    "QR": solve_qr,
    "SVD": solve_svd,
    "np.linalg.lstsq": solve_lstsq,
}
