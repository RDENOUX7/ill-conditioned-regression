"""Factorisation LU avec pivot partiel et résolution par substitutions.

Pour une matrice carrée A, on calcule une permutation des lignes ``perm``,
une matrice triangulaire inférieure L (diagonale unité) et une matrice
triangulaire supérieure U telles que :

    A[perm] = L @ U

La résolution de A x = b se fait alors en deux substitutions :

    L y = b[perm]   (descente)
    U x = y         (remontée)

Coût : environ 2n³/3 opérations pour la factorisation, puis 2n² par
second membre. Une fois A factorisée, résoudre pour un nouveau b est
donc beaucoup moins cher que tout recommencer.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]


def _as_square_matrix(matrix: ArrayLike) -> FloatArray:
    """Convertit en matrice float64 et vérifie qu'elle est carrée et non vide."""

    array = np.array(matrix, dtype=np.float64)

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("La matrice doit être carrée.")

    if array.size == 0:
        raise ValueError("La matrice ne doit pas être vide.")

    return array


def lu_factor(
    matrix: ArrayLike,
    pivoting: bool = True,
    tol: float = 1e-12,
) -> tuple[IntArray, FloatArray, FloatArray]:
    """
    Factorise A sous la forme A[perm] = L @ U.

    Parameters
    ----------
    matrix : matrice carrée.
    pivoting : si True (par défaut), pivot partiel : à chaque étape, on
        échange les lignes pour placer en pivot le coefficient de plus
        grande valeur absolue de la colonne. Si False, on garde l'ordre
        des lignes (utile pour montrer pourquoi le pivotage est nécessaire).
    tol : seuil relatif. Avec pivotage, un pivot inférieur à
        tol * max|A_ij| est considéré comme nul, et la matrice comme
        singulière. Sans pivotage, seul un pivot exactement nul arrête
        le calcul : on veut pouvoir observer l'effet d'un pivot minuscule.

    Returns
    -------
    perm, L, U
    """

    U = _as_square_matrix(matrix)
    n = U.shape[0]
    L = np.eye(n)
    perm = np.arange(n)

    threshold = tol * float(np.max(np.abs(U))) if pivoting else 0.0

    for k in range(n - 1):
        if pivoting:
            # Ligne du plus grand coefficient (en valeur absolue) sous la diagonale
            pivot_row = k + int(np.argmax(np.abs(U[k:, k])))

            if pivot_row != k:
                U[[k, pivot_row], :] = U[[pivot_row, k], :]
                perm[[k, pivot_row]] = perm[[pivot_row, k]]
                # Les multiplicateurs déjà calculés suivent leur ligne
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        if abs(U[k, k]) <= threshold:
            raise np.linalg.LinAlgError(
                f"Pivot nul ou trop petit à l'étape {k} : matrice singulière."
            )

        # Multiplicateurs, puis élimination sous le pivot (en une opération)
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :, k:] -= np.outer(L[k + 1 :, k], U[k, k:])
        U[k + 1 :, k] = 0.0

    if abs(U[n - 1, n - 1]) <= threshold:
        raise np.linalg.LinAlgError("Dernier pivot nul : matrice singulière.")

    return perm, L, U


def forward_substitution(L: FloatArray, b: FloatArray) -> FloatArray:
    """Résout L y = b, avec L triangulaire inférieure."""

    n = L.shape[0]
    y = np.zeros(n)

    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]

    return y


def back_substitution(U: FloatArray, y: FloatArray) -> FloatArray:
    """Résout U x = y, avec U triangulaire supérieure."""

    n = U.shape[0]
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1 :] @ x[i + 1 :]) / U[i, i]

    return x


def lu_solve_factored(
    perm: IntArray,
    L: FloatArray,
    U: FloatArray,
    b: ArrayLike,
) -> FloatArray:
    """Résout A x = b à partir d'une factorisation déjà calculée."""

    rhs = np.asarray(b, dtype=np.float64)

    if rhs.ndim != 1 or rhs.shape[0] != L.shape[0]:
        raise ValueError("Le second membre doit être un vecteur de taille n.")

    y = forward_substitution(L, rhs[perm])

    return back_substitution(U, y)


def lu_solve(matrix: ArrayLike, b: ArrayLike, pivoting: bool = True) -> FloatArray:
    """Résout A x = b par factorisation LU puis deux substitutions."""

    perm, L, U = lu_factor(matrix, pivoting=pivoting)

    return lu_solve_factored(perm, L, U, b)
