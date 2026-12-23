"""Factorisation de Cholesky des matrices symétriques définies positives.

Une matrice A est symétrique définie positive (SDP) si A = A^T et
x^T A x > 0 pour tout x non nul. Elle s'écrit alors de façon unique

    A = L @ L.T

avec L triangulaire inférieure à diagonale strictement positive.

Par rapport à LU :
- environ n³/3 opérations au lieu de 2n³/3 (deux fois moins) ;
- aucun pivotage nécessaire : la méthode est stable pour toute matrice SDP ;
- une seule matrice triangulaire à stocker.

En statistique, les matrices SDP sont partout : matrices de covariance,
matrice X^T X des équations normales quand les colonnes de X sont
indépendantes, matrices de Gram des méthodes à noyaux.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ill_conditioned_regression.lu import back_substitution, forward_substitution

FloatArray = NDArray[np.float64]


def cholesky_factor(matrix: ArrayLike, symmetry_tol: float = 1e-12) -> FloatArray:
    """
    Calcule L triangulaire inférieure telle que A = L @ L.T.

    Raises
    ------
    ValueError : la matrice n'est pas carrée ou pas symétrique.
    numpy.linalg.LinAlgError : la matrice n'est pas définie positive
        (un terme diagonal négatif ou nul apparaît pendant le calcul).
    """

    A = np.array(matrix, dtype=np.float64)

    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.size == 0:
        raise ValueError("La matrice doit être carrée et non vide.")

    scale = float(np.max(np.abs(A)))

    if not np.allclose(A, A.T, rtol=0.0, atol=symmetry_tol * max(scale, 1.0)):
        raise ValueError("La matrice doit être symétrique.")

    n = A.shape[0]
    L = np.zeros((n, n))

    for j in range(n):
        # Terme diagonal : l_jj² = a_jj - somme des l_jk² déjà calculés
        diagonal = A[j, j] - L[j, :j] @ L[j, :j]

        if diagonal <= 0.0:
            raise np.linalg.LinAlgError(
                f"Matrice non définie positive (pivot {diagonal:.3e} à l'étape {j})."
            )

        L[j, j] = np.sqrt(diagonal)

        # Colonne sous la diagonale, toutes les lignes d'un coup
        L[j + 1 :, j] = (A[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j]) / L[j, j]

    return L


def cholesky_solve_factored(L: FloatArray, b: ArrayLike) -> FloatArray:
    """Résout A x = b à partir de A = L @ L.T : L y = b, puis L^T x = y."""

    rhs = np.asarray(b, dtype=np.float64)

    if rhs.ndim != 1 or rhs.shape[0] != L.shape[0]:
        raise ValueError("Le second membre doit être un vecteur de taille n.")

    y = forward_substitution(L, rhs)

    return back_substitution(L.T, y)


def cholesky_solve(matrix: ArrayLike, b: ArrayLike) -> FloatArray:
    """Résout A x = b pour A symétrique définie positive."""

    return cholesky_solve_factored(cholesky_factor(matrix), b)
