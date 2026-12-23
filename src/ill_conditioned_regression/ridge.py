"""Régularisation de Tikhonov (régression Ridge) par la SVD.

Ridge minimise ||A x - b||² + λ ||x||², avec λ >= 0. Sa solution vérifie

    (A^T A + λ I) x = A^T b.

Avec la SVD A = U Σ V^T, elle s'écrit directement :

    x_λ = sum_i  σ_i / (σ_i² + λ) * (u_i^T b) * v_i

À comparer avec les moindres carrés ordinaires (λ = 0), où le coefficient
vaut 1 / σ_i et explose quand σ_i est petite. Ridge revient à multiplier
chaque terme par un facteur de filtrage

    f_i = σ_i² / (σ_i² + λ)  ∈ [0, 1] :

- f_i ≈ 1 si σ_i² >> λ : la direction est conservée ;
- f_i ≈ σ_i² / λ ≈ 0 si σ_i² << λ : la direction est coupée.

Ridge est donc un filtre passe-haut sur les valeurs singulières : il
supprime les directions instables, celles qui amplifient le bruit.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _check_lambda(lam: float) -> None:
    if lam < 0:
        raise ValueError("λ doit être positif ou nul.")


def filter_factors(singular_values: ArrayLike, lam: float) -> FloatArray:
    """Facteurs de filtrage f_i = σ_i² / (σ_i² + λ)."""

    _check_lambda(lam)
    sigma = np.asarray(singular_values, dtype=np.float64)

    return sigma**2 / (sigma**2 + lam)


def ridge_svd(A: ArrayLike, b: ArrayLike, lam: float) -> FloatArray:
    """Solution Ridge x_λ = V diag(σ / (σ² + λ)) U^T b."""

    _check_lambda(lam)
    A_array = np.asarray(A, dtype=np.float64)
    b_array = np.asarray(b, dtype=np.float64)

    if A_array.ndim != 2 or b_array.ndim != 1 or b_array.shape[0] != A_array.shape[0]:
        raise ValueError("Dimensions de A et b incompatibles.")

    U, sigma, Vt = np.linalg.svd(A_array, full_matrices=False)

    if lam == 0.0 and np.any(sigma == 0.0):
        raise np.linalg.LinAlgError("λ = 0 et A n'est pas de rang plein.")

    coefficients = sigma / (sigma**2 + lam)

    return Vt.T @ (coefficients * (U.T @ b_array))


def ridge_path(A: ArrayLike, b: ArrayLike, lambdas: ArrayLike) -> FloatArray:
    """
    Solutions Ridge pour plusieurs λ, avec une seule SVD.

    Renvoie une matrice de taille (nombre de λ, nombre de colonnes de A).
    C'est l'intérêt pratique de la SVD : une fois calculée, changer λ ne
    coûte presque rien.
    """

    A_array = np.asarray(A, dtype=np.float64)
    b_array = np.asarray(b, dtype=np.float64)
    lambda_array = np.asarray(lambdas, dtype=np.float64)

    if np.any(lambda_array < 0):
        raise ValueError("λ doit être positif ou nul.")

    U, sigma, Vt = np.linalg.svd(A_array, full_matrices=False)
    projections = U.T @ b_array

    coefficients = sigma / (sigma**2 + lambda_array[:, None])

    return (coefficients * projections) @ Vt


def ridge_loocv(A: ArrayLike, b: ArrayLike, lambdas: ArrayLike) -> FloatArray:
    """
    Erreur de validation croisée « leave-one-out » de Ridge, pour chaque λ.

    Retirer l'observation i et réajuster le modèle donne une erreur de
    prédiction sur i égale à r_i / (1 - H_ii), où r = b - A x_λ est le
    résidu sur toutes les données et H = A (A^T A + λ I)⁻¹ A^T la matrice
    « chapeau ». Avec la SVD, H = U diag(f) U^T : on obtient les n
    réajustements sans en calculer aucun.

    Renvoie l'erreur quadratique moyenne de validation pour chaque λ.
    Si un levier H_ii vaut 1 (le modèle passe obligatoirement par le
    point i, ce qui arrive pour λ = 0 en quasi-interpolation), l'erreur
    vaut +inf : ce point ne peut pas être prédit sans lui-même.
    """

    A_array = np.asarray(A, dtype=np.float64)
    b_array = np.asarray(b, dtype=np.float64)
    lambda_array = np.asarray(lambdas, dtype=np.float64)

    if np.any(lambda_array < 0):
        raise ValueError("λ doit être positif ou nul.")

    U, sigma, _ = np.linalg.svd(A_array, full_matrices=False)
    projections = U.T @ b_array
    errors = np.empty(lambda_array.shape[0])

    for k, lam in enumerate(lambda_array):
        factors = sigma**2 / (sigma**2 + lam)
        fitted = U @ (factors * projections)
        leverage = (U**2) @ factors  # diagonale de H
        with np.errstate(divide="ignore", invalid="ignore"):
            residuals = (b_array - fitted) / (1.0 - leverage)
        errors[k] = np.mean(residuals**2) if np.all(np.isfinite(residuals)) else np.inf

    return errors
