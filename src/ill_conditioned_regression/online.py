"""Moindres carrés pondérés et mise à jour en ligne par Sherman-Morrison.

1. Moindres carrés pondérés : min sum_i w_i (a_i^T x - b_i)², avec w_i > 0.
   On se ramène aux moindres carrés ordinaires en multipliant chaque ligne
   par √w_i, puis on résout par QR. Utile quand les observations n'ont pas
   toutes la même précision : on donne un poids w_i = 1 / variance_i.

2. Mise à jour en ligne. On maintient P = (A^T A + λ I)⁻¹ et la solution
   Ridge x. Quand une observation (a, y) arrive, la formule de
   Sherman-Morrison donne la nouvelle inverse sans rien recalculer :

       (M + a a^T)⁻¹ = M⁻¹ - (M⁻¹ a)(M⁻¹ a)^T / (1 + a^T M⁻¹ a)

   Coût d'une mise à jour : O(n²) pour n inconnues, au lieu de O(m n²)
   pour tout recalculer sur m observations. C'est l'algorithme des
   moindres carrés récursifs (RLS), utilisé en traitement du signal et
   pour les modèles qui apprennent au fil de l'eau.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ill_conditioned_regression.least_squares import solve_qr

FloatArray = NDArray[np.float64]


def weighted_least_squares(A: ArrayLike, b: ArrayLike, weights: ArrayLike) -> FloatArray:
    """Résout min sum_i w_i (a_i^T x - b_i)² en se ramenant à QR."""

    A_array = np.asarray(A, dtype=np.float64)
    b_array = np.asarray(b, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    if w.ndim != 1 or w.shape[0] != A_array.shape[0]:
        raise ValueError("Il faut un poids par observation.")

    if np.any(w <= 0):
        raise ValueError("Les poids doivent être strictement positifs.")

    root = np.sqrt(w)

    return solve_qr(A_array * root[:, None], b_array * root)


def sherman_morrison_update(P: FloatArray, a: FloatArray, weight: float = 1.0) -> FloatArray:
    """
    Renvoie (M + w a a^T)⁻¹ à partir de P = M⁻¹ (M symétrique).

    Le poids w permet d'ajouter une observation pondérée.
    """

    Pa = P @ a
    denominator = 1.0 + weight * (a @ Pa)

    return P - weight * np.outer(Pa, Pa) / denominator


class OnlineRidge:
    """
    Régression Ridge mise à jour observation par observation.

    Après avoir reçu les observations (a_1, y_1), ..., (a_t, y_t), la
    solution vaut exactement (A_t^T A_t + λ I)⁻¹ A_t^T y_t, comme si l'on
    avait tout recalculé, mais chaque mise à jour ne coûte que O(n²).

    On part de P = I / λ et x = 0 : c'est la solution Ridge sans aucune
    donnée. λ doit donc être strictement positif.
    """

    def __init__(self, n_features: int, lam: float) -> None:
        if n_features <= 0:
            raise ValueError("Il faut au moins une variable.")

        if lam <= 0:
            raise ValueError("λ doit être strictement positif pour démarrer sans données.")

        self.P: FloatArray = np.eye(n_features) / lam
        self.coefficients: FloatArray = np.zeros(n_features)
        self.n_observations = 0

    def update(self, a: ArrayLike, y: float, weight: float = 1.0) -> FloatArray:
        """Intègre une observation (a, y) et renvoie la nouvelle solution."""

        a_array = np.asarray(a, dtype=np.float64)

        if a_array.shape != self.coefficients.shape:
            raise ValueError("L'observation n'a pas le bon nombre de variables.")

        if weight <= 0:
            raise ValueError("Le poids doit être strictement positif.")

        Pa = self.P @ a_array
        gain = weight * Pa / (1.0 + weight * (a_array @ Pa))

        # Correction proportionnelle à l'erreur de prédiction sur la nouvelle donnée
        prediction_error = y - a_array @ self.coefficients
        self.coefficients = self.coefficients + gain * prediction_error
        self.P = self.P - np.outer(gain, Pa)
        self.n_observations += 1

        return self.coefficients
