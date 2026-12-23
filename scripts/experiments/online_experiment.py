"""
Expérience : régression Ridge mise à jour en ligne (Sherman-Morrison).

Les observations arrivent une par une. Après chaque arrivée, on compare
la solution mise à jour en ligne à la solution recalculée de zéro sur
toutes les données reçues (ridge_svd), et on mesure l'écart relatif.

Quatre cas :
- données bien conditionnées (5 variables gaussiennes), λ = 1e-3 ;
- polynôme de degré 15 (Vandermonde) avec λ = 1e-3, 1e-6 et 1e-10.

Sherman-Morrison met à jour l'inverse de A^T A + λ I : sa précision
dépend de κ(A^T A + λ I), donc du conditionnement au carré, comme les
équations normales. Le critère de 1e-10 n'est tenu que si λ rend le
problème assez bien conditionné.

On compare aussi le temps total : mise à jour en ligne contre recalcul
complet à chaque arrivée.

Sorties : data/processed/online_experiment.csv,
docs/figures/online_vs_batch.png
"""

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from ill_conditioned_regression.least_squares import vandermonde
from ill_conditioned_regression.online import OnlineRidge
from ill_conditioned_regression.ridge import ridge_svd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "online_experiment.csv"
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "online_vs_batch.png"

N_OBSERVATIONS = 1000
SEED = 0
TOLERANCE = 1e-10


def make_cases() -> list[tuple[str, NDArray[np.float64], NDArray[np.float64], float]]:
    rng = np.random.default_rng(SEED)

    A_good = rng.normal(size=(N_OBSERVATIONS, 5))
    y_good = A_good @ np.arange(1.0, 6.0) + rng.normal(0.0, 0.1, N_OBSERVATIONS)

    x = rng.uniform(0.0, 1.0, N_OBSERVATIONS)
    A_poly = vandermonde(x, 15)
    y_poly = np.sin(2 * np.pi * x) + rng.normal(0.0, 0.2, N_OBSERVATIONS)

    return [
        ("5 variables gaussiennes, λ = 1e-3", A_good, y_good, 1e-3),
        ("Polynôme de degré 15, λ = 1e-3", A_poly, y_poly, 1e-3),
        ("Polynôme de degré 15, λ = 1e-6", A_poly, y_poly, 1e-6),
        ("Polynôme de degré 15, λ = 1e-10", A_poly, y_poly, 1e-10),
    ]


def run_case(
    A: NDArray[np.float64], y: NDArray[np.float64], lam: float
) -> tuple[NDArray[np.float64], float, float]:
    """Écart relatif après chaque arrivée, temps en ligne et temps de recalcul."""

    model = OnlineRidge(n_features=A.shape[1], lam=lam)
    online_solutions = np.empty_like(A)

    start = time.perf_counter()
    for t in range(A.shape[0]):
        online_solutions[t] = model.update(A[t], float(y[t]))
    online_time = time.perf_counter() - start

    batch_solutions = np.empty_like(A)
    start = time.perf_counter()
    for t in range(A.shape[0]):
        batch_solutions[t] = ridge_svd(A[: t + 1], y[: t + 1], lam)
    batch_time = time.perf_counter() - start

    gaps = np.linalg.norm(online_solutions - batch_solutions, axis=1) / np.linalg.norm(
        batch_solutions, axis=1
    )

    return gaps, online_time, batch_time


def main() -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    rows = []

    print(f"{'Cas':<36} {'κ(AᵀA+λI)':>11} {'écart max':>10} {'≤ 1e-10':>8} "
          f"{'en ligne':>9} {'recalcul':>9}")

    for name, A, y, lam in make_cases():
        gaps, online_time, batch_time = run_case(A, y, lam)
        kappa = float(np.linalg.cond(A.T @ A + lam * np.eye(A.shape[1])))
        ok = bool(gaps.max() <= TOLERANCE)

        rows.append([name, lam, kappa, gaps.max(), ok, online_time, batch_time])
        print(f"{name:<36} {kappa:>11.1e} {gaps.max():>10.1e} {'oui' if ok else 'non':>8} "
              f"{online_time:>8.3f}s {batch_time:>8.3f}s")

        ax.semilogy(np.arange(1, N_OBSERVATIONS + 1), gaps,
                    label=f"{name} (κ ≈ {kappa:.0e})")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "lambda", "kappa_AtA_plus_lambda", "max_relative_gap",
                         "within_1e-10", "online_time_s", "batch_time_s"])
        writer.writerows(rows)

    ax.axhline(TOLERANCE, color="black", linestyle="--", label="Critère : 1e-10")
    ax.axhline(float(np.finfo(np.float64).eps), color="gray", linestyle=":",
               label="Précision machine ε")
    ax.set_xlabel("Nombre d'observations reçues")
    ax.set_ylabel("Écart relatif entre solution en ligne et solution recalculée")
    ax.set_title("Mise à jour en ligne par Sherman-Morrison")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)

    print(f"\nRésultats : {CSV_PATH}\nFigure : {FIGURE_PATH}")


if __name__ == "__main__":
    main()
