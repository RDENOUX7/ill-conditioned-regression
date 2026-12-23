"""
Expérience : ajustement polynomial de degré croissant sur [0, 1].

Pour chaque degré d de 1 à 20 :
- A est la matrice de Vandermonde (100 points équirépartis, colonnes 1..x^d) ;
- les données sont SANS bruit : b = A c, avec des coefficients connus
  c = (1, ..., 1). On connaît donc la vraie solution, et l'erreur mesure
  uniquement la perte de précision de chaque méthode ;
- on calcule l'erreur relative ||x̂ - c|| / ||c|| pour les cinq méthodes,
  ainsi que κ(A) et κ(A^T A).

Résultats enregistrés dans data/processed/conditioning_experiment.csv.
"""

import csv
from pathlib import Path

import numpy as np

from ill_conditioned_regression.least_squares import METHODS, vandermonde

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "conditioning_experiment.csv"

N_POINTS = 100
DEGREES = range(1, 21)


def run_experiment() -> list[dict[str, str | int | float]]:
    """Calcule les erreurs de chaque méthode pour chaque degré."""

    x = np.linspace(0.0, 1.0, N_POINTS)
    rows: list[dict[str, str | int | float]] = []

    for degree in DEGREES:
        A = vandermonde(x, degree)
        true_coefficients = np.ones(degree + 1)
        b = A @ true_coefficients

        kappa_A = float(np.linalg.cond(A))
        kappa_AtA = float(np.linalg.cond(A.T @ A))

        for name, solve in METHODS.items():
            try:
                estimate = solve(A, b)
                error = float(
                    np.linalg.norm(estimate - true_coefficients)
                    / np.linalg.norm(true_coefficients)
                )
                status = "ok"
            except np.linalg.LinAlgError:
                error = float("nan")
                status = "échec"

            rows.append(
                {
                    "degree": degree,
                    "kappa_A": kappa_A,
                    "kappa_AtA": kappa_AtA,
                    "method": name,
                    "relative_error": error,
                    "status": status,
                }
            )

    return rows


def write_csv(rows: list[dict[str, str | int | float]]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, str | int | float]]) -> None:
    """Tableau lisible : une ligne par degré, une colonne par méthode."""

    names = list(METHODS)
    print(f"{'Degré':>5} {'κ(A)':>9} " + " ".join(f"{n[:14]:>15}" for n in names))

    for degree in DEGREES:
        selected = [row for row in rows if row["degree"] == degree]
        cells = []

        for name in names:
            row = next(r for r in selected if r["method"] == name)
            cells.append(
                f"{'échec':>15}" if row["status"] == "échec"
                else f"{float(row['relative_error']):>15.1e}"
            )

        print(f"{degree:>5} {float(selected[0]['kappa_A']):>9.1e} " + " ".join(cells))


def main() -> None:
    rows = run_experiment()
    write_csv(rows)
    print_summary(rows)
    print(f"\nRésultats enregistrés dans {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
