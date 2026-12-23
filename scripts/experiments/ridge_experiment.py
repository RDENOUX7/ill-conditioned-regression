"""
Expérience Ridge : polynôme de degré 15 ajusté sur 20 points bruités.

Données : y = sin(2πx) + bruit gaussien (écart-type 0,2), avec 20 abscisses
tirées uniformément dans [0, 1]. Le polynôme de degré 15 a 16 coefficients
pour 20 points : sans régularisation, il sur-apprend.

L'expérience est répétée sur 200 jeux de données indépendants (graines 0 à
199) : l'erreur de généralisation est une moyenne sur les jeux de données
possibles, et un seul tirage de 20 points serait trop dépendant du hasard.

Pour λ de 1e-24 à 1e2 (et λ = 0, les moindres carrés ordinaires) :
- erreur d'entraînement (sur les 20 points) ;
- erreur de validation croisée leave-one-out (calculée sur les seules
  données d'entraînement : c'est elle qui sert à choisir λ) ;
- erreur de test, par rapport à la vraie fonction sur 500 points
  (utilisée uniquement pour évaluer, jamais pour choisir).

Sorties :
- data/processed/ridge_experiment.csv : médianes sur les 200 jeux de données
- docs/figures/ridge_generalization.png : les trois erreurs en fonction de λ
- docs/figures/ridge_fits.png : les courbes ajustées sur le premier jeu de données
- docs/figures/ridge_filter_factors.png : facteurs de filtrage σ²/(σ²+λ)
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from ill_conditioned_regression.least_squares import vandermonde
from ill_conditioned_regression.ridge import filter_factors, ridge_loocv, ridge_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "ridge_experiment.csv"
FIGURES = PROJECT_ROOT / "docs" / "figures"

DEGREE = 15
N_TRAIN = 20
NOISE = 0.2
N_DATASETS = 200
LAMBDAS = np.concatenate([[0.0], np.logspace(-24, 2, 105)])


def true_function(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.sin(2 * np.pi * x)


def generate_data(seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, N_TRAIN))
    y = true_function(x) + rng.normal(0.0, NOISE, N_TRAIN)

    return x, y


def run_one_dataset(
    seed: int, A_test: NDArray[np.float64], y_test: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """Erreurs et coefficients pour un jeu de données."""

    x_train, y_train = generate_data(seed)
    A_train = vandermonde(x_train, DEGREE)
    coefficients = ridge_path(A_train, y_train, LAMBDAS)

    return {
        "x": x_train,
        "y": y_train,
        "coefficients": coefficients,
        "train": np.mean((coefficients @ A_train.T - y_train) ** 2, axis=1),
        "test": np.mean((coefficients @ A_test.T - y_test) ** 2, axis=1),
        "loocv": ridge_loocv(A_train, y_train, LAMBDAS),
        "sigma": np.linalg.svd(A_train, compute_uv=False),
    }


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    x_test = np.linspace(0.0, 1.0, 500)
    y_test = true_function(x_test)
    A_test = vandermonde(x_test, DEGREE)

    runs = [run_one_dataset(seed, A_test, y_test) for seed in range(N_DATASETS)]

    train = np.array([run["train"] for run in runs])
    test = np.array([run["test"] for run in runs])
    loocv = np.array([run["loocv"] for run in runs])

    # Pour chaque jeu de données, λ choisi par validation croisée (sans le test)
    chosen = np.argmin(loocv, axis=1)
    test_at_chosen = test[np.arange(N_DATASETS), chosen]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["lambda", "median_train_mse", "median_loocv_mse",
                         "median_test_mse"])
        medians = zip(LAMBDAS, np.median(train, axis=0), np.median(loocv, axis=0),
                      np.median(test, axis=0), strict=True)
        for row in medians:
            writer.writerow([f"{value:.6e}" for value in row])

    sigma = runs[0]["sigma"]
    print(f"Premier jeu de données : κ(A) = {sigma[0] / sigma[-1]:.2e}, "
          f"σ_min = {sigma[-1]:.1e}")
    print(f"Sur {N_DATASETS} jeux de données (médianes) :")
    print(f"  moindres carrés (λ = 0)       : erreur de test {np.median(test[:, 0]):.3e}")
    print(f"  λ choisi par validation croisée : erreur de test "
          f"{np.median(test_at_chosen):.3e}")
    print(f"  λ choisi (médiane)             : {np.median(LAMBDAS[chosen]):.1e}")
    print(f"  erreur divisée par {np.median(test[:, 0] / test_at_chosen):.0f} "
          f"(médiane des rapports)")
    print(f"  Ridge meilleur que λ = 0 sur {np.mean(test_at_chosen < test[:, 0]):.0%} "
          f"des jeux de données")

    first = runs[0]
    lambda_cv = float(LAMBDAS[chosen[0]])

    plot_generalization(train, loocv, test, float(np.median(LAMBDAS[chosen])))
    plot_fits(first["x"], first["y"], x_test, A_test, first["coefficients"], lambda_cv)
    plot_filter_factors(sigma, lambda_cv)

    print(f"\nRésultats : {CSV_PATH}\nFigures : {FIGURES}")


def plot_generalization(
    train: NDArray[np.float64],
    loocv: NDArray[np.float64],
    test: NDArray[np.float64],
    lambda_cv: float,
) -> None:
    """Médianes sur les jeux de données, bande interquartile pour le test."""

    lambdas = LAMBDAS[1:]
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.loglog(lambdas, np.median(train[:, 1:], axis=0), label="Entraînement (20 points)")
    ax.loglog(lambdas, np.median(loocv[:, 1:], axis=0),
              label="Validation croisée leave-one-out")
    ax.loglog(lambdas, np.median(test[:, 1:], axis=0), linewidth=2.5, color="tab:green",
              label="Test (vraie fonction, 500 points)")
    ax.fill_between(lambdas, np.percentile(test[:, 1:], 25, axis=0),
                    np.percentile(test[:, 1:], 75, axis=0), color="tab:green", alpha=0.15,
                    label="Test : 25 % à 75 % des jeux de données")

    ax.axhline(np.median(test[:, 0]), color="tab:red", linestyle=":",
               label=f"Test sans régularisation (λ = 0) : {np.median(test[:, 0]):.0f}")
    ax.axhline(NOISE**2, color="gray", linestyle="--", linewidth=1,
               label=f"Variance du bruit ({NOISE**2:.2f})")
    ax.axvline(lambda_cv, color="black", linestyle="--", linewidth=1)
    ax.text(lambda_cv * 2, 1.0, f"λ choisi par validation\ncroisée (médiane) : "
            f"{lambda_cv:.0e}", fontsize=9)
    ax.text(0.02, 0.03, "← sur-apprentissage", transform=ax.transAxes,
            fontsize=9, color="dimgray")
    ax.text(0.80, 0.03, "sous-apprentissage →", transform=ax.transAxes,
            fontsize=9, color="dimgray")

    ax.set_xlabel("λ")
    ax.set_ylabel("Erreur quadratique moyenne (médiane sur 200 jeux de données)")
    ax.set_title("Ridge sur un polynôme de degré 15 : erreur en fonction de λ")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGURES / "ridge_generalization.png", dpi=150)
    plt.close(fig)


def plot_fits(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    x_test: NDArray[np.float64],
    A_test: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    lambda_cv: float,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(x_test, true_function(x_test), color="black", linewidth=2,
            label="Vraie fonction sin(2πx)")
    ax.scatter(x_train, y_train, color="black", zorder=5, label="Données (20 points)")

    for lam, color in [(0.0, "tab:red"), (lambda_cv, "tab:green"), (1.0, "tab:blue")]:
        index = int(np.argmin(np.abs(LAMBDAS - lam)))
        label = "λ = 0 (moindres carrés)" if lam == 0.0 else f"λ = {LAMBDAS[index]:.0e}"
        if lam == lambda_cv:
            label += " (validation croisée)"
        ax.plot(x_test, A_test @ coefficients[index], color=color, label=label)

    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Polynôme de degré 15 : sans régularisation, avec Ridge")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES / "ridge_fits.png", dpi=150)
    plt.close(fig)


def plot_filter_factors(sigma: NDArray[np.float64], lambda_cv: float) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    grid = np.logspace(np.log10(sigma[-1]) - 1, np.log10(sigma[0]) + 1, 400)

    for lam in [1e-10, 1e-6, lambda_cv, 1e-1]:
        ax.semilogx(grid, filter_factors(grid, lam), label=f"λ = {lam:.0e}")
        ax.scatter(sigma, filter_factors(sigma, lam), s=18)

    for value in sigma:
        ax.axvline(value, color="gray", alpha=0.15)

    ax.set_xlabel(r"Valeur singulière $\sigma$ (traits gris : les 16 valeurs de $A$)")
    ax.set_ylabel(r"Facteur de filtrage $\sigma^2 / (\sigma^2 + \lambda)$")
    ax.set_title(r"Ridge coupe les directions où $\sigma \ll \sqrt{\lambda}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES / "ridge_filter_factors.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
