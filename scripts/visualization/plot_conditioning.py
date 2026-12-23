"""
Figures de l'expérience de conditionnement (à lancer après
scripts/experiments/conditioning_experiment.py).

1. docs/figures/error_vs_degree.png : erreur relative de chaque méthode
   en fonction du degré du polynôme.
2. docs/figures/error_vs_condition.png : erreur en fonction de κ(A)
   (à gauche) et de κ(A^T A) (à droite), avec les droites théoriques
   ε κ(A) et ε κ(A)².
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "conditioning_experiment.csv"
FIGURES = PROJECT_ROOT / "docs" / "figures"

EPS = float(np.finfo(np.float64).eps)
NORMAL_METHODS = ["Équations normales (LU)", "Équations normales (Cholesky)"]
STYLES = {
    "Équations normales (LU)": {"marker": "o", "color": "tab:red"},
    "Équations normales (Cholesky)": {"marker": "s", "color": "tab:orange"},
    "QR": {"marker": "^", "color": "tab:blue"},
    "SVD": {"marker": "v", "color": "tab:green"},
    "np.linalg.lstsq": {"marker": "x", "color": "black"},
}


def load_rows() -> list[dict[str, str]]:
    with INPUT_PATH.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def series(rows: list[dict[str, str]], method: str, column: str) -> tuple[
    np.ndarray, np.ndarray
]:
    """Valeurs de `column` et erreurs d'une méthode, sans les échecs."""

    selected = [r for r in rows if r["method"] == method and r["status"] == "ok"]

    return (
        np.array([float(r[column]) for r in selected]),
        np.array([float(r["relative_error"]) for r in selected]),
    )


def plot_error_vs_degree(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for method, style in STYLES.items():
        degrees, errors = series(rows, method, "degree")
        ax.semilogy(degrees, errors, linestyle="-", label=method, **style)

        failures = [
            int(r["degree"]) for r in rows
            if r["method"] == method and r["status"] == "échec"
        ]
        if failures and method == "Équations normales (Cholesky)":
            ax.axvline(failures[0], color=style["color"], linestyle=":", alpha=0.7)
            ax.annotate(
                f"Cholesky échoue\nà partir du degré {failures[0]}",
                xy=(failures[0], 1e-14), xytext=(failures[0] + 0.3, 1e-14),
                color=style["color"], fontsize=9,
            )

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.text(17.2, 1.6, "erreur de 100 %", color="gray", fontsize=9)
    ax.set_xlabel("Degré du polynôme")
    ax.set_ylabel(r"Erreur relative $\|\hat c - c\| \,/\, \|c\|$")
    ax.set_title("Ajustement polynomial sans bruit : précision de chaque méthode")
    ax.set_xticks(range(1, 21))
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES / "error_vs_degree.png", dpi=150)
    plt.close(fig)


def plot_error_vs_condition(rows: list[dict[str, str]]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))

    # À gauche : toutes les méthodes en fonction de κ(A)
    kappa = np.array(sorted({float(r["kappa_A"]) for r in rows}))

    for method, style in STYLES.items():
        k, errors = series(rows, method, "kappa_A")
        left.loglog(k, errors, linestyle="none", label=method, **style)

    left.loglog(kappa, EPS * kappa, "--", color="tab:blue", alpha=0.6,
                label=r"théorie $\varepsilon\,\kappa(A)$")
    left.loglog(kappa, EPS * kappa**2, "--", color="tab:red", alpha=0.6,
                label=r"théorie $\varepsilon\,\kappa(A)^2$")
    left.set_ylim(1e-17, 1e3)
    left.set_xlabel(r"$\kappa(A)$")
    left.set_ylabel("Erreur relative")
    left.set_title(r"Erreur en fonction de $\kappa(A)$")
    left.grid(True, which="major", alpha=0.3)
    left.legend(fontsize=8, loc="upper left")

    # À droite : équations normales en fonction de κ(A^T A)
    for method in NORMAL_METHODS:
        k, errors = series(rows, method, "kappa_AtA")
        right.loglog(k, errors, linestyle="none", label=method, **STYLES[method])

    kappa_AtA = np.array(sorted({float(r["kappa_AtA"]) for r in rows}))
    right.loglog(kappa_AtA, EPS * kappa_AtA, "--", color="gray",
                 label=r"théorie $\varepsilon\,\kappa(A^TA)$")
    right.axvline(1 / EPS, color="gray", linestyle=":")
    right.text(1.5 / EPS, 1e-12, r"$\kappa = 1/\varepsilon$", rotation=90,
               color="gray", fontsize=9)
    right.set_ylim(1e-17, 1e3)
    right.set_xlabel(r"$\kappa(A^TA)$")
    right.set_title(r"Équations normales en fonction de $\kappa(A^TA)$")
    right.grid(True, which="major", alpha=0.3)
    right.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES / "error_vs_condition.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    plot_error_vs_degree(rows)
    plot_error_vs_condition(rows)
    print(f"Figures enregistrées dans {FIGURES}")


if __name__ == "__main__":
    main()
