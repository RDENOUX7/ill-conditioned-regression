# Ill-Conditioned Regression

**Résoudre $`Ax = b`$ de cinq façons, voir lesquelles s'effondrent quand le problème devient mal conditionné, et comprendre pourquoi la régularisation Ridge les sauve.**

Ajuster un polynôme à des points est l'un des problèmes les plus simples de la régression. Pourtant, dès le degré 12 ou 15, une méthode parfaitement correcte sur le papier peut renvoyer des coefficients faux de plusieurs milliers de pourcents, alors qu'une autre, mathématiquement équivalente, reste précise. La différence tient en un nombre : le **conditionnement** $`\kappa(A)`$.

Ce projet implémente les méthodes classiques (LU, Cholesky, équations normales, QR, SVD), mesure leur précision en fonction du conditionnement, montre comment Ridge filtre les directions instables, et termine par une régression mise à jour en ligne, observation par observation.

<p align="center">
  <img src="docs/figures/error_vs_condition.png" width="95%" alt="Erreur relative de chaque méthode en fonction du conditionnement">
  <br><em>À gauche, QR et SVD suivent la droite ε·κ(A), alors que les équations normales suivent ε·κ(A)², deux fois plus raide. À droite, les équations normales s'effondrent dès que κ(AᵀA) atteint 1/ε.</em>
</p>

---

## Ce que montre le projet

| Question | Réponse mesurée |
|---|---|
| Les cinq méthodes donnent-elles le même résultat ? | Oui pour un polynôme de degré faible. **Non au degré 15** : 6 600 % d'erreur avec les équations normales, contre $`5\times10^{-6}`$ avec QR et SVD. |
| Peut-on prévoir la perte de précision ? | Oui. L'erreur suit $`\varepsilon\,\kappa(A)`$ pour QR et SVD, et $`\varepsilon\,\kappa(A)^2`$ pour les équations normales. |
| Que gagne-t-on avec Ridge ? | Sur 200 jeux de 20 points bruités, l'erreur de test médiane passe de $`3\times10^{4}`$ à $`3\times10^{-2}`$, avec un λ choisi par validation croisée, sans jamais regarder le test. |
| La mise à jour en ligne est-elle exacte ? | Oui, à $`10^{-14}`$ près, si le problème est bien conditionné, et 4 à 16 fois plus rapide qu'un recalcul complet. Sinon, elle hérite du même défaut que les équations normales. |

---

## Sommaire

1. [Résoudre un système carré : LU et Cholesky](#1-résoudre-un-système-carré--lu-et-cholesky)
2. [Cinq méthodes de moindres carrés](#2-cinq-méthodes-de-moindres-carrés)
3. [Expérience : précision et conditionnement](#3-expérience--précision-et-conditionnement)
4. [Ridge, un filtre sur les valeurs singulières](#4-ridge-un-filtre-sur-les-valeurs-singulières)
5. [Moindres carrés pondérés et mise à jour en ligne](#5-moindres-carrés-pondérés-et-mise-à-jour-en-ligne)
6. [Questions clés](#6-questions-clés)
7. [Validation](#7-validation)
8. [Limites et pistes](#8-limites-et-pistes)
9. [Installation et reproduction](#9-installation-et-reproduction)

---

## 1. Résoudre un système carré : LU et Cholesky

### 1.1 Factorisation LU avec pivot partiel — `lu.py`

On écrit la matrice sous la forme

```math
A[\mathrm{perm}] = LU,
```

avec $`L`$ triangulaire inférieure à diagonale unité et $`U`$ triangulaire supérieure. On résout ensuite $`Ax = b`$ par deux substitutions : $`Ly = b[\mathrm{perm}]`$ de haut en bas, puis $`Ux = y`$ de bas en haut.

| Étape | Coût |
|---|---|
| Factorisation | $`2n^3/3`$ opérations |
| Chaque résolution | $`2n^2`$ opérations |

Une fois la matrice factorisée, résoudre pour un nouveau second membre ne coûte presque plus rien.

**Pourquoi pivoter ?** À chaque colonne, on place en pivot le coefficient de plus grande valeur absolue. Tous les multiplicateurs vérifient alors $`\lvert l_{ij}\rvert \le 1`$ : aucune ligne n'est multipliée par un nombre énorme. Le contre-exemple classique le montre :

```math
A = \begin{pmatrix} 10^{-20} & 1 \\ 1 & 1 \end{pmatrix}, \quad b = \begin{pmatrix} 1 \\ 2 \end{pmatrix}, \quad x \approx \begin{pmatrix} 1 \\ 1 \end{pmatrix}.
```

Sans pivotage, le multiplicateur $`10^{20}`$ écrase la deuxième équation et le calcul renvoie $`x = (0, 1)`$. Avec pivotage, on obtient $`(1, 1)`$.

### 1.2 Cholesky — `cholesky.py`

Une matrice **symétrique définie positive** s'écrit de façon unique $`A = LL^T`$. Par rapport à LU :

- **deux fois moins de calculs** ($`n^3/3`$ au lieu de $`2n^3/3`$), grâce à la symétrie ;
- **aucun pivotage** : la méthode est stable pour toute matrice symétrique définie positive ;
- **un test gratuit** : si la quantité sous la racine devient négative, la matrice n'est pas définie positive.

En statistique, ces matrices sont partout : matrices de covariance, et $`X^TX`$ en régression quand les variables ne sont pas colinéaires.

---

## 2. Cinq méthodes de moindres carrés

On cherche $`x`$ minimisant $`\lVert Ax - b\rVert_2`$, avec plus d'équations que d'inconnues. La solution est caractérisée par l'orthogonalité du résidu aux colonnes de $`A`$ :

```math
A^T(b - Ax) = 0 .
```

| Méthode (`least_squares.py`) | Principe | Coût | Précision |
|---|---|---|---|
| Équations normales (LU) | résout $`A^TAx = A^Tb`$ | le plus faible | $`\varepsilon\,\kappa(A)^2`$ |
| Équations normales (Cholesky) | idem, avec $`A^TA = LL^T`$ | encore 2 fois moins | $`\varepsilon\,\kappa(A)^2`$, et peut échouer |
| QR (Householder) | $`A = QR`$, puis $`Rx = Q^Tb`$ | environ 2 fois plus | $`\varepsilon\,\kappa(A)`$ |
| SVD | $`x = \sum_i \frac{u_i^Tb}{\sigma_i}\,v_i`$ | le plus élevé | $`\varepsilon\,\kappa(A)`$ |
| `np.linalg.lstsq` | référence de NumPy (SVD de LAPACK) | — | $`\varepsilon\,\kappa(A)`$ |

La **pseudo-inverse** $`A^+ = V\Sigma^+U^T`$ reprend la formule de la SVD en mettant à zéro l'inverse des valeurs singulières trop petites. Elle reste définie quand les colonnes sont liées.

---

## 3. Expérience : précision et conditionnement

**Protocole** (`scripts/experiments/conditioning_experiment.py`). On ajuste un polynôme de degré 1 à 20 sur 100 points équirépartis dans $`[0, 1]`$. La matrice est celle de Vandermonde, de colonnes $`1, x, x^2, \ldots, x^d`$.

Les données sont **sans bruit** : $`b = Ac`$, avec des coefficients connus $`c = (1, \ldots, 1)`$. On connaît donc la vraie solution, et l'erreur relative $`\lVert\hat c - c\rVert / \lVert c\rVert`$ mesure **uniquement** la perte de précision due à la méthode.

<p align="center">
  <img src="docs/figures/error_vs_degree.png" width="85%" alt="Erreur relative en fonction du degré">
</p>

| Degré | $`\kappa(A)`$ | Équations normales (LU) | Cholesky | QR | SVD |
|---:|---:|---:|---:|---:|---:|
| 5 | $`3,7\times10^{3}`$ | $`3,5\times10^{-10}`$ | $`1,8\times10^{-10}`$ | $`2,2\times10^{-14}`$ | $`1,0\times10^{-13}`$ |
| 10 | $`2,1\times10^{7}`$ | $`5,3\times10^{-3}`$ | $`2,7\times10^{-3}`$ | $`1,1\times10^{-9}`$ | $`1,8\times10^{-10}`$ |
| 12 | $`6,9\times10^{8}`$ | **2,6** | **5,8** | $`2,0\times10^{-8}`$ | $`1,1\times10^{-9}`$ |
| 15 | $`1,3\times10^{11}`$ | **66** | échec | $`4,7\times10^{-6}`$ | $`6,3\times10^{-6}`$ |
| 20 | $`8,6\times10^{14}`$ | **20** | échec | $`8,1\times10^{-3}`$ | $`3,1\times10^{-3}`$ |

**Lecture.** Une méthode stable perd environ $`\log_{10}\kappa`$ chiffres significatifs sur les 16 que compte un `float64` :

- **QR et SVD** perdent $`\log_{10}\kappa(A)`$ chiffres. Au degré 15, il en reste environ 5, d'où une erreur de l'ordre de $`10^{-6}`$.
- **Les équations normales** perdent $`\log_{10}\kappa(A)^2`$ chiffres, deux fois plus, parce que former $`A^TA`$ élève le conditionnement au carré : $`\kappa(A^TA) = \kappa(A)^2`$. Dès le degré 11 ou 12, $`\kappa(A)^2`$ dépasse $`10^{16}`$ et **il ne reste aucun chiffre correct**.
- **Cholesky échoue à partir du degré 14.** $`A^TA`$ est définie positive en théorie, mais ses plus petites valeurs propres deviennent inférieures aux erreurs d'arrondi : la quantité sous la racine devient négative et l'algorithme s'arrête.

---

## 4. Ridge, un filtre sur les valeurs singulières

### 4.1 La formule — `ridge.py`

Ridge minimise $`\lVert Ax - b\rVert^2 + \lambda\lVert x\rVert^2`$. Avec la SVD $`A = U\Sigma V^T`$ :

```math
x_\lambda = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda}\,(u_i^Tb)\,v_i
\qquad\text{au lieu de}\qquad
x_0 = \sum_i \frac{1}{\sigma_i}\,(u_i^Tb)\,v_i .
```

Ridge revient à multiplier chaque terme par le **facteur de filtrage**

```math
f_i = \frac{\sigma_i^2}{\sigma_i^2 + \lambda} \in [0, 1] :
```

la direction $`i`$ est gardée si $`\sigma_i \gg \sqrt\lambda`$ ($`f_i \approx 1`$) et coupée si $`\sigma_i \ll \sqrt\lambda`$ ($`f_i \approx 0`$), au lieu d'exploser en $`1/\sigma_i`$.

<p align="center">
  <img src="docs/figures/ridge_filter_factors.png" width="80%" alt="Facteurs de filtrage de Ridge">
</p>

Une seule SVD suffit pour calculer la solution pour tous les λ (`ridge_path`).

### 4.2 Expérience : erreur de généralisation en fonction de λ

**Protocole** (`scripts/experiments/ridge_experiment.py`). On tire 20 points $`x`$ au hasard dans $`[0, 1]`$, avec $`y = \sin(2\pi x)`$ plus un bruit gaussien d'écart-type 0,2. On les ajuste par un polynôme de degré 15, soit 16 coefficients pour 20 points. On répète l'expérience sur **200 jeux de données** : l'erreur de généralisation est une moyenne sur les jeux de données possibles, et un seul tirage dépendrait trop du hasard.

**Choix de λ sans tricher.** λ est choisi par **validation croisée « leave-one-out »**, calculée sur les seules données d'entraînement. Avec la SVD, elle a une formule exacte et gratuite : l'erreur commise en retirant le point $`i`$ vaut $`r_i/(1 - H_{ii})`$, où $`H = U\,\mathrm{diag}(f)\,U^T`$. Le jeu de test (la vraie fonction, sur 500 points) ne sert qu'à l'évaluation finale.

<p align="center">
  <img src="docs/figures/ridge_generalization.png" width="85%" alt="Erreur d'entraînement, de validation croisée et de test en fonction de λ">
</p>

| Sur 200 jeux de données (médianes) | Erreur de test |
|---|---:|
| Moindres carrés ordinaires (λ = 0) | $`3,1\times10^{4}`$ |
| Ridge, λ choisi par validation croisée (environ $`6\times10^{-5}`$) | $`3,1\times10^{-2}`$ |
| Variance du bruit, pour comparaison | $`4\times10^{-2}`$ |

Ridge fait mieux que les moindres carrés ordinaires sur **100 % des jeux de données**. On retrouve la courbe en U classique : un λ trop petit laisse le modèle sur-apprendre, un λ trop grand le fait sous-apprendre.

<p align="center">
  <img src="docs/figures/ridge_fits.png" width="85%" alt="Polynômes ajustés pour plusieurs valeurs de λ">
  <br><em>Sans régularisation (en rouge), le polynôme passe près des points mais oscille violemment entre eux. Avec le λ choisi (en vert), il suit la vraie fonction. Avec λ = 1 (en bleu), il est trop lissé.</em>
</p>

---

## 5. Moindres carrés pondérés et mise à jour en ligne

### 5.1 Moindres carrés pondérés — `online.py`

On minimise $`\sum_i w_i\,(a_i^Tx - b_i)^2`$ en multipliant chaque ligne par $`\sqrt{w_i}`$, puis en résolvant par QR. Un poids faible réduit l'influence d'une observation peu fiable ; la règle classique est $`w_i = 1/\text{variance}_i`$. Un test le vérifie : un point aberrant avec un poids de $`10^{-6}`$ ne déforme plus la droite ajustée.

### 5.2 Mise à jour en ligne par Sherman-Morrison

Quand une observation $`(a, y)`$ arrive, on met à jour $`P = (A^TA + \lambda I)^{-1}`$ sans rien recalculer, grâce à la formule de Sherman-Morrison :

```math
(M + aa^T)^{-1} = M^{-1} - \frac{(M^{-1}a)(M^{-1}a)^T}{1 + a^TM^{-1}a} .
```

La solution est corrigée proportionnellement à l'erreur de prédiction sur la nouvelle donnée : $`x \leftarrow x + k\,(y - a^Tx)`$, avec le gain $`k = Pa/(1 + a^TPa)`$. Chaque arrivée coûte $`O(n^2)`$, contre $`O(mn^2)`$ pour un recalcul complet. C'est l'algorithme des **moindres carrés récursifs** (RLS). On part de $`P = I/\lambda`$ et $`x = 0`$, la solution Ridge sans aucune donnée.

### 5.3 Expérience : exacte, mais seulement si le problème est bien conditionné

Après chacune des 1 000 arrivées, on compare la solution en ligne à la solution recalculée de zéro (`scripts/experiments/online_experiment.py`).

<p align="center">
  <img src="docs/figures/online_vs_batch.png" width="85%" alt="Écart entre la solution en ligne et la solution recalculée">
</p>

| Cas | $`\kappa(A^TA + \lambda I)`$ | Écart maximal | Critère $`10^{-10}`$ |
|---|---:|---:|:---:|
| 5 variables gaussiennes, λ = $`10^{-3}`$ | 1,3 | $`2\times10^{-14}`$ | ✅ |
| Polynôme de degré 15, λ = $`10^{-3}`$ | $`1,8\times10^{6}`$ | $`3\times10^{-13}`$ | ✅ |
| Polynôme de degré 15, λ = $`10^{-6}`$ | $`1,8\times10^{9}`$ | $`2\times10^{-9}`$ | ❌ |
| Polynôme de degré 15, λ = $`10^{-10}`$ | $`1,8\times10^{13}`$ | $`10^{-5}`$ | ❌ |

Sherman-Morrison met à jour l'inverse de $`A^TA + \lambda I`$ : c'est une forme d'équations normales, et sa précision dépend du **conditionnement au carré**. On retrouve la leçon de la section 3. Ridge joue ici un second rôle : en plus de limiter le sur-apprentissage, il **améliore le conditionnement**.

Sur les quatre cas, la mise à jour en ligne est **4 à 16 fois plus rapide** que le recalcul complet.

---

## 6. Questions clés

**Pourquoi les équations normales sont-elles dangereuses quand $`\kappa(A)`$ est grand ?**
Former $`A^TA`$ élève le conditionnement au carré : $`\kappa(A^TA) = \kappa(A)^2`$. On perd alors deux fois plus de chiffres significatifs. Avec $`\kappa(A) = 10^8`$, $`\kappa(A^TA) = 10^{16}`$ : il ne reste aucun chiffre correct en `float64`, alors que QR en garde 8. Au degré 15, l'erreur atteint 6 600 % contre $`5\times10^{-6}`$ pour QR.

**Comment Ridge agit-il sur les petites valeurs singulières ?**
Il remplace le coefficient $`1/\sigma_i`$ par $`\sigma_i/(\sigma_i^2 + \lambda)`$, c'est-à-dire qu'il multiplie chaque direction par $`f_i = \sigma_i^2/(\sigma_i^2 + \lambda)`$. Les directions où $`\sigma_i \ll \sqrt\lambda`$ sont coupées. C'est essentiel avec des données bruitées : sans régularisation, le bruit présent dans ces directions est divisé par $`\sigma_i`$, donc multiplié par environ $`10^{11}`$ ici.

**Quand Cholesky est-il applicable, et quel avantage donne-t-il ?**
Il s'applique aux matrices symétriques définies positives, comme les matrices de covariance ou $`X^TX`$. Il demande deux fois moins de calculs que LU et aucun pivotage. Il a échoué au degré 14 parce que $`\kappa(A^TA)`$ y dépasse $`1/\varepsilon`$ : la plus petite valeur propre de $`A^TA`$ passe sous les erreurs d'arrondi, et la quantité sous la racine devient négative.

---

## 7. Validation

**55 tests automatisés** (`pytest`) :

| Fichier | Tests | Ce qui est vérifié |
|---|---:|---|
| `test_lu.py` | 9 | $`A[\mathrm{perm}] = LU`$, multiplicateurs bornés par 1, accord avec `scipy.linalg.lu_solve`, nécessité du pivotage, matrices singulières rejetées, propriété de résidu (Hypothesis) |
| `test_cholesky.py` | 9 | $`A = LL^T`$, facteur identique à NumPy, accord avec `scipy.linalg.cho_solve`, matrices non définies positives et non symétriques rejetées |
| `test_least_squares.py` | 20 | accord des cinq méthodes, orthogonalité du résidu, données exactes retrouvées, pseudo-inverse comparée à NumPy |
| `test_ridge.py` | 10 | trois écritures équivalentes de Ridge (SVD, système régularisé, système augmenté), validation croisée comparée au calcul en retirant chaque point, norme décroissante en λ (Hypothesis) |
| `test_online.py` | 7 | formule de Sherman-Morrison, égalité avec la solution recalculée après chaque arrivée, version pondérée, moindres carrés pondérés |

`mypy --strict` et `ruff` ne signalent aucune erreur sur les 15 fichiers.

---

## 8. Limites et pistes

**Limites**

- Les polynômes sont exprimés dans la base des monômes $`1, x, x^2, \ldots`$, la pire possible pour le conditionnement. C'est voulu ici, mais en pratique on utiliserait des polynômes orthogonaux (Legendre, Tchebychev), qui rendent le problème bien conditionné.
- Ridge pénalise aussi le terme constant. En pratique, on centre les données et on ne pénalise pas l'ordonnée à l'origine.
- QR et SVD utilisent les implémentations de NumPy et de LAPACK. Seuls LU, Cholesky et les substitutions sont écrits à la main.

**Pistes**

1. Refaire l'expérience de la section 3 avec une base de Legendre, pour montrer que le choix de la base change $`\kappa(A)`$ de plusieurs ordres de grandeur.
2. Comparer Ridge à la troncature de la SVD (TSVD), qui coupe les directions brutalement au lieu de les atténuer.
3. Appliquer Ridge et la validation croisée à un vrai jeu de données à variables corrélées.

---

## 9. Installation et reproduction

Python ≥ 3.12.

```bash
git clone https://github.com/RDENOUX7/ill-conditioned-regression.git
cd ill-conditioned-regression
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

```bash
# Expériences (résultats dans data/processed/, figures dans docs/figures/)
python scripts/experiments/conditioning_experiment.py
python scripts/visualization/plot_conditioning.py
python scripts/experiments/ridge_experiment.py
python scripts/experiments/online_experiment.py

# Contrôles qualité
python -m pytest -v
python -m mypy --strict src tests scripts
python -m ruff check .
```

### Organisation

```text
ill-conditioned-regression/
├── src/ill_conditioned_regression/
│   ├── lu.py               # LU avec pivot partiel, substitutions
│   ├── cholesky.py         # Cholesky pour matrices SDP
│   ├── least_squares.py    # cinq méthodes de moindres carrés, pseudo-inverse
│   ├── ridge.py            # Ridge par SVD, facteurs de filtrage, validation croisée
│   └── online.py           # moindres carrés pondérés, Sherman-Morrison
├── scripts/
│   ├── experiments/        # conditionnement, Ridge, mise à jour en ligne
│   └── visualization/      # figures du conditionnement
├── tests/                  # 55 tests
├── data/processed/         # résultats en CSV
└── docs/figures/
```

## Licence

[MIT](LICENSE) — © 2026 Raphaël Denoux.
