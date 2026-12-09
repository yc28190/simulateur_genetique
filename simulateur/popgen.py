"""Génétique des populations : taille efficace, fixation, franchissement des cols (tunnel stochastique).

Trois grandeurs gouvernent le devenir d'une mutation :

* **N**, le nombre réel d'individus de la lignée dans la région (recensement). C'est le nombre de mutants qui
  apparaissent : N × μ par génération. Une mutation avantagée s'**établit** localement avec la probabilité
  d'un processus de branchement, ≈ 2s (Haldane, Kimura) : c'est un processus rapide et local.
* **Ne**, la taille efficace. Elle mesure la force de la dérive génétique, qui dépend aussi de l'auto-stop
  génétique (les balayages sélectifs voisins), de la structure de la population et des fluctuations de son
  effectif. Elle est bien plus petite que N chez les microbes (≈ 10⁸ à 10⁹ pour 10²⁰ individus ou plus).
  Une mutation dont l'effet est plus petit que ≈ 1/Ne est **invisible à la sélection** : son sort est décidé
  par le hasard (théorie quasi neutre de Ohta ; « barrière de dérive » de Lynch). Elle se substitue au taux
  K = μ × f(Ne s), avec f(x) = 2x / (1 − e^(−2x)) (Kimura) : μ pour une mutation neutre, un peu moins pour
  une mutation légèrement nuisible, presque rien dès que Ne |s| dépasse quelques unités.
* **le tunnel stochastique** (Iwasa, Michor et Nowak 2004 ; Weissman et al. 2009). Une première mutation
  neutre ou légèrement nuisible (s₁ ≤ 0) n'a pas besoin de se fixer : ses porteurs, peu nombreux et voués à
  disparaître, vivent en tout ≈ 1/|s₁| générations-individus par lignée, et l'un d'eux peut recevoir la
  seconde mutation, avantagée (s₂ > 0), qui s'établit avec la probabilité π₂ ≈ 2 s₂. Le taux de passage par
  génération vaut R = N μ₁ μ₂ π₂ × T, où T = 1 / max(|s₁|, √(μ₂ π₂), 1/Ne) : 1/|s₁| pour une première
  mutation nuisible (Iwasa et al.), 1/√(μ₂ π₂) quand elle est quasi neutre dans une grande population
  (régime de Weissman et al.), et au plus Ne générations, durée de vie d'une lignée neutre avant que la dérive
  ne l'efface.

Taille efficace des lignées. Elle n'est pas calculée à partir des balayages simulés : c'est une loi
empirique, ajustée sur les estimations compilées par Lynch et Conery (2003, Science 302:1401) et Lynch
(2007, « The Origins of Genome Architecture ») : ≈ 10⁸ à 10⁹ pour les procaryotes, 10⁷ à 10⁸ pour les
eucaryotes unicellulaires, 10⁵ à 10⁶ pour les invertébrés, 10⁴ à 10⁵ pour les vertébrés. Elle décroît avec
la masse du corps : Ne ≈ 5 × 10⁸ × (M / 10⁻¹⁵ kg)^(−0,27), sans dépasser l'effectif réel N.
"""

from __future__ import annotations

import numpy as np

NE_MICROBE = 5e8            # taille efficace d'un microbe de 10⁻¹⁵ kg
NE_EXPONENT = -0.27         # décroissance avec la masse (Lynch et Conery 2003 ; Lynch 2007)


def effective_size(mass_kg, N=None):
    """Taille efficace d'une lignée : loi empirique en fonction de la masse, plafonnée par l'effectif réel."""
    ne = NE_MICROBE * (np.asarray(mass_kg, dtype=np.float64) / 1e-15) ** NE_EXPONENT
    if N is not None:
        ne = np.minimum(ne, np.maximum(np.asarray(N, dtype=np.float64), 1.0))
    return np.maximum(ne, 1.0)


def establishment_probability(s, N):
    """Probabilité qu'un mutant unique s'établisse (Kimura avec l'effectif réel N) : (1 − e^(−2s)) / (1 − e^(−2Ns)).

    ≈ 2s pour un petit avantage dans une grande population ; 1/N pour un mutant neutre.
    """
    s = np.asarray(s, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    x = np.clip(-2.0 * s, -700.0, 700.0)
    y = np.clip(-2.0 * N * s, -700.0, 700.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = np.expm1(x) / np.expm1(y)
    neutral = np.abs(N * s) < 1e-8
    return np.where(neutral, 1.0 / np.maximum(N, 1.0), np.clip(np.nan_to_num(u, nan=0.0), 0.0, 1.0))


def drift_factor(s, Ne):
    """f(Ne s) = 2 Ne s / (1 − e^(−2 Ne s)) : taux de substitution relatif au neutre, quand la dérive décide.

    1 pour une mutation neutre ; ≈ 2 Ne |s| e^(−2 Ne |s|) pour une mutation légèrement nuisible.
    """
    x = 2.0 * np.asarray(Ne, dtype=np.float64) * np.asarray(s, dtype=np.float64)
    small = np.abs(x) < 1e-6
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        neg = x < 0
        # pour x < 0 : |x| e^x / (1 − e^x), écrit pour éviter les débordements
        val_neg = -x * np.exp(np.maximum(x, -745.0)) / np.maximum(-np.expm1(np.maximum(x, -745.0)), 1e-300)
        val_pos = x / np.maximum(-np.expm1(-np.minimum(x, 700.0)), 1e-300)
        out = np.where(neg, val_neg, val_pos)
    return np.where(small, 1.0 + 0.5 * x, out)


def substitution_factor(s, Ne, N):
    """Taux de substitution d'une mutation, relatif à son taux d'apparition par individu (K / μ).

    * effet visible par la sélection (Ne s > 1) : N × π(s), apparition chez N individus et établissement
      local (processus de branchement) ;
    * sinon (Ne s ≤ 1, neutre ou légèrement nuisible ou à peine avantagée) : f(Ne s), la dérive décide.
    """
    s = np.asarray(s, dtype=np.float64)
    Ne = np.asarray(Ne, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    selected = Ne * s > 1.0
    return np.where(selected, N * establishment_probability(s, N), drift_factor(np.minimum(s, 1.0 / np.maximum(Ne, 1.0)), Ne))


def tunnel_lifetime(s1, mu2, pi2, Ne):
    """T : générations-individus vécues par la descendance d'un premier mutant neutre ou nuisible."""
    s1 = np.abs(np.asarray(s1, dtype=np.float64))
    return 1.0 / np.maximum(np.maximum(s1, np.sqrt(np.maximum(mu2 * pi2, 0.0))), 1.0 / np.maximum(Ne, 1.0))


def tunnel_rate(N, mu1, s1, mu2, s2, Ne):
    """Taux de franchissement d'un col par génération : R = N μ₁ μ₂ π₂ T (voir l'en-tête du module).

    s₁ ≤ 0 (ou quasi neutre) : effet de la première mutation seule ; s₂ > 0 : effet des deux réunies.
    """
    pi2 = establishment_probability(s2, N)
    T = tunnel_lifetime(s1, mu2, pi2, Ne)
    return np.asarray(N, dtype=np.float64) * mu1 * mu2 * pi2 * T


def tunnel_first_proposal(rate1, s1, Ne, s1_max, defensive=0.5):
    """Loi de tirage des premières mutations à explorer pour un col, et masque des mutations éligibles.

    Éligibles : neutres ou nuisibles aux yeux de la sélection (Ne s₁ ≤ 1), de coût inférieur à ``s1_max``.
    Le nombre de mutants de second ordre qu'une première mutation laisse espérer est proportionnel à μ₁ T,
    avec T ≈ 1 / max(|s₁|, 1/Ne) ; la loi mélange cette pondération (part 1 − ``defensive``) et un tirage
    uniforme parmi les éligibles (part ``defensive``) : échantillonnage préférentiel « défensif » (Hesterberg
    1995). Aucune mutation éligible n'a donc une probabilité inférieure à defensive / (nombre d'éligibles),
    même si son μ₁ est très petit : une première mutation rare, suivie d'une seconde très avantageuse, garde
    sa chance d'être examinée. Chaque tirage j compte ensuite avec le poids 1 / (K q_j) pour K tirages, ce
    qui rend sans biais l'estimation de la somme sur toutes les premières mutations. Renvoie (q, ok) ; q est
    nul partout si aucune mutation n'est éligible.
    """
    rate1 = np.asarray(rate1, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    ok = (Ne * s1 <= 1.0) & (s1 > -s1_max) & (rate1 > 0)
    q = np.zeros(rate1.shape)
    if not ok.any():
        return q, ok
    w = np.where(ok, rate1 / np.maximum(np.maximum(np.abs(s1), 1.0 / max(float(Ne), 1.0)), 1e-300), 0.0)
    W = float(w.sum())
    if W <= 0:
        return q, ok & False
    q = (1.0 - defensive) * w / W + defensive * ok / float(ok.sum())
    return q / q.sum(), ok
