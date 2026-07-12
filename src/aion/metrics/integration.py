"""aion.metrics.integration — Intégration informationnelle (H-Intégration).

Proxies pratiques inspirés de l'Integrated Information Theory (IIT) :
on ne calcule pas le vrai Phi (intractable), mais des bornes mesurables
sur des séries temporelles multivariées — courbes de lumière multi-bandes,
oscillations stellaires, état multi-traceurs d'une galaxie.

Référence pratique : Barrett & Seth (2011), "Practical measures of
integrated information for time-series data".
"""
from __future__ import annotations

import numpy as np
from itertools import combinations


def _entropy_gaussian(cov: np.ndarray) -> float:
    """Entropie différentielle d'une gaussienne multivariée (nats).

    Covariance singulière (canaux exactement colinéaires ou constants) :
    slogdet donnerait −inf et empoisonnerait toute différence d'entropies en
    aval (NaN/±inf silencieux). On régularise alors par une crête minuscule
    proportionnelle à l'échelle des variances — l'entropie reste très
    négative (le système est bien quasi dégénéré) mais FINIE.
    """
    cov = np.atleast_2d(cov)
    k = cov.shape[0]
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0 or not np.isfinite(logdet):
        scale = float(np.trace(cov)) / max(k, 1)
        jitter = max(scale, 1.0) * 1e-12
        sign, logdet = np.linalg.slogdet(cov + jitter * np.eye(k))
    return 0.5 * (k * (1 + np.log(2 * np.pi)) + logdet)


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Information mutuelle gaussienne entre deux blocs de séries (T, kx), (T, ky).

    I(X;Y) = H(X) + H(Y) - H(X,Y). Approximation gaussienne : rapide,
    robuste, suffisante pour un premier crible (un raffinement kNN/Kraskov
    peut suivre via pyinform/IDTxl).
    """
    x = np.atleast_2d(np.asarray(x, float).T).T
    y = np.atleast_2d(np.asarray(y, float).T).T
    xy = np.hstack([x, y])
    return (_entropy_gaussian(np.cov(x, rowvar=False))
            + _entropy_gaussian(np.cov(y, rowvar=False))
            - _entropy_gaussian(np.cov(xy, rowvar=False)))


def _conditional_entropy_gaussian(present: np.ndarray,
                                  past: np.ndarray) -> float:
    """H(présent | passé) gaussienne : H(présent, passé) - H(passé)."""
    joint = np.hstack([np.atleast_2d(present.T).T, np.atleast_2d(past.T).T])
    return (_entropy_gaussian(np.cov(joint, rowvar=False))
            - _entropy_gaussian(np.cov(past, rowvar=False)))


def stochastic_interaction_phi(series: np.ndarray, lag: int = 1) -> float:
    """Interaction stochastique gaussienne sur la bipartition minimale (MIP).

    series : (T, k) — k canaux du système (ex. bandes photométriques,
    régions d'une galaxie, modes d'oscillation d'une étoile).

    Interaction stochastique (Ay 2001 ; Barrett & Seth 2011) pour une
    bipartition {A, B} :

        SI(A, B) = H(A_t | A_{t-lag}) + H(B_t | B_{t-lag}) - H(X_t | X_{t-lag})

    soit l'information perdue quand on modélise chaque partie par sa seule
    dynamique propre au lieu de la dynamique jointe. Non négative par
    construction (conditionner sur plus réduit l'entropie ; sous-additivité).
    On retourne SI à la bipartition qui la MINIMISE — convention MIP
    (« maillon faible ») : SI ≈ 0 signifie qu'il existe une coupe du système
    en deux moitiés dynamiquement indépendantes ; SI > 0 signifie qu'aucune
    coupe n'est anodine, le système ne se décompose pas.

    Garde-fou : proxy gaussien, sans normalisation de Balduzzi-Tononi entre
    bipartitions déséquilibrées — comparer des SI entre systèmes de même k.
    """
    series = np.asarray(series, float)
    T, k = series.shape
    if k < 2:
        raise ValueError("Il faut au moins 2 canaux pour mesurer l'intégration.")
    if not (1 <= int(lag) < T - 1):
        raise ValueError(f"lag doit être dans [1, T-2] (reçu {lag}, T={T}).")
    past, present = series[:-lag], series[lag:]

    h_whole = _conditional_entropy_gaussian(present, past)

    si_min = np.inf
    indices = range(k)
    # bipartitions (suffisant pour k modéré ; MIP exacte sur les bipartitions)
    for r in range(1, k // 2 + 1):
        for subset in combinations(indices, r):
            a = list(subset)
            b = [i for i in indices if i not in subset]
            si = (_conditional_entropy_gaussian(present[:, a], past[:, a])
                  + _conditional_entropy_gaussian(present[:, b], past[:, b])
                  - h_whole)
            si_min = min(si_min, si)
    return float(si_min)


def statistical_complexity(signal: np.ndarray, n_bins: int = 32) -> dict:
    """Complexité statistique de Lopez-Ruiz-Mancini-Calbet.

    C = H_norm * D où H est l'entropie de Shannon normalisée et D le
    déséquilibre (distance à l'équiprobabilité). Maximale ni dans l'ordre
    pur ni dans le bruit pur — exactement la zone où vit l'organisation.
    """
    signal = np.asarray(signal, float).ravel()
    hist, _ = np.histogram(signal, bins=n_bins, density=False)
    p = hist / hist.sum()
    p_nz = p[p > 0]
    h = -np.sum(p_nz * np.log(p_nz)) / np.log(n_bins)
    d = np.sum((p - 1.0 / n_bins) ** 2)
    return {"entropy_norm": float(h), "disequilibrium": float(d),
            "complexity": float(h * d)}


def persistence_ratio(coherence_lifetime: float,
                      relaxation_time: float) -> float:
    """Ratio de persistance hors équilibre.

    > 1 : la structure cohérente survit plus longtemps que la relaxation
    physique ne le prédit — candidat « métabolisme » (maintien actif).
    coherence_lifetime : durée observée de la structure (ex. Gyr).
    relaxation_time : temps de relaxation prédit par le modèle nul.
    """
    return float(coherence_lifetime / relaxation_time)
