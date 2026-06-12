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
    """Entropie différentielle d'une gaussienne multivariée (nats)."""
    cov = np.atleast_2d(cov)
    sign, logdet = np.linalg.slogdet(cov)
    k = cov.shape[0]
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


def stochastic_interaction_phi(series: np.ndarray, lag: int = 1) -> float:
    """Proxy Phi par interaction stochastique sur la bipartition minimale.

    series : (T, k) — k canaux du système (ex. bandes photométriques,
    régions d'une galaxie, modes d'oscillation d'une étoile).

    Phi_SI = I(passé_total ; présent_total) - max_partition somme des
    informations partie-par-partie. Positif => le système intègre plus
    d'information comme un tout que comme parties indépendantes.
    """
    series = np.asarray(series, float)
    T, k = series.shape
    if k < 2:
        raise ValueError("Il faut au moins 2 canaux pour mesurer l'intégration.")
    past, present = series[:-lag], series[lag:]

    i_whole = mutual_information(past, present)

    best_parts = -np.inf
    indices = range(k)
    # bipartitions (suffisant pour k modéré ; MIP approchée)
    for r in range(1, k // 2 + 1):
        for subset in combinations(indices, r):
            a = list(subset)
            b = [i for i in indices if i not in subset]
            i_parts = (mutual_information(past[:, a], present[:, a])
                       + mutual_information(past[:, b], present[:, b]))
            best_parts = max(best_parts, i_parts)
    return i_whole - best_parts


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
