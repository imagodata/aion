"""Tests de aion.cosmology.predictive — l'univers prédit-il ce qu'il génère ?

Comportements calibrables vérifiés :
  - `nonmarkov_memory_test` : contrôle NÉGATIF (AR(1) pur, markovien par
    construction) -> le modèle markovien gagne (delta_bic < 0) ; contrôle
    POSITIF (mémoire cachée + coarse-graining, via `inject_memory_term`
    pour l'état caché puis bruit d'observation — mémoire effective au sens
    de Mori-Zwanzig) -> le noyau mémoire est fortement favorisé ;
  - `markov_boundary_test` sur une chaîne causale X -> B -> Y : la CMI
    conditionnelle à la frontière s'effondre (≈ 0) alors que l'IM
    inconditionnelle X;Y reste positive (la frontière écrante) ;
  - `prediction_thermodynamics` : un système qui encode l'environnement
    FUTUR a une efficacité I_pred/I_mem bien supérieure à un système
    aléatoire non couplé ;
  - `assembly_proxy` : ordre attendu ordonné < structuré < aléatoire, avec
    l'aléatoire proche du plafond entropique log2(n_bins) — et le mode
    reste « exploratoire » dans tous les cas ;
  - `bayesian_retro_predictive` : sur des époques purement physiques
    (polynôme lisse + bruit), le modèle physique suffit (delta_bic ne
    dépasse pas le seuil « fort ») ; contrôle positif par injection d'un
    terme mémoire via `inject_memory_term` -> évidence FORTE (delta_bic >
    10) pour le modèle augmenté.

Seeds fixes partout ; suite < 60 s.
"""
from __future__ import annotations

import numpy as np
import pytest

from aion.cosmology.predictive import (
    assembly_proxy,
    bayesian_retro_predictive,
    inject_memory_term,
    markov_boundary_test,
    nonmarkov_memory_test,
    prediction_thermodynamics,
)


def _ar1(T: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) pur — Markovien par construction (contrôle négatif partagé)."""
    x = np.zeros(T)
    eps = rng.normal(scale=np.sqrt(1.0 - rho ** 2), size=T)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + eps[t]
    return x


# ------------------------------------------------------------ nonmarkov_memory_test

def test_nonmarkov_memory_ar1_pur_controle_negatif():
    """AR(1) pur : le modèle markovien (lag 1) suffit, pas de noyau mémoire."""
    x = _ar1(1500, rho=0.7, rng=np.random.default_rng(100))
    out = nonmarkov_memory_test(x, max_lag=5)
    assert out["delta_bic"] < 0.0
    assert out["memory_favored"] is False
    assert "markovienne AR(1) suffit" in out["interpretation"]


def test_nonmarkov_memory_hidden_state_controle_positif():
    """Contrôle positif : état caché AR(1) fortement corrélé (injecté via
    `inject_memory_term` sur une base nulle) observé avec du bruit de
    mesure -- coarse-graining à la Mori-Zwanzig, mémoire effective réelle
    au-delà du lag 1 -- doit battre fortement l'AR(1) markovien par BIC."""
    T = 1500
    epochs = np.arange(T, 0, -1, dtype=float)     # ordre déjà décroissant
    baseline = np.zeros(T)
    hidden = inject_memory_term(epochs, baseline, rho=0.95, amplitude=1.0,
                                rng=np.random.default_rng(101))
    observed = hidden + np.random.default_rng(102).normal(scale=0.8, size=T)

    out = nonmarkov_memory_test(observed, max_lag=5)
    assert out["delta_bic"] > 10.0
    assert out["memory_favored"] is True
    assert "FORTEMENT favorisé" in out["interpretation"]


def test_nonmarkov_memory_test_entrees_invalides():
    with pytest.raises(ValueError):
        nonmarkov_memory_test(np.zeros(50), max_lag=1)
    with pytest.raises(ValueError):
        nonmarkov_memory_test(np.zeros(10), max_lag=5)
    with pytest.raises(ValueError):
        nonmarkov_memory_test(np.array([1.0, np.nan, 3.0] * 20), max_lag=3)


# ------------------------------------------------------------- markov_boundary_test

def test_markov_boundary_chaine_x_b_y_ecrante():
    """Chaîne causale X -> B -> Y : la frontière B écrante X de Y (CMI ≈ 0),
    alors que l'IM inconditionnelle I(X;Y) reste nettement positive."""
    rng = np.random.default_rng(70)
    T = 3000
    x = rng.normal(size=T)
    b = 0.8 * x + rng.normal(scale=0.6, size=T)
    y = 0.8 * b + rng.normal(scale=0.6, size=T)

    out = markov_boundary_test(x, b, y, lag=1)
    assert out["cmi_instantaneous"] < 0.01
    assert out["mi_unconditional"] > 0.1
    assert out["screening_fraction"] > 0.9
    assert "écrante" in out["interpretation"]


def test_markov_boundary_test_entrees_invalides():
    rng = np.random.default_rng(70)
    x = rng.normal(size=100)
    with pytest.raises(ValueError):
        markov_boundary_test(x, x, x, lag=0)
    with pytest.raises(ValueError):
        markov_boundary_test(x, x, x, lag=200)


# --------------------------------------------------------- prediction_thermodynamics

def test_prediction_thermodynamics_systeme_predictif_plus_efficace():
    """Un système qui encode l'environnement FUTUR (s_t ~ e_{t+lag}) a une
    efficacité I_pred/I_mem bien plus élevée qu'un système aléatoire non
    couplé à l'environnement."""
    rng = np.random.default_rng(80)
    T, lag = 3000, 3
    env = np.zeros(T)
    eps = rng.normal(scale=np.sqrt(1.0 - 0.9 ** 2), size=T)
    for t in range(1, T):
        env[t] = 0.9 * env[t - 1] + eps[t]

    # système prédictif : encode presque exactement l'environnement futur
    predictive = np.empty(T)
    predictive[:-lag] = env[lag:]
    predictive[-lag:] = rng.normal(size=lag)
    predictive += rng.normal(scale=0.05, size=T)

    random_system = rng.normal(size=T)   # aucun couplage à l'environnement

    out_pred = prediction_thermodynamics(predictive, env, lag=lag)
    out_rand = prediction_thermodynamics(random_system, env, lag=lag)

    assert out_pred["efficiency"] > out_rand["efficiency"]
    assert out_pred["efficiency"] > 0.9
    assert out_rand["i_memory"] < 1e-3        # convention : efficacité nulle
    assert out_rand["efficiency"] == 0.0
    assert 0.0 <= out_pred["efficiency"] <= 1.0


def test_prediction_thermodynamics_entrees_invalides():
    rng = np.random.default_rng(80)
    s = rng.normal(size=100)
    with pytest.raises(ValueError):
        prediction_thermodynamics(s, s, lag=0)


# ------------------------------------------------------------------- assembly_proxy

def test_assembly_proxy_ordre_de_complexite_et_mode_exploratoire():
    """Ordre attendu : ordonné < structuré < aléatoire (compressibilité
    décroissante), l'aléatoire approchant le plafond entropique
    log2(n_bins) ; le mode reste « exploratoire » dans tous les cas."""
    rng = np.random.default_rng(9)
    T, n_bins = 4000, 16

    ordonne = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), T // 4)

    structure = np.zeros(T)
    eps = rng.normal(scale=np.sqrt(1.0 - 0.9 ** 2), size=T)
    for t in range(1, T):
        structure[t] = 0.9 * structure[t - 1] + eps[t]

    aleatoire = rng.normal(size=T)

    out_o = assembly_proxy(ordonne, n_bins=n_bins)
    out_s = assembly_proxy(structure, n_bins=n_bins)
    out_a = assembly_proxy(aleatoire, n_bins=n_bins)

    assert out_o["assembly_index_proxy"] < out_s["assembly_index_proxy"]
    assert out_s["assembly_index_proxy"] < out_a["assembly_index_proxy"]
    # l'aléatoire est proche du plafond entropique (incompressible)
    assert out_a["assembly_index_proxy"] > 0.9 * np.log2(n_bins)

    for out in (out_o, out_s, out_a):
        assert out["mode"] == "exploratoire"
        assert "CONTESTÉ" in out["caveat"]
        assert out["claim_ladder"]["is_test"] is True


def test_assembly_proxy_entrees_invalides():
    with pytest.raises(ValueError):
        assembly_proxy(np.zeros(3))                 # trop court
    with pytest.raises(ValueError):
        assembly_proxy(np.zeros(20), n_bins=1)       # n_bins invalide


# --------------------------------------------------------- bayesian_retro_predictive

def test_bayesian_retro_predictive_epoques_physiques_pures():
    """Époques purement physiques (polynôme lisse en x=log1p(z) + bruit) :
    le modèle physique suffit, pas d'évidence forte pour le terme mémoire."""
    n = 40
    rng = np.random.default_rng(4)
    z = np.linspace(3.0, 0.05, n)
    x = np.log1p(z)
    signatures = 2.0 - 1.5 * x + 0.3 * x ** 2 + rng.normal(scale=0.02, size=n)

    out = bayesian_retro_predictive(z, signatures, z_split=1.0, max_degree=3)
    assert out["delta_bic"] <= 6.0     # sous le seuil « fort », voire négatif
    assert "Pas d'évidence" in out["interpretation"]


def test_bayesian_retro_predictive_controle_positif_memoire_injectee():
    """Contrôle positif : injection d'un fort terme mémoire AR(1) via
    `inject_memory_term` sur la même base physique -> évidence FORTE
    (delta_bic > 10) pour le modèle augmenté."""
    n = 40
    rng = np.random.default_rng(4)
    z = np.linspace(3.0, 0.05, n)
    x = np.log1p(z)
    physical = 2.0 - 1.5 * x + 0.3 * x ** 2 + rng.normal(scale=0.02, size=n)
    with_memory = inject_memory_term(z, physical, rho=0.97, amplitude=4.0,
                                     rng=np.random.default_rng(6))

    out = bayesian_retro_predictive(z, with_memory, z_split=1.0, max_degree=3)
    assert out["delta_bic"] > 10.0
    assert "FORTE" in out["interpretation"]
    assert out["loo_mse_augmented"] < out["loo_mse_physical"]


def test_bayesian_retro_predictive_entrees_invalides():
    with pytest.raises(ValueError):
        bayesian_retro_predictive(np.arange(5, dtype=float),
                                  np.arange(5, dtype=float))   # < 8 époques
    with pytest.raises(ValueError):
        bayesian_retro_predictive(np.arange(10, dtype=float),
                                  np.arange(9, dtype=float))   # tailles différentes
