"""Tests de aion.metrics.embodiment — contrôles calibrables, seeds fixes.

Comportements vérifiés (chacun contre un nul explicite) :
  1. echo-state network piloté par bruit uniforme : memory_capacity > 0,
     DÉCROISSANTE quand le bruit d'état augmente, et total <= bound (rang) ;
  2. corps non-linéaire (tanh fort gain) : nonlinear_ratio > celui d'un corps
     quasi linéaire (même réservoir, même entrée) ;
  3. computation morphologique : MC_W d'un corps qui transforme le driver >
     MC_W d'un relais passif, et l'EXCÈS sur le nul AR est positif SEULEMENT
     pour le premier (contrôle inertie de Müller-Hoffmann) ;
  4. états purement aléatoires (sans lien avec l'entrée) : IPC ~ 0 après le
     seuillage surrogate de Kubota ;
  plus : reproductibilité (rng injectable), validation des entrées, claim
  ladders conformes, et contrôle positif morphologie <-> environnement.

Paramètres réduits pour la vitesse (validés : comportements stables). Total
mesuré < 10 s.
"""
import numpy as np
import pytest

from aion.metrics.embodiment import (
    information_processing_capacity,
    memory_capacity,
    morphological_computation,
    morphology_environment_information,
)

# ------------------------------------------------------------------ jouets

def _esn(T, N, gain, in_scale, noise, spectral, rng):
    """Echo-state network : x_{t+1} = tanh(gain*(rho W x_t + w_in u_t)) + bruit.

    Réservoir dont la dynamique interne mémorise et transforme un driver
    uniforme i.i.d. — analogue jouet d'un corps piloté par un flux externe.
    """
    W = rng.standard_normal((N, N))
    W *= spectral / np.max(np.abs(np.linalg.eigvals(W)))
    w_in = in_scale * rng.standard_normal(N)
    u = rng.uniform(-1.0, 1.0, T)
    x = np.zeros((T, N))
    for t in range(1, T):
        x[t] = (np.tanh(gain * (W @ x[t - 1] + w_in * u[t]))
                + noise * rng.standard_normal(N))
    return x, u


def _driver(T, rho, rng):
    """Driver AR(1) mildement autocorrélé (analogue vent solaire)."""
    a = np.zeros(T)
    for t in range(1, T):
        a[t] = rho * a[t - 1] + rng.standard_normal()
    return a


def _transform_body(T, phi, g, rng):
    """Corps à mémoire interne masquée par le driver : W_{t+1}=phi W_t+g A_t+bruit.

    La forte injection g·A_t dilue la corrélation W_t->W_{t+1} en marginal, mais
    conditionner sur A la révèle : MC_W élevée, excès AR positif (le corps calcule).
    """
    a = _driver(T, 0.5, rng)
    w = np.zeros(T)
    for t in range(1, T):
        w[t] = phi * w[t - 1] + g * a[t - 1] + 0.1 * rng.standard_normal()
    return w, a


def _relay_body(T, rng):
    """Relais passif W_t = A_t + bruit : aucune dynamique interne propre."""
    a = _driver(T, 0.5, rng)
    w = a + 0.05 * rng.standard_normal(T)
    return w, a


# ------------------------------------------------------------ 1. mémoire

def test_memory_capacity_positive_decreasing_and_bounded():
    """ESN : mémoire > 0, décroît avec le bruit d'état, total <= bound."""
    x_lo, u_lo = _esn(3000, 20, gain=1.0, in_scale=1.0, noise=0.01,
                      spectral=0.9, rng=np.random.default_rng(0))
    x_hi, u_hi = _esn(3000, 20, gain=1.0, in_scale=1.0, noise=0.4,
                      spectral=0.9, rng=np.random.default_rng(0))
    mc_lo = memory_capacity(x_lo, u_lo, max_delay=8, n_surrogates=30,
                            rng=np.random.default_rng(1))
    mc_hi = memory_capacity(x_hi, u_hi, max_delay=8, n_surrogates=30,
                            rng=np.random.default_rng(1))

    assert mc_lo["total"] > 0.0
    assert mc_hi["total"] > 0.0
    assert mc_lo["total"] > mc_hi["total"]           # bruit dégrade la mémoire
    assert mc_lo["total"] <= mc_lo["bound"]          # borne de Jaeger (i.i.d.)
    assert mc_hi["total"] <= mc_hi["bound"]
    # profil mémoire : décroissance globale de C_1(tau)
    prof = mc_lo["memory_profile"]
    assert prof.shape == (9,)
    assert prof[0] > prof[-1]
    assert mc_lo["delays"].tolist() == list(range(9))


# ------------------------------------------------- 2. calcul non-linéaire

def test_nonlinear_ratio_higher_for_nonlinear_body():
    """Fort gain tanh => plus de capacité non-linéaire qu'un corps quasi linéaire.

    Même réservoir, même entrée : seul le gain (donc la non-linéarité) change.
    """
    x_lin, u_lin = _esn(3000, 20, gain=0.15, in_scale=1.0, noise=0.02,
                        spectral=0.9, rng=np.random.default_rng(2))
    x_nl, u_nl = _esn(3000, 20, gain=2.5, in_scale=1.0, noise=0.02,
                      spectral=0.9, rng=np.random.default_rng(2))
    kw = dict(max_delay=6, max_degree=3, max_active_delays=2, n_surrogates=30)
    res_lin = information_processing_capacity(x_lin, u_lin, rng=np.random.default_rng(3), **kw)
    res_nl = information_processing_capacity(x_nl, u_nl, rng=np.random.default_rng(3), **kw)

    assert res_nl["nonlinear_ratio"] > res_lin["nonlinear_ratio"]
    assert res_nl["nonlinear_capacity"] > res_lin["nonlinear_capacity"]
    assert res_lin["bound_respected"] and res_nl["bound_respected"]
    # cohérence de l'agrégation
    assert res_nl["total"] == pytest.approx(
        res_nl["memory_capacity"] + res_nl["nonlinear_capacity"], abs=1e-9)


# --------------------------------------------- 3. computation morphologique

def test_morphological_computation_transform_vs_relay():
    """MC_W(transform) > MC_W(relais) ; excès AR positif SEULEMENT pour transform."""
    w_t, a_t = _transform_body(3500, phi=0.6, g=2.0, rng=np.random.default_rng(10))
    w_r, a_r = _relay_body(3500, rng=np.random.default_rng(11))
    res_t = morphological_computation(w_t, a_t, lag=1, n_surrogates=40,
                                      rng=np.random.default_rng(12))
    res_r = morphological_computation(w_r, a_r, lag=1, n_surrogates=40,
                                      rng=np.random.default_rng(12))

    # MC_W discrimine corps computationnel vs relais passif
    assert res_t["mc_w"] > res_r["mc_w"]
    assert res_t["mc_w"] > 0.5
    # contrôle inertie : l'excès sur le nul AR n'est un candidat computation
    # que pour le corps qui transforme réellement le driver
    assert res_t["excess_over_ar"] > 0.0
    assert res_t["excess_is_positive"] is True
    assert res_r["excess_over_ar"] < 0.0
    assert res_r["excess_is_positive"] is False
    # significativité vs surrogates IAAFT du driver, cohérente avec l'excès
    assert res_t["z_score"] > 3.0
    assert res_r["z_score"] < 0.0


# --------------------------------------------------- 4. seuillage surrogate

def test_ipc_random_states_threshold_to_zero():
    """États aléatoires sans lien avec l'entrée : IPC ~ 0 après seuillage Kubota."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2000, 10))
    u = rng.uniform(-1.0, 1.0, 2000)
    res = information_processing_capacity(
        x, u, max_delay=6, max_degree=3, max_active_delays=2,
        n_surrogates=30, rng=np.random.default_rng(5))

    assert res["total"] < 0.5                         # bound = 10 : quasi nul
    assert res["memory_capacity"] < 0.5
    assert res["bound_respected"]


# ------------------------------------------------------- contrats & robustesse

def test_ipc_output_contract_and_claim_ladder():
    x, u = _esn(1200, 8, gain=1.0, in_scale=1.0, noise=0.05,
                spectral=0.9, rng=np.random.default_rng(6))
    res = information_processing_capacity(x, u, max_delay=4, max_degree=2,
                                          max_active_delays=2, n_surrogates=20,
                                          rng=np.random.default_rng(7))
    for key in ("memory_capacity", "nonlinear_capacity", "total", "per_degree",
                "per_delay", "bound", "nonlinear_ratio", "bound_respected",
                "n_targets", "caveat", "claim_ladder"):
        assert key in res
    cl = res["claim_ladder"]
    for key in ("question_origine", "proxy_mesure", "positif_implique",
                "positif_n_implique_pas", "negatif_implique",
                "puissance_du_test", "is_test"):
        assert key in cl
    assert cl["is_test"] is True
    # désescalade sémantique inscrite dans le contrat lui-même
    assert "cognition" in cl["positif_n_implique_pas"]
    assert "effective" in res["caveat"].lower() or "effectiv" in res["caveat"].lower()
    assert set(res["per_degree"]) <= {1, 2}


def test_reproducible_with_fixed_rng():
    x, u = _esn(1500, 10, gain=1.5, in_scale=1.0, noise=0.05,
                spectral=0.9, rng=np.random.default_rng(8))
    kw = dict(max_delay=5, max_degree=2, max_active_delays=2, n_surrogates=15)
    r1 = information_processing_capacity(x, u, rng=np.random.default_rng(9), **kw)
    r2 = information_processing_capacity(x, u, rng=np.random.default_rng(9), **kw)
    assert r1["total"] == r2["total"]
    assert r1["nonlinear_ratio"] == r2["nonlinear_ratio"]

    w, a = _transform_body(1500, phi=0.6, g=2.0, rng=np.random.default_rng(10))
    m1 = morphological_computation(w, a, n_surrogates=20, rng=np.random.default_rng(1))
    m2 = morphological_computation(w, a, n_surrogates=20, rng=np.random.default_rng(1))
    assert m1["mc_w"] == m2["mc_w"]
    assert m1["excess_over_ar"] == m2["excess_over_ar"]


def test_input_validation():
    x, u = _esn(400, 6, gain=1.0, in_scale=1.0, noise=0.05,
                spectral=0.9, rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        information_processing_capacity(x, np.ones(400))          # entrée constante
    with pytest.raises(ValueError):
        information_processing_capacity(x, u, max_delay=400)      # T_eff <= N+1
    with pytest.raises(ValueError):
        morphological_computation(x, u, lag=0)                    # lag invalide
    with pytest.raises(ValueError):
        morphological_computation(x[:5], u[:5])                   # trop court


# ------------------------------------------- morphologie <-> environnement

def test_morphology_environment_positive_and_null_controls():
    """Contrôle positif (type Dressler) détecté ; indépendance non détectée."""
    rng = np.random.default_rng(20)
    n = 1500
    env = rng.standard_normal((n, 1))
    morph = np.column_stack([0.8 * env[:, 0] + 0.3 * rng.standard_normal(n),
                             rng.standard_normal(n)])
    res = morphology_environment_information(morph, env, n_surrogates=100,
                                             rng=np.random.default_rng(21))
    assert res["mutual_information"] > 0.1
    assert res["z_score"] > 3.0
    assert res["pte"] == pytest.approx(1.0 / (1 + 100))
    assert res["n_samples"] == n
    assert res["claim_ladder"]["is_test"] is True

    rng2 = np.random.default_rng(22)
    morph_indep = rng2.standard_normal((n, 2))
    res0 = morphology_environment_information(morph_indep, env, n_surrogates=100,
                                              rng=np.random.default_rng(23))
    assert res0["z_score"] < 3.0
    assert res0["pte"] > 0.05
