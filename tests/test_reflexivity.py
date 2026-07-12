"""Tests de aion.metrics.reflexivity — contrôles calibrables, seeds fixes.

Comportements vérifiés :
  - contrôle POSITIF (toy_mutual_system) : is_mutual=True, les deux z > seuil ;
  - contrôle NÉGATIF (toy_driven_system, analogue vent solaire→magnétosphère) :
    la direction forcée est détectée, le retour NE l'est PAS, is_mutual=False ;
  - contrôle découplé (coupling=0) : aucune direction détectée ;
  - S-index : synergie plus élevée pour le système mutuel que pour le système
    piloté, avec le MÊME signe de conclusion dans les deux variantes PID
    (MMI gaussienne et I_min de Williams-Beer) ;
  - cohérence interne des décompositions PID (atomes >= 0, somme = IM totale) ;
  - reproductibilité (rng injectable) et claim ladders conformes.
"""
import numpy as np
import pytest

from aion.metrics.reflexivity import (
    MUTUAL_Z_THRESHOLD,
    ReflexivityResult,
    r_index,
    s_index,
    toy_driven_system,
    toy_mutual_system,
)

# Paramètres réduits pour la vitesse (validés : comportements stables).
T_FAST = 2000
N_SURR = 60


# ---------------------------------------------------------------- jouets

def test_toy_systems_reproducible_and_shaped():
    x1, y1 = toy_mutual_system(T=500, rng=np.random.default_rng(0))
    x2, y2 = toy_mutual_system(T=500, rng=np.random.default_rng(0))
    assert x1.shape == y1.shape == (500,)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)

    a1, b1 = toy_driven_system(T=500, rng=np.random.default_rng(0))
    a2, b2 = toy_driven_system(T=500, rng=np.random.default_rng(0))
    assert a1.shape == b1.shape == (500,)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    # systèmes différents : le maître du driven n'est pas le x du mutual
    assert not np.allclose(x1, a1)


def test_toy_mutual_rejects_unstable_coupling():
    with pytest.raises(ValueError):
        toy_mutual_system(T=100, coupling=0.8)   # |a| + |c| = 1.2 >= 1


def test_toy_driven_is_stationary():
    x, y = toy_driven_system(T=4000, rng=np.random.default_rng(3))
    # AR stables : variances finies, pas de dérive explosive
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert x.std() < 10 and y.std() < 10


# ---------------------------------------------------------------- r_index

def test_r_index_positive_control_mutual_detected():
    """Contrôle positif : la boucle bidirectionnelle est détectée."""
    x, y = toy_mutual_system(T=T_FAST, coupling=0.5,
                             rng=np.random.default_rng(0))
    res = r_index(x, y, n_surrogates=N_SURR, rng=np.random.default_rng(1))
    assert isinstance(res, ReflexivityResult)
    assert res.is_mutual
    assert res.z_xy > MUTUAL_Z_THRESHOLD
    assert res.z_yx > MUTUAL_Z_THRESHOLD
    assert res.r_index == pytest.approx(min(res.z_xy, res.z_yx))
    assert res.te_xy > 0 and res.te_yx > 0
    # couplage symétrique → asymétrie proche de 0
    assert abs(res.asymmetry) < 0.3
    # PTE conservatrices : au plancher de résolution (1/(1+n_surrogates))
    assert res.pte_xy == pytest.approx(1.0 / (1 + N_SURR))
    assert res.pte_yx == pytest.approx(1.0 / (1 + N_SURR))


def test_r_index_negative_control_driven_not_mutual():
    """Contrôle négatif (analogue vent solaire→magnétosphère) :
    la direction forcée x→y est détectée, le retour y→x ne l'est pas."""
    x, y = toy_driven_system(T=T_FAST, coupling=0.5,
                             rng=np.random.default_rng(50))
    res = r_index(x, y, n_surrogates=N_SURR, rng=np.random.default_rng(1))
    assert res.z_xy > MUTUAL_Z_THRESHOLD          # le forçage est bien vu
    assert res.z_yx < MUTUAL_Z_THRESHOLD          # TE retour négligeable
    assert not res.is_mutual
    # R s'effondre sur la direction morte
    assert res.r_index == pytest.approx(res.z_yx)
    # asymétrie franche vers x→y
    assert res.asymmetry > 0.5


def test_r_index_uncoupled_control_nothing_detected():
    """coupling=0 : deux AR indépendants — aucune direction détectée."""
    x, y = toy_driven_system(T=T_FAST, coupling=0.0,
                             rng=np.random.default_rng(90))
    res = r_index(x, y, n_surrogates=N_SURR, rng=np.random.default_rng(1))
    assert not res.is_mutual
    assert res.z_xy < MUTUAL_Z_THRESHOLD
    assert res.z_yx < MUTUAL_Z_THRESHOLD


def test_r_index_reproducible_with_fixed_rng():
    x, y = toy_mutual_system(T=600, rng=np.random.default_rng(7))
    r1 = r_index(x, y, n_surrogates=20, rng=np.random.default_rng(5))
    r2 = r_index(x, y, n_surrogates=20, rng=np.random.default_rng(5))
    assert r1.z_xy == r2.z_xy and r1.z_yx == r2.z_yx
    assert r1.r_index == r2.r_index


def test_r_index_result_contract():
    """Champs, claim ladder et summary du résultat riche."""
    x, y = toy_mutual_system(T=600, rng=np.random.default_rng(7))
    res = r_index(x, y, n_surrogates=20, rng=np.random.default_rng(5))
    # claim ladder conforme au contrat aion.stats.ClaimLadder
    cl = res.claim_ladder
    assert isinstance(cl, dict)
    for key in ("question_origine", "proxy_mesure", "positif_implique",
                "positif_n_implique_pas", "negatif_implique",
                "puissance_du_test", "is_test"):
        assert key in cl
    assert cl["is_test"] is True
    # vocabulaire physique : la désescalade est dans le contrat lui-même
    assert "conscience" in cl["positif_n_implique_pas"]
    # bornes et types
    assert -1.0 <= res.asymmetry <= 1.0
    assert 0.0 < res.pte_xy <= 1.0 and 0.0 < res.pte_yx <= 1.0
    s = res.summary()
    assert isinstance(s, str) and "R =" in s and "TE(x→y)" in s


def test_r_index_input_validation():
    x, y = toy_mutual_system(T=600, rng=np.random.default_rng(7))
    with pytest.raises(ValueError):
        r_index(x[:10], y[:10])                    # trop court
    with pytest.raises(ValueError):
        r_index(np.ones(600), y)                   # série constante
    with pytest.raises(ValueError):
        r_index(x, y, lag=0)                       # lag invalide


# ---------------------------------------------------------------- s_index

def test_s_index_synergy_higher_for_mutual_in_both_variants():
    """La synergie de co-modélisation distingue boucle vs chaîne pilotée,
    avec le MÊME signe de conclusion dans les deux variantes PID."""
    xm, ym = toy_mutual_system(T=3000, coupling=0.5,
                               rng=np.random.default_rng(0))
    xd, yd = toy_driven_system(T=3000, coupling=0.5,
                               rng=np.random.default_rng(100))
    sm = s_index(xm, ym, n_bins=4)
    sd = s_index(xd, yd, n_bins=4)
    diff_mmi = sm["synergy_mmi"] - sd["synergy_mmi"]
    diff_wb = sm["synergy_wb"] - sd["synergy_wb"]
    assert diff_mmi > 0                       # variante MMI : mutuel > piloté
    assert diff_wb > 0                        # variante WB : mutuel > piloté
    assert np.sign(diff_mmi) == np.sign(diff_wb)   # intersection robuste


def test_s_index_pid_decomposition_consistency():
    """Atomes >= 0 et somme des atomes = information mutuelle totale,
    pour les DEUX variantes."""
    x, y = toy_mutual_system(T=2000, coupling=0.4,
                             rng=np.random.default_rng(2))
    out = s_index(x, y, n_bins=4)
    for variant in ("mmi", "williams_beer"):
        atoms = out[variant]
        total = (atoms["redundancy"] + atoms["unique_x"]
                 + atoms["unique_y"] + atoms["synergy"])
        assert total == pytest.approx(atoms["total_mi"], abs=1e-10)
        for key in ("redundancy", "unique_x", "unique_y", "synergy"):
            assert atoms[key] >= -1e-9, f"{variant}.{key} négatif"
        # la redondance ne dépasse jamais la plus faible des deux IM
        assert atoms["redundancy"] <= min(atoms["mi_x"], atoms["mi_y"]) + 1e-9


def test_s_index_output_contract():
    x, y = toy_mutual_system(T=1000, rng=np.random.default_rng(4))
    out = s_index(x, y, lag=1, n_bins=4)
    for key in ("mmi", "williams_beer", "synergy_mmi", "synergy_wb",
                "variants_agree_on_dominance", "lag", "n_bins", "n_samples",
                "claim_ladder", "note"):
        assert key in out
    assert out["lag"] == 1 and out["n_bins"] == 4
    assert out["n_samples"] == 999
    assert isinstance(out["variants_agree_on_dominance"], bool)
    cl = out["claim_ladder"]
    assert cl["is_test"] is True
    assert "conscience" in cl["positif_n_implique_pas"]


def test_s_index_input_validation():
    x, y = toy_mutual_system(T=600, rng=np.random.default_rng(7))
    with pytest.raises(ValueError):
        s_index(x, y, lag=0)
    with pytest.raises(ValueError):
        s_index(x, y, n_bins=1)
    with pytest.raises(ValueError):
        s_index(x[:8], y[:8])


# ------------------------------------------------- surrogates directionnels

def test_directional_surrogates_kill_only_the_tested_direction():
    """Le nul directionnel détruit le couplage testé : la TE du système
    piloté chute sous surrogates de la source, pas la TE des données."""
    from aion.metrics.anticipation import transfer_entropy
    from aion.nullmodels.surrogates import iaaft

    x, y = toy_driven_system(T=T_FAST, coupling=0.5,
                             rng=np.random.default_rng(11))
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    te_data = transfer_entropy(x, y, lag=1)
    te_null = transfer_entropy(iaaft(x, rng=np.random.default_rng(12)), y,
                               lag=1)
    assert te_data > 5 * max(te_null, 1e-6)
