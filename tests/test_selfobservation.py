"""Tests de aion.observer.selfobservation — bornes pédagogiques NOT_A_TEST.

Comportements calibrables vérifiés :
- valeurs théoriques retrouvées (ordres de grandeur de la littérature :
  ~10^122 bits d'horizon, ~10^120 opérations de Lloyd, âge Planck18) ;
- monotonies attendues des courbes (âge, horizon, μ) ;
- le repli sans astropy (table codée en dur) reproduit astropy à ~1 % ;
- les TROIS fonctions portent is_test=False dans leur claim_ladder
  (recommandation n°10 : tout le module est NOT_A_TEST).
"""
import sys

import numpy as np
import pytest

from aion.observer.selfobservation import (_AGE_TABLE_GYR, _AGE_TABLE_Z,
                                           _age_from_table,
                                           delayed_choice_context,
                                           first_possible_observers,
                                           mu_of_z)
from aion.stats import ClaimLadder


# ---------------------------------------------------------------------------
# mu_of_z — courbes finies, monotones là où attendu, ordres de grandeur
# ---------------------------------------------------------------------------

_CURVE_KEYS = ("age_gyr", "hubble_radius_m", "bits_horizon", "ops_lloyd",
               "bits_radiation", "bits_observer", "mu", "bits_model",
               "model_affordability")


def test_mu_of_z_default_finite_positive_and_complete():
    res = mu_of_z()
    assert res["z"].shape == res["mu"].shape
    for key in _CURVE_KEYS:
        assert np.all(np.isfinite(res[key])), key
        assert np.all(res[key] > 0), key
    # contrat NOT_A_TEST + métadonnées documentaires présentes
    assert res["is_test"] is False
    assert res["backend"] in ("astropy.Planck18", "table_planck18")
    assert isinstance(res["references"], dict) and res["references"]
    assert isinstance(res["caveats"], list) and res["caveats"]
    assert res["params"]["H0_km_s_Mpc"] == pytest.approx(67.66)


def test_mu_of_z_monotonicities():
    res = mu_of_z(np.linspace(0.0, 30.0, 61))
    z = res["z"]
    # âge et information d'horizon décroissent strictement vers le passé
    assert np.all(np.diff(res["age_gyr"]) < 0)
    assert np.all(np.diff(res["bits_horizon"]) < 0)
    # μ = B_obs/B_tot croît strictement avec z (horizon plus « petit »)
    assert np.all(np.diff(res["mu"]) > 0)
    # budget de Landauer non croissant (constant tant que T_CMB < 288 K)
    assert np.all(np.diff(res["bits_observer"]) <= 0)
    # opérations de Lloyd décroissantes hors du léger maximum d'ère Λ
    ops = res["ops_lloyd"][z >= 0.5]
    assert np.all(np.diff(ops) < 0)


def test_mu_of_z_literature_orders_of_magnitude():
    res = mu_of_z(np.array([0.0]))
    # âge de l'univers Planck18 : 13.787 Gyr
    assert res["age_gyr"][0] == pytest.approx(13.787, abs=0.05)
    # entropie d'horizon ~3e122 bits (Egan & Lineweaver 2010 : 2.6e122 k_B)
    assert 1e122 < res["bits_horizon"][0] < 1e123
    # borne de Lloyd ~10^120 opérations (Lloyd 2002)
    assert 1e120 < res["ops_lloyd"][0] < 1e122
    # entropie de radiation ~10^88-90 bits (Lloyd 2002 : 10^90 sur l'horizon
    # des particules ; volume de Hubble ici)
    assert 1e88 < res["bits_radiation"][0] < 1e91
    # observateur étalon : 1.74e17 W x 10 Gyr / (k_B 288 K ln2) ~ 2e55 bits
    assert 1e54 < res["bits_observer"][0] < 1e56
    # mu ~ 1e-68 : fraction infinitésimale de l'horizon
    assert 1e-70 < res["mu"][0] < 1e-65
    # un modèle coarse-grained (~2e13 bits) est payable (rapport ~1e42)
    assert 1e12 < res["bits_model"][0] < 1e15
    assert res["model_affordability"][0] > 1e38


def test_mu_of_z_landauer_window_closes_at_high_z():
    # T_CMB(z) > 288 K pour z > ~105 : le coût de Landauer croît et le
    # budget de l'observateur étalon chute — la fenêtre se ferme.
    res = mu_of_z(np.array([0.0, 150.0]))
    assert res["bits_observer"][1] < res["bits_observer"][0]
    expected_ratio = 288.0 / (2.7255 * 151.0)
    assert (res["bits_observer"][1] / res["bits_observer"][0]
            == pytest.approx(expected_ratio, rel=1e-6))


def test_mu_of_z_validates_inputs():
    with pytest.raises(ValueError):
        mu_of_z(np.array([-0.5, 1.0]))
    with pytest.raises(ValueError):
        mu_of_z(np.array([np.nan]))
    with pytest.raises(ValueError):
        mu_of_z(np.array([]))


# ---------------------------------------------------------------------------
# Repli sans astropy : table Planck18 codée en dur
# ---------------------------------------------------------------------------

def test_age_table_exact_at_nodes_and_decreasing():
    ages = _age_from_table(_AGE_TABLE_Z)
    assert ages == pytest.approx(_AGE_TABLE_GYR, rel=1e-10)
    fine = _age_from_table(np.linspace(0.0, 60.0, 121))
    assert np.all(np.isfinite(fine)) and np.all(fine > 0)
    assert np.all(np.diff(fine) < 0)
    # prolongement z > 30 : ère de matière, t (1+z)^1.5 = constante
    t40, t60 = _age_from_table(np.array([40.0, 60.0]))
    assert t40 * 41.0**1.5 == pytest.approx(t60 * 61.0**1.5, rel=1e-12)


def test_age_table_matches_astropy_planck18():
    pytest.importorskip("astropy")  # dépendance optionnelle
    from astropy.cosmology import Planck18
    # valeurs théoriques retrouvées : nœuds codés en dur = astropy
    expected = Planck18.age(_AGE_TABLE_Z).to_value("Gyr")
    assert _AGE_TABLE_GYR == pytest.approx(expected, rel=1e-3)
    # interpolation entre les nœuds : < 2 % d'écart (pire cas z ~ 0.25)
    z_mid = np.array([0.25, 0.75, 1.5, 3.0, 8.0, 15.0, 25.0])
    interp = _age_from_table(z_mid)
    exact = Planck18.age(z_mid).to_value("Gyr")
    assert np.all(np.abs(interp / exact - 1.0) < 0.02)
    # prolongement matière au-delà de la table : < 3 % à z = 50
    t50 = _age_from_table(np.array([50.0]))[0]
    assert abs(t50 / float(Planck18.age(50.0).to_value("Gyr")) - 1.0) < 0.03


def test_mu_of_z_fallback_without_astropy(monkeypatch):
    # simuler l'absence d'astropy : l'import dans _age_gyr doit échouer
    monkeypatch.setitem(sys.modules, "astropy", None)
    monkeypatch.setitem(sys.modules, "astropy.cosmology", None)
    res = mu_of_z(np.array([0.0, 1.0, 10.0, 30.0]))
    assert res["backend"] == "table_planck18"
    assert res["age_gyr"][0] == pytest.approx(13.787, abs=0.05)
    assert np.all(np.isfinite(res["mu"])) and np.all(res["mu"] > 0)


# ---------------------------------------------------------------------------
# first_possible_observers — recensement documenté
# ---------------------------------------------------------------------------

def test_first_possible_observers_structure_and_references():
    res = first_possible_observers()
    miles = res["milestones"]
    assert len(miles) >= 4
    for m in miles:
        # chaque nombre avec sa référence et son statut épistémique
        for key in ("nom", "description", "statut", "reference"):
            assert isinstance(m[key], str) and m[key].strip(), key
        assert 0.0 <= m["z_min"] <= m["z_max"]
        assert 0.0 < m["age_gyr_min"] <= m["age_gyr_max"] < 14.0
    # ordonnés du plus haut redshift au plus bas
    z_max = [m["z_max"] for m in miles]
    assert z_max == sorted(z_max, reverse=True)
    # jalons clés : fenêtre de Loeb (z ~ 100-136), Pop III (z ~ 20-30)
    names = {m["nom"]: m for m in miles}
    assert names["fenetre_thermique_de_loeb"]["z_max"] > 100
    assert names["premieres_etoiles_pop_iii"]["z_min"] == pytest.approx(20.0)
    # cohérence interne : âges décroissants quand z croît
    loeb = names["fenetre_thermique_de_loeb"]
    window = names["fenetre_des_observateurs_plausibles"]
    assert loeb["age_gyr_max"] < window["age_gyr_min"]


# ---------------------------------------------------------------------------
# NOT_A_TEST partout — recommandation n°10 de la critique
# ---------------------------------------------------------------------------

def test_all_three_functions_are_not_a_test():
    assert mu_of_z(np.array([0.0]))["claim_ladder"]["is_test"] is False
    assert first_possible_observers()["claim_ladder"]["is_test"] is False
    ladder = delayed_choice_context()
    assert isinstance(ladder, ClaimLadder)
    assert ladder.is_test is False
    assert ladder.to_dict()["is_test"] is False


def test_delayed_choice_context_content():
    ladder = delayed_choice_context()
    # l'expérience RÉALISÉE est citée, et le summary affiche NOT_A_TEST
    assert "Jacques" in ladder.proxy_mesure
    assert "2007" in ladder.proxy_mesure
    assert "rétrocausalité" in ladder.positif_n_implique_pas
    assert "NOT_A_TEST" in ladder.summary()
