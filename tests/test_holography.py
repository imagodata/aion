"""Tests de aion.cosmology.holography — extensivité aire vs volume.

Comportements calibrables vérifiés :
  - contrôle NÉGATIF (le nul « mort ») : un champ de points de Poisson 3D
    homogène donne un scaling S(L) EXTENSIF (alpha proche de 3), et
    l'évidence AIC préfère nettement le modèle volume (alpha=3) au modèle
    aire (alpha=2) ;
  - contrôle POSITIF (injection) : des points confinés sur un feuillet plan
    (`surface_concentrated_points`) rapprochent le scaling d'une loi d'aire
    (alpha nettement < 3, tolérance LARGE — corrections logarithmiques
    attendues), avec un delta_aic qui bascule en faveur de l'aire ;
  - `gaussian_mi_area_law` sur un champ gaussien 3D à corrélations
    contrôlées retrouve la loi d'aire standard (alpha proche de 2) — la
    prédiction ΛCDM ordinaire, PAS une confirmation d'holographie ;
  - la plage dynamique de L réellement disponible (« dynamic_range ») est
    correctement rapportée et cohérente avec les L_cells utilisées ;
  - `entropy_budget_census` est bien NOT_A_TEST (is_test=False dans son
    claim_ladder), avec des valeurs finies aux ordres de grandeur de la
    littérature (Egan & Lineweaver 2010 : TN supermassifs ~10^104, CMB
    ~10^89, borne A/4 de l'horizon ~10^122).

Aucune dépendance optionnelle requise (pas de healpy ici).
"""
from __future__ import annotations

import numpy as np
import pytest

from aion.cosmology.holography import (
    configuration_entropy_scaling,
    entropy_budget_census,
    gaussian_mi_area_law,
    gaussian_random_field,
    surface_concentrated_points,
)
from aion.nullmodels.gravity import poisson_field


# --------------------------------------------------- configuration_entropy_scaling

@pytest.fixture(scope="module")
def poisson_scaling() -> dict:
    """Champ de Poisson homogène : le nul mort de l'extensivité (alpha=3)."""
    rng = np.random.default_rng(0)
    pts = poisson_field(200_000, box_size=500.0, dim=3, rng=rng)
    return configuration_entropy_scaling(pts, n_grid=24)


@pytest.fixture(scope="module")
def surface_scaling() -> dict:
    """Points concentrés sur UN feuillet plan : injection « loi d'aire »."""
    rng = np.random.default_rng(11)
    pts = surface_concentrated_points(300_000, box_size=1.0, n_sheets=1,
                                      thickness=0.001, rng=rng)
    return configuration_entropy_scaling(pts, n_grid=32)


def test_poisson_field_donne_un_scaling_extensif(poisson_scaling):
    """Contrôle négatif : Poisson homogène -> alpha proche de 3 (volume)."""
    out = poisson_scaling
    assert abs(out["alpha"] - 3.0) < 0.3
    # l'évidence AIC doit préférer nettement le modèle volume au modèle aire
    assert out["delta_aic"] > 2.0
    assert out["scaling_favored"] == "volume"
    assert out["n_occupied"].sum() > 0
    cl = out["claim_ladder"]
    assert cl["is_test"] is True
    assert "holographique" in cl["positif_n_implique_pas"]


def test_surface_concentree_rapproche_loi_daire(poisson_scaling,
                                                surface_scaling):
    """Contrôle positif (tolérance LARGE) : feuillet plan -> alpha << 3,
    nettement inférieur à celui du champ de Poisson, et l'AIC bascule vers
    l'aire (corrections logarithmiques : alpha n'est pas exactement 2)."""
    alpha_surface = surface_scaling["alpha"]
    alpha_poisson = poisson_scaling["alpha"]
    # tolérance large : on exige seulement un net rapprochement de 2, pas
    # une égalité stricte (S(L) ~ L^2 (ln L + cste) pour ce mock)
    assert alpha_surface < 2.6
    assert alpha_surface < alpha_poisson - 0.3
    assert surface_scaling["delta_aic"] < 0.0
    assert surface_scaling["scaling_favored"] == "aire"


def test_configuration_entropy_scaling_plage_dynamique(poisson_scaling):
    """SPEC : la plage dynamique de L réellement disponible est rapportée
    et cohérente avec les tailles L_cells effectivement utilisées."""
    out = poisson_scaling
    dyn = out["dynamic_range"]
    l_cells = out["L_cells"]
    assert dyn["L_min_cells"] == pytest.approx(l_cells.min())
    assert dyn["L_max_cells"] == pytest.approx(l_cells.max())
    assert dyn["n_scales"] == l_cells.size
    assert dyn["ratio"] == pytest.approx(l_cells.max() / l_cells.min())
    assert dyn["n_decades"] == pytest.approx(np.log10(dyn["ratio"]))
    assert dyn["L_min"] == pytest.approx(dyn["L_min_cells"] * out["cell_size"])
    assert dyn["L_max"] == pytest.approx(dyn["L_max_cells"] * out["cell_size"])
    # erreur minuscule sur alpha (200k points, Poisson) -> test bien puissant
    assert dyn["can_discriminate_area_vs_volume"] is True
    assert dyn["separation_sigma_area_vs_volume"] > 3.0


def test_configuration_entropy_scaling_entrees_invalides():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        configuration_entropy_scaling(rng.uniform(size=(10, 2)))   # < 100 pts, mauvaise forme
    with pytest.raises(ValueError):
        configuration_entropy_scaling(poisson_field(500, rng=rng), n_grid=4)
    with pytest.raises(ValueError):
        configuration_entropy_scaling(poisson_field(500, rng=rng),
                                      L_values=[1, 1000])           # < 3 tailles valides


# -------------------------------------------------------------- gaussian_mi_area_law

def test_gaussian_mi_area_law_champ_correle_suit_la_loi_daire():
    """Champ gaussien 3D à corrélations intégrables : loi d'aire STANDARD
    (alpha proche de 2), la prédiction ordinaire pour ΛCDM — pas une
    confirmation d'holographie."""
    field = gaussian_random_field(n_grid=20, correlation_length=3.0,
                                  rng=np.random.default_rng(5))
    out = gaussian_mi_area_law(field)
    assert abs(out["exponent"] - 2.0) < 0.5   # tolérance large (lacune n°10)
    assert out["delta_aic"] < -2.0
    assert out["scaling_favored"] == "aire"
    assert np.all(np.isfinite(out["mi"])) and np.all(out["mi"] > 0)
    assert np.isfinite(out["nugget_used"]) and out["nugget_used"] > 0
    cl = out["claim_ladder"]
    assert cl["is_test"] is True
    assert "holographique" in cl["positif_n_implique_pas"]


def test_gaussian_mi_area_law_dynamic_range_et_erreurs():
    field = gaussian_random_field(n_grid=20, correlation_length=3.0,
                                  rng=np.random.default_rng(5))
    out = gaussian_mi_area_law(field)
    dyn = out["dynamic_range"]
    assert dyn["n_scales"] == out["L_values"].size
    assert dyn["L_max_cells"] == pytest.approx(out["L_values"].max())
    with pytest.raises(ValueError):
        gaussian_mi_area_law(np.zeros((8, 8, 8)))          # grille trop petite
    with pytest.raises(ValueError):
        gaussian_mi_area_law(np.ones((20, 20, 20)))        # champ constant


# ------------------------------------------------------------- entropy_budget_census

def test_entropy_budget_census_not_a_test_et_ordres_de_grandeur():
    """NOT_A_TEST : recensement documentaire, jamais une PTE. Les ordres de
    grandeur doivent correspondre à Egan & Lineweaver 2010."""
    out = entropy_budget_census()
    assert out["is_test"] is False
    assert out["claim_ladder"]["is_test"] is False

    assert np.isfinite(out["total_S_kB"]) and out["total_S_kB"] > 0
    assert np.isfinite(out["bound_horizon_S_kB"])
    assert np.isfinite(out["margin_ratio"]) and out["margin_ratio"] > 1.0
    assert np.isfinite(out["sous_saturation_log10"])

    # ordres de grandeur de la littérature (tolérance = 1 décade)
    assert 103.0 < np.log10(out["total_S_kB"]) < 105.0        # ~10^104 (TN SMBH)
    assert 121.0 < np.log10(out["bound_horizon_S_kB"]) < 123.0  # ~10^122 (A/4)
    assert 17.0 < out["sous_saturation_log10"] < 19.0           # ~18 décades
    # l'entropie du CMB (composant documenté) est bien ~10^89
    cmb = next(c for c in out["components"] if "CMB" in c["nom"])
    assert 88.0 < np.log10(cmb["S_kB"]) < 90.0

    for c in out["components"]:
        assert np.isfinite(c["S_kB"]) and c["S_kB"] > 0
        assert isinstance(c["reference"], str) and len(c["reference"]) > 0
