"""Tests de aion.cosmology.blackholes — trous noirs vérifiables + Smolin.

Chaque test vérifie un comportement CALIBRABLE : valeur théorique exacte
(aire de Schwarzschild), contrôle positif/négatif (aire qui croît → P≈1, qui
décroît → P≈0), et propriétés attendues de la postérieure de Smolin (déplacement
au-delà de 2 M☉ avec la mesure contestée, élargissement sans elle,
normalisation). Seeds fixes, tout synthétique, aucune dépendance optionnelle.
"""
import numpy as np
import pytest

from aion.cosmology.blackholes import (REFERENCE_PULSAR_MASSES,
                                        SMOLIN_PREDICTED_MMAX,
                                        area_theorem_test, kerr_horizon_area,
                                        reference_arrays,
                                        smolin_mmax_posterior)


# ---------------------------------------------------------------------------
# kerr_horizon_area
# ---------------------------------------------------------------------------

def test_kerr_recovers_schwarzschild_at_zero_spin():
    """À χ = 0 : A = 16π M² (Schwarzschild, A = 4π r_s² avec r_s = 2M)."""
    for M in (1.0, 2.5, 10.0):
        assert kerr_horizon_area(M, 0.0) == pytest.approx(16.0 * np.pi * M * M)
    # extrémalité |χ| = 1 : A = 8π M² (moitié de Schwarzschild)
    assert kerr_horizon_area(1.0, 1.0) == pytest.approx(8.0 * np.pi)
    assert kerr_horizon_area(1.0, -1.0) == pytest.approx(8.0 * np.pi)


def test_kerr_area_decreases_with_spin_magnitude():
    """L'aire est monotone décroissante en |χ| et paire en χ."""
    M = 3.0
    chis = np.array([0.0, 0.3, 0.6, 0.9, 0.99])
    areas = kerr_horizon_area(M, chis)
    assert np.all(np.diff(areas) < 0.0)                 # strictement décroissant
    # parité : A(+χ) = A(−χ)
    assert kerr_horizon_area(M, 0.7) == pytest.approx(kerr_horizon_area(M, -0.7))
    # borne : Schwarzschild ≥ A ≥ extrémal
    assert areas[0] == pytest.approx(16.0 * np.pi * M * M)
    assert areas[-1] > 8.0 * np.pi * M * M


def test_kerr_vectorized_broadcast():
    """Diffusion masse × spin correcte et cohérente avec la boucle scalaire."""
    masses = np.array([1.0, 2.0, 3.0])
    chis = np.array([0.0, 0.5, 0.8])
    out = kerr_horizon_area(masses, chis)
    assert out.shape == (3,)
    expected = np.array([kerr_horizon_area(m, c)
                         for m, c in zip(masses, chis)])
    assert np.allclose(out, expected)


def test_kerr_rejects_superextremal_and_negative_mass():
    with pytest.raises(ValueError):
        kerr_horizon_area(1.0, 1.5)                     # |χ| > 1
    with pytest.raises(ValueError):
        kerr_horizon_area(1.0, np.array([0.2, -1.4]))   # un χ hors borne
    with pytest.raises(ValueError):
        kerr_horizon_area(-1.0, 0.0)                     # masse négative


# ---------------------------------------------------------------------------
# area_theorem_test
# ---------------------------------------------------------------------------

def test_area_theorem_increase_gives_prob_near_one():
    """Postérieurs où l'aire finale croît nettement → P(A_f > A_1+A_2) ≈ 1."""
    rng = np.random.default_rng(0)
    n = 4000
    # deux progéniteurs ~30 M☉ à spin modéré ; final ~60 M☉ (fusion réaliste :
    # A_finale >> A_1 + A_2 car A ∝ M²).
    m1 = rng.normal(30.0, 1.0, n)
    m2 = rng.normal(30.0, 1.0, n)
    chi1 = rng.uniform(0.0, 0.5, n)
    chi2 = rng.uniform(0.0, 0.5, n)
    mf = rng.normal(58.0, 1.0, n)
    chif = rng.uniform(0.6, 0.7, n)
    res = area_theorem_test(m1, m2, chi1, chi2, mf, chif)
    assert res["prob_area_increase"] > 0.99
    assert res["delta_area"]["median"] > 0.0
    assert res["n_samples"] == n
    assert res["claim_ladder"]["is_test"] is True


def test_area_theorem_decrease_gives_prob_near_zero():
    """Postérieurs où l'aire finale décroît → P ≈ 0 (violation apparente)."""
    rng = np.random.default_rng(1)
    n = 4000
    # final trop léger : A_finale < A_1 + A_2 → le théorème « échoue » sur ce
    # jeu synthétique (contrôle négatif du calcul de probabilité).
    m1 = rng.normal(30.0, 1.0, n)
    m2 = rng.normal(30.0, 1.0, n)
    chi1 = rng.uniform(0.0, 0.3, n)
    chi2 = rng.uniform(0.0, 0.3, n)
    mf = rng.normal(35.0, 1.0, n)
    chif = rng.uniform(0.9, 0.98, n)
    res = area_theorem_test(m1, m2, chi1, chi2, mf, chif)
    assert res["prob_area_increase"] < 0.01
    assert res["delta_area"]["median"] < 0.0


def test_area_theorem_requires_aligned_lengths():
    a = np.ones(10)
    with pytest.raises(ValueError):
        area_theorem_test(a, a, a, a, a, np.ones(9))    # longueurs inégales
    with pytest.raises(ValueError):
        area_theorem_test(*([np.array([])] * 6))         # vides


# ---------------------------------------------------------------------------
# smolin_mmax_posterior
# ---------------------------------------------------------------------------

def test_smolin_posterior_integrates_to_one():
    """Les deux postérieures intègrent bien à 1 (densités normalisées)."""
    masses, sigma, contested = reference_arrays()
    res = smolin_mmax_posterior(masses, sigma, contested)
    grid = res["m_grid"]
    for variant in ("with_contested", "without_contested"):
        dens = res[variant]["posterior"]
        assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=1e-6)
        assert np.all(dens >= 0.0)


def test_smolin_contested_shifts_beyond_two_and_widens_when_excluded():
    """Inclure J0952-0607 pousse la médiane au-delà de 2 M☉ ; l'exclure la fait
    redescendre et élargit l'incertitude (borne inférieure moins contrainte)."""
    masses, sigma, contested = reference_arrays()
    res = smolin_mmax_posterior(masses, sigma, contested)
    with_c = res["with_contested"]
    without_c = res["without_contested"]

    # dict contient bien les deux variantes distinctes
    assert with_c["n_measurements"] == 3
    assert without_c["n_measurements"] == 2

    # avec la mesure contestée (2,35), la postérieure se déplace au-delà de 2
    assert with_c["median"] > SMOLIN_PREDICTED_MMAX
    # l'exclure fait redescendre la médiane
    assert without_c["median"] < with_c["median"]
    # ... et élargit l'IC 95 % (contrainte de borne inférieure relâchée)
    width_with = with_c["ci95"][1] - with_c["ci95"][0]
    width_without = without_c["ci95"][1] - without_c["ci95"][0]
    assert width_without > width_with

    # verdict = probabilités, jamais un booléen « réfuté »
    assert 0.0 <= with_c["p_above_prediction"] <= 1.0
    assert res["prediction_smolin"] == SMOLIN_PREDICTED_MMAX
    assert res["claim_ladder"]["is_test"] is True
    assert res["reference_masses"] is REFERENCE_PULSAR_MASSES


def test_smolin_single_measurement_constrains_from_below():
    """Une mesure isolée m ± σ : la postérieure ~0 bien en dessous de m."""
    grid = np.linspace(1.0, 3.5, 3001)
    res = smolin_mmax_posterior(np.array([2.1]), np.array([0.05]),
                                np.array([False]), m_grid=grid)
    with_c = res["with_contested"]
    # médiane au-dessus de la mesure (borne inférieure), densité négligeable
    # loin en dessous.
    assert with_c["median"] > 2.1
    dens = with_c["posterior"]
    below = dens[grid < 1.8]
    assert below.max() < dens.max() * 1e-3
    # sans mesure contestée ici : les deux variantes coïncident
    assert res["without_contested"]["median"] == pytest.approx(with_c["median"])


def test_smolin_all_contested_falls_back_to_prior():
    """Si toutes les mesures sont contestées, la variante robuste = prior plat."""
    grid = np.linspace(1.0, 3.0, 2001)
    res = smolin_mmax_posterior(np.array([2.35, 2.1]), np.array([0.17, 0.1]),
                                np.array([True, True]), m_grid=grid)
    without = res["without_contested"]
    assert without["n_measurements"] == 0
    # postérieure uniforme → médiane au centre de la grille, ∫ = 1
    assert without["median"] == pytest.approx(2.0, abs=0.02)
    assert np.trapezoid(without["posterior"], grid) == pytest.approx(1.0, abs=1e-6)
    assert np.std(without["posterior"]) == pytest.approx(0.0, abs=1e-9)


def test_smolin_input_validation():
    with pytest.raises(ValueError):
        smolin_mmax_posterior(np.array([2.0]), np.array([0.1, 0.2]),
                              np.array([False]))                # tailles
    with pytest.raises(ValueError):
        smolin_mmax_posterior(np.array([2.0]), np.array([-0.1]),
                              np.array([False]))                # σ ≤ 0
    with pytest.raises(ValueError):
        smolin_mmax_posterior(np.array([2.0]), np.array([0.1]),
                              np.array([False]), m_grid=np.array([2.0]))  # 1 pt
