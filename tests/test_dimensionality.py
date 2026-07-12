"""Tests de aion.experiments.dimensionality.

Seeds fixes, paramètres réduits — budget total < 60 s. Chaque test vérifie un
comportement CALIBRABLE : valeur théorique retrouvée (dimension spectrale d'une
grille, exposant de Huygens), contrôle positif détecté (mémoire non nulle),
borne respectée (MC ≤ n_nodes, Phi ≥ 0), et l'invariant central du module
(degré moyen effectivement fixé entre dimensions).
"""
import time

import numpy as np
import pytest

from aion.experiments.dimensionality import (
    causal_lattice,
    run_dynamics,
    phi_vs_dimension,
    spectral_dimension,
    huygens_channel_fidelity,
    memory_capacity_vs_dimension,
    percolation_window,
)


def _grid_adjacency(L: int, dim: int = 2) -> np.ndarray:
    """Adjacence binaire d'une grille régulière L^dim (voisins de plus proche).

    d_s d'une grille régulière infinie = sa dimension euclidienne ; sur une
    grille finie, la pente reste proche aux temps intermédiaires (avant que le
    marcheur ne sente les bords).
    """
    shape = (L,) * dim
    n = L ** dim
    A = np.zeros((n, n))
    idx = np.arange(n).reshape(shape)
    for axis in range(dim):
        a = np.take(idx, range(L - 1), axis=axis).ravel()
        b = np.take(idx, range(1, L), axis=axis).ravel()
        A[a, b] = 1.0
        A[b, a] = 1.0
    return A


# ---------------------------------------------------------------------------
# Test 1 — Huygens : seul test fondé sur un théorème exact
# ---------------------------------------------------------------------------

def test_huygens_fidelity_and_tail_parity():
    res = huygens_channel_fidelity(d_values=(1, 2, 3, 4, 5), duration=20.0)
    fid = res["fidelity"]
    tail = res["tail_energy"]

    # (a) fidélité de transmission : d=3 (net, Huygens fort) > d=2 (queue).
    assert fid[3] > fid[2]
    # d=3 est un retard pur => réplique parfaite (auto-validation).
    assert fid[3] == pytest.approx(1.0, abs=1e-6)
    assert res["self_validation"]["d3_fidelity"] == pytest.approx(1.0, abs=1e-6)

    # (b) énergie de queue : d PAIR >> d IMPAIR ≥ 3 (principe de Huygens).
    assert min(tail[2], tail[4]) > max(tail[3], tail[5])
    # d impairs ≥ 3 : support sur le cône seul => queue essentiellement nulle.
    assert tail[3] < 1e-6 and tail[5] < 1e-6
    # d=2 (décroissance lente 1/√) réverbère plus que d=4 (décroissance 1/t³).
    assert tail[2] > tail[4] > 0.0

    # exposant de Hadamard exact (d-1)/2 (auto-validation de forme analytique).
    assert res["tail_exponent"] == {1: 0.0, 2: 0.5, 3: 1.0, 4: 1.5, 5: 2.0}


# ---------------------------------------------------------------------------
# Test 2 — dimension spectrale d'une grille régulière
# ---------------------------------------------------------------------------

def test_spectral_dimension_2d_grid():
    d_s = spectral_dimension(_grid_adjacency(20, dim=2), t_max=200)
    assert d_s == pytest.approx(2.0, abs=0.5)


def test_spectral_dimension_1d_chain():
    # chaîne (grille 1D) => d_s ≈ 1, contrôle de calibration supplémentaire.
    d_s = spectral_dimension(_grid_adjacency(120, dim=1), t_max=200)
    assert d_s == pytest.approx(1.0, abs=0.5)


# ---------------------------------------------------------------------------
# Test 3 — Phi vs dimension : rapide, fini, ≥ 0, degré moyen contrôlé
# ---------------------------------------------------------------------------

def test_phi_vs_dimension_fast_finite_nonnegative():
    rng = np.random.default_rng(20240712)
    t0 = time.perf_counter()
    res = phi_vs_dimension(dims=(2, 3, 4), n_nodes=24, n_real=3,
                           mean_degree=6.0, rng=rng)
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0

    for d, vals in res["phi_all"].items():
        assert np.all(np.isfinite(vals))
        assert np.all(vals >= 0.0)
    for v in res["phi_median"].values():
        assert np.isfinite(v) and v >= 0.0

    # INVARIANT CENTRAL : le degré moyen est bien fixé entre dimensions (sinon
    # on mesurerait la densité, pas la dimension). Les degrés empiriques doivent
    # rester comparables d'une dimension à l'autre.
    degs = np.array(list(res["empirical_degree"].values()))
    assert degs.max() / degs.min() < 1.6
    assert np.all(np.abs(degs - 6.0) < 3.0)


# ---------------------------------------------------------------------------
# Test 4 — capacité mémoire : positive et bornée par n_nodes
# ---------------------------------------------------------------------------

def test_memory_capacity_positive_and_bounded():
    rng = np.random.default_rng(2001)
    n_nodes = 48
    res = memory_capacity_vs_dimension(dims=(2, 3), n_nodes=n_nodes,
                                       max_delay=15, rng=rng)
    assert res["bound"] == n_nodes
    for d, mc in res["mc_mean"].items():
        assert mc > 0.0
        assert mc <= n_nodes
    # profil MC(k) : chaque R² dans [0, 1], délai 0 reconstruit presque tout.
    for d, curve in res["mc_curve"].items():
        assert np.all(curve >= 0.0) and np.all(curve <= 1.0 + 1e-9)
        assert curve[0] > 0.3


# ---------------------------------------------------------------------------
# Tests de garde-fou (substrat + percolation)
# ---------------------------------------------------------------------------

def test_causal_lattice_stable_and_shaped():
    rng = np.random.default_rng(7)
    lat = causal_lattice(3, 40, 0.35, rng)
    W, pts = lat["adjacency"], lat["positions"]
    assert W.shape == (40, 40)
    assert pts.shape == (40, 3)
    # rayon spectral < 1 (stabilité de la dynamique tanh).
    assert np.max(np.abs(np.linalg.eigvals(W))) < 1.0


def test_run_dynamics_finite_bounded():
    rng = np.random.default_rng(7)
    W = causal_lattice(2, 30, 0.4, rng)["adjacency"]
    X = run_dynamics(W, 200, noise=0.1, rng=rng)
    assert X.shape == (200, 30)
    assert np.all(np.isfinite(X))
    # tanh borne l'état ; le bruit ne peut l'éloigner que d'un peu.
    assert np.abs(X).max() < 2.0


def test_percolation_window_sane():
    rng = np.random.default_rng(3)
    res = percolation_window(2, n_nodes=90, n_real=3, rng=rng)
    # composante géante monotone-ish : nulle à bas degré, complète à haut degré.
    assert res["giant_fraction"][0] < 0.5
    assert res["giant_fraction"][-1] > 0.9
    # seuil de percolation strictement avant la sur-connexion.
    assert 0.0 < res["kbar_percolation"] < res["kbar_overconnection"]
