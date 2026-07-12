import numpy as np
import pytest
from aion.metrics.fractal import box_counting_dimension, correlation_dimension
from aion.metrics.integration import stochastic_interaction_phi
from aion.metrics.anticipation import transfer_entropy
from aion.nullmodels.gravity import poisson_field

def test_poisson_dimension_close_to_3():
    pts = poisson_field(30_000)
    d2 = correlation_dimension(pts).dimension
    assert 2.6 < d2 < 3.3

def test_box_counting_2d_uniform():
    pts = np.random.default_rng(0).uniform(0, 1, (20_000, 2))
    d0 = box_counting_dimension(pts).dimension
    assert 1.7 < d0 < 2.2

def test_phi_positive_for_coupled_system():
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000).cumsum()
    series = np.column_stack([x + rng.normal(size=3000) * .1,
                              np.roll(x, 1) + rng.normal(size=3000) * .1])
    assert stochastic_interaction_phi(series) > 0

def test_phi_near_zero_for_independent_channels():
    rng = np.random.default_rng(3)
    a = rng.normal(size=4000).cumsum()
    b = rng.normal(size=4000).cumsum()
    series = np.column_stack([a, b])
    phi = stochastic_interaction_phi(series)
    assert -1e-9 <= phi < 0.05


def test_phi_nonnegative_on_random_systems():
    # propriété structurelle de l'interaction stochastique (Ay 2001) :
    # SI >= 0 quel que soit le système — aurait attrapé le bug de signe
    for seed in range(5):
        rng = np.random.default_rng(seed)
        k = rng.integers(2, 5)
        series = rng.normal(size=(800, k)).cumsum(axis=0)
        assert stochastic_interaction_phi(series) >= -1e-9


def test_phi_finite_on_duplicated_channels():
    # canaux exactement colinéaires : covariances singulières — le résultat
    # doit rester FINI et >= 0 (régression : renvoyait ±inf via slogdet)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(1000, 1)).cumsum(axis=0)
    for series in (np.hstack([x, x]), np.hstack([x, 2.0 * x])):
        phi = stochastic_interaction_phi(series)
        assert np.isfinite(phi) and phi >= -1e-9


def test_phi_rejects_invalid_lag():
    series = np.random.default_rng(8).normal(size=(100, 2))
    for lag in (0, -1, 99, 200):
        with pytest.raises(ValueError, match="lag"):
            stochastic_interaction_phi(series, lag=lag)


def test_te_detects_directed_coupling():
    rng = np.random.default_rng(2)
    s = rng.normal(size=5000).cumsum()
    t_ = np.roll(s, 3) + rng.normal(size=5000) * .5
    assert transfer_entropy(s, t_, lag=3) > transfer_entropy(t_, s, lag=3)
