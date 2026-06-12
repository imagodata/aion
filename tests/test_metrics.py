import numpy as np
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

def test_te_detects_directed_coupling():
    rng = np.random.default_rng(2)
    s = rng.normal(size=5000).cumsum()
    t_ = np.roll(s, 3) + rng.normal(size=5000) * .5
    assert transfer_entropy(s, t_, lag=3) > transfer_entropy(t_, s, lag=3)
