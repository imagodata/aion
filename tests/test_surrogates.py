"""Tests de aion.nullmodels.surrogates — seeds fixes, comportements calibrables."""
import numpy as np
import pytest

from aion.metrics.anticipation import transfer_entropy
from aion.nullmodels.surrogates import (
    block_sign_flips,
    circular_shift,
    iaaft,
    phase_randomized,
    surrogate_distribution,
    time_slides,
)


def _colored_noise(n: int, rng: np.random.Generator, alpha: float = 1.5
                   ) -> np.ndarray:
    """Bruit 1/f^alpha : spectre non trivial pour exercer les surrogates."""
    white = rng.normal(size=n)
    f = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    f *= freqs ** (-alpha / 2)
    x = np.fft.irfft(f, n=n)
    return x / x.std()


# ---------------------------------------------------------------- phase

def test_phase_randomized_preserves_power_spectrum_odd_length():
    rng = np.random.default_rng(0)
    x = _colored_noise(1001, rng)                     # longueur impaire : pas de Nyquist
    s = phase_randomized(x, rng=rng)
    assert np.allclose(np.abs(np.fft.rfft(s)), np.abs(np.fft.rfft(x)),
                       rtol=1e-8, atol=1e-10)
    assert not np.allclose(s, x)                      # mais série différente


def test_phase_randomized_even_length_spectrum_except_nyquist():
    rng = np.random.default_rng(1)
    x = _colored_noise(1024, rng)
    s = phase_randomized(x, rng=rng)
    amp_x = np.abs(np.fft.rfft(x))
    amp_s = np.abs(np.fft.rfft(s))
    # tous les modes hors Nyquist exactement conservés (comportement anticipation.py)
    assert np.allclose(amp_s[:-1], amp_x[:-1], rtol=1e-8, atol=1e-10)


def test_phase_randomized_matches_inline_anticipation_surrogate():
    """Contrat de factorisation : reproduit bit-à-bit le surrogate inline
    historique de aion.metrics.anticipation.anticipation_index."""
    x = _colored_noise(512, np.random.default_rng(2))
    s_module = phase_randomized(x, rng=np.random.default_rng(7))
    # réimplémentation inline identique à anticipation.py
    rng = np.random.default_rng(7)
    f = np.fft.rfft(x)
    phases = rng.uniform(0, 2 * np.pi, len(f))
    phases[0] = 0.0
    s_inline = np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=len(x))
    assert np.allclose(s_module, s_inline)


# ---------------------------------------------------------------- iaaft

def test_iaaft_preserves_marginal_exactly():
    rng = np.random.default_rng(3)
    x = np.exp(_colored_noise(1024, rng))             # marginale non gaussienne
    s = iaaft(x, rng=rng)
    assert np.array_equal(np.sort(s), np.sort(x))     # mêmes valeurs, réordonnées
    assert not np.allclose(s, x)


def test_iaaft_preserves_power_spectrum():
    rng = np.random.default_rng(4)
    x = np.exp(_colored_noise(1024, rng))
    s = iaaft(x, n_iter=200, rng=rng)
    amp_x = np.abs(np.fft.rfft(x))[1:]
    amp_s = np.abs(np.fft.rfft(s))[1:]
    corr = np.corrcoef(amp_x, amp_s)[0, 1]
    assert corr > 0.99                                # critère SPEC §2.3


def test_iaaft_reproducible_with_seed():
    x = np.exp(_colored_noise(256, np.random.default_rng(5)))
    s1 = iaaft(x, rng=np.random.default_rng(42))
    s2 = iaaft(x, rng=np.random.default_rng(42))
    s3 = iaaft(x, rng=np.random.default_rng(43))
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)


# ----------------------------------------------- couplage dirigé (TE)

def _coupled_pair(n: int = 1500, seed: int = 6):
    """Contrôle positif : y est piloté par x avec un retard de 2 pas."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + rng.normal()          # AR(1) autocorrélé
    y = 0.8 * np.roll(x, 2) + 0.3 * rng.normal(size=n)
    return x, y


def test_directed_coupling_vanishes_in_iaaft_surrogates():
    """Un couplage dirigé réel disparaît dans les surrogates : la TE chute."""
    x, y = _coupled_pair()
    te_data = transfer_entropy(x, y, lag=2)
    null = surrogate_distribution(lambda s: transfer_entropy(s, y, lag=2),
                                  x, n=60, method="iaaft",
                                  rng=np.random.default_rng(7))
    assert te_data > null.max()                       # contrôle positif net
    pte = (1 + np.sum(null >= te_data)) / (1 + len(null))
    assert pte < 0.05
    assert null.mean() < 0.2 * te_data                # la TE chute fortement


def test_uncoupled_pair_is_not_flagged():
    """Contrôle négatif : deux AR(1) indépendants -> PTE non extrême."""
    rng = np.random.default_rng(8)
    n = 1500
    x = np.empty(n); y = np.empty(n)
    x[0] = y[0] = 0.0
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + rng.normal()
        y[t] = 0.9 * y[t - 1] + rng.normal()
    te_data = transfer_entropy(x, y, lag=2)
    null = surrogate_distribution(lambda s: transfer_entropy(s, y, lag=2),
                                  x, n=60, method="iaaft",
                                  rng=np.random.default_rng(9))
    pte = (1 + np.sum(null >= te_data)) / (1 + len(null))
    assert pte > 0.05


# ------------------------------------------------------- circular_shift

def test_circular_shift_is_a_rotation_with_min_shift_respected():
    n, min_shift = 200, 30
    x = np.zeros(n); x[0] = 1.0                       # impulsion : le shift se lit à l'argmax
    for seed in range(10):
        s = circular_shift(x, min_shift=min_shift,
                           rng=np.random.default_rng(seed))
        assert np.array_equal(np.sort(s), np.sort(x))  # rotation pure
        shift = int(np.argmax(s))
        assert min_shift <= shift <= n - min_shift


def test_circular_shift_default_min_shift_and_validation():
    x = np.arange(100, dtype=float)
    s = circular_shift(x)                             # défaut : n // 10
    assert np.array_equal(np.sort(s), np.sort(x))
    with pytest.raises(ValueError):
        circular_shift(x, min_shift=60)               # 2*min_shift > n


# ----------------------------------------------------------- time_slides

def test_time_slides_destroys_synchronous_correlation():
    rng = np.random.default_rng(10)
    n, min_shift, n_slides = 512, 50, 20
    x = rng.normal(size=n)
    y = x.copy()                                      # corrélation synchrone parfaite
    pairs = list(time_slides(x, y, n_slides=n_slides, min_shift=min_shift))
    assert len(pairs) == n_slides
    for xs, ys in pairs:
        assert np.array_equal(xs, x)                  # x inchangé
        assert np.array_equal(np.sort(ys), np.sort(y))  # y = rotation
        corr = np.corrcoef(xs, ys)[0, 1]
        assert abs(corr) < 0.25                       # cohérence détruite (bruit blanc)
    assert abs(np.corrcoef(x, y)[0, 1] - 1.0) < 1e-12  # alors que les données corrèlent


def test_time_slides_shifts_distinct_and_in_range():
    n, min_shift, n_slides = 300, 40, 15
    x = np.zeros(n)
    y = np.zeros(n); y[0] = 1.0
    shifts = [int(np.argmax(ys)) for _, ys in
              time_slides(x, y, n_slides=n_slides, min_shift=min_shift)]
    assert len(set(shifts)) == n_slides               # tous distincts
    assert min(shifts) >= min_shift
    assert max(shifts) <= n - min_shift
    # déterminisme : deux appels donnent les mêmes décalages
    shifts2 = [int(np.argmax(ys)) for _, ys in
               time_slides(x, y, n_slides=n_slides, min_shift=min_shift)]
    assert shifts == shifts2


def test_time_slides_validation():
    x = np.zeros(50); y = np.zeros(50)
    with pytest.raises(ValueError):
        list(time_slides(x, y, n_slides=100, min_shift=20))   # trop de slides
    with pytest.raises(ValueError):
        list(time_slides(x, y, n_slides=2, min_shift=0))      # min_shift < 1


# ------------------------------------------------------ block_sign_flips

def test_block_sign_flips_preserves_amplitudes_blockwise():
    rng = np.random.default_rng(11)
    n, block = 256, 16
    x = rng.normal(size=n) + 5.0                      # aucune valeur nulle
    s = block_sign_flips(x, block_size=block, rng=rng)
    assert np.array_equal(np.sort(np.abs(s)), np.sort(np.abs(x)))
    signs = s / x
    assert np.allclose(np.abs(signs), 1.0)
    for b in range(n // block):                       # signe constant par bloc
        blk = signs[b * block:(b + 1) * block]
        assert np.allclose(blk, blk[0])
    assert np.any(signs < 0) and np.any(signs > 0)    # les deux signes présents


def test_block_sign_flips_destroys_common_signal_correlation():
    rng = np.random.default_rng(12)
    n = 2048
    common = _colored_noise(n, rng, alpha=2.0)        # signal commun basse fréquence
    x = common + 0.3 * rng.normal(size=n)
    y = common + 0.3 * rng.normal(size=n)
    assert np.corrcoef(x, y)[0, 1] > 0.8              # corrélation réelle forte
    corrs = [np.corrcoef(block_sign_flips(x, block_size=32,
                                          rng=np.random.default_rng(100 + i)),
                         y)[0, 1] for i in range(20)]
    assert np.max(np.abs(corrs)) < 0.4                # détruite dans le nul
    assert abs(np.mean(corrs)) < 0.1                  # centrée sur zéro


# ------------------------------------------------- surrogate_distribution

def test_surrogate_distribution_shape_and_reproducibility():
    x = _colored_noise(256, np.random.default_rng(13))
    for method in ("iaaft", "phase", "shift", "sign_flip"):
        d = surrogate_distribution(np.var, x, n=10, method=method,
                                   rng=np.random.default_rng(14))
        assert d.shape == (10,)
        assert np.all(np.isfinite(d))
    d1 = surrogate_distribution(np.mean, x, n=8, method="iaaft",
                                rng=np.random.default_rng(15))
    d2 = surrogate_distribution(np.mean, x, n=8, method="iaaft",
                                rng=np.random.default_rng(15))
    assert np.array_equal(d1, d2)


def test_surrogate_distribution_unknown_method_raises():
    x = _colored_noise(64, np.random.default_rng(16))
    with pytest.raises(ValueError):
        surrogate_distribution(np.var, x, n=4, method="bootstrap")
