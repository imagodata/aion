"""Tests de aion.nullmodels.skies — ciels gaussiens et injection.

Comportements calibrables vérifiés :
  - le spectre reconstruit (anafast) d'un ciel généré ≈ C_ell d'entrée ;
  - beam et fenêtre de pixel suppriment la puissance haute-ℓ selon les
    valeurs THÉORIQUES (gauss_beam², pixwin²), à réalisation identique ;
  - contrôle positif : l'injection de points de Hawking élève la variance
    locale aux centres et produit la pente radiale théorique −A·σ/r ;
  - contrôle négatif : un ciel gaussien pur n'a pas de pente moyenne ;
  - le masque jouet atteint la fraction de ciel demandée.
"""
from __future__ import annotations

import numpy as np
import pytest

hp = pytest.importorskip("healpy")

from aion.nullmodels.skies import (  # noqa: E402
    disc_mask,
    example_cl,
    gaussian_sky,
    inject_hawking_points,
)

NSIDE = 64
LMAX = 128


def _ring_slope(sky: np.ndarray, vec: np.ndarray,
                r1: float, r2: float) -> float:
    """Pente de régression T vs distance angulaire dans l'anneau [r1, r2]."""
    nside = hp.npix2nside(len(sky))
    pix = np.setdiff1d(hp.query_disc(nside, vec, r2),
                       hp.query_disc(nside, vec, r1))
    pvec = np.asarray(hp.pix2vec(nside, pix))
    x = np.arccos(np.clip(vec @ pvec, -1.0, 1.0))
    t = sky[pix]
    n = float(len(x))
    return float((n * (x * t).sum() - x.sum() * t.sum())
                 / (n * (x ** 2).sum() - x.sum() ** 2))


# ---------------------------------------------------------------- example_cl

def test_example_cl_shape_et_monopole():
    cl = example_cl(lmax=512)
    assert cl.shape == (513,)
    assert cl[0] == 0.0 and cl[1] == 0.0
    assert np.all(cl[2:] > 0)


def test_example_cl_premier_pic_acoustique():
    # le premier pic du D_ell jouet doit tomber près de ell = 220
    cl = example_cl(lmax=512)
    ell = np.arange(513, dtype=float)
    dl = ell * (ell + 1) * cl / (2 * np.pi)
    peak = 100 + int(np.argmax(dl[100:400]))
    assert abs(peak - 220) < 40


def test_example_cl_amortissement():
    # le spectre jouet est amorti aux hautes multipôles (Silk)
    cl = example_cl(lmax=512)
    assert cl[500] < cl[220]
    with pytest.raises(ValueError):
        example_cl(lmax=1)


# --------------------------------------------------------------- gaussian_sky

def test_gaussian_sky_spectre_reconstruit():
    """anafast(ciel) ≈ C_ell d'entrée (sans beam ni pixwin)."""
    cl = example_cl(lmax=LMAX)
    rng = np.random.default_rng(101)
    sky = gaussian_sky(cl, NSIDE, beam_fwhm_arcmin=None, pixwin=False,
                       rng=rng)
    assert sky.shape == (hp.nside2npix(NSIDE),)
    cl_hat = hp.anafast(sky, lmax=LMAX)
    # bandes larges : la variance cosmique par bande est de quelques %
    for lo, hi in [(5, 35), (35, 65), (65, 95), (95, 126)]:
        ratio = cl_hat[lo:hi].mean() / cl[lo:hi].mean()
        assert 0.8 < ratio < 1.2, f"bande [{lo},{hi}] : ratio={ratio:.3f}"


def test_gaussian_sky_monopole_nul():
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(2))
    assert abs(sky.mean()) < 0.05 * sky.std()


def test_gaussian_sky_beam_suppression_theorique():
    """À réalisation IDENTIQUE (même graine), le ratio de spectres = B_ell²."""
    cl = example_cl(lmax=LMAX)
    fwhm_arcmin = 120.0
    sky0 = gaussian_sky(cl, NSIDE, beam_fwhm_arcmin=None, pixwin=False,
                        rng=np.random.default_rng(7))
    sky_b = gaussian_sky(cl, NSIDE, beam_fwhm_arcmin=fwhm_arcmin,
                         pixwin=False, rng=np.random.default_rng(7))
    cl0 = hp.anafast(sky0, lmax=LMAX)
    clb = hp.anafast(sky_b, lmax=LMAX)
    bl2 = hp.gauss_beam(np.radians(fwhm_arcmin / 60.0), lmax=LMAX) ** 2
    band = slice(60, 120)
    ratio = clb[band].mean() / cl0[band].mean()
    expected = (cl0[band] * bl2[band]).mean() / cl0[band].mean()
    assert abs(ratio - expected) < 0.15 * expected
    assert ratio < 0.5  # suppression effective de la haute-ℓ


def test_gaussian_sky_pixwin_suppression_theorique():
    """À réalisation identique, le ratio de spectres = pixwin²."""
    cl = example_cl(lmax=LMAX)
    sky0 = gaussian_sky(cl, NSIDE, pixwin=False,
                        rng=np.random.default_rng(13))
    sky_p = gaussian_sky(cl, NSIDE, pixwin=True,
                         rng=np.random.default_rng(13))
    cl0 = hp.anafast(sky0, lmax=LMAX)
    clp = hp.anafast(sky_p, lmax=LMAX)
    pw2 = np.asarray(hp.pixwin(NSIDE, lmax=LMAX)) ** 2
    band = slice(90, 126)
    ratio = clp[band].mean() / cl0[band].mean()
    expected = (cl0[band] * pw2[band]).mean() / cl0[band].mean()
    assert abs(ratio - expected) < 0.1 * expected
    assert ratio < 0.95  # la fenêtre de pixel supprime bien la haute-ℓ


def test_gaussian_sky_reproductibilite():
    cl = example_cl(lmax=LMAX)
    a = gaussian_sky(cl, NSIDE, rng=np.random.default_rng(42))
    b = gaussian_sky(cl, NSIDE, rng=np.random.default_rng(42))
    c = gaussian_sky(cl, NSIDE, rng=np.random.default_rng(43))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_gaussian_sky_entrees_invalides():
    with pytest.raises(ValueError):
        gaussian_sky(np.array([1.0]), NSIDE)
    with pytest.raises(ValueError):
        gaussian_sky(np.array([0.0, -1.0, 1.0]), NSIDE)


# ------------------------------------------------------- inject_hawking_points

def test_injection_pente_radiale_theorique():
    """Valeur théorique : Δpente = −amplitude·σ/radius (profil linéaire)."""
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(21))
    sigma = sky.std()
    radius, amplitude = 0.035, 5.0
    sky_inj, centers = inject_hawking_points(
        sky, n_points=6, radius_rad=radius, amplitude=amplitude,
        rng=np.random.default_rng(22))
    expected = -amplitude * sigma / radius
    for theta, phi in centers:
        vec = hp.ang2vec(theta, phi)
        delta = (_ring_slope(sky_inj, vec, 0.005, 0.030)
                 - _ring_slope(sky, vec, 0.005, 0.030))
        # la différence de pentes est EXACTEMENT la pente du profil injecté
        assert np.isclose(delta, expected, rtol=1e-3)


def test_injection_eleve_variance_locale():
    """SPEC 2.4 : l'injection élève la variance locale aux centres."""
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(31))
    sky_inj, centers = inject_hawking_points(
        sky, n_points=8, radius_rad=0.035, amplitude=5.0,
        rng=np.random.default_rng(32))
    ratios = []
    for theta, phi in centers:
        pix = hp.query_disc(NSIDE, hp.ang2vec(theta, phi), 0.05)
        ratios.append(np.var(sky_inj[pix]) / np.var(sky[pix]))
    ratios = np.asarray(ratios)
    assert ratios.mean() > 1.2
    assert (ratios > 1.0).sum() >= 6  # quasi tous les centres


def test_injection_locale_et_centres():
    """La carte n'est modifiée QUE dans les disques ; centres bien formés."""
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(41))
    radius = 0.035
    sky_inj, centers = inject_hawking_points(
        sky, n_points=5, radius_rad=radius, amplitude=4.0,
        rng=np.random.default_rng(42))
    assert centers.shape == (5, 2)
    assert np.all((centers[:, 0] >= 0) & (centers[:, 0] <= np.pi))
    assert np.all((centers[:, 1] >= 0) & (centers[:, 1] < 2 * np.pi))
    # séparation minimale respectée
    vecs = np.asarray([hp.ang2vec(t, p) for t, p in centers])
    cosd = np.clip(vecs @ vecs.T, -1, 1)
    np.fill_diagonal(cosd, -1.0)
    assert np.arccos(cosd).min() > 2.0 * radius
    # pixels loin de tout centre : inchangés
    pvec = np.asarray(hp.pix2vec(NSIDE, np.arange(len(sky))))
    dmin = np.arccos(np.clip(vecs @ pvec, -1, 1)).min(axis=0)
    far = dmin > 2.0 * radius
    assert np.array_equal(sky_inj[far], sky[far])
    # la carte d'origine n'est pas modifiée en place
    assert not np.shares_memory(sky_inj, sky)


def test_injection_controle_negatif_vs_positif():
    """Pentes aux centres injectés ≪ pentes en positions aléatoires."""
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(51))
    sky_inj, centers = inject_hawking_points(
        sky, n_points=6, radius_rad=0.035, amplitude=5.0,
        rng=np.random.default_rng(52))
    slopes_inj = np.asarray([
        _ring_slope(sky_inj, hp.ang2vec(t, p), 0.005, 0.030)
        for t, p in centers])
    # contrôle négatif : positions aléatoires sur le ciel gaussien PUR
    rng = np.random.default_rng(53)
    slopes_null = []
    for _ in range(40):
        theta = np.arccos(1 - 2 * rng.uniform())
        phi = 2 * np.pi * rng.uniform()
        slopes_null.append(_ring_slope(sky, hp.ang2vec(theta, phi),
                                       0.005, 0.030))
    slopes_null = np.asarray(slopes_null)
    # le ciel gaussien pur n'a pas de pente moyenne préférée
    assert abs(slopes_null.mean()) < slopes_null.std()
    # le signal injecté sort à plusieurs sigmas du nul
    assert slopes_inj.mean() < slopes_null.mean() - 3 * slopes_null.std()


def test_injection_profil_gaussien_et_erreurs():
    cl = example_cl(lmax=LMAX)
    sky = gaussian_sky(cl, NSIDE, pixwin=False,
                       rng=np.random.default_rng(61))
    sky_g, centers = inject_hawking_points(
        sky, n_points=3, profile="gaussian",
        rng=np.random.default_rng(62))
    # le profil gaussien élève la température au centre
    for theta, phi in centers:
        pix0 = hp.ang2pix(NSIDE, theta, phi)
        assert sky_g[pix0] > sky[pix0]
    with pytest.raises(ValueError):
        inject_hawking_points(sky, 3, profile="tophat")
    with pytest.raises(ValueError):
        inject_hawking_points(sky, 0)


# ------------------------------------------------------------------ disc_mask

def test_disc_mask_fraction_de_ciel():
    mask = disc_mask(NSIDE, fsky=0.8, rng=np.random.default_rng(71))
    assert mask.dtype == bool
    assert mask.shape == (hp.nside2npix(NSIDE),)
    assert abs(mask.mean() - 0.8) < 0.05


def test_disc_mask_ciel_complet_et_erreurs():
    mask = disc_mask(NSIDE, fsky=1.0)
    assert mask.all()
    with pytest.raises(ValueError):
        disc_mask(NSIDE, fsky=0.0)
    with pytest.raises(ValueError):
        disc_mask(NSIDE, fsky=1.5)


def test_disc_mask_reproductible():
    a = disc_mask(NSIDE, fsky=0.7, rng=np.random.default_rng(81))
    b = disc_mask(NSIDE, fsky=0.7, rng=np.random.default_rng(81))
    assert np.array_equal(a, b)
