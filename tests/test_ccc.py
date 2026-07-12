"""Tests de aion.cosmology.ccc — signatures CMB de la CCC de Penrose.

Comportements CALIBRABLES vérifiés (tout synthétique, hors-ligne) :
  - la pente annulaire en forme fermée vectorisée est EXACTEMENT la régression
    naïve T vs distance (validation de l'invariant de pipeline) ;
  - contrôle NÉGATIF : un ciel gaussien pur donne une PTE look-elsewhere non
    significative (hawking_point_scan) ;
  - contrôle POSITIF : 8 points de Hawking forts injectés sont détectés (PTE
    basse) ET coincidence_test apparie les candidats de deux scans bruités du
    MÊME ciel injecté (non circulaire : bruits de fond indépendants) ;
  - contre-vérification de Bodnia : l'écrêtage |T|>5σ fait disparaître les
    anneaux à variance anormale fabriqués par des pixels brillants isolés.

Paramètres réduits (nside ≤ 64, lmax ≤ 128, n_sims ≤ 30, spectre example_cl,
graines fixes) pour tenir sous ~60 s au total.
"""
from __future__ import annotations

import numpy as np
import pytest

hp = pytest.importorskip("healpy")

from aion.cosmology.ccc import (  # noqa: E402
    DEFAULT_SCALES,
    CCCScanReport,
    coincidence_test,
    hawking_point_scan,
    ring_slopes,
    ring_variance_scan,
    shared_sky_coincidence_null,
    stack_profiles,
)
from aion.nullmodels.skies import (  # noqa: E402
    disc_mask,
    example_cl,
    gaussian_sky,
    inject_hawking_points,
)

NSIDE = 32
LMAX = 96
CL = example_cl(lmax=LMAX)

# petit jeu d'échelles couvrant le rayon d'injection (~0,04-0,06 rad), suffisant
# pour un look-elsewhere non trivial tout en restant rapide
TEST_SCALES = [(0.0, 0.02), (0.0, 0.03), (0.0, 0.04),
               (0.01, 0.02), (0.01, 0.03), (0.02, 0.04)]


def _naive_ring_slope(sky, vec, r1, r2):
    """Régression naïve T vs distance angulaire dans l'anneau [r1, r2]."""
    nside = hp.npix2nside(len(sky))
    pix = np.setdiff1d(hp.query_disc(nside, vec, r2),
                       hp.query_disc(nside, vec, r1))
    pvec = np.asarray(hp.pix2vec(nside, pix))
    x = np.arccos(np.clip(vec @ pvec, -1.0, 1.0))
    t = sky[pix]
    n = float(len(x))
    return float((n * (x * t).sum() - x.sum() * t.sum())
                 / (n * (x ** 2).sum() - x.sum() ** 2))


# --------------------------------------------------------------- DEFAULT_SCALES

def test_default_scales_compte_52_et_coupure_causale():
    """Grille de Jow & Scott : 52 anneaux, tous à r1+eps ≤ 0,08 rad."""
    assert len(DEFAULT_SCALES) == 52
    assert all(r1 + eps <= 0.08 + 1e-9 for r1, eps in DEFAULT_SCALES)
    assert all(r1 >= 0.0 and eps > 0.0 for r1, eps in DEFAULT_SCALES)


# ---------------------------------------------------------------- ring_slopes

def test_ring_slopes_egale_la_regression_naive():
    """La forme fermée vectorisée reproduit EXACTEMENT la régression naïve."""
    sky = gaussian_sky(CL, NSIDE, pixwin=False, rng=np.random.default_rng(1))
    mask = np.ones(len(sky), dtype=bool)
    nc = 8
    centers = np.asarray(hp.pix2vec(nc, np.arange(hp.nside2npix(nc)))).T
    r1, eps = 0.01, 0.04
    slopes = ring_slopes(sky, mask, centers, r1, eps)
    assert slopes.shape == (len(centers),)
    checked = 0
    for j, vec in enumerate(centers):
        if not np.isfinite(slopes[j]):
            continue
        assert np.isclose(slopes[j], _naive_ring_slope(sky, vec, r1, r1 + eps),
                          rtol=1e-9, atol=1e-12)
        checked += 1
    assert checked > 50            # la grande majorité des centres est valide


def test_ring_slopes_detecte_le_gradient_injecte():
    """Aux centres injectés, la pente annulaire est fortement négative."""
    sky = gaussian_sky(CL, NSIDE, pixwin=False, rng=np.random.default_rng(3))
    mask = np.ones(len(sky), dtype=bool)
    sky_inj, centers = inject_hawking_points(
        sky, n_points=6, radius_rad=0.05, amplitude=8.0,
        rng=np.random.default_rng(4))
    cvec = np.asarray([hp.ang2vec(t, p) for t, p in centers])
    slope_inj = ring_slopes(sky_inj, mask, cvec, 0.0, 0.04)
    # pente moyenne aux points injectés nettement négative
    assert np.nanmean(slope_inj) < 0.0
    assert np.all(slope_inj < 0.0)


# ------------------------------------------------- hawking_point_scan : négatif

def test_hawking_scan_ciel_gaussien_pur_non_significatif():
    """Contrôle NÉGATIF : ciel gaussien pur -> PTE look-elsewhere non basse.

    La carte est générée EXACTEMENT comme les sims internes du scan
    (gaussian_sky(cl, nside), même fenêtre de pixel) : c'est le nul « mort ». Un
    tirage du nul ne doit pas se signaler contre lui-même.
    """
    sky = gaussian_sky(CL, NSIDE, rng=np.random.default_rng(11))
    mask = disc_mask(NSIDE, fsky=0.9, rng=np.random.default_rng(12))
    report = hawking_point_scan(sky, mask, CL, nside_centers=16,
                                scales=TEST_SCALES, n_sims=25,
                                rng=np.random.default_rng(13))
    assert isinstance(report, CCCScanReport)
    assert 0.0 < report.pte_global <= 1.0
    # un ciel gaussien tiré du même nul ne doit pas se signaler
    assert report.pte_global > 0.05
    # le rapport est cohérent et sérialisable
    assert report.pte_per_scale.shape[0] == report.config["n_scales_used"]
    assert report.claim_ladder["is_test"] is True
    assert isinstance(report.summary(), str)


# ------------------------------------------------- hawking_point_scan : positif

def test_hawking_scan_detecte_points_injectes_et_coincidence():
    """Contrôle POSITIF non circulaire : détection + coïncidence Planck/WMAP.

    Deux cartes = MÊMES 8 positions injectées (signal partagé) mais fonds
    gaussiens INDÉPENDANTS (bruit non partagé). Chaque scan doit détecter le
    signal (PTE basse) et leurs candidats doivent coïncider bien plus que le
    hasard — imitant la coïncidence Planck/WMAP d'An et al., testée ici contre
    un nul de positions aléatoires.
    """
    mask = disc_mask(NSIDE, fsky=0.95, rng=np.random.default_rng(20))

    bg_a = gaussian_sky(CL, NSIDE, rng=np.random.default_rng(100))
    bg_b = gaussian_sky(CL, NSIDE, rng=np.random.default_rng(200))
    # graine d'injection IDENTIQUE -> mêmes centres dans les deux cartes
    sky_a, cen_a = inject_hawking_points(bg_a, n_points=8, radius_rad=0.06,
                                         amplitude=8.0,
                                         rng=np.random.default_rng(300))
    sky_b, cen_b = inject_hawking_points(bg_b, n_points=8, radius_rad=0.06,
                                         amplitude=8.0,
                                         rng=np.random.default_rng(300))
    assert np.allclose(cen_a, cen_b)        # signal réellement partagé

    rep_a = hawking_point_scan(sky_a, mask, CL, nside_centers=16,
                               scales=TEST_SCALES, n_sims=25,
                               rng=np.random.default_rng(301))
    rep_b = hawking_point_scan(sky_b, mask, CL, nside_centers=16,
                               scales=TEST_SCALES, n_sims=25,
                               rng=np.random.default_rng(302))

    # détection : PTE basse dans les deux cartes (résolution ~1/(25+1)=0,038)
    assert rep_a.pte_global < 0.05
    assert rep_b.pte_global < 0.05
    assert rep_a.n_candidates >= 8 and rep_b.n_candidates >= 8

    # Coïncidence sur les candidats les PLUS FORTS (top-K), comme l'argument
    # Planck/WMAP d'An et al. porte sur les 5 points les plus significatifs :
    # les faux positifs gaussiens des deux fonds INDÉPENDANTS ne coïncident
    # pas, seuls les 8 points injectés PARTAGÉS s'apparient (non circulaire).
    top = 12
    coinc = coincidence_test(rep_a.positions()[:top], rep_b.positions()[:top],
                             match_radius_rad=0.08, n_sims=500,
                             rng=np.random.default_rng(303), mask=mask)
    assert coinc["n_match_observed"] >= 5
    assert coinc["n_match_observed"] > coinc["null_mean"] + 3 * coinc["null_std"]
    assert coinc["pte"] < 0.05
    assert coinc["claim_ladder"]["is_test"] is True


def test_coincidence_nul_respecte_l_empreinte():
    """Régression : deux jeux INDÉPENDANTS confinés à une calotte ne doivent
    PAS être déclarés coïncidents quand le nul est tiré dans l'empreinte.

    Sans le paramètre `mask`, le nul ré-tire B sur la sphère entière alors que
    A et B vivent dans la calotte : le comptage nul s'effondre et la PTE
    devient faussement significative (nul anti-conservateur).
    """
    rng = np.random.default_rng(404)
    center = np.array([0.0, 0.0, 1.0])
    cap = np.zeros(hp.nside2npix(NSIDE))
    cap[hp.query_disc(NSIDE, center, 0.25)] = 1.0     # calotte de 0,25 rad

    def _random_in_cap(n, rr):
        pts = []
        while len(pts) < n:
            theta = np.arccos(1.0 - 2.0 * rr.uniform())
            phi = 2.0 * np.pi * rr.uniform()
            if cap[hp.ang2pix(NSIDE, theta, phi)] > 0.5:
                pts.append((theta, phi))
        return np.array(pts)

    cand_a = _random_in_cap(25, rng)
    cand_b = _random_in_cap(25, rng)                   # INDÉPENDANT de A

    fair = coincidence_test(cand_a, cand_b, match_radius_rad=0.1,
                            n_sims=400, rng=np.random.default_rng(405),
                            mask=cap)
    biased = coincidence_test(cand_a, cand_b, match_radius_rad=0.1,
                              n_sims=400, rng=np.random.default_rng(405))
    # nul dans l'empreinte : rien à signaler ; nul sphère entière : faux signal
    assert fair["pte"] > 0.1
    assert biased["pte"] < fair["pte"]
    assert fair["fsky_footprint"] < 0.05


def test_stack_profiles_empilement_decroit_au_centre():
    """L'empilement de points de Hawking décroît du centre vers le bord."""
    sky = gaussian_sky(CL, NSIDE, pixwin=False, rng=np.random.default_rng(30))
    sky_inj, centers = inject_hawking_points(
        sky, n_points=8, radius_rad=0.06, amplitude=8.0,
        rng=np.random.default_rng(31))
    prof = stack_profiles(sky_inj, centers, r_max_deg=4.0, n_bins=10)
    assert prof["n_candidates"] == 8
    p = prof["profile"]
    finite = np.isfinite(p)
    assert finite.sum() >= 5
    # le centre (premier bin fini) est plus chaud que le bord (dernier bin fini)
    idx = np.nonzero(finite)[0]
    assert p[idx[0]] > p[idx[-1]]


# ---------------------------------------------- ring_variance_scan : Bodnia

def test_bodnia_clipping_supprime_les_cercles_de_pixels_brillants():
    """Contrôle Bodnia : des pixels brillants isolés gonflent les anneaux à
    variance anormale ; l'écrêtage |T|>5σ les fait disparaître.

    Résolution nside=64 + anneaux larges (1°) pour que chaque anneau contienne
    assez de pixels : un pixel écrêté à 5σ n'y domine plus la variance, tandis
    que le même pixel à +20σ la faisait exploser avant écrêtage.
    """
    nside = 64
    sky = gaussian_sky(CL, nside, pixwin=False, rng=np.random.default_rng(40))
    mask = np.ones(len(sky), dtype=bool)
    radii = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])     # degrés
    width = 1.0

    # référence : ciel gaussien pur (l'écrêtage ne change presque rien)
    clean = ring_variance_scan(sky, mask, CL, radii_deg=radii, width_deg=width,
                               nside_centers=8, n_sims=20,
                               rng=np.random.default_rng(41))
    assert clean["clip_removed"] <= 2                    # ~rien à écrêter

    # contamination : injecter des pixels isolés très brillants (+20σ)
    sky_bright = sky.copy()
    sigma = sky.std()
    hot = np.random.default_rng(42).choice(len(sky), size=25, replace=False)
    sky_bright[hot] += 20.0 * sigma
    dirty = ring_variance_scan(sky_bright, mask, CL, radii_deg=radii,
                               width_deg=width, nside_centers=8, n_sims=20,
                               rng=np.random.default_rng(41))

    # les pixels brillants créent un large excès d'anneaux anormaux...
    excess = dirty["n_anomalous_rings"] - clean["n_anomalous_rings"]
    assert excess > 20
    # ...que l'écrêtage supprime en masse (bien plus que sur le ciel propre)
    assert dirty["clip_removed"] > clean["clip_removed"] + 20
    assert dirty["n_anomalous_rings_clipped"] < dirty["n_anomalous_rings"]
    # l'écrêtage retire l'essentiel de l'excès induit par les pixels brillants
    residual = dirty["n_anomalous_rings_clipped"] - clean["n_anomalous_rings"]
    assert residual < 0.5 * excess
    assert set(dirty["claim_ladder"]).issuperset({"question_origine", "is_test"})


# ------------------------------------- shared_sky_coincidence_null (nul décisif)
#
# Le nul décisif Planck × WMAP : un MÊME ciel gaussien vu par deux instruments
# à bruits indépendants coïncide nécessairement. Ces tests calibrent ce nul et
# démontrent qu'il distingue un signal réellement PARTAGÉ d'un simple ciel commun.
# Paramètres minuscules (nside=32, 2 échelles, n_sims interne 8, n_null 6,
# top_k 8) : chaque test = ~12 scans, marqué `slow`.

SHARED_SCALES = [(0.0, 0.04), (0.02, 0.04)]      # exploitables dès nside=32
SHARED_SCAN = dict(nside_centers=16, scales=SHARED_SCALES, n_sims=8)
SHARED_TOPK = 8
SHARED_MATCH_RADIUS = 0.08
# bruit blanc à 0,25×σ_carte : le ciel commun domine encore la sélection des
# candidats (coïncidences bien au-dessus du hasard), mais assez de bruit
# indépendant pour que 8 points injectés se DÉTACHENT du fond gaussien partagé.
SIGMA_MAP = float(gaussian_sky(CL, NSIDE, rng=np.random.default_rng(1)).std())
SHARED_NOISE = 0.25 * SIGMA_MAP


def _shared_sky_pair(mask, seed, inject, amp=15.0):
    """Reproduit UN tirage du nul ciel-partagé (banc de sims interne partagé
    entre les deux scans, comme shared_sky_coincidence_null) : ciel gaussien
    commun (+ éventuels points de Hawking injectés PARTAGÉS) + bruits blancs
    INDÉPENDANTS A/B. Retourne les top_k positions candidates de chaque carte.
    """
    r = np.random.default_rng(seed)
    s = [int(r.integers(1, 2**32 - 1)) for _ in range(5)]
    sky = gaussian_sky(CL, NSIDE, rng=np.random.default_rng(s[0]))
    if inject:
        sky, _ = inject_hawking_points(sky, n_points=8, radius_rad=0.06,
                                       amplitude=amp,
                                       rng=np.random.default_rng(s[1]))
    map_a = sky + np.random.default_rng(s[2]).normal(scale=SHARED_NOISE,
                                                     size=sky.size)
    map_b = sky + np.random.default_rng(s[3]).normal(scale=SHARED_NOISE,
                                                     size=sky.size)
    rep_a = hawking_point_scan(map_a, mask, CL,
                               rng=np.random.default_rng(s[4]), **SHARED_SCAN)
    rep_b = hawking_point_scan(map_b, mask, CL,
                               rng=np.random.default_rng(s[4]), **SHARED_SCAN)
    return rep_a.positions()[:SHARED_TOPK], rep_b.positions()[:SHARED_TOPK]


def _match_count(pos_a, pos_b, mask):
    """Comptage d'appariements observé via l'API publique (n_sims=1, jeté)."""
    return coincidence_test(pos_a, pos_b, match_radius_rad=SHARED_MATCH_RADIUS,
                            n_sims=1, rng=np.random.default_rng(0),
                            mask=mask)["n_match_observed"]


@pytest.mark.slow
def test_shared_sky_null_calibration_negatif():
    """Calibration : SANS injection, l'observé (ciel partagé + bruit) tombe DANS
    la distribution nulle ciel-partagé — le nul est bien calibré sur lui-même
    (pte non extrême). C'est le contrôle négatif du nul décisif.
    """
    mask = disc_mask(NSIDE, fsky=0.95, rng=np.random.default_rng(20))
    pos_a, pos_b = _shared_sky_pair(mask, seed=5107, inject=False)
    obs = _match_count(pos_a, pos_b, mask)
    res = shared_sky_coincidence_null(
        CL, NSIDE, mask, SHARED_MATCH_RADIUS,
        noise_sigma_a=SHARED_NOISE, noise_sigma_b=SHARED_NOISE,
        top_k=SHARED_TOPK, n_null=6, scan_kwargs=SHARED_SCAN,
        observed_count=obs, rng=np.random.default_rng(5101))

    assert res["null_counts"].shape == (6,)
    # observé non extrême ET dans la plage du nul ciel-partagé
    assert 0.05 < res["pte"] <= 1.0
    assert res["null_counts"].min() <= obs <= res["null_counts"].max()
    assert res["claim_ladder"]["is_test"] is True
    assert res["config"]["noise_model"].startswith("bruit blanc")


@pytest.mark.slow
def test_shared_sky_null_positif_distingue_signal_partage():
    """Positif : ciel partagé + MÊMES 8 points de Hawking forts injectés +
    bruits indépendants -> l'observé domine la distribution nulle ciel-partagé.

    C'EST la démonstration que ce nul distingue un « signal réellement PARTAGÉ »
    d'un « simple ciel gaussien commun » : le fond gaussien partagé (contrôle
    négatif) plafonne le comptage bien en dessous des 8 points injectés.
    """
    mask = disc_mask(NSIDE, fsky=0.95, rng=np.random.default_rng(20))
    pos_a, pos_b = _shared_sky_pair(mask, seed=6100, inject=True, amp=15.0)
    obs = _match_count(pos_a, pos_b, mask)
    res = shared_sky_coincidence_null(
        CL, NSIDE, mask, SHARED_MATCH_RADIUS,
        noise_sigma_a=SHARED_NOISE, noise_sigma_b=SHARED_NOISE,
        top_k=SHARED_TOPK, n_null=6, scan_kwargs=SHARED_SCAN,
        observed_count=obs, rng=np.random.default_rng(6101))
    nc = res["null_counts"]

    assert obs >= 5                              # coïncidence réelle détectée
    assert obs > nc.max()                        # au-dessus de TOUT le nul
    assert obs > res["null_mean"] + 2 * res["null_std"]
    assert res["pte"] < 0.2                      # pte au plancher 1/(1+n_null)


@pytest.mark.slow
def test_shared_sky_null_moyenne_superieure_au_nul_positions_aleatoires():
    """Le nul ciel-partagé a une moyenne PLUS ÉLEVÉE que le nul positions-
    aléatoires de coincidence_test sur les MÊMES candidats.

    Tout l'intérêt du nul décisif : le nul naïf « positions aléatoires dans
    l'empreinte » sous-estime les coïncidences attendues, car il ignore que
    Planck et WMAP partagent le même ciel (extrêmes gaussiens communs).
    """
    mask = disc_mask(NSIDE, fsky=0.95, rng=np.random.default_rng(20))
    pos_a, pos_b = _shared_sky_pair(mask, seed=7100, inject=False)
    rand = coincidence_test(pos_a, pos_b, match_radius_rad=SHARED_MATCH_RADIUS,
                            n_sims=300, rng=np.random.default_rng(7101),
                            mask=mask)
    shared = shared_sky_coincidence_null(
        CL, NSIDE, mask, SHARED_MATCH_RADIUS,
        noise_sigma_a=SHARED_NOISE, noise_sigma_b=SHARED_NOISE,
        top_k=SHARED_TOPK, n_null=6, scan_kwargs=SHARED_SCAN,
        rng=np.random.default_rng(7102))

    assert rand["n_a"] > 0 and rand["n_b"] > 0
    assert shared["null_mean"] > rand["null_mean"]
    assert shared["pte"] is None                 # pas d'observed_count fourni
