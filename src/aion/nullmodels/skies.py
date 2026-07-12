"""aion.nullmodels.skies — Ciels gaussiens contraints et injection de signaux CMB.

Le débat sur la Cosmologie Cyclique Conforme (CCC) de Penrose a porté, à
chaque vague (cercles à faible variance 2010, points de Hawking 2018), sur la
construction du MODÈLE NUL : Moss, Scott & Zibin (2011), Wehus & Eriksen
(2011) et Hajian (2011) ont montré que les « cercles » de Gurzadyan & Penrose
(2010) apparaissent au même taux dans des ciels gaussiens correctement
simulés (spectre de puissance complet) ; Jow & Scott (JCAP 2020) ont montré
que la significativité des points de Hawking d'An, Meissner, Nurowski &
Penrose (2018) s'effondre (PTE 13 %) une fois le look-elsewhere marginalisé
contre le même nul. Ce module rend ce nul NATIF : réalisations gaussiennes
isotropes d'un spectre C_ell donné, convoluées par le beam instrumental et la
fenêtre de pixel — exactement la recette acceptée par les deux camps.

Fonctions :
  1. gaussian_sky          — réalisation gaussienne C_ell × B_ell² × pixwin²
  2. example_cl            — spectre TT jouet d'allure ΛCDM (tests hors-ligne)
  3. inject_hawking_points — contrôle positif : disques à gradient radial
                             négatif (profil An et al. 2018)
  4. disc_mask             — masque jouet (disques retirés) pour les tests

Ce module NE teste PAS la CCC et ne mesure rien sur des données réelles :
il fournit le modèle nul « mort » (ΛCDM gaussien isotrope) et des contrôles
positifs synthétiques servant à calibrer l'efficacité de détection des
estimateurs de `aion.cosmology.ccc`. Un ciel généré ici n'est PAS une carte
Planck : en production, utiliser les produits PR3 du Planck Legacy Archive
(https://pla.esac.esa.int, miroir
https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/) :
  - carte    : COM_CMB_IQU-smica_2048_R3.00_full.fits (champ I_STOKES, beam 5')
  - masque   : COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits
  - spectre  : COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-
               minimum-theory_R3.01.txt (conversion C_ell = 2π D_ell/(ℓ(ℓ+1)))
et, pour le nul « de luxe » (bruit anisotrope, beam effectif, lensing), les
simulations FFP10 (PLA, rubrique Simulations).

Dépendance optionnelle : healpy (importé à l'intérieur des fonctions).

Références : Gurzadyan & Penrose 2010 (arXiv:1011.3706) ; Moss, Scott &
Zibin 2011 (arXiv:1012.1305) ; An, Meissner, Nurowski & Penrose 2018-2022
(arXiv:1808.01740) ; Jow & Scott 2020 (arXiv:1909.09672) ; Bodnia et al.
2022-2024 (arXiv:2208.06021).
"""
from __future__ import annotations

import numpy as np


def _require_healpy():
    """Importe healpy ou lève une erreur explicite (dépendance optionnelle)."""
    try:
        import healpy as hp
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise ImportError(
            "aion.nullmodels.skies requiert healpy (pip install healpy) "
            "pour générer et manipuler des cartes HEALPix."
        ) from exc
    return hp


def gaussian_sky(cl: np.ndarray, nside: int,
                 beam_fwhm_arcmin: float | None = None,
                 pixwin: bool = True,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Réalisation gaussienne isotrope d'un spectre C_ell (le nul « mort »).

    Génère une carte HEALPix de spectre effectif
        C_ell^eff = C_ell × B_ell(fwhm)² × pixwin(nside)²,
    c'est-à-dire exactement le modèle nul standard du débat CCC : ΛCDM
    gaussien isotrope convolué par le beam instrumental et la fenêtre de
    pixel (l'omission du spectre complet était l'erreur originale de
    Gurzadyan & Penrose, cf. Moss-Scott-Zibin 2011).

    Les a_lm sont tirés explicitement depuis `rng` (hp.synfast utilise
    l'état aléatoire GLOBAL de numpy, incompatible avec la convention de
    reproductibilité du projet) : a_l0 ~ N(0, C_l) réel,
    a_lm (m>0) complexe de variance C_l (C_l/2 par quadrature).

    Paramètres
    ----------
    cl : spectre TT, indices 0..lmax (C_0 et C_1 typiquement nuls).
    nside : résolution HEALPix de la carte produite.
    beam_fwhm_arcmin : FWHM du beam gaussien en minutes d'arc (ex. 5.0 pour
        SMICA) ; None = pas de beam.
    pixwin : appliquer la fenêtre de pixel HEALPix (recommandé : les
        simulations doivent être pixelisées comme les données). Si
        lmax > 4*nside, le spectre est tronqué à 4*nside (limite de la
        fenêtre de pixel tabulée).
    rng : générateur numpy (défaut : graine fixe 5).

    Retour : carte (12*nside²,) dans les unités de sqrt(C_ell).
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(5)

    cl = np.asarray(cl, dtype=float)
    if cl.ndim != 1 or len(cl) < 2:
        raise ValueError("cl doit être un vecteur (lmax+1,) avec lmax >= 1.")
    if np.any(cl < 0):
        raise ValueError("cl doit être positif ou nul.")

    lmax = len(cl) - 1
    if pixwin and lmax > 4 * nside:
        # la fenêtre de pixel n'est tabulée que jusqu'à 4*nside
        lmax = 4 * nside
    cl_eff = cl[: lmax + 1].copy()

    if beam_fwhm_arcmin is not None:
        bl = hp.gauss_beam(np.radians(beam_fwhm_arcmin / 60.0), lmax=lmax)
        cl_eff *= bl ** 2
    if pixwin:
        pw = np.asarray(hp.pixwin(nside, lmax=lmax), dtype=float)
        cl_eff *= pw ** 2

    # tirage explicite des a_lm (ordre healpy : index -> (ell, m))
    ell, m = hp.Alm.getlm(lmax)
    sigma = np.sqrt(cl_eff[ell])
    re = rng.normal(size=ell.size)
    im = rng.normal(size=ell.size)
    alm = (re + 1j * im) * (sigma / np.sqrt(2.0))
    is_m0 = m == 0
    alm[is_m0] = re[is_m0] * sigma[is_m0]  # a_l0 réels, variance C_l

    return hp.alm2map(alm, nside, lmax=lmax)


def example_cl(lmax: int = 512) -> np.ndarray:
    """Spectre TT jouet d'allure ΛCDM pour les tests hors-ligne.

    Forme analytique : plateau Sachs-Wolfe + trois pics acoustiques
    gaussiens (ℓ ≈ 220, 540, 810) amortis par une enveloppe de Silk
    exp(-(ℓ/1300)²), en unités arbitraires ~μK². C_0 = C_1 = 0.

    Ce spectre n'est PAS un fit cosmologique : il sert uniquement à donner
    aux tests un nul réaliste (corrélations multi-échelles, pics amortis)
    sans accès réseau. En PRODUCTION, charger le spectre best-fit
    Planck 2018 depuis le Planck Legacy Archive (https://pla.esac.esa.int) :
        COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-
        minimum-theory_R3.01.txt
    (colonnes ell, D_ell ; conversion C_ell = 2π D_ell / (ℓ(ℓ+1))), voir
    `.claude/research/ccc-penrose.json` et docs/DATA_SOURCES.md.

    Retour : C_ell, shape (lmax+1,).
    """
    if lmax < 2:
        raise ValueError("lmax doit être >= 2.")
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.zeros(lmax + 1)
    l = ell[2:]
    # D_ell = ℓ(ℓ+1) C_ℓ / 2π : plateau + pics acoustiques (unités ~μK²)
    dl = (
        850.0                                          # plateau Sachs-Wolfe
        + 1000.0 * np.exp(-l / 80.0)                   # remontée bas-ℓ (jouet)
        + 5200.0 * np.exp(-((l - 220.0) / 90.0) ** 2)  # 1er pic
        + 2300.0 * np.exp(-((l - 540.0) / 120.0) ** 2)  # 2e pic
        + 2400.0 * np.exp(-((l - 810.0) / 130.0) ** 2)  # 3e pic
    )
    dl *= np.exp(-((l / 1300.0) ** 2))                 # amortissement de Silk
    cl[2:] = 2.0 * np.pi * dl / (l * (l + 1.0))
    return cl


def inject_hawking_points(sky: np.ndarray, n_points: int,
                          radius_rad: float = 0.035,
                          amplitude: float = 3.0,
                          profile: str = "radial_gradient",
                          rng: np.random.Generator | None = None
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Injecte des « points de Hawking » synthétiques (contrôle positif).

    Profil « radial_gradient » (An, Meissner, Nurowski & Penrose 2018) :
    disque CHAUD de rayon `radius_rad` dont la température décroît
    linéairement du centre vers le bord,
        ΔT(θ) = amplitude · σ_carte · max(0, 1 − θ/radius_rad),
    soit une pente radiale NÉGATIVE de −amplitude·σ/radius_rad — exactement
    la signature recherchée par les pentes annulaires de
    `aion.cosmology.ccc.ring_slopes`. La prédiction CCC 2018-2025 borne le
    rayon à ≤ 0,035 rad (diamètre ≤ 0,08 rad, cut-off causal).

    Profil « gaussian » : ΔT(θ) = amplitude·σ·exp(−θ²/(2(radius_rad/2)²)),
    utile pour calibrer les tests de distribution de tailles (signature 4
    du JSON de recherche).

    Les centres sont tirés uniformément sur la sphère, avec une séparation
    minimale de 2,5×radius_rad entre eux (relâchée si la sphère sature).

    Paramètres
    ----------
    sky : carte HEALPix (non masquée) — non modifiée (copie retournée).
    n_points : nombre de points injectés.
    radius_rad : rayon angulaire du disque en radians (défaut 0,035 = borne
        causale CCC).
    amplitude : amplitude centrale en unités d'écart-type de la carte
        (si la carte est constante, l'unité retombe à 1).
    profile : "radial_gradient" (défaut) ou "gaussian".
    rng : générateur numpy (défaut : graine fixe 6).

    Retour : (carte modifiée, centres (n_points, 2) en radians (theta, phi)).
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(6)
    if profile not in ("radial_gradient", "gaussian"):
        raise ValueError(
            f"Profil inconnu {profile!r} : choisir 'radial_gradient' "
            "ou 'gaussian'."
        )
    if n_points < 1:
        raise ValueError("n_points doit être >= 1.")

    sky = np.asarray(sky, dtype=float).copy()
    nside = hp.npix2nside(len(sky))
    sigma = float(np.std(sky))
    if sigma == 0.0:
        sigma = 1.0  # carte constante : amplitude absolue

    # tirage des centres avec séparation minimale (évite les recouvrements,
    # important pour les courbes d'efficacité de détection)
    min_sep = 2.5 * radius_rad
    centers: list[tuple[float, float]] = []
    vecs: list[np.ndarray] = []
    tries = 0
    while len(centers) < n_points:
        tries += 1
        u, v = rng.uniform(size=2)
        theta = float(np.arccos(1.0 - 2.0 * u))
        phi = float(2.0 * np.pi * v)
        vec = hp.ang2vec(theta, phi)
        if tries <= 100 * n_points and vecs:
            cosd = np.clip(np.asarray(vecs) @ vec, -1.0, 1.0)
            if np.arccos(cosd).min() < min_sep:
                continue  # trop proche d'un centre existant
        centers.append((theta, phi))
        vecs.append(vec)

    for vec in vecs:
        pix = hp.query_disc(nside, vec, radius_rad, inclusive=True)
        pvec = np.asarray(hp.pix2vec(nside, pix))      # (3, n_pix)
        dist = np.arccos(np.clip(vec @ pvec, -1.0, 1.0))
        if profile == "radial_gradient":
            bump = amplitude * sigma * np.clip(1.0 - dist / radius_rad,
                                               0.0, None)
        else:  # gaussian
            s = radius_rad / 2.0
            bump = amplitude * sigma * np.exp(-0.5 * (dist / s) ** 2)
        sky[pix] += bump

    return sky, np.asarray(centers, dtype=float)


def disc_mask(nside: int, fsky: float = 0.8,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Masque jouet : disques aléatoires retirés jusqu'à atteindre fsky.

    Imite grossièrement un masque de sources ponctuelles/zones contaminées
    pour les TESTS (le vrai masque de production est
    COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits du Planck Legacy Archive).
    Des disques de rayon fixe (chacun ≈ (1−fsky)/8 du ciel) sont masqués
    séquentiellement jusqu'à ce que la fraction observée passe sous fsky ;
    la fraction finale est donc légèrement ≤ fsky (dans la limite d'un
    disque près).

    Paramètres
    ----------
    nside : résolution HEALPix.
    fsky : fraction de ciel observée visée, dans ]0, 1].
    rng : générateur numpy (défaut : graine fixe 7).

    Retour : masque booléen (12*nside²,), True = pixel observé.
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(7)
    if not 0.0 < fsky <= 1.0:
        raise ValueError("fsky doit être dans ]0, 1].")

    npix = hp.nside2npix(nside)
    mask = np.ones(npix, dtype=bool)
    if fsky >= 1.0:
        return mask

    # rayon tel qu'un disque couvre ~ (1-fsky)/8 de la sphère
    frac_disc = max((1.0 - fsky) / 8.0, 1e-4)
    radius = float(np.arccos(np.clip(1.0 - 2.0 * frac_disc, -1.0, 1.0)))

    for _ in range(10_000):
        if mask.mean() <= fsky:
            break
        u, v = rng.uniform(size=2)
        theta = float(np.arccos(1.0 - 2.0 * u))
        phi = float(2.0 * np.pi * v)
        pix = hp.query_disc(nside, hp.ang2vec(theta, phi), radius,
                            inclusive=True)
        mask[pix] = False
    return mask
