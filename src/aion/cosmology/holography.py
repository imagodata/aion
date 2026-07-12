"""aion.cosmology.holography — Extensivité de l'information cosmique : aire vs volume.

Question scientifique : l'information contenue dans un volume de l'univers
est-elle bornée par l'AIRE de sa frontière (principe holographique de
't Hooft 1993 et Susskind 1995, borne covariante de Bousso 1999) plutôt que
par son volume ? Ce module opérationnalise la seule version honnêtement
MESURABLE de cette question sur des données astronomiques : l'extensivité
(scaling en L³) ou la sub-extensivité (scaling en L², « loi d'aire ») de
deux quantités informationnelles calculables sur des catalogues et des
champs de densité :

  1. `configuration_entropy_scaling` — entropie de configuration des
     comptages en cellules dans des sous-cubes de taille L croissante
     (méthodologie inspirée de Pandey & Sarkar 2015, Pandey 2023) ;
  2. `gaussian_mi_area_law` — information mutuelle gaussienne entre un
     sous-cube de côté L et sa coquille adjacente, via la fonction de
     corrélation mesurée empiriquement sur le champ (théorème de
     Wolf-Verstraete-Hastings-Cirac, PRL 100, 070502, 2008 ; extension
     classique : Haas 2024 ; vérification en laboratoire : Tajik et al.,
     Nature Physics 2023) ;
  3. `entropy_budget_census` — recensement PÉDAGOGIQUE (NOT_A_TEST) des
     entropies connues face à la borne A/4 (Egan & Lineweaver 2010).

GARDE-FOU INTERPRÉTATIF CENTRAL — en toutes lettres : un scaling en volume
de l'entropie de configuration des galaxies ne réfute PAS le principe
holographique. La borne de Bousso porte sur l'entropie TOTALE d'une feuille
lumière (degrés de liberté fondamentaux de la gravité quantique), pas sur
les statistiques coarse-grained de galaxies ; l'entropie observable est
sous-saturée d'un facteur ~10^18 (Egan & Lineweaver 2010) et l'entropie de
configuration des catalogues lui est encore inférieure de dizaines d'ordres
de grandeur. Le module mesure l'EXTENSIVITÉ de l'organisation, pas la
validité de l'holographie. Symétriquement, une loi d'aire de l'information
mutuelle est la prédiction STANDARD pour tout champ quasi-gaussien à
corrélations intégrables (donc pour ΛCDM) : l'observer ne « confirme » pas
l'holographie ; seules une SATURATION de I(L) ou une sub-extensivité de
S(L) seraient des anomalies — à répliquer avant toute annonce.

Caveats supplémentaires (verdicts adversariaux de la recherche) :
  - l'information mutuelle d'un champ continu est UV-dépendante : I ∝ (L/ε)²
    n'a de sens qu'à résolution de lissage ε FIXÉE — comparer des scalings,
    jamais des valeurs absolues entre résolutions ;
  - pour tout champ à corrélations intégrables et résolution fixée, la loi
    d'aire est quasi automatique : le pouvoir discriminant dépend de la
    PLAGE DYNAMIQUE de L réellement disponible. C'est pourquoi chaque
    résultat rapporte un champ « dynamic_range » (peut-on même distinguer
    L² de L³ avec ces données ? — lacune n°10 de la critique) ;
  - distorsions en espace de redshift, biais des traceurs, masque et cône
    de lumière ne sont PAS modélisés ici : ils doivent être forward-modélisés
    dans le nul avant toute application aux données réelles.

SÉQUENCE OBLIGATOIRE (recommandation n°7 de la critique) : valider d'abord
sur mocks log-normaux (`aion.nullmodels.gravity.lognormal_clustered_field`,
`gaussian_random_field` ci-dessous), puis sur les simulations Quijote
(https://quijote-simulations.readthedocs.io), et SEULEMENT ENSUITE sur les
données (BOSS DR12 CMASS, DESI DR1) — soit : mocks log-normaux → Quijote →
données. L'extrapolation de Wolf et al. n'a jamais été vérifiée
numériquement, même sur mocks : cette validation EST le premier résultat
publiable du module.

Ce que ce module NE mesure PAS : la borne holographique fondamentale (non
testable par saturation sur données astronomiques), la dualité AdS/CFT (non
falsifiable empiriquement), le bruit holographique d'interféromètre (volet
Holometer/GQuEST, hors périmètre), ni bien sûr une quelconque « réalité
holographique » de l'univers.

Références : 't Hooft 1993 (gr-qc/9310026) ; Susskind 1995 ; Bousso 1999
(JHEP 07:004) ; Casini 2008 ; Wolf, Verstraete, Hastings & Cirac 2008 (PRL
100, 070502) ; Eisert, Cramer & Plenio 2010 ; Tajik et al. 2023 (Nature
Physics 19, 1022) ; Haas 2024 (arXiv:2404.12320) ; Pandey & Sarkar 2015
(MNRAS 454, 2647) ; Pandey 2023 (Entropy 25, 1094) ; Egan & Lineweaver 2010
(ApJ 710, 1825).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import linregress

from ..stats import ClaimLadder

_SEQUENCE_NOTE = ("Séquence obligatoire : mocks log-normaux → Quijote → "
                  "données réelles. Un scaling en volume ne réfute PAS le "
                  "principe holographique (voir docstring du module) ; le "
                  "module mesure l'extensivité de l'organisation.")


# ---------------------------------------------------------------------------
# Helpers de fit : exposant libre + évidence AIC aire (L²) vs volume (L³)
# ---------------------------------------------------------------------------

def _aic_fixed_exponent(log_l: np.ndarray, log_s: np.ndarray,
                        exponent: float) -> float:
    """AIC du modèle log S = exponent·log L + cste (1 paramètre libre).

    AIC = n·ln(RSS/n) + 2k avec k = 1 (l'ordonnée à l'origine) — l'exposant
    est FIXÉ, c'est tout l'intérêt : comparer « aire » (2) et « volume » (3)
    à nombre de paramètres égal réduit l'AIC à un rapport de RSS.
    """
    resid = log_s - exponent * log_l
    rss = float(np.sum((resid - resid.mean()) ** 2))
    n = log_l.size
    return float(n * np.log(max(rss, 1e-12) / n) + 2.0)


def _scaling_fit(l_vals: np.ndarray, s_vals: np.ndarray) -> dict:
    """Fit log-log de S(L) : exposant libre + AIC aire vs volume.

    Convention : ``delta_aic = aic_area - aic_volume`` — NÉGATIF si le
    scaling en aire (L²) est favorisé, POSITIF si le volume (L³) l'est.
    Seuil conventionnel |ΔAIC| > 2 pour « scaling_favored » ; sinon
    « indetermine ». Retourne des NaN (et favored = « indetermine ») si
    moins de 3 points valides (S > 0 et fini).
    """
    l_vals = np.asarray(l_vals, float)
    s_vals = np.asarray(s_vals, float)
    valid = np.isfinite(s_vals) & (s_vals > 0) & np.isfinite(l_vals)
    out = {"alpha": float("nan"), "alpha_err": float("nan"),
           "aic_area": float("nan"), "aic_volume": float("nan"),
           "delta_aic": float("nan"), "scaling_favored": "indetermine",
           "n_valid": int(valid.sum())}
    if valid.sum() < 3:
        return out
    x, y = np.log(l_vals[valid]), np.log(s_vals[valid])
    fit = linregress(x, y)
    aic_area = _aic_fixed_exponent(x, y, 2.0)
    aic_volume = _aic_fixed_exponent(x, y, 3.0)
    delta = aic_area - aic_volume
    if delta < -2.0:
        favored = "aire"
    elif delta > 2.0:
        favored = "volume"
    else:
        favored = "indetermine"
    out.update({"alpha": float(fit.slope), "alpha_err": float(fit.stderr),
                "aic_area": aic_area, "aic_volume": aic_volume,
                "delta_aic": float(delta), "scaling_favored": favored})
    return out


def _dynamic_range(l_cells: np.ndarray, cell_size: float,
                   alpha_err: float) -> dict:
    """Plage dynamique de L réellement disponible (lacune n°10).

    Discriminer α = 2 d'α = 3 exige que l'erreur sur l'exposant soit petite
    devant |3 − 2| = 1 : « separation_sigma_area_vs_volume » = 1/σ_α est le
    nombre de sigmas qui séparent les deux hypothèses avec CES échelles et
    CE bruit. À publier AVANT toute donnée réelle (recommandation n°7) : un
    test sous-puissant doit l'avouer, pas le cacher.
    """
    l_cells = np.asarray(l_cells, float)
    ratio = float(l_cells.max() / l_cells.min())
    sep = float(1.0 / max(alpha_err, 1e-12)) if np.isfinite(alpha_err) \
        else float("nan")
    return {
        "L_min_cells": float(l_cells.min()),
        "L_max_cells": float(l_cells.max()),
        "L_min": float(l_cells.min() * cell_size),
        "L_max": float(l_cells.max() * cell_size),
        "ratio": ratio,
        "n_decades": float(np.log10(ratio)),
        "n_scales": int(l_cells.size),
        "alpha_err": float(alpha_err),
        "separation_sigma_area_vs_volume": sep,
        "can_discriminate_area_vs_volume": bool(np.isfinite(sep) and sep > 3),
        "note": ("Peut-on même distinguer L² de L³ ? Avec moins d'une décade "
                 "de L, la réponse est souvent non — publier cette plage "
                 "dynamique avec tout résultat (lacune n°10 de la critique)."),
    }


def _puissance_str(dyn: dict) -> str:
    """Phrase de puissance du test à partir du champ dynamic_range."""
    sep = dyn["separation_sigma_area_vs_volume"]
    if not np.isfinite(sep):
        return "non calibrée (moins de 3 échelles valides)"
    return (f"séparation aire/volume : {sep:.1f} sigma sur "
            f"{dyn['n_decades']:.2f} décade(s) de L "
            f"({dyn['n_scales']} échelles) — voir dynamic_range")


# ---------------------------------------------------------------------------
# 1. Entropie de configuration : S(L) extensif (volume) ou sub-extensif (aire)
# ---------------------------------------------------------------------------

def configuration_entropy_scaling(points: np.ndarray, L_values=None,
                                  n_grid: int = 64,
                                  min_count: int = 1) -> dict:
    """Scaling S(L) de l'entropie de configuration d'un catalogue 3D.

    Méthode (signature 1 de holographie.json, adaptée aux sous-cubes) :
      1. griller les points sur une grille cubique ``n_grid³`` (comptages en
         cellules, np.histogramdd) ;
      2. pour chaque taille L (en cellules), paver la grille en sous-cubes
         disjoints de L³ cellules ; ne garder que les sous-cubes contenant
         au moins ``min_count`` points (analogue des centres tirés parmi les
         randoms du relevé chez Pandey : les régions vides hors du support
         ne portent pas de configuration) ;
      3. par sous-cube : entropie de Shannon de la distribution empirique
         des comptages sur ses L³ cellules, corrigée du biais de
         sous-échantillonnage par Miller-Madow ((K−1)/(2M), K = nombre de
         valeurs de comptage observées, M = L³), multipliée par M — c'est
         l'entropie de configuration sous l'approximation de cellules
         indépendantes (exacte pour Poisson, borne supérieure sinon) ;
      4. moyenner sur les sous-cubes occupés, ajuster log S = α·log L + cste
         (exposant libre) et comparer par AIC les modèles à exposant FIXÉ
         α = 2 (aire) et α = 3 (volume) ;
      5. rapporter la plage dynamique de L réellement disponible
         (« dynamic_range », lacune n°10) : sans elle, ni un α ≈ 3 ni un
         α ≈ 2 ne sont interprétables.

    Calibration analytique : un champ de Poisson homogène donne S(L) = M·h
    avec h constant, donc α = 3 exactement (extensivité) ; des points
    confinés sur des surfaces (cf. `surface_concentrated_points`) donnent
    S(L) ≈ c·L²·(ln L + cste), donc α ≈ 2 + correction logarithmique — la
    paire contrôle négatif / contrôle positif du test.

    Paramètres
    ----------
    points : (N, 3) coordonnées (ex. comobiles, Mpc/h).
    L_values : tailles de sous-cubes EN CELLULES (entiers, ≥ 3 valeurs) ;
        défaut : ~7 valeurs géométriques entre 4 et n_grid/2.
    n_grid : résolution de la grille de comptage (l'échelle UV ε : les
        valeurs de S n'ont de sens qu'à n_grid fixé, seul le SCALING compte).
    min_count : occupation minimale d'un sous-cube pour entrer dans la
        moyenne (défaut 1).

    Retour (dict)
    -------------
    « L_cells », « L_phys », « S_mean », « S_std », « n_tiles »,
    « n_occupied », « alpha », « alpha_err », « aic_area », « aic_volume »,
    « delta_aic » (aire − volume : négatif → aire favorisée),
    « scaling_favored » (« aire » / « volume » / « indetermine » — un constat
    d'extensivité, JAMAIS un verdict sur l'holographie), « dynamic_range »,
    « cell_size », « claim_ladder », « note ».
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points doit être un tableau (N, 3).")
    if len(pts) < 100:
        raise ValueError("Au moins 100 points sont nécessaires.")
    if int(n_grid) < 8:
        raise ValueError("n_grid doit être >= 8.")
    n_grid = int(n_grid)

    mins = pts.min(axis=0)
    extent = float(np.max(pts.max(axis=0) - mins))
    if extent <= 0:
        raise ValueError("Les points sont dégénérés (étendue nulle).")
    cell_size = extent / n_grid
    edges = [np.linspace(mins[d], mins[d] + extent, n_grid + 1)
             for d in range(3)]
    counts, _ = np.histogramdd(pts, bins=edges)

    if L_values is None:
        L_values = np.round(np.geomspace(4, max(8, n_grid // 2), 7))
    l_arr = np.unique(np.asarray(L_values, dtype=int))
    l_arr = l_arr[(l_arr >= 2) & (l_arr <= n_grid)]
    if l_arr.size < 3:
        raise ValueError("Il faut au moins 3 tailles L valides "
                         "(2 <= L <= n_grid) pour ajuster un scaling.")

    s_mean = np.full(l_arr.size, np.nan)
    s_std = np.full(l_arr.size, np.nan)
    n_tiles = np.zeros(l_arr.size, dtype=int)
    n_occ = np.zeros(l_arr.size, dtype=int)
    for i, L in enumerate(l_arr):
        nt = n_grid // L
        sub = counts[: nt * L, : nt * L, : nt * L]
        tiles = (sub.reshape(nt, L, nt, L, nt, L)
                 .transpose(0, 2, 4, 1, 3, 5)
                 .reshape(-1, L ** 3))
        n_tiles[i] = tiles.shape[0]
        occupied = tiles.sum(axis=1) >= min_count
        n_occ[i] = int(occupied.sum())
        if n_occ[i] == 0:
            continue
        m_cells = L ** 3
        s_vals = np.empty(n_occ[i])
        for j, row in enumerate(tiles[occupied]):
            _, cnt = np.unique(row, return_counts=True)
            q = cnt / m_cells
            # entropie plug-in + correction de biais Miller-Madow
            h = -float(np.sum(q * np.log(q))) + (len(cnt) - 1) / (2.0 * m_cells)
            s_vals[j] = m_cells * h
        s_mean[i] = float(s_vals.mean())
        s_std[i] = float(s_vals.std())

    fit = _scaling_fit(l_arr, s_mean)
    dyn = _dynamic_range(l_arr, cell_size, fit["alpha_err"])

    ladder = ClaimLadder(
        question_origine=("L'information de l'univers scale-t-elle en aire "
                          "plutôt qu'en volume (principe holographique) ?"),
        proxy_mesure=("exposant alpha du scaling S(L) de l'entropie de "
                      "configuration des comptages en cellules dans des "
                      "sous-cubes de taille L"),
        positif_implique=("organisation sub-extensive (alpha proche de 2) à "
                          "ces échelles et cette résolution — anomalie à "
                          "répliquer (mocks log-normaux → Quijote → données)"),
        positif_n_implique_pas=("ne valide PAS le principe holographique : "
                                "la borne de Bousso porte sur l'entropie "
                                "totale d'une feuille lumière, pas sur les "
                                "statistiques coarse-grained de galaxies"),
        negatif_implique=("extensivité (alpha proche de 3) conforme à ΛCDM ; "
                          "un scaling en volume ne réfute PAS le principe "
                          "holographique"),
        puissance_du_test=_puissance_str(dyn),
        is_test=True,
    )

    return {
        "L_cells": l_arr.astype(float),
        "L_phys": l_arr * cell_size,
        "S_mean": s_mean,
        "S_std": s_std,
        "n_tiles": n_tiles,
        "n_occupied": n_occ,
        "alpha": fit["alpha"],
        "alpha_err": fit["alpha_err"],
        "aic_area": fit["aic_area"],
        "aic_volume": fit["aic_volume"],
        "delta_aic": fit["delta_aic"],
        "scaling_favored": fit["scaling_favored"],
        "dynamic_range": dyn,
        "cell_size": cell_size,
        "claim_ladder": ladder.to_dict(),
        "note": _SEQUENCE_NOTE,
    }


# ---------------------------------------------------------------------------
# 2. Information mutuelle gaussienne sous-cube / coquille : loi d'aire ?
# ---------------------------------------------------------------------------

def gaussian_mi_area_law(field: np.ndarray, L_values=None,
                         shell_thickness: int = 1,
                         nugget: float = 1e-8) -> dict:
    """Loi d'aire de l'information mutuelle gaussienne I(L) sur un champ 3D.

    Méthode (signature 2 de holographie.json) :
      1. mesurer la fonction de corrélation ξ(r) EMPIRIQUE du champ par
         autocorrélation FFT circulaire (le champ est supposé issu d'une
         boîte périodique — Quijote, mocks FFT ; pour des données masquées,
         apodiser en amont) puis moyenne radiale ;
      2. pour chaque côté L (en cellules) : A = sous-cube de L³ cellules,
         B = coquille adjacente d'épaisseur fixe ``shell_thickness`` —
         l'IM avec la coquille est le proxy standard de l'IM avec le
         complément pour des corrélations intégrables ;
      3. construire les matrices de covariance Σ_ij = ξ(|r_i − r_j|) par
         interpolation de la ξ empirique (covariance empirique des patchs,
         sous stationnarité et isotropie), régularisées par un nugget
         diagonal — escaladé ×100 tant que les slogdet ne sont pas définis
         positifs (la ξ empirique n'est pas exactement PSD, et les noyaux
         très lisses, ex. gaussiens, sont notoirement mal conditionnés),
         puis appliqué IDENTIQUEMENT à toutes les échelles L (le nugget
         retenu est le maximum requis, sinon les I(L) ne seraient pas
         comparables entre eux) ;
      4. I(A:B) = ½·(ln det Σ_A + ln det Σ_B − ln det Σ_AB) en nats
         (np.linalg.slogdet) — exact pour un champ gaussien, approximation
         contrôlée pour le champ de densité lissé à > 10 Mpc/h ;
      5. ajuster l'exposant du scaling I(L) ~ L^α et comparer par AIC les
         modèles aire (α = 2) et volume (α = 3) ; rapporter la plage
         dynamique de L (lacune n°10).

    Lecture des résultats : pour TOUT champ gaussien à corrélations
    intégrables, la loi d'aire (α ≈ 2, corrections logarithmiques possibles
    pour des corrélations à longue portée) est la prédiction standard (Wolf
    et al. 2008 ; Haas 2024) — l'observer sur ΛCDM ne confirme rien
    d'holographique. L'anomalie serait une SATURATION (I indépendant de L)
    ou un exposant incompatible avec 2. I est UV-dépendante : ne comparer
    que des scalings à résolution de grille fixée.

    Paramètres
    ----------
    field : (n, n, n) champ 3D (ex. contraste de densité lissé, boîte
        périodique). La grille doit être cubique.
    L_values : côtés L des sous-cubes EN CELLULES (entiers, ≥ 3 valeurs,
        L + 2·shell_thickness ≤ n/2 pour que ξ soit mesurée sur toute la
        gamme de distances requise) ; défaut : ~6 valeurs entre 3 et
        min(12, n/2 − 2·shell_thickness − 2).
    shell_thickness : épaisseur t de la coquille B (cellules).
    nugget : régularisation diagonale relative (fraction de la variance).

    Retour (dict)
    -------------
    « L_values », « mi » (nats), « mi_per_area » (I/L², plateau attendu pour
    une loi d'aire), « exponent », « exponent_err », « aic_area »,
    « aic_volume », « delta_aic » (négatif → aire favorisée),
    « scaling_favored », « dynamic_range », « shell_thickness »,
    « nugget_used » (commun à toutes les échelles), « n_cells_A »,
    « n_cells_B », « xi_r », « xi » (diagnostic), « claim_ladder », « note ».
    """
    f = np.asarray(field, dtype=float)
    if f.ndim != 3:
        raise ValueError("field doit être un champ 3D (n, n, n).")
    if len(set(f.shape)) != 1:
        raise ValueError("field doit être cubique (n, n, n).")
    n = f.shape[0]
    if n < 16:
        raise ValueError("Grille trop petite (n >= 16 requis).")
    t = int(shell_thickness)
    if t < 1:
        raise ValueError("shell_thickness doit être >= 1.")

    # 1. ξ(r) empirique : autocorrélation FFT circulaire + moyenne radiale
    delta = f - f.mean()
    var = float(delta.var())
    if var <= 0:
        raise ValueError("Le champ est constant : pas de covariance.")
    spec = np.abs(np.fft.fftn(delta)) ** 2
    acf = np.fft.ifftn(spec).real / delta.size
    lag = np.minimum(np.arange(n), n - np.arange(n)).astype(float)
    r = np.sqrt(lag[:, None, None] ** 2 + lag[None, :, None] ** 2
                + lag[None, None, :] ** 2)
    rbin = np.rint(r).astype(int).ravel()
    n_bins = rbin.max() + 1
    sums = np.bincount(rbin, weights=acf.ravel(), minlength=n_bins)
    cnts = np.bincount(rbin, minlength=n_bins)
    xi = sums / np.maximum(cnts, 1)
    r_centers = np.arange(n_bins, dtype=float)
    # au-delà de la dernière distance mesurée : ξ → 0
    xp = np.append(r_centers, r_centers[-1] + 1.0)
    fp = np.append(xi, 0.0)

    if L_values is None:
        l_hi = max(4, min(12, n // 2 - 2 * t - 2))
        L_values = np.round(np.geomspace(3, l_hi, 6))
    l_arr = np.unique(np.asarray(L_values, dtype=int))
    l_arr = l_arr[l_arr >= 2]
    if l_arr.size < 3:
        raise ValueError("Il faut au moins 3 tailles L valides pour "
                         "ajuster un scaling.")
    if np.any(l_arr + 2 * t > n // 2):
        raise ValueError(
            f"L + 2·shell_thickness doit rester <= n/2 = {n // 2} (gamme de "
            "distances couverte par la ξ empirique) ; réduire L_values.")

    # matrices de covariance par échelle (géométrie sous-cube + coquille)
    sigmas, n_cells_a, n_cells_b = [], [], []
    for L in l_arr:
        g = np.arange(-t, L + t, dtype=float)
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        inner = np.all((pos >= 0) & (pos < L), axis=1)
        pos = np.vstack([pos[inner], pos[~inner]])
        n_cells_a.append(int(inner.sum()))
        n_cells_b.append(pos.shape[0] - n_cells_a[-1])
        sigmas.append(np.interp(cdist(pos, pos), xp, fp))
    n_cells_a = np.array(n_cells_a)
    n_cells_b = np.array(n_cells_b)

    def _mi_at(i: int, ng: float) -> float:
        """I(A:B) à l'échelle i avec nugget relatif ng (NaN si non PSD)."""
        s = sigmas[i].copy()
        s[np.diag_indices_from(s)] += ng * var
        n_a = n_cells_a[i]
        sg_a, ld_a = np.linalg.slogdet(s[:n_a, :n_a])
        sg_b, ld_b = np.linalg.slogdet(s[n_a:, n_a:])
        sg_ab, ld_ab = np.linalg.slogdet(s)
        if sg_a > 0 and sg_b > 0 and sg_ab > 0:
            return float(0.5 * (ld_a + ld_b - ld_ab))
        return float("nan")

    # passe 1 : plus petit nugget rendant TOUTES les échelles définies
    # positives — appliqué ensuite identiquement partout (comparabilité)
    ng_global = float("nan")
    ng = float(nugget)
    for _ in range(6):
        if all(np.isfinite(_mi_at(i, ng)) for i in range(l_arr.size)):
            ng_global = ng
            break
        ng *= 100.0
    # passe 2 : I(L) final au nugget commun
    if np.isfinite(ng_global):
        mi = np.array([_mi_at(i, ng_global) for i in range(l_arr.size)])
    else:
        mi = np.full(l_arr.size, np.nan)

    fit = _scaling_fit(l_arr, mi)
    dyn = _dynamic_range(l_arr, 1.0, fit["alpha_err"])

    ladder = ClaimLadder(
        question_origine=("La frontière d'une région cosmique « sait »-elle "
                          "tout de son intérieur (loi d'aire de "
                          "l'information, version mesurable de "
                          "l'holographie) ?"),
        proxy_mesure=("exposant du scaling I(L) de l'information mutuelle "
                      "gaussienne entre un sous-cube de côté L et sa "
                      "coquille adjacente, à résolution de grille fixée"),
        positif_implique=("écart à la loi d'aire gaussienne (saturation de "
                          "I(L) ou exposant incompatible avec 2) — encodage "
                          "frontière anormal OU non-gaussianité/systématique "
                          "non modélisée ; à répliquer (mocks → Quijote → "
                          "données)"),
        positif_n_implique_pas=("ne démontre PAS un encodage holographique "
                                "fondamental : I est UV-dépendante (fonction "
                                "de la résolution de lissage) et la borne "
                                "A/4 porte sur les degrés de liberté de la "
                                "gravité quantique, pas sur l'IM "
                                "coarse-grained"),
        negatif_implique=("loi d'aire conforme à la prédiction standard pour "
                          "un champ quasi-gaussien à corrélations "
                          "intégrables (Wolf et al. 2008) — ne confirme PAS "
                          "l'holographie"),
        puissance_du_test=_puissance_str(dyn),
        is_test=True,
    )

    return {
        "L_values": l_arr.astype(float),
        "mi": mi,
        "mi_per_area": mi / l_arr.astype(float) ** 2,
        "exponent": fit["alpha"],
        "exponent_err": fit["alpha_err"],
        "aic_area": fit["aic_area"],
        "aic_volume": fit["aic_volume"],
        "delta_aic": fit["delta_aic"],
        "scaling_favored": fit["scaling_favored"],
        "dynamic_range": dyn,
        "shell_thickness": t,
        "nugget_used": ng_global,
        "n_cells_A": n_cells_a,
        "n_cells_B": n_cells_b,
        "xi_r": r_centers,
        "xi": xi,
        "claim_ladder": ladder.to_dict(),
        "note": _SEQUENCE_NOTE,
    }


# ---------------------------------------------------------------------------
# 3. Recensement d'entropie vs borne A/4 — NOT_A_TEST (borne pédagogique)
# ---------------------------------------------------------------------------

def entropy_budget_census() -> dict:
    """Recensement PÉDAGOGIQUE des entropies connues face à la borne A/4.

    NOT_A_TEST (``is_test=False``) : cette fonction ne teste AUCUNE
    hypothèse. Elle code en dur les constantes de la littérature (Egan &
    Lineweaver 2010, ApJ 710, 1825) pour quantifier POURQUOI la borne
    holographique n'est pas testable par saturation sur données
    astronomiques : l'entropie de l'univers observable, dominée par les
    trous noirs supermassifs (~3×10^104 k_B), est ~18 ordres de grandeur
    sous la borne A/4 de l'horizon cosmique (~2,6×10^122 k_B) — et
    l'entropie de configuration des galaxies (cf.
    `configuration_entropy_scaling`) est encore inférieure de dizaines
    d'ordres de grandeur. Aucune mesure ne peut approcher la saturation ;
    de plus, la borne porte sur les degrés de liberté FONDAMENTAUX (gravité
    quantique), pas sur l'information coarse-grained accessible.

    Retour (dict) : « components » (liste {nom, S_kB, reference}),
    « total_S_kB », « bound_horizon_S_kB », « margin_ratio » (borne/total),
    « sous_saturation_log10 » (~18), « is_test » (False), « claim_ladder »
    (is_test=False), « note », « references ».
    """
    components = [
        {"nom": "trous noirs supermassifs",
         "S_kB": 3.1e104,
         "reference": "Egan & Lineweaver 2010, ApJ 710, 1825 (terme dominant)"},
        {"nom": "trous noirs stellaires",
         "S_kB": 5.9e97,
         "reference": "Egan & Lineweaver 2010, ApJ 710, 1825"},
        {"nom": "photons du CMB",
         "S_kB": 5.4e89,
         "reference": ("Egan & Lineweaver 2010 ; densité s_CMB ≈ 1,5×10^9 "
                       "k_B/m³ × volume de Hubble")},
        {"nom": "neutrinos reliques",
         "S_kB": 5.2e89,
         "reference": ("Egan & Lineweaver 2010 ; densité s_nu ≈ 1,4×10^9 "
                       "k_B/m³ × volume de Hubble")},
        {"nom": "gaz interstellaire et intergalactique",
         "S_kB": 7.1e81,
         "reference": "Egan & Lineweaver 2010 (ordre de grandeur)"},
        {"nom": "étoiles",
         "S_kB": 9.5e80,
         "reference": "Egan & Lineweaver 2010 (ordre de grandeur)"},
    ]
    total = float(sum(c["S_kB"] for c in components))
    bound = 2.6e122  # borne A/4 de l'horizon cosmique (Egan & Lineweaver 2010)
    margin = bound / total

    ladder = ClaimLadder(
        question_origine=("L'entropie de l'univers observable sature-t-elle "
                          "la borne holographique A/4 ?"),
        proxy_mesure=("recensement documentaire des entropies publiées "
                      "(Egan & Lineweaver 2010) vs A/4 de l'horizon — "
                      "constantes codées en dur, AUCUNE mesure"),
        positif_implique=("sans objet : NOT_A_TEST, aucune hypothèse n'est "
                          "testée"),
        positif_n_implique_pas=("rien — une borne pédagogique ne confirme ni "
                                "ne réfute le principe holographique"),
        negatif_implique=("sans objet : la sous-saturation (~10^18) montre "
                          "précisément que la borne ne peut PAS être testée "
                          "par saturation sur données astronomiques"),
        puissance_du_test="sans objet (note documentaire, hors batterie)",
        is_test=False,
    )

    return {
        "components": components,
        "total_S_kB": total,
        "bound_horizon_S_kB": bound,
        "margin_ratio": float(margin),
        "sous_saturation_log10": float(np.log10(margin)),
        "is_test": False,
        "claim_ladder": ladder.to_dict(),
        "note": ("NOT_A_TEST : borne pédagogique. La marge de ~18 ordres de "
                 "grandeur entre l'entropie observable et A/4 est en soi le "
                 "constat documentaire central : la borne en aire ne "
                 "« mord » jamais aux échelles observables."),
        "references": [
            "Egan & Lineweaver 2010, ApJ 710, 1825 (arXiv:0909.3983)",
            "Bousso 1999, JHEP 07:004 (borne covariante)",
            "Casini 2008, CQG 25, 205021 (borne de Bekenstein = théorème QFT)",
        ],
    }


# ---------------------------------------------------------------------------
# Générateurs synthétiques : mocks (étape 1 de la séquence) et injection
# ---------------------------------------------------------------------------

def gaussian_random_field(n_grid: int = 32, correlation_length: float = 3.0,
                          sigma: float = 1.0, spectrum: str = "exponential",
                          rng: np.random.Generator | None = None
                          ) -> np.ndarray:
    """Champ gaussien périodique à corrélations contrôlées (mock, étape 1).

    Généré par FFT (boîte périodique — cohérent avec l'estimation circulaire
    de ξ dans `gaussian_mi_area_law`), ℓ = ``correlation_length`` en
    CELLULES. Deux spectres :
      - « exponential » (défaut) : P(k) ∝ 1/(1 + k²ℓ²)², corrélations
        quasi exponentielles — covariances bien conditionnées, le bon mock
        pour la loi d'aire ;
      - « gaussian » : P(k) ∝ exp(−k²ℓ²/2), champ très lisse — covariances
        notoirement mal conditionnées (utile pour éprouver l'escalade du
        nugget).
    C'est le modèle nul de référence de la loi d'aire gaussienne ;
    ``np.exp(field)`` en fait un mock log-normal (première étape de la
    séquence obligatoire mocks log-normaux → Quijote → données).
    """
    rng = rng or np.random.default_rng(5)
    n = int(n_grid)
    if n < 8:
        raise ValueError("n_grid doit être >= 8.")
    k = np.fft.fftfreq(n) * 2 * np.pi
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    if spectrum == "exponential":
        power = 1.0 / (1.0 + k2 * correlation_length ** 2) ** 2
    elif spectrum == "gaussian":
        power = np.exp(-k2 * correlation_length ** 2 / 2.0)
    else:
        raise ValueError("spectrum doit être « exponential » ou « gaussian ».")
    noise = rng.normal(size=(n,) * 3) + 1j * rng.normal(size=(n,) * 3)
    field = np.fft.ifftn(np.sqrt(power) * noise).real
    return sigma * field / field.std()


def surface_concentrated_points(n_points: int, box_size: float = 1.0,
                                n_sheets: int = 3, thickness: float = 0.005,
                                rng: np.random.Generator | None = None
                                ) -> np.ndarray:
    """Points confinés sur des feuillets plans : injection « loi d'aire ».

    Contrôle positif et mécanisme d'injection du module (point n°9 du
    contrat de style, lacune n°6 de la critique) : des points distribués
    sur ``n_sheets`` plans alignés sur les axes (épaisseur gaussienne
    ``thickness``·box) ont une entropie de configuration analytiquement
    sub-extensive, S(L) ≈ c·L²·(ln L + cste). Mélanger une fraction f de
    ces points à un fond de Poisson et mesurer la fraction détectée (par
    exemple via le critère pré-enregistré ``delta_aic < −4``) donne la
    courbe d'efficacité du test via `aion.stats.detection_efficiency`.
    """
    rng = rng or np.random.default_rng(11)
    n_points, n_sheets = int(n_points), int(n_sheets)
    if n_points < 1 or n_sheets < 1:
        raise ValueError("n_points et n_sheets doivent être >= 1.")
    axes = rng.integers(0, 3, size=n_sheets)
    offsets = rng.uniform(0.1 * box_size, 0.9 * box_size, size=n_sheets)
    which = rng.integers(0, n_sheets, size=n_points)
    pts = rng.uniform(0.0, box_size, size=(n_points, 3))
    normal_coord = (offsets[which]
                    + rng.normal(0.0, thickness * box_size, size=n_points))
    pts[np.arange(n_points), axes[which]] = np.clip(
        normal_coord, 0.0, box_size)
    return pts
