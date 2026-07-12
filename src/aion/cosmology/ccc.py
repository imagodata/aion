"""aion.cosmology.ccc — Cosmologie Cyclique Conforme de Penrose : signatures CMB.

Question scientifique
---------------------
La Cosmologie Cyclique Conforme (CCC) de Penrose postule une succession d'éons
séparés par un « crossover » conforme. Sa version observationnelle prédit des
empreintes dans le fond diffus cosmologique (CMB) : d'abord des CERCLES
concentriques à faible variance (fusions de trous noirs supermassifs de l'éon
précédent, Gurzadyan & Penrose 2010), puis des POINTS DE HAWKING — disques
chauds de diamètre ≤ 0,08 rad à gradient radial de température négatif
(évaporation de ces trous noirs, An, Meissner, Nurowski & Penrose 2018-2020).
Ce module opérationnalise ces signatures en tests statistiques falsifiables
contre un modèle nul explicite (ΛCDM gaussien isotrope).

Histoire épistémique (pourquoi geler les paramètres via aion.prereg)
--------------------------------------------------------------------
La prédiction observationnelle de la CCC a GLISSÉ trois fois après chaque
réfutation : cercles à faible variance (2010) → triples concentriques (2013)
→ points de Hawking (2018) → spots « deux fois trop grands » expliqués a
posteriori par une époque d'ondes gravitationnelles (Meissner & Penrose 2025).
Aucune échelle n'a jamais été fixée AVANT l'analyse. Le point de friction
central du débat est le modèle nul et la marginalisation des choix d'échelle :
Jow & Scott (2020) reproduisent le « 99,98 % » d'An et al. sur SMICA 2018, puis
montrent qu'après marginalisation sur les 52 tailles d'anneaux (look-elsewhere,
jamais corrigé par An et al.) la PTE remonte à 13 % (~1σ). En conséquence, un
module AION honnête (a) PRÉ-ENREGISTRE les échelles via aion.prereg avant tout
passage sur données réelles, (b) impose la correction look-elsewhere PAR
CONSTRUCTION (max-statistique par réalisation), (c) applique un pipeline
strictement IDENTIQUE aux données et au nul. La traçabilité pré-enregistrée
EST le résultat.

Ce que ce module NE mesure PAS
------------------------------
Il ne teste PAS « la CCC est-elle vraie » : il rapporte des PTE relatives à un
nul gaussien EXPLICITE. Une PTE basse ne « confirme » jamais la CCC (avant-
plans galactiques, systématiques instrumentales, ou nul mal spécifié produisent
le même excès) ; seule une réplication indépendante vaut « signal ». Une PTE
haute contraint les paramètres An-Meissner-Nurowski-Penrose TELS QUE GELÉS,
pas la CCC dans sa généralité. Le module ne teste ni le crossover conforme, ni
le « mass fade-out », ni les erebons (aucun taux de désintégration prédit), ni
le spectre primordial CCC (aucun C_ell dérivé n'existe).

Références
----------
Gurzadyan & Penrose 2010 (arXiv:1011.3706) ; Moss, Scott & Zibin 2011
(arXiv:1012.1305) ; Meissner 2012 (arXiv:1206.4000, statistique de queue) ;
An, Meissner, Nurowski & Penrose 2018-2022 (arXiv:1808.01740) ; Jow & Scott
2020 (arXiv:1909.09672, look-elsewhere → PTE 13 %) ; Bodnia et al. 2022-2024
(arXiv:2208.06021, HawkingNet : pixels brillants isolés → faux cercles) ;
DeAbreu, Contreras & Scott 2015 (arXiv:1508.05158) ; Meissner & Penrose 2025
(arXiv:2503.24263).

Dépendance optionnelle : healpy (importé à l'intérieur des fonctions).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binned_statistic

from ..nullmodels.skies import gaussian_sky
from ..stats import ClaimLadder, lookelsewhere_pte, pte


# ---------------------------------------------------------------------------
# Échelles pré-enregistrables et exposant de queue Meissner
# ---------------------------------------------------------------------------

def _default_scales() -> list[tuple[float, float]]:
    """Les 52 anneaux (r1, eps) de Meissner / Jow & Scott (r1+eps ≤ 0,08 rad).

    Grille exacte de Jow & Scott 2020 : 9 rayons internes r1 × 8 largeurs eps,
    en excluant les paires dont le bord externe dépasse la coupure causale
    CCC de 0,08 rad. Le décompte (52) reproduit leur marginalisation.
    """
    r1_grid = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04]
    eps_grid = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
    return [(r1, eps) for r1 in r1_grid for eps in eps_grid
            if r1 + eps <= 0.08 + 1e-9]


DEFAULT_SCALES: list[tuple[float, float]] = _default_scales()

# Exposant b de la statistique de queue de Meissner (An et al. utilisent
# b = 10000 sur des cartes pleine résolution, N_dir ≈ 49152). En pratique on
# borne b par le nombre de directions valides N de l'échelle : au-delà de N,
# (1−F)^b sature à 0 pour TOUTES les directions (la queue empirique n'est pas
# résolue plus finement que 1/N) et la statistique perd tout pouvoir. Ce garde-
# fou est sans effet en production (N ≫ 10000) et rend les tests rapides sûrs.
TAIL_EXPONENT = 10000


def _require_healpy():
    """Importe healpy ou lève une erreur explicite (dépendance optionnelle)."""
    try:
        import healpy as hp
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise ImportError(
            "aion.cosmology.ccc requiert healpy (pip install healpy) pour "
            "manipuler des cartes HEALPix (query_disc, pix2vec, synfast)."
        ) from exc
    return hp


# ---------------------------------------------------------------------------
# Géométrie des anneaux : précalculée UNE fois, réutilisée pour données + sims
# ---------------------------------------------------------------------------

@dataclass
class _RingGeometry:
    """Géométrie d'un anneau [r1, r1+eps], indépendante du ciel.

    La pente de régression de T contre la distance angulaire dans l'anneau est
    une fonctionnelle LINÉAIRE des températures des pixels :
        a(n̂) = Σ_i w_i · T[pix_i],   w_i = (n·x_i − Σx) / (n·Σx² − (Σx)²)
    où x_i est la distance angulaire au centre et n le nombre de pixels non
    masqués de l'anneau. Les poids w_i ne dépendent QUE de la géométrie (masque
    + échelle), jamais des températures : on les précalcule une fois, puis la
    pente de n'importe quel ciel se réduit à un produit pondéré vectorisé
    (bincount). C'est ce qui garantit un pipeline strictement identique entre
    la carte réelle et chaque réalisation nulle — l'invariant central du débat
    CCC (Moss-Scott-Zibin 2011, Jow-Scott 2020).
    """

    flat_pix: np.ndarray     # (K,) indices de pixels concaténés sur les centres
    flat_w: np.ndarray       # (K,) poids de régression correspondants
    seg_id: np.ndarray       # (K,) indice de centre valide (0..n_valid-1)
    n_valid: int             # nombre de centres exploitables à cette échelle
    center_idx: np.ndarray   # (n_valid,) indice d'origine dans centers_vec
    theta: np.ndarray        # (n_valid,) colatitude des centres valides
    phi: np.ndarray          # (n_valid,) longitude des centres valides


def _build_ring_geometry(nside: int, mask: np.ndarray, centers_vec: np.ndarray,
                         r1: float, eps: float, min_pixels: int,
                         min_coverage: float) -> _RingGeometry:
    """Construit la géométrie de l'anneau [r1, r1+eps] autour de chaque centre.

    Un centre est REJETÉ si son anneau contient moins de `min_pixels` pixels
    non masqués, si sa couverture (non masqués / total) tombe sous
    `min_coverage`, ou si le dénominateur de régression est dégénéré (tous les
    pixels à la même distance) — exactement le critère « disque trop masqué »
    d'An et al., transposé à l'anneau réellement utilisé.
    """
    hp = _require_healpy()
    r_out = r1 + eps
    flat_pix: list[np.ndarray] = []
    flat_w: list[np.ndarray] = []
    seg_id: list[np.ndarray] = []
    center_idx: list[int] = []
    thetas: list[float] = []
    phis: list[float] = []
    seg = 0
    for j, vec in enumerate(centers_vec):
        outer = hp.query_disc(nside, vec, r_out)
        if r1 > 0.0:
            inner = hp.query_disc(nside, vec, r1)
            ring = np.setdiff1d(outer, inner, assume_unique=True)
        else:
            ring = outer
        n_total = ring.size
        if n_total == 0:
            continue
        ring = ring[mask[ring]]                       # pixels non masqués
        n = ring.size
        if n < min_pixels or n / n_total < min_coverage:
            continue
        pvec = np.asarray(hp.pix2vec(nside, ring))    # (3, n)
        x = np.arccos(np.clip(vec @ pvec, -1.0, 1.0))
        sx = x.sum()
        denom = n * (x * x).sum() - sx * sx
        # rejet si les distances sont dégénérées OU quasi dégénérées : un
        # étalement < 0,1 % de la largeur d'anneau (pixels concentrés sur un
        # arc iso-distance d'un anneau très masqué) donnerait des poids
        # d'amplitude ~1/denom numériquement instables
        if denom <= n * n * (1.0e-3 * eps) ** 2:
            continue
        w = (n * x - sx) / denom
        flat_pix.append(ring)
        flat_w.append(w)
        seg_id.append(np.full(n, seg, dtype=np.int64))
        center_idx.append(j)
        theta, phi = hp.vec2ang(np.asarray(vec))      # tableaux de longueur 1
        thetas.append(float(theta[0]))
        phis.append(float(phi[0]))
        seg += 1

    if seg == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=float)
        return _RingGeometry(empty_i, empty_f, empty_i, 0, empty_i,
                             empty_f, empty_f)
    return _RingGeometry(
        flat_pix=np.concatenate(flat_pix),
        flat_w=np.concatenate(flat_w),
        seg_id=np.concatenate(seg_id),
        n_valid=seg,
        center_idx=np.asarray(center_idx, dtype=np.int64),
        theta=np.asarray(thetas, dtype=float),
        phi=np.asarray(phis, dtype=float),
    )


def _slopes_from_geometry(sky: np.ndarray, geom: _RingGeometry) -> np.ndarray:
    """Pentes annulaires de `sky` aux centres valides (produit pondéré vectorisé)."""
    if geom.n_valid == 0:
        return np.empty(0, dtype=float)
    contrib = sky[geom.flat_pix] * geom.flat_w
    return np.bincount(geom.seg_id, weights=contrib, minlength=geom.n_valid)


def ring_slopes(sky: np.ndarray, mask: np.ndarray, centers_vec: np.ndarray,
                r1: float, eps: float) -> np.ndarray:
    """Pente de régression T vs distance angulaire dans l'anneau [r1, r1+eps].

    Pour chaque direction n̂ (ligne de `centers_vec`), régresse linéairement la
    température des pixels NON MASQUÉS de l'anneau [r1, r1+eps] contre leur
    distance angulaire au centre, et renvoie la pente
        a(n̂) = [n·Σx_iT_i − Σx_i·ΣT_i] / [n·Σx_i² − (Σx_i)²]
    en forme fermée vectorisée (identique à la régression naïve, cf. tests). Un
    point de Hawking (disque chaud à gradient radial négatif, An et al. 2018)
    produit une pente NÉGATIVE ; c'est l'observable de `hawking_point_scan`.

    Paramètres
    ----------
    sky : carte HEALPix (12·nside²,) de température.
    mask : masque booléen (12·nside²,), True = pixel observé.
    centers_vec : (n_centers, 3) vecteurs unitaires des directions de scan.
    r1, eps : rayon interne et largeur de l'anneau, en radians (r1+eps ≤ 0,08
        rad pour respecter la coupure causale CCC).

    Retour : pentes (n_centers,) ; NaN pour les centres dont l'anneau est trop
        masqué ou dégénéré (couverture < 50 %, < 4 pixels, ou distances
        toutes égales).
    """
    hp = _require_healpy()
    sky = np.asarray(sky, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    centers_vec = np.atleast_2d(np.asarray(centers_vec, dtype=float))
    nside = hp.npix2nside(sky.size)
    geom = _build_ring_geometry(nside, mask, centers_vec, r1, eps,
                                min_pixels=4, min_coverage=0.5)
    out = np.full(centers_vec.shape[0], np.nan, dtype=float)
    if geom.n_valid > 0:
        out[geom.center_idx] = _slopes_from_geometry(sky, geom)
    return out


# ---------------------------------------------------------------------------
# Statistique de queue de Meissner (An et al. 2018)
# ---------------------------------------------------------------------------

def _meissner_tail_minus(z: np.ndarray, sorted_null: np.ndarray,
                         b: int) -> np.ndarray:
    """Statistique de queue NÉGATIVE A⁻ de Meissner (points de Hawking).

    A⁻ = −(b/N) · Σ_i log(1 − (1 − F(ẑ_i))^b)
    où F est la CDF empirique des pentes normalisées du NUL (pool des sims),
    évaluée sur les N pentes normalisées ẑ_i de la réalisation. Le terme pèse
    fortement les directions dont la pente est très NÉGATIVE (F proche de 0,
    survie 1−F proche de 1) : A⁻ croît avec l'excès de gradients radiaux
    négatifs — la signature « point de Hawking ». Le pendant A⁺ (queue
    positive) s'obtient en échangeant F et 1−F.

    F est prise en (rang+½)/(M+1) ∈ (0,1), ce qui évite log(0) sans clipping
    ad hoc. `z` peut être 1D (une réalisation) ou 2D (n_real, N) — vectorisé.
    """
    m = sorted_null.size
    rank = np.searchsorted(sorted_null, z, side="right")
    surv = 1.0 - (rank + 0.5) / (m + 1.0)             # 1 − F ∈ (0, 1)
    n = z.shape[-1]
    return -(b / n) * np.sum(np.log1p(-(surv ** b)), axis=-1)


# ---------------------------------------------------------------------------
# Rapport de scan
# ---------------------------------------------------------------------------

@dataclass
class CCCScanReport:
    """Résultat d'un scan de points de Hawking avec correction look-elsewhere.

    Le verdict à rapporter est `pte_global` (PTE conservatrice du maximum de la
    statistique de queue sur les échelles, face aux maxima des réalisations
    nulles). `pte_per_scale` est diagnostique SEULEMENT (PTE locales non
    corrigées) : la lire comme un verdict, c'est refaire l'erreur look-elsewhere
    d'An et al. Les `candidates` sont les directions à pente anormalement
    négative, dédupliquées par centre (meilleure échelle conservée).
    """

    pte_global: float
    pte_per_scale: np.ndarray
    n_candidates: int
    candidates: list[dict]           # {theta, phi, r1, eps, z_score}
    n_sims: int
    config: dict
    claim_ladder: dict
    best_scale_index: int = -1

    def positions(self) -> np.ndarray:
        """Positions (theta, phi) des candidats, (n_candidates, 2) en radians."""
        if not self.candidates:
            return np.empty((0, 2), dtype=float)
        return np.asarray([[c["theta"], c["phi"]] for c in self.candidates],
                          dtype=float)

    def summary(self) -> str:
        """Résumé lisible — une PTE et un rappel de réplication, jamais un verdict."""
        scales = self.config.get("scales_used", [])
        best = "-"
        if 0 <= self.best_scale_index < len(scales):
            r1, eps = scales[self.best_scale_index]
            best = f"(r1={r1:.3f}, eps={eps:.3f})"
        return (
            f"CCC / points de Hawking — {self.n_sims} sims, "
            f"{len(scales)} échelle(s)\n"
            f"  PTE globale (look-elsewhere) = {self.pte_global:.4g} "
            f"[échelle dominante {best}]\n"
            f"  {self.n_candidates} candidat(s) à pente négative anormale\n"
            f"  Rappel : une PTE basse n'implique PAS la CCC (avant-plans, "
            f"systématiques) ; réplication indépendante requise."
        )


def _hawking_claim_ladder() -> dict:
    """Contrat interprétatif du scan de points de Hawking."""
    return ClaimLadder(
        question_origine=(
            "La Cosmologie Cyclique Conforme de Penrose : l'éon précédent "
            "laisse-t-il des points de Hawking (disques à gradient radial "
            "négatif) dans le CMB ?"),
        proxy_mesure=(
            "Excès de pentes radiales de température négatives dans des anneaux "
            "[r1, r1+eps] autour de directions scannées, vs ciels gaussiens "
            "ΛCDM, avec correction look-elsewhere par max-statistique sur les "
            "échelles (statistique de queue de Meissner)."),
        positif_implique=(
            "Un excès de gradients radiaux négatifs au-delà du nul gaussien "
            "aux échelles GELÉES via aion.prereg."),
        positif_n_implique_pas=(
            "N'implique PAS la CCC : avant-plans galactiques, systématiques "
            "instrumentales ou nul mal spécifié produisent le même excès ; "
            "réplication indépendante (WMAP, autre séparation de composantes) "
            "obligatoire avant tout « signal »."),
        negatif_implique=(
            "Contraint les paramètres An-Meissner-Nurowski-Penrose (échelles, "
            "amplitude) tels que gelés : à ces échelles, pas de signal au-delà "
            "du gaussien (cohérent avec Jow & Scott 2020, PTE 13 %)."),
        puissance_du_test=(
            "calibrable par injection via "
            "aion.nullmodels.skies.inject_hawking_points + "
            "aion.stats.detection_efficiency."),
    ).to_dict()


def hawking_point_scan(sky: np.ndarray, mask: np.ndarray, cl: np.ndarray,
                       nside_centers: int = 16,
                       scales: list[tuple[float, float]] | None = None,
                       n_sims: int = 100,
                       rng: np.random.Generator | None = None
                       ) -> CCCScanReport:
    """Scan de points de Hawking avec look-elsewhere natif (le test central).

    Pipeline STRICTEMENT identique sur la carte et sur chaque réalisation nulle
    (réponse au point de friction du débat CCC) :
      1. Directions de scan = centres des pixels HEALPix Nside=`nside_centers` ;
         les anneaux trop masqués sont rejetés (même géométrie pour données et
         sims, donc mêmes directions valides).
      2. Nul « mort » : `n_sims` ciels gaussiens isotropes du spectre `cl`
         (aion.nullmodels.skies.gaussian_sky, même nside, même fenêtre de
         pixel), masqués et scannés à l'identique.
      3. Normalisation POSITION-DÉPENDANTE : à chaque échelle, la pente de
         chaque direction est divisée par l'écart-type des sims À CETTE
         DIRECTION (σ_j) — cela retire la modulation par la structure de grande
         échelle et le masque (l'omission de cette normalisation était l'erreur
         de Gurzadyan & Penrose).
      4. Statistique de queue A⁻ de Meissner par échelle (pentes normalisées
         évaluées contre la CDF empirique du nul).
      5. Standardisation de A⁻ par échelle, puis PTE look-elsewhere via
         aion.stats.lookelsewhere_pte : la distribution nulle du MAXIMUM sur
         les échelles contient déjà le facteur d'essais.

    Paramètres
    ----------
    sky : carte HEALPix de température (12·nside²,).
    mask : masque booléen (12·nside²,), True = observé.
    cl : spectre C_ell du nul gaussien (indices 0..lmax). En production, le
        spectre best-fit Planck 2018 ; hors-ligne, aion.nullmodels.skies.example_cl.
    nside_centers : résolution de la grille de directions de scan.
    scales : liste d'anneaux (r1, eps) en radians ; défaut = DEFAULT_SCALES
        (les 52 de Jow & Scott). À GELER via aion.prereg avant données réelles.
    n_sims : nombre de réalisations nulles.
    rng : générateur numpy (défaut : graine fixe 2024).

    Retour : CCCScanReport (voir sa docstring). `pte_global` est le verdict.
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(2024)
    sky = np.asarray(sky, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    nside = hp.npix2nside(sky.size)
    if mask.shape != sky.shape:
        raise ValueError("sky et mask doivent avoir la même taille.")
    scales = list(DEFAULT_SCALES if scales is None else scales)
    if n_sims < 2:
        raise ValueError("n_sims doit être >= 2 pour estimer un nul.")

    min_pixels, min_coverage = 4, 0.5
    candidate_z = 2.0                 # seuil |ẑ| des candidats (An et al. ~2)
    n_valid_min = 8                   # échelle inexploitable en deçà

    centers_vec = np.asarray(
        hp.pix2vec(nside_centers, np.arange(hp.nside2npix(nside_centers)))
    ).T

    # 1) sims générés UNE fois (la synthèse est le coût dominant), réutilisés
    #    à toutes les échelles ; graines dérivées de rng pour la reproductibilité
    seeds = rng.integers(0, 2**32 - 1, size=n_sims)
    sims = [gaussian_sky(cl, nside, rng=np.random.default_rng(int(s)))
            for s in seeds]

    scales_used: list[tuple[float, float]] = []
    data_A: list[float] = []
    null_A: list[np.ndarray] = []
    per_center_best: dict[int, dict] = {}   # centre -> meilleur candidat

    for (r1, eps) in scales:
        geom = _build_ring_geometry(nside, mask, centers_vec, r1, eps,
                                    min_pixels, min_coverage)
        if geom.n_valid < n_valid_min:
            continue
        # pentes brutes : données + chaque sim (MÊME géométrie => MÊME pipeline)
        a_data = _slopes_from_geometry(sky, geom)                # (N,)
        a_null = np.vstack([_slopes_from_geometry(s, geom)       # (n_sims, N)
                            for s in sims])
        # z-score position-dépendant (par direction), traité OUT-OF-SAMPLE des
        # deux côtés : la carte utilise μ, σ du pool complet des sims ; chaque
        # sim utilise μ, σ LEAVE-ONE-OUT (les 24 autres). Sans ce LOO, la sim
        # est normalisée par un σ qui l'inclut (variance de queue artificiellement
        # ramenée à 1), alors que la carte ne l'est pas — la carte paraîtrait
        # alors systématiquement plus extrême et A⁻ serait maximal à toutes les
        # échelles même pour un ciel gaussien pur (négatif faussement détecté).
        n = a_null.shape[0]
        s1 = a_null.sum(axis=0)                                  # (N,)
        s2 = (a_null * a_null).sum(axis=0)
        mean_full = s1 / n
        var_full = np.clip(s2 / n - mean_full ** 2, 0.0, None)
        sigma_data = np.sqrt(var_full)
        sigma_data[sigma_data <= 0.0] = np.inf                  # centre figé -> z=0
        z_data = (a_data - mean_full) / sigma_data
        mean_loo = (s1 - a_null) / (n - 1)                       # (n_sims, N)
        var_loo = np.clip((s2 - a_null * a_null) / (n - 1)
                          - mean_loo ** 2, 0.0, None)
        sigma_loo = np.sqrt(var_loo)
        sigma_loo[sigma_loo <= 0.0] = np.inf
        z_null = (a_null - mean_loo) / sigma_loo
        # CDF empirique du nul (pool de toutes les sims et directions).
        # Asymétries résiduelles ASSUMÉES, de direction sûre (mesurées sur
        # ciels gaussiens purs) : (1) le σ des données vient du pool complet
        # quand chaque sim est normalisée leave-one-out ; (2) chaque sim
        # reste dans le pool de la CDF qui la score. Effet net : PTE des
        # données légèrement biaisée VERS LE HAUT (conservateur — perte de
        # puissance ~×2 au seuil 0,1 à n_sims=25, négligeable à
        # n_sims >= 1000), jamais de faux positif induit.
        sorted_null = np.sort(z_null.ravel())
        b = min(TAIL_EXPONENT, geom.n_valid)
        data_A.append(float(_meissner_tail_minus(z_data, sorted_null, b)))
        null_A.append(_meissner_tail_minus(z_null, sorted_null, b))
        scales_used.append((float(r1), float(eps)))

        # candidats : directions à pente anormalement négative (ẑ < −seuil)
        flagged = np.nonzero(z_data < -candidate_z)[0]
        for k in flagged:
            j = int(geom.center_idx[k])
            z = float(z_data[k])
            prev = per_center_best.get(j)
            if prev is None or z < prev["z_score"]:
                per_center_best[j] = {"theta": float(geom.theta[k]),
                                      "phi": float(geom.phi[k]),
                                      "r1": float(r1), "eps": float(eps),
                                      "z_score": z}

    if not scales_used:
        raise ValueError(
            "Aucune échelle exploitable : trop de directions masquées ou "
            "anneaux vides (augmenter nside de la carte ou nside_centers).")

    data_A_arr = np.asarray(data_A)                              # (S,)
    null_A_arr = np.vstack(null_A).T                             # (n_sims, S)
    # standardisation par échelle -> comparabilité pour le max look-elsewhere
    mu = null_A_arr.mean(axis=0)
    sd = null_A_arr.std(axis=0)
    sd[sd <= 0.0] = 1.0
    data_std = (data_A_arr - mu) / sd
    null_std = (null_A_arr - mu) / sd
    le = lookelsewhere_pte(data_std, null_std, tail="greater")

    candidates = sorted(per_center_best.values(), key=lambda c: c["z_score"])
    config = {
        "nside": int(nside),
        "nside_centers": int(nside_centers),
        "scales_tested": [(float(a), float(b_)) for a, b_ in scales],
        "scales_used": scales_used,
        "n_scales_used": len(scales_used),
        "candidate_z_thresh": candidate_z,
        "tail_exponent_ref": TAIL_EXPONENT,
        "min_coverage": min_coverage,
        "min_pixels": min_pixels,
        "statistic": "Meissner A- (queue negative) + look-elsewhere max-stat",
        "note_prereg": ("Geler `scales` via aion.prereg AVANT le premier "
                        "passage sur données réelles (git tag aion-prereg-*)."),
    }
    return CCCScanReport(
        pte_global=float(le["pte_global"]),
        pte_per_scale=np.asarray(le["pte_per_scale"], dtype=float),
        n_candidates=len(candidates),
        candidates=candidates,
        n_sims=int(n_sims),
        config=config,
        claim_ladder=_hawking_claim_ladder(),
        best_scale_index=int(le["best_scale_index"]),
    )


# ---------------------------------------------------------------------------
# Cercles à faible variance de Gurzadyan-Penrose (nul position-dépendant)
# ---------------------------------------------------------------------------

@dataclass
class _RingVarGeometry:
    """Géométrie des anneaux (centre, rayon) pour les variances G&P."""

    flat_pix: np.ndarray     # (K,) pixels concaténés sur les segments valides
    seg_id: np.ndarray       # (K,) indice de segment (0..n_seg-1)
    seg_count: np.ndarray    # (n_seg,) nombre de pixels par segment
    n_seg: int
    center_of_seg: np.ndarray  # (n_seg,) indice de centre
    radius_of_seg: np.ndarray  # (n_seg,) indice de rayon
    n_centers: int
    n_radii: int


def _build_ringvar_geometry(nside: int, mask: np.ndarray,
                            centers_vec: np.ndarray, radii_rad: np.ndarray,
                            width_rad: float, min_pixels: int,
                            min_coverage: float) -> _RingVarGeometry:
    """Anneaux [r−w/2, r+w/2] pour chaque (centre, rayon) ; segments valides."""
    hp = _require_healpy()
    n_centers = len(centers_vec)
    n_radii = len(radii_rad)
    flat_pix: list[np.ndarray] = []
    seg_id: list[np.ndarray] = []
    seg_count: list[int] = []
    center_of_seg: list[int] = []
    radius_of_seg: list[int] = []
    seg = 0
    half = 0.5 * width_rad
    for jc, vec in enumerate(centers_vec):
        for jr, r in enumerate(radii_rad):
            outer = hp.query_disc(nside, vec, r + half)
            r_in = r - half
            if r_in > 0.0:
                inner = hp.query_disc(nside, vec, r_in)
                ring = np.setdiff1d(outer, inner, assume_unique=True)
            else:
                ring = outer
            n_total = ring.size
            if n_total == 0:
                continue
            ring = ring[mask[ring]]
            n = ring.size
            if n < min_pixels or n / n_total < min_coverage:
                continue
            flat_pix.append(ring)
            seg_id.append(np.full(n, seg, dtype=np.int64))
            seg_count.append(n)
            center_of_seg.append(jc)
            radius_of_seg.append(jr)
            seg += 1
    if seg == 0:
        e_i = np.empty(0, dtype=np.int64)
        return _RingVarGeometry(e_i, e_i, e_i, 0, e_i, e_i, n_centers, n_radii)
    return _RingVarGeometry(
        flat_pix=np.concatenate(flat_pix),
        seg_id=np.concatenate(seg_id),
        seg_count=np.asarray(seg_count, dtype=np.int64),
        n_seg=seg,
        center_of_seg=np.asarray(center_of_seg, dtype=np.int64),
        radius_of_seg=np.asarray(radius_of_seg, dtype=np.int64),
        n_centers=n_centers,
        n_radii=n_radii,
    )


def _variances_from_geometry(sky: np.ndarray,
                             geom: _RingVarGeometry) -> np.ndarray:
    """Variance de T par (centre, rayon), (n_centers, n_radii) ; NaN si invalide."""
    out = np.full((geom.n_centers, geom.n_radii), np.nan, dtype=float)
    if geom.n_seg == 0:
        return out
    vals = sky[geom.flat_pix]
    s1 = np.bincount(geom.seg_id, weights=vals, minlength=geom.n_seg)
    s2 = np.bincount(geom.seg_id, weights=vals * vals, minlength=geom.n_seg)
    cnt = geom.seg_count
    var = s2 / cnt - (s1 / cnt) ** 2
    var = np.clip(var, 0.0, None)                 # arrondi : jamais négatif
    out[geom.center_of_seg, geom.radius_of_seg] = var
    return out


def _clip_extreme(sky: np.ndarray, mask: np.ndarray,
                  clip_sigma: float) -> np.ndarray:
    """Écrête les pixels |T−médiane| > clip_sigma·σ (contre-vérification Bodnia).

    Bodnia et al. (2022-2024) montrent que des pixels isolés anormalement
    brillants OU sombres fabriquent artificiellement des anneaux à variance
    anormale : après écrêtage à ±clip_sigma·σ, ces artefacts disparaissent.
    L'échelle σ est estimée de façon ROBUSTE (1,4826·MAD) sur les pixels non
    masqués : sinon les pixels aberrants gonflent σ et le seuil d'écrêtage se
    déplace au point de ne plus rien couper (l'écrêtage se sabote lui-même).
    """
    sky = sky.copy()
    obs = sky[mask]
    med = float(np.median(obs))
    sig = 1.4826 * float(np.median(np.abs(obs - med)))   # MAD robuste
    if sig == 0.0:
        return sky
    lo, hi = med - clip_sigma * sig, med + clip_sigma * sig
    sky[mask] = np.clip(sky[mask], lo, hi)
    return sky


def _ringvar_claim_ladder() -> dict:
    """Contrat interprétatif du scan de cercles à faible variance."""
    return ClaimLadder(
        question_origine=(
            "La CCC de Penrose : les fusions de trous noirs de l'éon précédent "
            "laissent-elles des familles de cercles concentriques à variance "
            "anormalement basse dans le CMB (Gurzadyan & Penrose 2010) ?"),
        proxy_mesure=(
            "Nombre de centres possédant ≥ k anneaux concentriques à variance "
            "de T anormalement basse (z < seuil), avec nul POSITION-DÉPENDANT "
            "(normalisation par centre et par rayon sur les sims) et contre-"
            "vérification par écrêtage |T|>5σ (Bodnia)."),
        positif_implique=(
            "Un excès de triples concentriques à faible variance au-delà du nul "
            "gaussien ΛCDM (à distinguer de l'excès induit par des pixels "
            "brillants isolés — d'où l'écrêtage)."),
        positif_n_implique_pas=(
            "N'implique PAS la CCC : les trois réfutations de 2011 (Moss-Scott-"
            "Zibin, Wehus-Eriksen, Hajian) attribuent les cercles de G&P à un "
            "nul défectueux ; d'autres cosmologies pré-Big-Bang (rebond LQC) "
            "prédisent des cercles similaires (Tod 2012)."),
        negatif_implique=(
            "Pas d'excès de cercles à faible variance au-delà du nul gaussien "
            "correctement construit (cohérent avec DeAbreu et al. 2015)."),
        puissance_du_test=(
            "calibrable par injection de structures annulaires synthétiques ; "
            "l'écrêtage Bodnia quantifie la contamination par pixels isolés."),
    ).to_dict()


def ring_variance_scan(sky: np.ndarray, mask: np.ndarray, cl: np.ndarray,
                       radii_deg: np.ndarray | None = None,
                       width_deg: float = 0.5, nside_centers: int = 8,
                       n_sims: int = 100,
                       rng: np.random.Generator | None = None) -> dict:
    """Cercles concentriques de Gurzadyan-Penrose avec nul position-dépendant.

    Correction clé vs G&P : la variance annulaire est modulée par la structure
    de grande échelle et l'anisotropie du bruit. On la normalise donc PAR
    CENTRE ET PAR RAYON à partir des simulations (nul position-dépendant),
        z(centre, rayon) = (var_data − μ_sims) / σ_sims,
    où μ, σ sont estimés sur les sims à CE couple (centre, rayon). Statistique
    G&P : nombre de centres à ≥ 3 anneaux « triples » à faible variance
    (z < −2,5). PTE = fraction des sims dont le comptage ≥ celui des données.

    Exige ``n_sims >= 3`` : le nul leave-one-out de chaque sim requiert au
    moins deux autres réalisations pour estimer (μ, σ).

    Contre-vérification de Bodnia et al. : on recompte les anneaux à variance
    ANORMALE (|z| > seuil) avant et après écrêtage |T| > 5σ. Des pixels
    brillants isolés gonflent ce comptage (par la queue haute) ; l'écrêtage les
    supprime. La chute `clip_removed` = raw − clipped mesure directement la
    contamination — c'est le test de robustesse de HawkingNet.

    Paramètres
    ----------
    sky, mask, cl : comme `hawking_point_scan`.
    radii_deg : rayons des anneaux en degrés ; défaut = 1°..15° pas 0,5°.
    width_deg : largeur des anneaux en degrés (défaut 0,5°, comme G&P).
    nside_centers : grille des centres scannés.
    n_sims : réalisations nulles.
    rng : générateur numpy (défaut : graine fixe 2025).

    Retour (dict) : « n_triple_centers », « pte » (verdict G&P), versions
    « _clipped », comptages d'anneaux anormaux « n_anomalous_rings[_clipped] »
    et leur différence « clip_removed », « radii_deg », « n_centers »,
    « config », « claim_ladder ».
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(2025)
    if n_sims < 3:
        raise ValueError("n_sims doit être >= 3 : le nul leave-one-out de "
                         "chaque sim exige au moins 2 autres réalisations.")
    sky = np.asarray(sky, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    nside = hp.npix2nside(sky.size)
    if radii_deg is None:
        radii_deg = np.arange(1.0, 15.5, 0.5)
    radii_deg = np.asarray(radii_deg, dtype=float)
    radii_rad = np.radians(radii_deg)
    width_rad = np.radians(width_deg)
    z_thresh = 2.5                    # seuil G&P (z < −2,5 = faible variance)
    k_min = 3                         # « triples » de G&P
    clip_sigma = 5.0
    min_pixels, min_coverage = 5, 0.7

    centers_vec = np.asarray(
        hp.pix2vec(nside_centers, np.arange(hp.nside2npix(nside_centers)))
    ).T
    geom = _build_ringvar_geometry(nside, mask, centers_vec, radii_rad,
                                   width_rad, min_pixels, min_coverage)
    if geom.n_seg == 0:
        raise ValueError("Aucun anneau exploitable (carte trop masquée ou "
                         "rayons trop grands pour le nside).")

    # nul : var par (centre, rayon) sur chaque sim -> μ, σ position-dépendants.
    # On dérive μ, σ (et plus loin le LOO) des sommes s1, s2, cnt plutôt que de
    # np.nanmean/np.nanstd : cela évite les RuntimeWarning « empty slice » sur
    # les couples (centre, rayon) entièrement invalides et ne calcule qu'une fois.
    seeds = rng.integers(0, 2**32 - 1, size=n_sims)
    var_null = np.stack([
        _variances_from_geometry(
            gaussian_sky(cl, nside, rng=np.random.default_rng(int(s))), geom)
        for s in seeds])                                # (n_sims, C, R)
    finite = np.isfinite(var_null)
    v0 = np.where(finite, var_null, 0.0)
    s1 = v0.sum(axis=0)
    s2 = (v0 * v0).sum(axis=0)
    cnt = finite.sum(axis=0)                            # sims finis par (c, r)
    mu = np.full_like(s1, np.nan)
    sd = np.full_like(s1, np.nan)
    pool = cnt >= 2
    mu[pool] = s1[pool] / cnt[pool]
    sd[pool] = np.sqrt(np.clip(s2[pool] / cnt[pool] - mu[pool] ** 2, 0.0, None))
    valid = pool & np.isfinite(sd) & (sd > 0.0)

    def _counts(sky_map: np.ndarray) -> tuple[int, int]:
        """(comptage triples à faible variance, comptage anneaux anormaux |z|)."""
        var = _variances_from_geometry(sky_map, geom)
        z = np.full_like(var, np.nan)
        z[valid] = (var[valid] - mu[valid]) / sd[valid]
        low = np.isfinite(z) & (z < -z_thresh)           # faible variance (G&P)
        n_triple = int((low.sum(axis=1) >= k_min).sum())
        n_anom = int((np.isfinite(z) & (np.abs(z) > z_thresh)).sum())
        return n_triple, n_anom

    n_triple_data, n_anom_data = _counts(sky)
    sky_clip = _clip_extreme(sky, mask, clip_sigma)
    n_triple_clip, n_anom_clip = _counts(sky_clip)

    # distribution nulle du comptage de triples : chaque sim est évaluée
    # LEAVE-ONE-OUT (μ, σ des n−1 AUTRES sims), exactement comme les données
    # sont hors-échantillon vis-à-vis du pool. Sans ce LOO, la variance de la
    # sim est ramenée dans sa propre normalisation et son comptage est
    # sous-estimé, ce qui biaiserait la PTE des données vers le bas.
    null_triples = np.empty(n_sims, dtype=int)
    for i in range(n_sims):
        vi = var_null[i]
        fin = np.isfinite(vi) & (cnt >= 3)              # ≥2 autres sims + soi
        m = (cnt - fin).astype(float)                   # nombre d'autres sims
        mean_loo = np.full_like(vi, np.nan)
        sd_loo = np.full_like(vi, np.nan)
        mean_loo[fin] = (s1[fin] - vi[fin]) / m[fin]
        var_loo = (s2[fin] - vi[fin] ** 2) / m[fin] - mean_loo[fin] ** 2
        sd_loo[fin] = np.sqrt(np.clip(var_loo, 0.0, None))
        ok = fin & np.isfinite(sd_loo) & (sd_loo > 0.0)
        z = np.full_like(vi, np.nan)
        z[ok] = (vi[ok] - mean_loo[ok]) / sd_loo[ok]
        low = np.isfinite(z) & (z < -z_thresh)
        null_triples[i] = int((low.sum(axis=1) >= k_min).sum())

    config = {
        "nside": int(nside),
        "nside_centers": int(nside_centers),
        "width_deg": float(width_deg),
        "z_thresh": z_thresh,
        "k_min_triples": k_min,
        "clip_sigma": clip_sigma,
        "min_coverage": min_coverage,
        "min_pixels": min_pixels,
        "note_prereg": ("Geler radii_deg, width_deg, z_thresh via aion.prereg "
                        "avant données réelles."),
    }
    return {
        "n_triple_centers": n_triple_data,
        "pte": pte(n_triple_data, null_triples, tail="greater"),
        "n_triple_centers_clipped": n_triple_clip,
        "pte_clipped": pte(n_triple_clip, null_triples, tail="greater"),
        "n_anomalous_rings": n_anom_data,
        "n_anomalous_rings_clipped": n_anom_clip,
        "clip_removed": n_anom_data - n_anom_clip,
        "radii_deg": radii_deg,
        "n_centers": int(geom.n_centers),
        "n_sims": int(n_sims),
        "config": config,
        "claim_ladder": _ringvar_claim_ladder(),
    }


# ---------------------------------------------------------------------------
# Coïncidence de candidats entre deux cartes (Planck / WMAP)
# ---------------------------------------------------------------------------

def _to_vecs(positions: np.ndarray):
    """Convertit (n, 2) directions (theta, phi) en vecteurs unitaires (n, 3)."""
    hp = _require_healpy()
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    if positions.size == 0:
        return np.empty((0, 3), dtype=float)
    return np.asarray(hp.ang2vec(positions[:, 0], positions[:, 1]))


def _count_matches(vec_a: np.ndarray, vec_b: np.ndarray,
                   cos_radius: float) -> int:
    """Nombre de directions de A ayant ≥ 1 direction de B à < match_radius."""
    if vec_a.shape[0] == 0 or vec_b.shape[0] == 0:
        return 0
    cosd = vec_a @ vec_b.T                        # (na, nb) cos de la distance
    return int((cosd >= cos_radius).any(axis=1).sum())


def _random_directions_in_footprint(n: int, mask: np.ndarray | None,
                                    rng: np.random.Generator) -> np.ndarray:
    """`n` vecteurs unitaires uniformes, restreints à l'empreinte du masque.

    `mask=None` → sphère entière. Sinon, tirage par rejet : uniforme sur la
    sphère, conservé si le pixel HEALPix correspondant est non masqué
    (mask > 0,5) — exact, sans quantification aux centres de pixels.
    """
    if n == 0:
        return np.empty((0, 3), dtype=float)
    if mask is None:
        good, nside, accept = None, 0, 1.0
    else:
        hp = _require_healpy()
        mask = np.asarray(mask, dtype=float).ravel()
        nside = hp.npix2nside(mask.size)
        good = mask > 0.5
        accept = float(good.mean())
        if accept <= 0.0:
            raise ValueError("Masque sans pixel valide : impossible de tirer "
                             "le nul dans l'empreinte.")
    chunks: list[np.ndarray] = []
    got = 0
    while got < n:
        m = int(np.ceil((n - got) / accept * 1.5)) + 8
        theta = np.arccos(1.0 - 2.0 * rng.uniform(size=m))
        phi = 2.0 * np.pi * rng.uniform(size=m)
        if good is not None:
            hp = _require_healpy()
            keep = good[hp.ang2pix(nside, theta, phi)]
            theta, phi = theta[keep], phi[keep]
        chunks.append(np.column_stack([np.sin(theta) * np.cos(phi),
                                       np.sin(theta) * np.sin(phi),
                                       np.cos(theta)]))
        got += chunks[-1].shape[0]
    return np.vstack(chunks)[:n]


def coincidence_test(candidates_a: np.ndarray, candidates_b: np.ndarray,
                     match_radius_rad: float, n_sims: int = 1000,
                     rng: np.random.Generator | None = None,
                     mask: np.ndarray | None = None) -> dict:
    """Coïncidence des positions de candidats entre deux cartes (Planck/WMAP).

    Compte combien de candidats de A ont un candidat de B à moins de
    `match_radius_rad`, et compare ce comptage à un nul où les positions de B
    sont RÉ-TIRÉES aléatoirement dans l'empreinte du masque (`n_sims` fois).
    PTE = fraction des tirages nuls dont le comptage ≥ observé.

    L'EMPREINTE EST OBLIGATOIRE dès que les candidats proviennent d'une
    analyse masquée : passer le MÊME masque que le scan. Ré-tirer B sur la
    sphère entière alors que A et B ne peuvent naître que dans la région
    non masquée rend le nul anti-conservateur — deux jeux de candidats
    INDÉPENDANTS confinés à la même empreinte (fsky 0,6-0,8 pour un masque
    CMB réaliste) seraient déclarés « coïncidents ». `mask=None` (sphère
    entière) n'est légitime que pour des candidats plein ciel.

    AVERTISSEMENT SCIENTIFIQUE — PARAMÈTRES À GELER via aion.prereg.
    C'est le test décisif JAMAIS réalisé dans la littérature : l'argument
    résiduel le plus fort d'An et al. v5 est la coïncidence des 5 points les
    plus forts entre Planck 70 GHz et WMAP, jamais évaluée contre le nul
    APPROPRIÉ. Le nul « positions aléatoires dans l'empreinte » implémenté ici
    réfute seulement l'hypothèse « aucune relation spatiale » : une PTE basse
    n'implique PAS la CCC, car Planck et WMAP observent le MÊME ciel CMB — des
    extrêmes gaussiens COMMUNS coïncident nécessairement. Le nul décisif est
    « même réalisation gaussienne + bruits indépendants Planck/WMAP passés
    dans le pipeline complet » ; `match_radius_rad`, le seuil de candidats et
    l'empreinte des tirages nuls doivent être PRÉ-ENREGISTRÉS avant de
    toucher aux données.

    Paramètres
    ----------
    candidates_a, candidates_b : (n, 2) directions (theta, phi) en radians
        (p. ex. CCCScanReport.positions()).
    match_radius_rad : rayon d'appariement angulaire.
    n_sims : nombre de tirages nuls.
    rng : générateur numpy (défaut : graine fixe 2026).
    mask : carte HEALPix de l'empreinte des candidats (>0,5 = valide) — le
        même masque que celui du scan ; None = sphère entière.

    Retour (dict) : « n_match_observed », « pte », « null_mean », « null_std »,
    « match_radius_rad », « n_a », « n_b », « n_sims », « fsky_footprint »,
    « note » (rappel prereg / ciel partagé), « claim_ladder ».
    """
    rng = rng or np.random.default_rng(2026)
    vec_a = _to_vecs(candidates_a)
    vec_b = _to_vecs(candidates_b)
    n_a, n_b = vec_a.shape[0], vec_b.shape[0]
    cos_radius = float(np.cos(match_radius_rad))
    fsky = (1.0 if mask is None
            else float((np.asarray(mask, dtype=float).ravel() > 0.5).mean()))

    n_obs = _count_matches(vec_a, vec_b, cos_radius)
    null = np.empty(n_sims, dtype=int)
    for i in range(n_sims):
        if n_b == 0 or n_a == 0:
            null[i] = 0
            continue
        rand_b = _random_directions_in_footprint(n_b, mask, rng)
        null[i] = _count_matches(vec_a, rand_b, cos_radius)

    ladder = ClaimLadder(
        question_origine=(
            "La coïncidence des candidats points de Hawking entre deux cartes "
            "CMB (Planck/WMAP) est-elle plus forte que le hasard ?"),
        proxy_mesure=(
            "Nombre de candidats de A appariés à un candidat de B sous "
            "`match_radius_rad`, vs positions de B ré-tirées aléatoirement "
            "dans l'empreinte du masque."),
        positif_implique=(
            "Les positions des candidats des deux cartes sont spatialement "
            "corrélées au-delà du hasard."),
        positif_n_implique_pas=(
            "N'implique PAS la CCC : Planck et WMAP observent le MÊME ciel, "
            "donc les extrêmes gaussiens communs coïncident nécessairement — "
            "le nul décisif est « ciel gaussien partagé + bruits indépendants »,"
            " à geler via aion.prereg."),
        negatif_implique=(
            "Les candidats des deux cartes ne coïncident pas plus que des "
            "positions aléatoires."),
        puissance_du_test="dépend du nombre de candidats et de match_radius_rad.",
    ).to_dict()

    return {
        "n_match_observed": int(n_obs),
        "pte": pte(float(n_obs), null.astype(float), tail="greater"),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "match_radius_rad": float(match_radius_rad),
        "n_a": int(n_a),
        "n_b": int(n_b),
        "n_sims": int(n_sims),
        "fsky_footprint": fsky,
        "note": ("Nul = positions B aléatoires dans l'empreinte du masque "
                 "(réfute « aucune relation spatiale »). Le nul décisif "
                 "Planck/WMAP est le ciel gaussien PARTAGÉ ; geler "
                 "match_radius_rad, le seuil et l'empreinte via aion.prereg."),
        "claim_ladder": ladder,
    }


# ---------------------------------------------------------------------------
# Nul DÉCISIF « ciel partagé » de la coïncidence Planck × WMAP
# ---------------------------------------------------------------------------

def shared_sky_coincidence_null(cl, nside, mask, match_radius_rad,
                                noise_sigma_a=0.0, noise_sigma_b=0.0,
                                top_k=12, n_null=20, scan_kwargs=None,
                                observed_count: int | None = None,
                                rng: np.random.Generator | None = None) -> dict:
    """Nul décisif de la coïncidence Planck × WMAP : ciel gaussien PARTAGÉ.

    Pourquoi CE nul est LE nul décisif du débat (An et al. v5)
    ---------------------------------------------------------
    L'argument résiduel le plus fort d'An, Meissner, Nurowski & Penrose (v5)
    n'est plus la significativité d'une seule carte — effondrée à ~1σ après le
    look-elsewhere de Jow & Scott 2020 — mais la COÏNCIDENCE des points de
    Hawking candidats les plus forts entre Planck 70 GHz et WMAP. `coincidence_test`
    ne la confronte qu'à un nul « positions de B aléatoires dans l'empreinte »,
    qui réfute seulement « aucune relation spatiale ». Or Planck et WMAP
    observent le MÊME ciel CMB : les extrêmes gaussiens COMMUNS aux deux cartes
    coïncident NÉCESSAIREMENT, sans aucune physique nouvelle. Le nul approprié —
    annoncé dans la docstring de `coincidence_test`, jamais réalisé dans la
    littérature — est donc : « une même réalisation gaussienne, vue par deux
    instruments à bruits INDÉPENDANTS, repassée dans le pipeline complet ».
    C'est ce que construit cette fonction. Un comptage observé AU-DESSUS de
    cette distribution nulle est la première réfutation de « les coïncidences
    s'expliquent par le ciel gaussien partagé + bruit ».

    Procédure (pour chaque réalisation nulle, n_null au total)
    ---------------------------------------------------------
    1. UN ciel CMB partagé ``sky = gaussian_sky(cl, nside, rng)`` (même recette,
       même fenêtre de pixel, que le nul « mort » interne des scans).
    2. carte A = sky + bruit blanc gaussien pixel σ=noise_sigma_a ; carte B =
       sky + bruit blanc gaussien pixel σ=noise_sigma_b, bruits INDÉPENDANTS
       (le seul écart entre A et B est le bruit d'instrument, pas le ciel).
    3. scan des DEUX cartes par `hawking_point_scan` avec la MÊME config
       (mask, scales, nside_centers, n_sims internes via scan_kwargs) —
       l'invariant « pipeline identique » du débat CCC, appliqué aussi entre
       les deux expériences.
    4. top_k candidats les plus forts de chaque carte (pente normalisée la plus
       NÉGATIVE, comme le contrôle positif de coincidence_test) puis comptage
       d'appariements sous `match_radius_rad` (réutilise `_count_matches`).

    Coût réel du test
    -----------------
    Chaque réalisation nulle = DEUX scans complets, chacun synthétisant ses
    propres ``scan_kwargs['n_sims']`` ciels gaussiens de normalisation. Le coût
    total est donc ``n_null × 2 × (coût d'un hawking_point_scan)``, la synthèse
    des sims internes dominant. C'est la structure de coût irréductible de ce
    nul : contrairement au nul « positions aléatoires » de coincidence_test
    (quasi gratuit), il faut re-scanner deux cartes par réalisation.

    Mode mock vs production
    -----------------------
    Le bruit blanc gaussien scalaire (noise_sigma_a/b) est le MODE MOCK. En
    production, on le remplace par les simulations de bruit d'INSTRUMENT —
    FFP10 pour Planck, sims de bruit WMAP — additionnées au ciel partagé,
    afin de capturer le bruit anisotrope corrélé au balayage ; le reste du
    pipeline (scans, top_k, appariement) est inchangé.

    Ce qu'un positif réfute — et n'implique toujours PAS
    ---------------------------------------------------
    Un comptage observé au-dessus de cette distribution réfute « les
    coïncidences s'expliquent par le ciel gaussien partagé + bruit ». Il
    n'implique TOUJOURS PAS la CCC : des avant-plans galactiques CORRÉLÉS entre
    expériences (mêmes structures d'émission dans les deux cartes) et des
    systématiques COMMUNES (fenêtres de pixel, résidus de séparation de
    composantes) produisent le même excès. Voir `claim_ladder`.

    Paramètres
    ----------
    cl : spectre C_ell du ciel partagé ET du nul interne des scans (mêmes que
        `hawking_point_scan`).
    nside : résolution HEALPix des cartes A et B.
    mask : masque booléen (12·nside²,), True = observé — le MÊME passé aux deux
        scans et à l'appariement.
    match_radius_rad : rayon d'appariement angulaire (à geler via aion.prereg).
    noise_sigma_a, noise_sigma_b : écart-type du bruit blanc pixel de A et B,
        dans les unités de la carte (0 = aucun bruit ; si les deux sont nuls,
        A ≡ B et le test dégénère — le bruit indépendant est ce qui distingue
        les deux « instruments »).
    top_k : nombre de candidats les plus forts retenus par carte.
    n_null : nombre de réalisations nulles (chacune = 2 scans complets).
    scan_kwargs : réglages passés à `hawking_point_scan` (nside_centers, scales,
        n_sims) ; défauts délégués à hawking_point_scan (nside_centers=16,
        scales=DEFAULT_SCALES, n_sims=100). sky/mask/cl/rng restent pilotés ici.
    observed_count : comptage d'appariements MESURÉ sur les vraies cartes
        (Planck/WMAP). Si fourni, « pte » = PTE conservatrice (queue droite) du
        comptage observé face à la distribution nulle ciel-partagé ; sinon None.
    rng : générateur numpy (défaut : graine fixe 2027) ; graines dérivées
        déterministes.

    Retour (dict) : « null_counts » (array n_null), « null_mean », « null_std »,
    « observed_count », « pte » (ou None), « match_radius_rad », « top_k »,
    « n_null », « fsky_footprint », « config » (à geler via aion.prereg),
    « claim_ladder ».
    """
    hp = _require_healpy()
    rng = rng or np.random.default_rng(2027)
    mask = np.asarray(mask, dtype=bool)
    npix = hp.nside2npix(nside)
    if mask.size != npix:
        raise ValueError("mask doit couvrir 12*nside**2 pixels.")
    if n_null < 1:
        raise ValueError("n_null doit être >= 1.")

    cos_radius = float(np.cos(match_radius_rad))

    # config de scan appliquée à l'IDENTIQUE aux deux cartes (invariant du
    # débat CCC, étendu à la comparaison inter-expériences). Les défauts
    # délèguent à hawking_point_scan ; sky/mask/cl/rng restent sous notre
    # contrôle et ne peuvent être surchargés par l'appelant.
    scan_cfg = {"nside_centers": 16, "n_sims": 100}
    if scan_kwargs:
        forbidden = {"sky", "mask", "cl", "rng"} & set(scan_kwargs)
        if forbidden:
            raise ValueError(
                f"scan_kwargs ne doit pas contenir {sorted(forbidden)} : ces "
                "arguments sont pilotés par shared_sky_coincidence_null.")
        scan_cfg.update(scan_kwargs)

    # graines dérivées déterministes (idiome du module : rng.integers ->
    # default_rng). 4 colonnes par réalisation : ciel partagé, bruit A, bruit B,
    # banc de sims interne. Les bruits A/B sont INDÉPENDANTS (les deux
    # « instruments »), MAIS les deux scans partagent le MÊME banc de sims
    # internes : la normalisation σ par direction est une fonction déterministe
    # de (mask, scales, cl) à la limite grand n_sims ; partager le banc au petit
    # n_sims du mock retire cette variance d'échantillonnage de nuisance, si
    # bien que la coïncidence reflète le CIEL PARTAGÉ (l'objet du test) et non
    # le tirage des sims. À n_sims de production ce choix est sans effet
    # (σ converge) ; à bruit nul il garantit A ≡ B => coïncidence pleine.
    seeds = rng.integers(0, 2**32 - 1, size=(n_null, 4))
    null_counts = np.empty(n_null, dtype=int)
    for i in range(n_null):
        sky = gaussian_sky(cl, nside,
                           rng=np.random.default_rng(int(seeds[i, 0])))
        map_a = sky.copy()
        map_b = sky.copy()
        if noise_sigma_a > 0.0:
            map_a += np.random.default_rng(int(seeds[i, 1])).normal(
                scale=noise_sigma_a, size=npix)
        if noise_sigma_b > 0.0:
            map_b += np.random.default_rng(int(seeds[i, 2])).normal(
                scale=noise_sigma_b, size=npix)
        rep_a = hawking_point_scan(
            map_a, mask, cl,
            rng=np.random.default_rng(int(seeds[i, 3])), **scan_cfg)
        rep_b = hawking_point_scan(
            map_b, mask, cl,
            rng=np.random.default_rng(int(seeds[i, 3])), **scan_cfg)
        vec_a = _to_vecs(rep_a.positions()[:top_k])
        vec_b = _to_vecs(rep_b.positions()[:top_k])
        null_counts[i] = _count_matches(vec_a, vec_b, cos_radius)

    fsky = float((mask.astype(float) > 0.5).mean())
    pte_observed = (None if observed_count is None
                    else pte(float(observed_count), null_counts.astype(float),
                             tail="greater"))

    scan_cfg_repr = dict(scan_cfg)
    if scan_cfg_repr.get("scales") is not None:
        scan_cfg_repr["scales"] = [(float(a), float(b_))
                                   for a, b_ in scan_cfg_repr["scales"]]
    config = {
        "nside": int(nside),
        "match_radius_rad": float(match_radius_rad),
        "noise_sigma_a": float(noise_sigma_a),
        "noise_sigma_b": float(noise_sigma_b),
        "noise_model": "bruit blanc gaussien pixel scalaire (mode mock)",
        "top_k": int(top_k),
        "n_null": int(n_null),
        "scan_kwargs": scan_cfg_repr,
        "fsky_footprint": fsky,
        "note_prereg": ("Geler match_radius_rad, top_k, le seuil de candidats "
                        "du scan et le modèle de bruit via aion.prereg avant "
                        "données réelles ; en production, remplacer le bruit "
                        "blanc par les sims FFP10 (Planck) et WMAP."),
    }
    ladder = ClaimLadder(
        question_origine=(
            "La coïncidence des points de Hawking candidats entre Planck et "
            "WMAP dépasse-t-elle ce qu'un MÊME ciel gaussien, observé par les "
            "deux expériences à bruits indépendants, produit nécessairement ?"),
        proxy_mesure=(
            "Nombre de candidats de A appariés à un candidat de B sous "
            "match_radius_rad, comparé à la distribution de ce comptage sur des "
            "réalisations « ciel gaussien PARTAGÉ + bruits blancs indépendants "
            "A/B », chacune repassée dans le pipeline hawking_point_scan complet."),
        positif_implique=(
            "La coïncidence observée dépasse ce que le ciel gaussien commun aux "
            "deux expériences explique : les positions partagées ne sont pas de "
            "simples extrêmes gaussiens communs."),
        positif_n_implique_pas=(
            "N'implique PAS la CCC : des avant-plans galactiques CORRÉLÉS entre "
            "expériences (mêmes structures d'émission) et des systématiques "
            "COMMUNES (fenêtres de pixel, résidus de séparation de composantes) "
            "produisent le même excès ; réplication et modèle de bruit "
            "d'instrument (FFP10 / sims WMAP) requis."),
        negatif_implique=(
            "La coïncidence observée est compatible avec le ciel gaussien "
            "partagé + bruit : l'argument résiduel d'An et al. v5 (coïncidence "
            "des points les plus forts Planck/WMAP) s'explique sans nouvelle "
            "physique."),
        puissance_du_test=(
            "calibrable par injection de points de Hawking PARTAGÉS (contrôle "
            "positif) ; dépend de top_k, match_radius_rad et du niveau de bruit."),
    ).to_dict()

    return {
        "null_counts": null_counts,
        "null_mean": float(null_counts.mean()),
        "null_std": float(null_counts.std()),
        "observed_count": (None if observed_count is None
                           else int(observed_count)),
        "pte": pte_observed,
        "match_radius_rad": float(match_radius_rad),
        "top_k": int(top_k),
        "n_null": int(n_null),
        "fsky_footprint": fsky,
        "config": config,
        "claim_ladder": ladder,
    }


# ---------------------------------------------------------------------------
# Empilement de profils radiaux
# ---------------------------------------------------------------------------

def stack_profiles(sky: np.ndarray, candidates: np.ndarray,
                   r_max_deg: float = 3.0, n_bins: int = 30) -> dict:
    """Profil radial de température empilé autour des candidats.

    Pour chaque direction candidate, extrait la température des pixels dans un
    disque de rayon `r_max_deg`, puis moyenne azimutalement et empile sur tous
    les candidats (bins de distance angulaire réguliers 0..r_max_deg). Un
    empilement de points de Hawking décroît avec le rayon (centre chaud) ; c'est
    aussi le socle du test de polarisation E de Jow & Scott (non implémenté ici,
    qui exige les cartes Q/U — voir la signature 3 de ccc-penrose.json).

    Paramètres
    ----------
    sky : carte HEALPix de température.
    candidates : (n, 2) directions (theta, phi) en radians.
    r_max_deg : rayon maximal du profil en degrés.
    n_bins : nombre de bins radiaux.

    Retour (dict) : « r_deg » (centres des bins), « profile » (T moyen par bin),
    « profile_err » (erreur sur la moyenne), « n_candidates », « n_pixels »
    (effectif par bin), « r_max_deg », « n_bins ».
    """
    hp = _require_healpy()
    sky = np.asarray(sky, dtype=float)
    nside = hp.npix2nside(sky.size)
    positions = np.atleast_2d(np.asarray(candidates, dtype=float))
    edges = np.linspace(0.0, r_max_deg, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    r_max_rad = np.radians(r_max_deg)

    dists: list[np.ndarray] = []
    temps: list[np.ndarray] = []
    n_cand = 0
    if positions.size:
        for theta, phi in positions:
            vec = hp.ang2vec(theta, phi)
            pix = hp.query_disc(nside, vec, r_max_rad)
            if pix.size == 0:
                continue
            pvec = np.asarray(hp.pix2vec(nside, pix))
            d = np.degrees(np.arccos(np.clip(vec @ pvec, -1.0, 1.0)))
            dists.append(d)
            temps.append(sky[pix])
            n_cand += 1

    profile = np.full(n_bins, np.nan)
    err = np.full(n_bins, np.nan)
    n_pix = np.zeros(n_bins, dtype=int)
    if n_cand:
        d_all = np.concatenate(dists)
        t_all = np.concatenate(temps)
        mean, _, _ = binned_statistic(d_all, t_all, statistic="mean",
                                      bins=edges)
        std, _, _ = binned_statistic(d_all, t_all, statistic="std", bins=edges)
        cnt, _, _ = binned_statistic(d_all, t_all, statistic="count",
                                     bins=edges)
        profile = mean
        n_pix = cnt.astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            err = np.where(cnt > 0, std / np.sqrt(cnt), np.nan)

    return {
        "r_deg": centers,
        "profile": profile,
        "profile_err": err,
        "n_candidates": n_cand,
        "n_pixels": n_pix,
        "r_max_deg": float(r_max_deg),
        "n_bins": int(n_bins),
    }
