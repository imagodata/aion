"""aion.cosmology.blackholes — Trous noirs vérifiables + prédiction de Smolin.

Le contrepoint « science qui marche » du projet : après les modules dont les
verdicts restent ténus (CCC, holographie, réflexivité...), voici DEUX tests
réellement tranchables, adossés à des données publiques et à des prédictions
falsifiables — l'angle mort n°1 de la critique de complétude (les trous noirs
comme objets physiques testables, pas seulement les « univers de Penrose »).

  1. `area_theorem_test` — théorème des aires de Hawking (seconde loi des trous
     noirs) : lors d'une fusion binaire, l'aire de l'horizon final ne peut être
     inférieure à la somme des aires initiales. Première preuve : Isi, Farr,
     Giesler, Scheel & Teukolsky (2021, PRL 127, 011103), GW150914, P > 95 %.
     Meilleure vérification actuelle : LVK 2025 (PRL 135, 111403,
     arXiv:2509.08054), GW250114 (SNR record 80), confiance 99,999 % — plus
     une confirmation indépendante hors-collaboration sur GWTC-4.0 (Tang et
     al. 2026, Science Bulletin, arXiv:2509.03480, GW230814 ≳ 99,5 %). Ce
     module reproduit ce calcul à partir des échantillons postérieurs publics
     (GWOSC / GWTC) : postérieurs (masse, spin) → aires de Kerr → probabilité
     que l'aire croisse.

  2. `smolin_mmax_posterior` — sélection naturelle cosmologique de Smolin (1997,
     « The Life of the Cosmos » ; reformulée arXiv:1202.3373, 2012). Seule
     prédiction nettement falsifiable du corpus « univers prédictif » : la masse
     maximale des étoiles à neutrons serait ≲ 2 M☉ (l'EOS optimisant la
     production de trous noirs). Chaque masse de pulsar mesurée est une borne
     inférieure bruitée sur M_max ; on en tire la POSTÉRIEURE P(M_max), avec et
     sans les mesures contestées (pulsars « veuves noires », masse dépendante du
     modèle d'irradiation du compagnon).

Politique de verdict (lacune n°11 de `critique.json`) — EN TOUTES LETTRES : ce
module ne renvoie JAMAIS un booléen « réfuté ». Le verdict de Smolin est une
DISTRIBUTION postérieure, rapportée avec ses quantiles (médiane, IC 68/95 %) et
la probabilité P(M_max > seuil), toujours accompagnée de ses variantes
avec/sans mesures contestées. Une prédiction « en forte tension » n'est pas une
prédiction « prouvée fausse » : la nuance est le résultat.

Ce que ce module NE mesure PAS :
  - Pas la structure QUANTIQUE de l'horizon : le théorème des aires est une
    inégalité CLASSIQUE de la relativité générale ; le test ne sonde ni
    l'évaporation de Hawking, ni les corrections quantiques, ni la question
    « le trou noir a-t-il un intérieur ». Un positif confirme une loi
    thermodynamique classique, rien de plus.
  - Pas une réfutation de la sélection naturelle cosmologique EN TANT QU'IDÉE :
    la prédiction M_max ≲ 2 M☉ repose sur une hypothèse auxiliaire d'équation
    d'état (Bethe-Brown à condensat de kaons) ; sa mise en tension ne réfute pas
    le mécanisme de sélection lui-même.
  - Pas une propagation microphysique des systématiques de pulsars : la
    correction de rotation et la dépendance au modèle d'irradiation ne sont PAS
    modélisées point par point — elles sont encapsulées dans le drapeau
    `contested` (variante robuste) et dans les σ fournis. C'est la lacune n°11
    traitée au niveau du protocole, pas un forward-model détaillé. Leçon de
    veille (2026-07-12) : le biais de modélisation optique n'est pas circonscrit
    aux veuves noires — il a aussi touché un pulsar « propre » (J0348+0432,
    révisé de 2,01 à 1,806 M☉ par timing radio pur, Saffer et al. 2025). Le
    drapeau `contested` borne le risque connu, pas le risque inconnu : d'où la
    postérieure toujours rapportée en DEUX variantes.
  - `kerr_horizon_area` rend une aire en unités GÉOMÉTRISÉES (G = c = 1), pas en
    m² : elle ne sert qu'à des comparaisons homogènes (le préfacteur s'annule).

Références : Hawking 1971 (PRL 26, 1344) ; Bardeen, Carter & Hawking 1973
(CMP 31, 161) ; Isi et al. 2021 (PRL 127, 011103, arXiv:2012.04486) ; LVK 2025
(PRL 135, 111403, arXiv:2509.08054, GW250114) ; Tang et al. 2026 (Science
Bulletin, arXiv:2509.03480) ; Smolin 1997 / 2012 (arXiv:1202.3373) ; Fonseca
et al. 2021 (ApJL 915, L12) ; Saffer et al. 2025 (ApJL 983, L20,
arXiv:2412.02850, révision de J0348+0432) ; Antoniadis et al. 2013 (Science
340, 1233232) ; Romani et al. 2022 (ApJL 934, L17) et 2025 (arXiv:2512.05099) ;
Clark et al. 2023 (Nature Astronomy 7, 451, révision de B1957+20).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..stats import ClaimLadder


# ---------------------------------------------------------------------------
# Constantes de référence — la littérature codée pour un appel sans ressaisie
# ---------------------------------------------------------------------------

#: Masse maximale d'étoile à neutrons prédite par la sélection naturelle
#: cosmologique de Smolin, en masses solaires (arXiv:1202.3373, 2012 :
#: « the correct prediction is UML_kaon < 2 M☉ »). C'est le SEUIL de tension,
#: pas un couperet : le verdict reste la postérieure complète.
SMOLIN_PREDICTED_MMAX = 2.0

#: Masses de pulsars les plus lourdes bien mesurées (M☉), avec leur incertitude
#: 1σ, un drapeau `contested` (mesure dépendante du modèle — veuves noires) et
#: leur référence. Exposées pour appeler `smolin_mmax_posterior` sans ressaisir
#: la bibliographie (cf. `reference_arrays`).
REFERENCE_PULSAR_MASSES = [
    {"name": "PSR J0348+0432", "mass": 1.806, "sigma": 0.037,
     "contested": False,
     "reference": "Saffer et al. 2025, ApJL 983, L20 (arXiv:2412.02850 ; "
                  "timing radio CHIME, décroissance orbitale relativiste — "
                  "RÉVISE ~5σ à la baisse la valeur optique 2,01 ± 0,04 "
                  "d'Antoniadis et al. 2013, biaisée par la modélisation "
                  "spectroscopique de la naine blanche compagne)"},
    {"name": "PSR J0740+6620", "mass": 2.08, "sigma": 0.07, "contested": False,
     "reference": "Fonseca et al. 2021, ApJL 915, L12 (délai de Shapiro ; "
                  "confirmée par NICER 2024 à 2,073 ± 0,069)"},
    {"name": "PSR J0952-0607", "mass": 2.35, "sigma": 0.11, "contested": True,
     "reference": "Romani et al. 2025, ApJL (arXiv:2512.05099, resserre le "
                  "σ de Romani et al. 2022, ApJL 934, L17) ; veuve noire — "
                  "masse dépendante du modèle d'irradiation du compagnon, "
                  "dépendance reconnue par les auteurs eux-mêmes (cf. la "
                  "révision de B1957+20 par Clark et al. 2023, Nat. Astron.)"},
]


def reference_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Déballe `REFERENCE_PULSAR_MASSES` en (masses, sigma, contested).

    Convenance pour appeler `smolin_mmax_posterior` directement sur les pulsars
    de référence, sans ressaisir la littérature :

    >>> masses, sigma, contested = reference_arrays()
    >>> res = smolin_mmax_posterior(masses, sigma, contested)

    Retour : trois arrays alignés (masses M☉, sigma M☉, contested booléen).
    """
    masses = np.array([m["mass"] for m in REFERENCE_PULSAR_MASSES], dtype=float)
    sigma = np.array([m["sigma"] for m in REFERENCE_PULSAR_MASSES], dtype=float)
    contested = np.array([m["contested"] for m in REFERENCE_PULSAR_MASSES],
                         dtype=bool)
    return masses, sigma, contested


# ---------------------------------------------------------------------------
# Aire de l'horizon de Kerr
# ---------------------------------------------------------------------------

def kerr_horizon_area(mass: np.ndarray, chi: np.ndarray) -> np.ndarray:
    """Aire de l'horizon d'un trou noir de Kerr, en unités géométrisées.

    Formule fermée (G = c = 1) :

        A = 8π M² (1 + √(1 − χ²))

    où M est la masse et χ = J c / (G M²) ∈ [−1, 1] le spin adimensionné (a/M).
    À χ = 0 on retrouve Schwarzschild, A = 16π M² (avec r_s = 2M, A = 4π r_s²) ;
    à l'extrémalité |χ| = 1, A = 8π M² (l'horizon a rétréci de moitié). L'aire
    est donc monotone DÉCROISSANTE en |χ| : à masse fixée, plus un trou noir
    tourne vite, plus son horizon est petit — le fait central derrière le
    théorème des aires (un spin down libère de la surface).

    Unités : en G = c = 1, M a la dimension d'une longueur (M_géo = G M / c²)
    et A celle d'une longueur². Pour une aire SI en m², multiplier le résultat
    par (G / c²)² si M est en kg, ou convertir M en mètres au préalable. Comme
    `area_theorem_test` ne compare que des aires HOMOGÈNES (A_finale vs somme
    des A_initiales), le préfacteur et le choix d'unité de masse s'annulent :
    on peut y passer des masses en M☉ sans conversion.

    Paramètres
    ----------
    mass : masse(s) M ≥ 0 (scalaire ou array — diffusé avec `chi`).
    chi : spin(s) adimensionné(s), |χ| ≤ 1 (censure cosmique / borne de Kerr).

    Retour : aire(s) A, array de la forme diffusée de `mass` et `chi`.

    Lève ValueError si une masse est négative ou si |χ| > 1 (au-delà de la
    borne de Kerr, l'horizon n'existe pas — singularité nue).
    """
    m = np.asarray(mass, dtype=float)
    c = np.asarray(chi, dtype=float)
    if np.any(m < 0.0):
        raise ValueError("Les masses doivent être positives (M ≥ 0).")
    # tolérance flottante à l'extrémalité : |χ| = 1 exact est admis.
    if np.any(np.abs(c) > 1.0 + 1e-9):
        raise ValueError(
            "Le spin adimensionné doit vérifier |χ| ≤ 1 (borne de Kerr / "
            "censure cosmique) : au-delà, il n'y a pas d'horizon.")
    # clip pour absorber une erreur d'arrondi à |χ| = 1 (√ d'un −0 machine).
    root = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    return 8.0 * np.pi * m * m * (1.0 + root)


# ---------------------------------------------------------------------------
# Théorème des aires de Hawking
# ---------------------------------------------------------------------------

def _sample_quantiles(samples: np.ndarray) -> dict:
    """Quantiles usuels d'un échantillon : médiane et IC 68 % / 95 %."""
    q = np.quantile(samples, [0.025, 0.16, 0.5, 0.84, 0.975])
    return {
        "median": float(q[2]),
        "ci68": (float(q[1]), float(q[3])),
        "ci95": (float(q[0]), float(q[4])),
    }


def area_theorem_test(m1, m2, chi1, chi2, mf, chif) -> dict:
    """Teste le théorème des aires sur des échantillons postérieurs de fusion.

    Le théorème des aires de Hawking (1971 ; seconde loi des trous noirs de
    Bardeen-Carter-Hawking 1973) impose que l'aire totale des horizons ne
    décroît jamais. Pour une fusion binaire de trous noirs, cela se traduit par

        A_finale ≥ A_1 + A_2.

    À partir des échantillons postérieurs JOINTS de (masse, spin) des deux
    corps initiaux et du corps final — tels que fournis par l'inférence
    paramétrique des ondes gravitationnelles (GWOSC / GWTC, données publiques) —
    on estime la probabilité postérieure que l'inégalité soit satisfaite :

        P(A_finale > A_1 + A_2).

    C'est le test d'Isi, Farr, Giesler, Scheel & Teukolsky (2021, PRL 127,
    011103) : sur GW150914, ils trouvent P > 95 %, première vérification
    observationnelle directe du théorème.

    IMPORTANT : les six arrays sont des tirages APPARIÉS de la MÊME postérieure
    jointe — l'échantillon k de `mf`/`chif` correspond aux échantillons k de
    `m1`/`chi1`/`m2`/`chi2`. La comparaison se fait tirage par tirage (elle
    propage les corrélations de la postérieure) ; ils doivent donc avoir la même
    longueur.

    Paramètres
    ----------
    m1, chi1, m2, chi2 : postérieurs (masse, spin) des deux trous noirs
        progéniteurs (arrays de même longueur).
    mf, chif : postérieurs (masse, spin) du trou noir final (mêmes longueurs).

    Retour (dict)
    -------------
    - « prob_area_increase » : P(A_finale > A_1 + A_2) — LA valeur à rapporter ;
    - « n_samples » : nombre de tirages postérieurs ;
    - « delta_area » : quantiles de ΔA = A_finale − (A_1 + A_2), unités
      géométrisées (médiane, IC 68/95 %) ;
    - « area_final » / « area_initial_sum » : quantiles des aires (diagnostic) ;
    - « claim_ladder » : contrat interprétatif (dict) ;
    - « reference », « note ».

    Lève ValueError si les six arrays n'ont pas la même longueur.
    """
    arrs = [np.asarray(a, dtype=float).ravel()
            for a in (m1, chi1, m2, chi2, mf, chif)]
    n = arrs[0].size
    if n == 0:
        raise ValueError("Les postérieurs sont vides.")
    if any(a.size != n for a in arrs):
        raise ValueError(
            "Les six postérieurs doivent avoir la même longueur (tirages "
            "appariés de la postérieure jointe).")
    a1, c1, a2, c2, af, cf = arrs

    area_1 = kerr_horizon_area(a1, c1)
    area_2 = kerr_horizon_area(a2, c2)
    area_f = kerr_horizon_area(af, cf)
    area_init = area_1 + area_2
    delta = area_f - area_init

    prob_increase = float(np.mean(delta > 0.0))

    ladder = ClaimLadder(
        question_origine=("Les trous noirs de la relativité générale sont-ils "
                          "des objets physiques vérifiables (le contrepoint "
                          "« science qui marche ») ?"),
        proxy_mesure=("probabilité postérieure P(A_finale > A_1 + A_2) que "
                      "l'aire de l'horizon croisse lors d'une fusion binaire, "
                      "sur les échantillons postérieurs (masse, spin) de GW"),
        positif_implique=("confirmation observationnelle du théorème des aires "
                          "de Hawking (seconde loi classique des trous noirs) — "
                          "Isi et al. 2021 : P > 95 % sur GW150914"),
        positif_n_implique_pas=("ne sonde PAS la structure quantique de "
                                "l'horizon ni l'évaporation de Hawking : c'est "
                                "une inégalité CLASSIQUE de la RG, pas un test "
                                "de gravité quantique"),
        negatif_implique=("une aire décroissante (P faible) signalerait une "
                          "violation du théorème — nouvelle physique OU, plus "
                          "probablement, une systématique de reconstruction du "
                          "signal (à répliquer avant toute annonce)"),
        puissance_du_test=("fixée par la largeur des postérieurs de masse/spin "
                           "(SNR de l'événement) ; calibrée directement sur les "
                           "échantillons fournis"),
        is_test=True,
    )

    return {
        "prob_area_increase": prob_increase,
        "n_samples": int(n),
        "delta_area": _sample_quantiles(delta),
        "area_final": _sample_quantiles(area_f),
        "area_initial_sum": _sample_quantiles(area_init),
        "claim_ladder": ladder.to_dict(),
        "reference": ("Isi, Farr, Giesler, Scheel & Teukolsky 2021, PRL 127, "
                      "011103 (arXiv:2012.04486, première preuve, GW150914 "
                      "> 95 %) ; LVK 2025, PRL 135, 111403 (arXiv:2509.08054, "
                      "GW250114, 99,999 %) ; postérieurs GWOSC/GWTC publics."),
        "note": ("P proche de 1 confirme le théorème des aires sur cet "
                 "événement ; une P faible est d'abord un signal de "
                 "systématique de reconstruction, à répliquer avant toute "
                 "interprétation en nouvelle physique."),
    }


# ---------------------------------------------------------------------------
# Postérieure M_max de Smolin
# ---------------------------------------------------------------------------

def _mmax_posterior_on_grid(m_grid: np.ndarray, masses: np.ndarray,
                            sigma: np.ndarray) -> np.ndarray:
    """Postérieure normalisée P(M_max) sur `m_grid`, prior plat.

    Vraisemblance = Π_i Φ((M_max − m_i)/σ_i) : chaque mesure de pulsar est une
    borne inférieure bruitée sur M_max (la probabilité que la mesure i soit
    « en dessous » de M_max). On travaille en log via `norm.logcdf` (stable en
    queue gauche profonde, là où Φ sous-déborderait à 0), puis on recentre par
    le maximum avant d'exponentier — sinon le produit sous-déborde sur toute la
    partie basse de la grille. Sans mesure (array vide), le produit vaut 1
    partout et l'on retombe sur le prior uniforme.
    """
    z = (m_grid[:, None] - masses[None, :]) / sigma[None, :]
    loglik = norm.logcdf(z).sum(axis=1)          # (n_grid,) ; vide → zeros
    loglik -= loglik.max()
    dens = np.exp(loglik)
    area = np.trapezoid(dens, m_grid)
    return dens / area


def _grid_quantiles(m_grid: np.ndarray, dens: np.ndarray,
                    qs: np.ndarray) -> np.ndarray:
    """Quantiles d'une densité tabulée sur `m_grid` (CDF trapézoïdale)."""
    cell = 0.5 * (dens[1:] + dens[:-1]) * np.diff(m_grid)
    cdf = np.concatenate([[0.0], np.cumsum(cell)])
    cdf /= cdf[-1]
    return np.interp(qs, cdf, m_grid)


def _summarize_posterior(m_grid: np.ndarray, masses: np.ndarray,
                         sigma: np.ndarray, threshold: float) -> dict:
    """Postérieure + quantiles + P(M_max > seuil) pour un jeu de mesures."""
    dens = _mmax_posterior_on_grid(m_grid, masses, sigma)
    lo95, lo68, med, hi68, hi95 = _grid_quantiles(
        m_grid, dens, np.array([0.025, 0.16, 0.5, 0.84, 0.975]))
    # P(M_max > seuil) = 1 − CDF(seuil), via la même CDF trapézoïdale.
    cell = 0.5 * (dens[1:] + dens[:-1]) * np.diff(m_grid)
    cdf = np.concatenate([[0.0], np.cumsum(cell)])
    cdf /= cdf[-1]
    p_above = float(1.0 - np.interp(threshold, m_grid, cdf))
    return {
        "posterior": dens,
        "n_measurements": int(masses.size),
        "median": float(med),
        "ci68": (float(lo68), float(hi68)),
        "ci95": (float(lo95), float(hi95)),
        "p_above_prediction": p_above,
    }


def smolin_mmax_posterior(masses: np.ndarray, sigma: np.ndarray,
                          contested: np.ndarray, m_grid=None) -> dict:
    """Postérieure de la masse maximale d'étoile à neutrons M_max (Smolin).

    La sélection naturelle cosmologique de Smolin (1997, reformulée
    arXiv:1202.3373, 2012) fait la SEULE prédiction nettement falsifiable du
    corpus « univers prédictif » : l'équation d'état des étoiles à neutrons
    serait celle qui maximise la production de trous noirs, plafonnant M_max
    autour de 2 M☉. Chaque masse de pulsar mesurée m_i ± σ_i est une BORNE
    INFÉRIEURE BRUITÉE sur M_max : si le vrai plafond est M_max, la mesure i
    lui est consistante avec probabilité Φ((M_max − m_i)/σ_i) (la mesure doit
    « tomber en dessous » du plafond). D'où la vraisemblance produit et, avec un
    prior plat sur la grille, la postérieure

        P(M_max) ∝ Π_i Φ((M_max − m_i)/σ_i).

    Cette fonction renvoie DEUX postérieures : l'une sur toutes les mesures,
    l'autre en excluant les mesures `contested` (pulsars « veuves noires », dont
    la masse dépend fortement du modèle d'irradiation du compagnon — cf. la
    révision de B1957+20 de 2,40 à 1,81 M☉ par Clark et al. 2023). C'est la
    réponse à la lacune n°11 de `critique.json` : le biais de sélection des
    veuves noires est traité au niveau du protocole (variante robuste), et le
    VERDICT EST LA DISTRIBUTION — jamais un booléen « réfuté ».

    Nature de la contrainte (à lire) : la vraisemblance Π Φ est monotone
    CROISSANTE en M_max (elle tend vers 1 au-delà de la mesure la plus lourde) ;
    la postérieure est donc une contrainte de type BORNE INFÉRIEURE. Sa masse se
    concentre juste au-dessus du pulsar le plus lourd bien mesuré, mais sa QUEUE
    HAUTE est dominée par le prior (le haut de `m_grid`) : les quantiles
    supérieurs se lisent « M_max ≳ x », pas « M_max ≈ x ». La grille par défaut
    court de 1,0 à 3,0 M☉ (plancher réaliste des étoiles à neutrons → limite
    causale ~3 M☉ au-delà de laquelle aucune EOS ne tient) ; passer une
    `m_grid` explicite pour d'autres priors.

    Paramètres
    ----------
    masses : (k,) masses de pulsars mesurées, en M☉.
    sigma : (k,) incertitudes 1σ associées, en M☉ (> 0).
    contested : (k,) booléens — True pour les mesures dépendantes du modèle
        (veuves noires) à exclure de la variante robuste.
    m_grid : grille de M_max (M☉), croissante, ≥ 2 points ; par défaut
        np.linspace(1.0, 3.0, 2001).

    Retour (dict)
    -------------
    - « m_grid » : la grille employée ;
    - « with_contested » / « without_contested » : chacune un dict
      {posterior, n_measurements, median, ci68, ci95, p_above_prediction} ;
    - « prediction_smolin » : le seuil de tension (= SMOLIN_PREDICTED_MMAX) ;
    - « reference_masses » : REFERENCE_PULSAR_MASSES (bibliographie) ;
    - « claim_ladder », « note ».

    Lève ValueError si les longueurs diffèrent, si un σ ≤ 0, ou si `m_grid`
    n'est pas croissante avec ≥ 2 points.
    """
    masses = np.asarray(masses, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    contested = np.asarray(contested, dtype=bool).ravel()
    if not (masses.size == sigma.size == contested.size):
        raise ValueError("masses, sigma et contested doivent avoir la même "
                         "longueur.")
    if masses.size == 0:
        raise ValueError("Fournir au moins une mesure de masse.")
    if np.any(sigma <= 0.0):
        raise ValueError("Les incertitudes σ doivent être strictement "
                         "positives.")

    if m_grid is None:
        m_grid = np.linspace(1.0, 3.0, 2001)
    else:
        m_grid = np.asarray(m_grid, dtype=float).ravel()
        if m_grid.size < 2 or np.any(np.diff(m_grid) <= 0.0):
            raise ValueError("m_grid doit être strictement croissante avec au "
                             "moins deux points.")

    keep = ~contested
    with_all = _summarize_posterior(m_grid, masses, sigma,
                                    SMOLIN_PREDICTED_MMAX)
    without = _summarize_posterior(m_grid, masses[keep], sigma[keep],
                                   SMOLIN_PREDICTED_MMAX)

    ladder = ClaimLadder(
        question_origine=("L'univers est-il sélectionné pour maximiser sa "
                          "production de trous noirs (sélection naturelle "
                          "cosmologique de Smolin) ?"),
        proxy_mesure=("postérieure de la masse maximale des étoiles à neutrons "
                      "M_max, contrainte par les masses de pulsars mesurées "
                      "(bornes inférieures bruitées, vraisemblance Π Φ)"),
        positif_implique=("une M_max nettement supérieure à ~2 M☉ met en forte "
                          "TENSION la prédiction falsifiable de Smolin "
                          "(UML_kaon < 2 M☉, arXiv:1202.3373)"),
        positif_n_implique_pas=("ne « réfute » PAS la sélection naturelle "
                                "cosmologique comme idée (hypothèse auxiliaire "
                                "d'EOS Bethe-Brown) ; et les masses de veuves "
                                "noires restent dépendantes du modèle — d'où la "
                                "variante robuste sans mesures contestées"),
        negatif_implique=("une M_max compatible avec ~2 M☉ laisserait la "
                          "prédiction de Smolin viable"),
        puissance_du_test=("fixée par la précision des masses et le traitement "
                           "des systématiques (rotation, irradiation des "
                           "compagnons) ; le verdict est une DISTRIBUTION, "
                           "jamais un booléen « réfuté »"),
        is_test=True,
    )

    return {
        "m_grid": m_grid,
        "with_contested": with_all,
        "without_contested": without,
        "prediction_smolin": SMOLIN_PREDICTED_MMAX,
        "reference_masses": REFERENCE_PULSAR_MASSES,
        "claim_ladder": ladder.to_dict(),
        "note": ("Verdict = distribution, PAS un booléen « réfuté » (lacune "
                 "n°11). La postérieure est une contrainte de borne inférieure "
                 "sur M_max : sa queue haute est dominée par le prior/grille. "
                 "Comparer with_contested et without_contested — l'écart mesure "
                 "l'influence des masses de veuves noires dépendantes du "
                 "modèle."),
    }
