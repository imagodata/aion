"""aion.observer.selfobservation — Chronologie du budget informationnel d'auto-observation.

Rendre le diagramme en U de Wheeler (l'œil qui regarde l'univers qui l'a
engendré ; Wheeler 1990, « Information, Physics, Quantum ») quantitatif et
daté : à chaque époque cosmique, quel rapport entre l'information qu'un
sous-système interne hors équilibre peut physiquement acquérir et traiter
(bornes de Landauer 1961, Bekenstein 1981, Lloyd 2002) et l'information
totale de l'univers observable (entropie de l'horizon, Gibbons & Hawking
1977) ? La courbe μ(z) = B_obs(z)/B_tot(z) est une chronologie de BORNES,
encadrée par deux extrêmes : un univers computationnellement saturé (borne
de Lloyd, ~10^120 opérations sur ~10^90-10^122 bits) en haut, une biosphère
isolée en bas. La physique sous-jacente est établie — le coût de Landauer
est vérifié expérimentalement (Bérut et al. 2012, Nature 483, 187) et son
extension à l'horizon cosmologique est étudiée (Krauss & Starkman 2004 ;
Trivedi 2024, arXiv:2407.15231) — mais la position réelle de l'univers
entre les deux bornes est inconnue.

Le théorème de Wolpert (2008, Physica D 237, 1257 ; vérifié sur le texte
formel) fixe le plafond logique : aucune réalité ne peut contenir deux
« dispositifs d'inférence forte » qui se prédisent mutuellement avec
certitude, et aucun dispositif ne peut s'inférer fortement lui-même — toute
auto-modélisation cosmique est donc nécessairement partielle, ce que μ « 1
exprime quantitativement.

GARDE-FOU INTERPRÉTATIF — ce module ne mesure RIEN. Conformément à la
recommandation n°10 de la critique de complétude, TOUTES les sorties sont
étiquetées NOT_A_TEST (``is_test=False`` dans leur claim ladder) et ne
participent jamais à la batterie statistique d'AION :

* `mu_of_z` ne détecte aucune auto-observation : c'est un calcul de bornes
  reproductible (constantes CODATA via scipy.constants, paramètres Planck
  2018), pas un test d'hypothèse — le « nul » épistémique μ = 0 (univers
  sans sous-système auto-modélisant) n'est PAS testé ;
* `first_possible_observers` est un recensement documentaire de jalons
  publiés, pas une datation : la fenêtre thermique de Loeb (2014) est une
  borne de possibilité, et la fenêtre z ≲ 1 une extrapolation à échantillon
  de taille 1 (la Terre) ;
* `delayed_choice_context` rappelle que l'unique ancrage expérimental de
  l'« univers participatif » — l'expérience à choix retardé, RÉALISÉE par
  Jacques et al. (2007, Science 315, 966) — est intégralement compatible
  avec la mécanique quantique standard SANS rétrocausalité (lacune n°4 de
  la critique) : la thèse ontologique de Wheeler n'a aucune prédiction
  discriminante et n'est donc pas testable.

Références principales : Wheeler 1990 ; Lloyd 2002 (PRL 88, 237901) ;
Bekenstein 1981 (PRD 23, 287) ; Gibbons & Hawking 1977 (PRD 15, 2738) ;
Landauer 1961 (IBM J. Res. Dev. 5, 183) ; Bérut et al. 2012 (Nature 483,
187) ; Krauss & Starkman 2004 (astro-ph/0404510) ; Loeb 2014 (Int. J.
Astrobiology 13, 337) ; Wolpert 2008 (Physica D 237, 1257) ; Planck
Collaboration VI 2020 (A&A 641, A6).
"""
from __future__ import annotations

import numpy as np
from scipy import constants as _cst

from aion.stats import ClaimLadder

# ---------------------------------------------------------------------------
# Constantes physiques — chaque nombre avec sa référence
# ---------------------------------------------------------------------------

_C = _cst.c                    # 299 792 458 m/s — exact (SI 2019)
_HBAR = _cst.hbar              # 1.054 571 817e-34 J s — exact (SI 2019)
_G = _cst.G                    # 6.674 30e-11 m³ kg⁻¹ s⁻² — CODATA 2018
_K_B = _cst.k                  # 1.380 649e-23 J/K — exact (SI 2019)
_SIGMA_SB = _cst.Stefan_Boltzmann  # 5.670 374 419e-8 W m⁻² K⁻⁴ — exact (SI 2019)
_LN2 = float(np.log(2.0))

# Longueur de Planck l_P = sqrt(ħG/c³) = 1.616 255e-35 m (CODATA 2018).
_L_PLANCK = float(np.sqrt(_HBAR * _G / _C**3))

# Mégaparsec : pc = 648 000/π ua (résolution IAU 2015 B2, ua exacte).
_MPC = _cst.parsec * 1e6       # 3.085 677 581e22 m × 1e6
# Gigaannée en secondes (année julienne de 365.25 jours, convention IAU).
_GYR = _cst.Julian_year * 1e9  # 3.155 76e16 s

# --- Cosmologie : jeu de paramètres « Planck18 » (celui d'astropy) ---------
# Planck Collaboration VI (2020), A&A 641, A6, table 2, colonne
# TT,TE,EE+lowE+lensing+BAO.
_H0_KM_S_MPC = 67.66           # km/s/Mpc
_OMEGA_M0 = 0.30966            # densité de matière (CDM + baryons)
# T_CMB aujourd'hui : Fixsen (2009), ApJ 707, 916 — 2.7255 ± 0.0006 K.
_T_CMB0_K = 2.7255
# Nombre effectif d'espèces de neutrinos : Mangano et al. (2005),
# Nucl. Phys. B 729, 221.
_NEFF = 3.046

_H0_SI = _H0_KM_S_MPC * 1e3 / _MPC                      # s⁻¹
_RHO_CRIT0 = 3.0 * _H0_SI**2 / (8.0 * np.pi * _G)       # kg/m³ (~8.6e-27)
# Densité de photons : u_γ = (4σ/c) T⁴ → Ω_γ0 ≈ 5.40e-5 (dérivée, pas
# recopiée — cohérente avec astropy.cosmology.Planck18.Ogamma0).
_OMEGA_G0 = (4.0 * _SIGMA_SB * _T_CMB0_K**4 / _C) / (_RHO_CRIT0 * _C**2)
# Radiation totale avec neutrinos RELATIVISTES SANS MASSE :
# Ω_r = Ω_γ (1 + 0.2271 N_eff). Approximation documentée : astropy Planck18
# porte un neutrino massif de 0.06 eV ; l'écart sur H(z) est < 0.3 % pour
# z ≤ 30 — négligeable pour des bornes en ordres de grandeur.
_OMEGA_R0 = _OMEGA_G0 * (1.0 + 0.2271 * _NEFF)
_OMEGA_L0 = 1.0 - _OMEGA_M0 - _OMEGA_R0                 # platitude (Planck18)

# Densité d'entropie de radiation aujourd'hui : photons
# s_γ = (4π²/45) k_B (k_B T/ħc)³ (Kolb & Turner 1990, eq. 3.54), plus
# neutrinos s_ν/s_γ = (7/8)·3·(4/11) = 21/22 — soit s_rad ≈ 2.9e9 k_B/m³.
_S_GAMMA0 = (4.0 * np.pi**2 / 45.0) * _K_B * (_K_B * _T_CMB0_K / (_HBAR * _C))**3
_S_RAD0 = _S_GAMMA0 * (1.0 + (7.0 / 8.0) * 3.0 * (4.0 / 11.0))

# --- Observateur étalon (planète tellurique insolée) ------------------------
# Constante solaire : 1361 W/m² (Kopp & Lean 2011, GRL 38, L01706 :
# TSI = 1360.8 ± 0.5 W/m² au minimum solaire de 2008).
_SOLAR_CONSTANT_W_M2 = 1361.0
# Rayon terrestre moyen (IUGG) : 6 371 km.
_R_EARTH_M = 6.371e6
# Puissance interceptée par la section efficace πR⊕² ≈ 1.74e17 W — la valeur
# « L = 1.7e17 W » de la signature μ(z) (recherche réflexivité).
_P_OBSERVER_W = _SOLAR_CONSTANT_W_M2 * np.pi * _R_EARTH_M**2
# Température de fonctionnement de l'observateur étalon : température
# moyenne de surface de la Terre, ~288 K (ère préindustrielle, GIEC AR6).
_T_OBSERVER_K = 288.0
# Durée d'intégration : vie de séquence principale d'une étoile de type
# solaire, ~10 Gyr (Sackmann, Boothroyd & Kraemer 1993, ApJ 418, 457).
_T_STAR_GYR = 10.0

# --- Modèle coarse-grained de l'univers observable --------------------------
# Choix ARBITRAIRES affichés comme tels : une cellule comobile de 1 Mpc
# (échelle de transition linéaire/non-linéaire aujourd'hui) décrite par
# 64 bits (un flottant double). Seule l'échelle relative est informative.
_CELL_COMOVING_MPC = 1.0
_BITS_PER_CELL = 64.0

# ---------------------------------------------------------------------------
# Âges cosmiques : astropy optionnel, table Planck18 codée en dur en repli
# ---------------------------------------------------------------------------

# Âges de l'univers t(z) en Gyr pour la cosmologie Planck18, calculés avec
# astropy.cosmology.Planck18.age(z) (astropy 7.1) et codés en dur pour que
# le module reste 100 % numpy/scipy quand astropy est absent.
_AGE_TABLE_Z = np.array([0.0, 0.5, 1.0, 2.0, 6.0, 10.0, 20.0, 30.0])
_AGE_TABLE_GYR = np.array([13.786885, 8.5906458, 5.8513433, 3.2768304,
                           0.92926495, 0.47141478, 0.17811163, 0.098957558])


def _e_of_z(z: np.ndarray) -> np.ndarray:
    """Fonction de Hubble réduite E(z) = H(z)/H0, ΛCDM plat Planck18.

    E²(z) = Ω_r0 (1+z)⁴ + Ω_m0 (1+z)³ + Ω_Λ0, neutrinos traités comme
    radiation sans masse (écart < 0.3 % vs astropy Planck18 pour z ≤ 30).
    """
    zp1 = 1.0 + np.asarray(z, dtype=float)
    return np.sqrt(_OMEGA_R0 * zp1**4 + _OMEGA_M0 * zp1**3 + _OMEGA_L0)


def _age_from_table(z_values: np.ndarray) -> np.ndarray:
    """Âge cosmique t(z) en Gyr SANS astropy : table Planck18 interpolée.

    Interpolation linéaire en (log10(1+z), log10 t) sur la table codée en
    dur (z = 0 … 30) — exacte aux nœuds, écart < 1.2 % entre les nœuds par
    rapport à astropy Planck18. Pour z > 30, prolongement en ère de matière
    t ∝ (1+z)^(-3/2) ancré à z = 30 (écart < ~2 % jusqu'à z ≈ 100, où la
    radiation redevient non négligeable). Largement suffisant pour des
    bornes pédagogiques en ordres de grandeur.
    """
    z = np.asarray(z_values, dtype=float)
    ages = np.empty_like(z)
    inside = z <= _AGE_TABLE_Z[-1]
    ages[inside] = 10.0 ** np.interp(np.log10(1.0 + z[inside]),
                                     np.log10(1.0 + _AGE_TABLE_Z),
                                     np.log10(_AGE_TABLE_GYR))
    if np.any(~inside):
        anchor = (1.0 + _AGE_TABLE_Z[-1]) / (1.0 + z[~inside])
        ages[~inside] = _AGE_TABLE_GYR[-1] * anchor**1.5
    return ages


def _age_gyr(z: np.ndarray) -> tuple[np.ndarray, str]:
    """Âge cosmique t(z) en Gyr : astropy.Planck18 si présent, sinon table.

    Retour : (âges (n,), nom du backend utilisé).
    """
    try:
        from astropy.cosmology import Planck18
    except ImportError:
        return _age_from_table(z), "table_planck18"
    ages = np.atleast_1d(Planck18.age(z).to_value("Gyr")).astype(float)
    return ages, "astropy.Planck18"


# ---------------------------------------------------------------------------
# mu_of_z — la courbe pédagogique (NOT_A_TEST)
# ---------------------------------------------------------------------------

def mu_of_z(z_values: np.ndarray | None = None) -> dict:
    """Courbe pédagogique μ(z) : budget d'auto-observation vs information d'horizon.

    NOT_A_TEST — calcul de bornes reproductible, PAS un test d'hypothèse.
    Pour chaque redshift, le module compare :

    * ``bits_horizon`` — B_tot(z) = A/(4 l_P² ln 2), l'entropie de
      Bekenstein-Hawking de l'horizon de Hubble en bits (Gibbons & Hawking
      1977 ; Bekenstein 1981) : ~3×10^122 bits aujourd'hui, en accord avec
      le recensement d'Egan & Lineweaver (2010, ApJ 710, 1825 :
      S_horizon ≈ 2.6×10^122 k_B) ;
    * ``ops_lloyd`` — nombre maximal d'opérations élémentaires effectuées
      dans le volume de Hubble depuis le Big Bang, 2 E t/(π ħ) (théorème de
      Margolus-Levitin appliqué par Lloyd 2002, PRL 88, 237901 :
      ~10^120 opérations aujourd'hui) ;
    * ``bits_radiation`` — entropie CMB + neutrinos du volume de Hubble en
      bits (~4×10^88 aujourd'hui ; le « ~10^90 bits » de Lloyd 2002 utilise
      l'horizon des particules, ~3.3 fois plus grand en rayon) ;
    * ``bits_observer`` — B_obs(z), borne de Landauer d'un observateur
      étalon : puissance stellaire interceptée par une planète tellurique
      (1361 W/m² × πR⊕² ≈ 1.74e17 W ; Kopp & Lean 2011) intégrée sur une
      vie stellaire de 10 Gyr, divisée par le coût d'effacement
      k_B T_env ln 2 (Landauer 1961 ; vérifié par Bérut et al. 2012), avec
      T_env(z) = max(288 K, T_CMB(z)) — le coût croît avec T_CMB, ce qui
      ferme la fenêtre à haut redshift (z ≳ 105) ;
    * ``mu`` — μ(z) = B_obs/B_tot : la fraction de l'information d'horizon
      qu'un observateur étalon peut traiter (~10^-68 aujourd'hui) ;
    * ``bits_model`` / ``model_affordability`` — information minimale d'un
      modèle coarse-grained de l'univers observable (cellules comobiles de
      1 Mpc × 64 bits, choix arbitraires affichés : ~2×10^13 bits) et le
      rapport B_obs/bits_model (~10^42 aujourd'hui) : le budget d'un seul
      observateur planétaire paie sans peine une carte grossière de son
      horizon — la contrainte liante n'est PAS le budget informationnel,
      c'est l'existence de structures dissipatives (cf.
      `first_possible_observers`).

    Monotonies attendues (et testées) sur z ∈ [0, 30] : ``age_gyr``,
    ``bits_horizon`` strictement décroissants en z ; ``mu`` strictement
    croissant en z (l'horizon contenait moins d'information dans le passé —
    mais aucun observateur n'existait pour en profiter) ; ``bits_observer``
    non croissant ; ``ops_lloyd`` décroissant pour z ≳ 0.2 (léger maximum à
    z ≈ 0.15, ère Λ). ``bits_radiation`` et ``bits_model`` sont
    non monotones (rayon de Hubble comobile maximal à z ≈ 0.6).

    Paramètres
    ----------
    z_values : (n,) redshifts ≥ 0, ou None → grille par défaut
        np.linspace(0, 30, 61). astropy est OPTIONNEL : sans lui, les âges
        viennent d'une table Planck18 codée en dur (interpolée, < 1.2 %
        d'écart) — voir le champ « backend » du résultat.

    Retour (dict)
    -------------
    « z », « age_gyr », « hubble_radius_m », « bits_horizon »,
    « ops_lloyd », « bits_radiation », « bits_observer », « mu »,
    « bits_model », « model_affordability », « backend », « params »
    (toutes les constantes et conventions), « references » (chaque nombre →
    sa source), « caveats », « is_test » (False), « claim_ladder »
    (is_test=False — NOT_A_TEST, hors batterie statistique).
    """
    if z_values is None:
        z = np.linspace(0.0, 30.0, 61)
    else:
        z = np.atleast_1d(np.asarray(z_values, dtype=float)).ravel()
    if z.size == 0:
        raise ValueError("z_values ne doit pas être vide.")
    if not np.all(np.isfinite(z)) or np.any(z < 0):
        raise ValueError("z_values doit être fini et >= 0.")

    age_gyr, backend = _age_gyr(z)
    t_s = age_gyr * _GYR
    zp1 = 1.0 + z

    # Horizon de Hubble (proxy d'« univers observable », convention unique).
    hubble_radius = _C / (_H0_SI * _e_of_z(z))                  # m
    area = 4.0 * np.pi * hubble_radius**2                       # m²
    volume = (4.0 / 3.0) * np.pi * hubble_radius**3             # m³

    # B_tot : entropie de Bekenstein-Hawking de l'horizon, en bits.
    bits_horizon = area / (4.0 * _L_PLANCK**2 * _LN2)

    # Borne de Lloyd (opérations) : 2 E t / (π ħ), E = masse-énergie de la
    # matière dans le volume de Hubble.
    energy_matter = _OMEGA_M0 * _RHO_CRIT0 * zp1**3 * _C**2 * volume   # J
    ops_lloyd = 2.0 * energy_matter * t_s / (np.pi * _HBAR)

    # Bits « matière » de Lloyd : entropie de radiation (CMB + neutrinos).
    bits_radiation = _S_RAD0 * zp1**3 * volume / (_K_B * _LN2)

    # B_obs : budget de Landauer de l'observateur étalon.
    t_env = np.maximum(_T_OBSERVER_K, _T_CMB0_K * zp1)          # K
    bits_observer = (_P_OBSERVER_W * _T_STAR_GYR * _GYR
                     / (_K_B * t_env * _LN2))

    mu = bits_observer / bits_horizon

    # Information minimale d'un modèle coarse-grained (volume comobile).
    r_comoving_mpc = zp1 * hubble_radius / _MPC
    n_cells = (4.0 / 3.0) * np.pi * (r_comoving_mpc / _CELL_COMOVING_MPC)**3
    bits_model = _BITS_PER_CELL * n_cells

    ladder = ClaimLadder(
        question_origine=("L'univers se regarde-t-il lui-même ? Quand "
                          "l'auto-observation cosmique est-elle devenue "
                          "physiquement possible (diagramme en U de "
                          "Wheeler) ?"),
        proxy_mesure=("Bornes physiques encadrantes, PAS une mesure : "
                      "entropie d'horizon (Bekenstein-Hawking), bornes de "
                      "Lloyd (opérations, bits), budget de Landauer d'un "
                      "observateur étalon ; μ(z) = B_obs/B_tot."),
        positif_implique=("Sans objet : aucun seuil de détection n'est "
                          "défini. μ > 0 dit seulement que les bornes "
                          "n'interdisent pas une auto-modélisation "
                          "partielle (partielle par nécessité : théorème "
                          "de Wolpert 2008)."),
        positif_n_implique_pas=("Ni l'existence d'observateurs, ni une "
                                "« conscience cosmique », ni la thèse "
                                "participative de Wheeler : la position "
                                "réelle entre la borne inférieure "
                                "(biosphère seule) et la borne supérieure "
                                "(univers computationnellement saturé, "
                                "Lloyd) est inconnue."),
        negatif_implique=("Sans objet : le « nul » épistémique μ = 0 "
                          "(univers sans sous-système auto-modélisant) "
                          "n'est pas testé par ce calcul."),
        puissance_du_test=("non applicable — NOT_A_TEST (calcul de bornes "
                           "pédagogique, hors batterie statistique)"),
        is_test=False,
    )

    return {
        "z": z,
        "age_gyr": age_gyr,
        "hubble_radius_m": hubble_radius,
        "bits_horizon": bits_horizon,
        "ops_lloyd": ops_lloyd,
        "bits_radiation": bits_radiation,
        "bits_observer": bits_observer,
        "mu": mu,
        "bits_model": bits_model,
        "model_affordability": bits_observer / bits_model,
        "backend": backend,
        "params": {
            "H0_km_s_Mpc": _H0_KM_S_MPC,
            "Omega_m0": _OMEGA_M0,
            "Omega_r0": float(_OMEGA_R0),
            "T_cmb0_K": _T_CMB0_K,
            "Neff": _NEFF,
            "l_planck_m": _L_PLANCK,
            "observer_power_W": float(_P_OBSERVER_W),
            "observer_T_K": _T_OBSERVER_K,
            "observer_integration_Gyr": _T_STAR_GYR,
            "cell_comoving_Mpc": _CELL_COMOVING_MPC,
            "bits_per_cell": _BITS_PER_CELL,
            "horizon_convention": "rayon de Hubble c/H(z)",
        },
        "references": {
            "cosmologie": ("Planck Collaboration VI (2020), A&A 641, A6, "
                           "table 2, TT,TE,EE+lowE+lensing+BAO (jeu "
                           "« Planck18 » d'astropy)"),
            "T_cmb0": "Fixsen (2009), ApJ 707, 916 : 2.7255 ± 0.0006 K",
            "bits_horizon": ("S = k_B A/(4 l_P²) : Gibbons & Hawking "
                             "(1977), PRD 15, 2738 ; Bekenstein (1981), "
                             "PRD 23, 287 ; ordre de grandeur : Egan & "
                             "Lineweaver (2010), ApJ 710, 1825"),
            "ops_lloyd": ("Lloyd (2002), PRL 88, 237901 : N ≤ 2Et/(πħ) "
                          "(Margolus & Levitin 1998), ~10^120 opérations"),
            "bits_radiation": ("Lloyd (2002) : ~10^90 bits sur l'horizon "
                               "des particules ; ici volume de Hubble "
                               "(~10^88-89) ; s_γ : Kolb & Turner (1990)"),
            "bits_observer": ("Landauer (1961), IBM J. Res. Dev. 5, 183 ; "
                              "vérification expérimentale : Bérut et al. "
                              "(2012), Nature 483, 187 ; extension à "
                              "l'horizon cosmologique : Trivedi (2024), "
                              "arXiv:2407.15231 ; TSI 1361 W/m² : Kopp & "
                              "Lean (2011), GRL 38, L01706 ; vie solaire "
                              "~10 Gyr : Sackmann et al. (1993), ApJ 418, "
                              "457"),
            "mu_futur": ("information totale acquérable par un observateur "
                         "dans un univers en accélération : ~10^120 bits "
                         "(Krauss & Starkman 2004, astro-ph/0404510)"),
            "constantes": "CODATA 2018 / SI 2019 via scipy.constants",
        },
        "caveats": [
            "Toutes les quantités sont des BORNES encadrantes, pas des "
            "mesures : borne supérieure = univers computationnellement "
            "saturé (Lloyd), borne inférieure = biosphère seule ; la "
            "position réelle entre les deux est inconnue (le « nul » "
            "épistémique μ = 0 n'est pas testé).",
            "Convention d'horizon : rayon de Hubble c/H(z) partout ; "
            "l'horizon des particules (~3.3 c/H0 aujourd'hui) "
            "multiplierait les volumes par ~40 sans changer la "
            "chronologie relative.",
            "E(z) analytique avec neutrinos relativistes sans masse : "
            "écart < 0.3 % sur H(z) vs astropy Planck18 (neutrino massif "
            "de 0.06 eV) pour z ≤ 30.",
            "ops_lloyd présente un léger maximum à z ≈ 0.15 (ère Λ : le "
            "volume de Hubble physique décroît vers le passé moins vite "
            "que t² ne croît) — décroissant pour z ≳ 0.2.",
            "La pondération par l'histoire de formation stellaire (Madau "
            "& Dickinson 2014) et une densité d'« observateurs possibles » "
            "ne sont volontairement PAS implémentées : elles "
            "transformeraient une borne en pseudo-détection.",
            "bits_model dépend de choix arbitraires affichés (cellules "
            "comobiles de 1 Mpc, 64 bits/cellule) : seule l'échelle "
            "relative est informative.",
        ],
        "is_test": False,
        "claim_ladder": ladder.to_dict(),
    }


# ---------------------------------------------------------------------------
# first_possible_observers — recensement documentaire (NOT_A_TEST)
# ---------------------------------------------------------------------------

def first_possible_observers() -> dict:
    """Jalons documentés de l'émergence possible d'observateurs (NOT_A_TEST).

    Recensement de bornes PUBLIÉES, ordonnées du redshift le plus haut au
    plus bas — chaque valeur avec sa référence et son statut épistémique
    (borne de possibilité / prédiction théorique / détection /
    extrapolation). Aucun jalon n'est une détection d'observateurs : le
    plus ancien (fenêtre thermique de Loeb) est une simple borne de
    possibilité thermodynamique, et le plus récent (fenêtre z ≲ 1) une
    extrapolation à échantillon de taille 1 — la Terre.

    Les âges cosmiques cités utilisent la cosmologie Planck18 (cf. table de
    ce module) ; les plages traduisent les incertitudes publiées.

    Retour (dict) : « milestones » (liste de dicts à champs uniformes :
    nom, z_min, z_max, age_gyr_min, age_gyr_max, description, statut,
    reference), « note », « caveats », « is_test » (False),
    « claim_ladder » (is_test=False).
    """
    milestones = [
        {
            "nom": "fenetre_thermique_de_loeb",
            "z_min": 99.0, "z_max": 136.0,
            "age_gyr_min": 0.010, "age_gyr_max": 0.017,
            "description": ("Eau liquide possible partout : "
                            "T_CMB = 2.7255(1+z) K entre 273 et 373 K, "
                            "soit 100 ≲ 1+z ≲ 137 (t ≈ 10-17 Myr)."),
            "statut": ("borne de possibilité thermodynamique — PAS une "
                       "détection ; chimie quasi impossible (métaux "
                       "absents avant les premières supernovae)"),
            "reference": ("Loeb A. (2014), Int. J. Astrobiology 13, 337 "
                          "(arXiv:1312.0613)"),
        },
        {
            "nom": "premieres_etoiles_pop_iii",
            "z_min": 20.0, "z_max": 30.0,
            "age_gyr_min": 0.099, "age_gyr_max": 0.178,
            "description": ("Première génération d'étoiles (population "
                            "III) dans des minihalos de ~10^6 M☉ : les "
                            "premières machines dissipatives complexes et "
                            "la première nucléosynthèse stellaire."),
            "statut": ("prédiction théorique robuste ; aucune étoile "
                       "Pop III observée individuellement à ce jour"),
            "reference": ("Bromm V. & Larson R.B. (2004), ARA&A 42, 79 ; "
                          "Klessen R.S. & Glover S.C.O. (2023), ARA&A "
                          "61, 65"),
        },
        {
            "nom": "galaxie_confirmee_la_plus_lointaine",
            "z_min": 14.18, "z_max": 14.18,
            "age_gyr_min": 0.29, "age_gyr_max": 0.29,
            "description": ("JADES-GS-z14-0 : galaxie spectroscopiquement "
                            "confirmée la plus lointaine (~290 Myr après "
                            "le Big Bang) — la formation stellaire est "
                            "bien engagée."),
            "statut": "détection (spectroscopie JWST/NIRSpec + ALMA)",
            "reference": ("Carniani S. et al. (2024), Nature 633, 318 ; "
                          "confirmation [OIII] 88 μm : Schouws S. et al. "
                          "(2025), ApJ, z = 14.1793"),
        },
        {
            "nom": "premieres_planetes_telluriques_datees",
            "z_min": 1.8, "z_max": 3.9,
            "age_gyr_min": 1.6, "age_gyr_max": 3.6,
            "description": ("Kepler-444 : cinq planètes sub-terrestres "
                            "autour d'une étoile de 11.2 ± 1.0 Gyr — des "
                            "planètes telluriques existaient quand "
                            "l'univers avait ~2.6 Gyr (z ≈ 2.5)."),
            "statut": ("détection (astérosismologie + transits) — borne "
                       "d'existence ; masses des planètes non mesurées"),
            "reference": ("Campante T.L. et al. (2015), ApJ 799, 170 ; "
                          "voir aussi PSR B1620-26 b, géante de "
                          "~12.7 Gyr : Sigurdsson S. et al. (2003), "
                          "Science 301, 193"),
        },
        {
            "nom": "pic_de_formation_stellaire",
            "z_min": 1.9, "z_max": 1.9,
            "age_gyr_min": 3.4, "age_gyr_max": 3.4,
            "description": ("Maximum de la densité de formation stellaire "
                            "cosmique (compilation UV + IR) : le gros des "
                            "étoiles — et de leurs planètes — se forme "
                            "autour de z ≈ 1.9."),
            "statut": "mesure observationnelle consolidée",
            "reference": "Madau P. & Dickinson M. (2014), ARA&A 52, 415",
        },
        {
            "nom": "fenetre_des_observateurs_plausibles",
            "z_min": 0.0, "z_max": 1.0,
            "age_gyr_min": 5.9, "age_gyr_max": 13.8,
            "description": ("Pic de formation stellaire (z ≈ 1.9) + délai "
                            "« formation planétaire → observateurs "
                            "technologiques » de ~4.5 Gyr (un seul point "
                            "de données : la Terre) → systèmes "
                            "auto-modélisants plausibles surtout à "
                            "z ≲ 1 ; l'âge médian des planètes "
                            "telluriques dépasse déjà celui de la Terre."),
            "statut": ("extrapolation à échantillon de taille 1 — aucune "
                       "statistique possible"),
            "reference": ("Lineweaver C.H. (2001), Icarus 151, 307 (âge "
                          "médian des planètes telluriques : "
                          "6.4 ± 0.9 Gyr) ; Spiegel D.S. & Turner E.L. "
                          "(2012), PNAS 109, 395 (à N = 1, le prior "
                          "domine la postérieure)"),
        },
    ]

    ladder = ClaimLadder(
        question_origine=("Quand les premiers systèmes auto-modélisants "
                          "ont-ils PU émerger dans l'histoire cosmique ?"),
        proxy_mesure=("Recensement documentaire de jalons publiés (fenêtre "
                      "thermique, premières étoiles, premières planètes "
                      "datées, pic de formation stellaire) — aucune mesure "
                      "AION."),
        positif_implique="Sans objet : aucun test n'est défini.",
        positif_n_implique_pas=("Aucun jalon n'est une détection "
                                "d'observateurs : la fenêtre de Loeb est "
                                "une borne de possibilité thermodynamique "
                                "et la fenêtre z ≲ 1 une extrapolation à "
                                "échantillon de taille 1 (la Terre)."),
        negatif_implique="Sans objet : aucun test n'est défini.",
        puissance_du_test=("non applicable — NOT_A_TEST (note documentaire, "
                           "hors batterie statistique)"),
        is_test=False,
    )

    return {
        "milestones": milestones,
        "note": ("Chronologie de POSSIBILITÉS, pas de détections : entre "
                 "la fenêtre thermique de Loeb (z ≈ 100-136, sans chimie "
                 "disponible) et les observateurs avérés (z = 0, N = 1), "
                 "chaque jalon resserre la fenêtre d'émergence sans jamais "
                 "dater une « auto-observation cosmique »."),
        "caveats": [
            "La datation d'une première « auto-modélisation » cosmique "
            "est spéculative par construction : une seule réalisation, "
            "aucun ensemble statistique, aucun contrefactuel observable.",
            "Les âges cités dépendent de la cosmologie (Planck18) et des "
            "incertitudes publiées de chaque mesure ; les plages ne sont "
            "pas des intervalles de confiance homogènes.",
        ],
        "is_test": False,
        "claim_ladder": ladder.to_dict(),
    }


# ---------------------------------------------------------------------------
# delayed_choice_context — note documentaire (NOT_A_TEST)
# ---------------------------------------------------------------------------

def delayed_choice_context() -> ClaimLadder:
    """Note documentaire : le choix retardé de Wheeler, seul ancrage expérimental.

    Réponse à la lacune n°4 de la critique de complétude : la dimension
    temporelle de la boucle observateur/univers (« une conscience émerge et
    regarde EN ARRIÈRE ») possède UNE opérationnalisation expérimentale
    existante — l'expérience de pensée à choix retardé de Wheeler (1978),
    réellement RÉALISÉE avec des photons uniques et un choix spatialement
    séparé du passage dans l'interféromètre par Jacques et al. (2007,
    Science 315, 966 ; arXiv:quant-ph/0610241), puis déclinée jusqu'à
    l'échantillonnage cosmique (revue : Ma, Kofler & Zeilinger 2016, Rev.
    Mod. Phys. 88, 015005).

    Le résultat est tranché : les statistiques observées suivent EXACTEMENT
    les prédictions de la mécanique quantique standard, que le choix soit
    retardé ou non — aucune rétrocausalité n'est requise ni mise en
    évidence. L'« univers participatif » de Wheeler n'a donc, à ce jour,
    aucune prédiction discriminante par rapport à la MQ standard : c'est
    précisément pourquoi ce module le traite en note documentaire
    (``is_test=False``) et non en signature falsifiable.

    Retour : un `aion.stats.ClaimLadder` avec ``is_test=False`` —
    NOT_A_TEST, jamais compté dans la batterie statistique.
    """
    return ClaimLadder(
        question_origine=("L'« univers participatif » de Wheeler : l'acte "
                          "d'observation tardif participe-t-il "
                          "rétroactivement à la définition du passé "
                          "observé ?"),
        proxy_mesure=("Aucune mesure AION — note documentaire. L'unique "
                      "ancrage expérimental existant est l'expérience à "
                      "choix retardé, réalisée par Jacques et al. (2007), "
                      "Science 315, 966 (revue : Ma, Kofler & Zeilinger "
                      "2016, Rev. Mod. Phys. 88, 015005)."),
        positif_implique=("Sans objet : la note ne produit aucune "
                          "statistique. Le résultat expérimental établi "
                          "est que les corrélations observées suivent les "
                          "prédictions de la mécanique quantique standard, "
                          "que le choix soit retardé ou non."),
        positif_n_implique_pas=("Aucune rétrocausalité ni ontologie "
                                "participative : aucun signal n'est envoyé "
                                "vers le passé, et aucune prédiction "
                                "discriminante ne sépare la thèse de "
                                "Wheeler de la MQ standard — c'est "
                                "précisément pourquoi elle n'est pas "
                                "testable."),
        negatif_implique="Sans objet : aucun test n'est défini.",
        puissance_du_test=("non applicable — NOT_A_TEST (note documentaire, "
                           "hors batterie statistique)"),
        is_test=False,
    )
