"""aion.experiments.calibration — Puissance du pipeline par injection (porte G3).

Question d'instrument, pas de nature : à partir de quelle force de signal le
pipeline de détection détecte-t-il réellement ? La règle du projet (porte G3
du cycle de vie d'un claim) : la discriminabilité doit être PROUVÉE sur mocks
AVANT tout passage sur données réelles — sans courbe d'efficacité publiée, un
résultat nul est ININTERPRÉTABLE (sous-puissance ou absence de signal ?).

Ce module orchestre la campagne d'injection pour le scan de points de Hawking
(`aion.cosmology.ccc.hawking_point_scan`) : ciels gaussiens de fond
indépendants, injection de points d'amplitude croissante
(`aion.nullmodels.skies.inject_hawking_points` — contrôle positif PROPRE, non
circulaire), re-scan à l'identique, et courbe d'efficacité via
`aion.stats.detection_efficiency` (amplitude minimale détectable à 50 % et
90 %). L'amplitude 0 fournit le taux de faux positifs du critère de détection
choisi — il doit rester ≈ `detection_pte` (calibration du nul, vérifiée
indépendamment lors de l'implémentation : fraction PTE ≤ 0,05 mesurée à 0,05
sur ciels gaussiens purs).

Ce que ce module NE mesure PAS : rien sur le ciel réel. Une efficacité de
détection est une propriété de l'INSTRUMENT — elle est étiquetée NOT_A_TEST
(is_test=False) et n'entre jamais dans la batterie statistique. Les chiffres
obtenus à petite échelle (nside 32-64, spectre jouet `example_cl`) sont
INDICATIFS : la calibration opposable de la campagne réelle se refait aux
paramètres gelés du pré-enregistrement (nside 2048, spectre Planck PR3,
masque commun, sims FFP10), avec le MÊME code.

Dépendances : numpy (cœur) ; healpy requis à l'exécution (via ccc/skies).
"""
from __future__ import annotations

import numpy as np

from ..cosmology.ccc import hawking_point_scan
from ..nullmodels.skies import disc_mask, example_cl, gaussian_sky, \
    inject_hawking_points
from ..stats import ClaimLadder, detection_efficiency

#: Échelles de scan par défaut de la calibration jouet — couvrent le rayon
#: d'injection par défaut (0,035-0,06 rad) tout en restant rapides.
DEFAULT_CALIBRATION_SCALES: list[tuple[float, float]] = [
    (0.02, 0.02), (0.03, 0.03), (0.05, 0.03),
]


def ccc_injection_efficiency(amplitudes=(0.0, 2.0, 4.0, 6.0, 8.0),
                             n_trials: int = 10, nside: int = 32,
                             lmax: int = 95, n_points: int = 8,
                             radius_rad: float = 0.05,
                             scales=None, nside_centers: int = 8,
                             n_sims: int = 19, fsky: float = 0.9,
                             detection_pte: float = 0.05,
                             rng: np.random.Generator | None = None) -> dict:
    """Courbe d'efficacité de détection du scan de points de Hawking.

    Pour chaque amplitude (en unités de σ de la carte) et chaque essai : un
    fond gaussien INDÉPENDANT est généré, `n_points` points de Hawking y sont
    injectés (amplitude 0 = aucun signal, contrôle du taux de faux positifs),
    puis `hawking_point_scan` est relancé à configuration STRICTEMENT
    identique. Détection = PTE look-elsewhere ≤ `detection_pte` (critère à
    GELER via aion.prereg pour la campagne réelle).

    Le masque est tiré UNE fois et partagé par tous les essais, comme dans
    une campagne réelle (le masque est un paramètre d'instrument, pas une
    variable aléatoire).

    Attention au plancher de PTE : avec `n_sims` réalisations nulles, la PTE
    minimale est 1/(n_sims+1) ; choisir `detection_pte` ≥ ce plancher, sinon
    AUCUNE détection n'est possible (une ValueError le rappelle).

    Retour (dict) : « per_amplitude » (amplitude, n, n_detected, fraction,
    mean_pte), « false_positive_rate » (fraction détectée à amplitude 0,
    NaN si absente), « efficiency » (sortie de
    `aion.stats.detection_efficiency` sur les amplitudes > 0, avec
    « strength_50 »/« strength_90 »), « n_scans », « config » (paramètres
    complets, prêts à geler), « claim_ladder » (is_test=False).
    """
    rng = rng or np.random.default_rng(20260712)
    amplitudes = [float(a) for a in amplitudes]
    if len(amplitudes) < 2:
        raise ValueError("Fournir au moins 2 amplitudes (dont 0 recommandé "
                         "pour le taux de faux positifs).")
    if n_trials < 1:
        raise ValueError("n_trials doit être >= 1.")
    floor = 1.0 / (n_sims + 1)
    if detection_pte < floor:
        raise ValueError(
            f"detection_pte={detection_pte} est sous le plancher de PTE "
            f"1/(n_sims+1)={floor:.4g} : aucune détection ne serait possible. "
            f"Augmenter n_sims ou relâcher le critère.")

    scales = list(DEFAULT_CALIBRATION_SCALES if scales is None else scales)
    cl = example_cl(lmax=lmax)
    mask = disc_mask(nside, fsky=fsky, rng=rng)

    per_amplitude = []
    strengths: list[float] = []
    detected: list[bool] = []
    for amp in amplitudes:
        ptes = np.empty(n_trials)
        for t in range(n_trials):
            sky = gaussian_sky(cl, nside, rng=rng)
            if amp > 0.0:
                sky, _ = inject_hawking_points(sky, n_points=n_points,
                                               radius_rad=radius_rad,
                                               amplitude=amp, rng=rng)
            report = hawking_point_scan(sky, mask, cl,
                                        nside_centers=nside_centers,
                                        scales=scales, n_sims=n_sims, rng=rng)
            ptes[t] = report.pte_global
        hits = ptes <= detection_pte
        per_amplitude.append({
            "amplitude": amp,
            "n": int(n_trials),
            "n_detected": int(hits.sum()),
            "fraction": float(hits.mean()),
            "mean_pte": float(ptes.mean()),
        })
        if amp > 0.0:
            strengths.extend([amp] * n_trials)
            detected.extend(bool(h) for h in hits)

    fp = next((row["fraction"] for row in per_amplitude
               if row["amplitude"] == 0.0), float("nan"))
    n_pos_amp = len({s for s in strengths})
    eff = (detection_efficiency(np.asarray(strengths), np.asarray(detected),
                                n_bins=max(2, n_pos_amp))
           if n_pos_amp >= 2 else None)

    ladder = ClaimLadder(
        question_origine=(
            "À partir de quelle amplitude le scan de points de Hawking "
            "détecte-t-il un signal injecté (puissance de l'instrument) ?"),
        proxy_mesure=(
            "Fraction d'essais d'injection dont la PTE look-elsewhere passe "
            "sous le critère gelé, par amplitude, sur mocks gaussiens."),
        positif_implique=(
            "Le pipeline est capable de détecter un signal de cette force "
            "dans CES conditions de mock — rien sur le ciel réel."),
        positif_n_implique_pas=(
            "Ne valide ni le modèle nul de la campagne réelle (avant-plans, "
            "bruit anisotrope absents du mock) ni la présence d'un signal."),
        negatif_implique=(
            "Sous-puissance à cette force : un résultat nul de campagne ne "
            "contraint RIEN en deçà de strength_90 — à publier tel quel."),
        puissance_du_test="C'est la mesure de puissance elle-même.",
        is_test=False,
    ).to_dict()

    return {
        "per_amplitude": per_amplitude,
        "false_positive_rate": fp,
        "efficiency": eff,
        "n_scans": int(len(amplitudes) * n_trials),
        "detection_pte": float(detection_pte),
        "config": {
            "amplitudes": amplitudes, "n_trials": int(n_trials),
            "nside": int(nside), "lmax": int(lmax),
            "n_points": int(n_points), "radius_rad": float(radius_rad),
            "scales": [list(s) for s in scales],
            "nside_centers": int(nside_centers), "n_sims": int(n_sims),
            "fsky": float(fsky), "detection_pte": float(detection_pte),
            "spectrum": "example_cl (jouet) — Planck PR3 en production",
        },
        "claim_ladder": ladder,
    }
