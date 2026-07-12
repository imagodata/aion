# Calibration de puissance — porte G3

> Règle du projet : la discriminabilité d'un détecteur est PROUVÉE sur mocks
> AVANT tout passage sur données réelles. Sans courbe d'efficacité publiée,
> un résultat nul est ininterprétable (sous-puissance ou absence de signal ?).
> Une calibration est une propriété de l'INSTRUMENT : elle est étiquetée
> NOT_A_TEST et n'entre jamais dans la batterie statistique.

## Méthode

`aion.experiments.calibration.ccc_injection_efficiency` orchestre la campagne
d'injection du scan de points de Hawking :

1. fonds gaussiens indépendants (`nullmodels.skies.gaussian_sky`, spectre
   jouet `example_cl` à cette échelle) ;
2. injection de points de Hawking d'amplitude croissante
   (`inject_hawking_points` — contrôle positif propre, non circulaire) ;
   l'amplitude 0 mesure le taux de faux positifs du critère ;
3. re-scan à configuration STRICTEMENT identique
   (`cosmology.ccc.hawking_point_scan`) ; détection = PTE look-elsewhere
   ≤ `detection_pte` (critère à geler via `aion.prereg`) ;
4. courbe d'efficacité et amplitudes minimales détectables à 50 %/90 % via
   `aion.stats.detection_efficiency`.

Exécution : `PYTHONPATH=src python scripts/calibrate_ccc.py --trials 10 --out
calibration_ccc.json` (relancée chaque nuit par le job CI `nightly`,
rapport archivé en artefact).

## Résultat indicatif — échelle jouet (2026-07-12)

Config : nside 32, lmax 95, 8 points de rayon 0,05 rad, grille de centres
nside 16, 3 échelles [(0,02, 0,02), (0,03, 0,03), (0,05, 0,03)], 19 sims
nulles/scan (plancher de PTE 0,05), critère PTE ≤ 0,05, fsky 0,9,
10 essais/amplitude, graine 20260712 — 70 scans, ~50 s.

| Amplitude (σ) | Détections | Fraction |
|---------------|-----------|----------|
| 0 (faux positifs) | 1/10 | 0,10 |
| 2 | 1/10 | 0,10 |
| 3 | 3/10 | 0,30 |
| 4 | 4/10 | 0,40 |
| 5 | 4/10 | 0,40 |
| 6 | 10/10 | 1,00 |
| 8 | 10/10 | 1,00 |

**Amplitude minimale détectable : ≈ 5,7σ à 50 % d'efficacité, ≈ 6,3σ à 90 %.**
Taux de faux positifs compatible avec le critère (0,10 mesuré pour un critère
à 0,05 sur 10 essais — le plancher de PTE à 19 sims est exactement 0,05).

## Ce que ces chiffres NE disent PAS

- **Rien sur le ciel réel.** Échelle jouet : nside 32 (pixels ~1,8°), spectre
  analytique, masque jouet, nul gaussien idéal. La calibration opposable de la
  campagne réelle se refait aux paramètres GELÉS du pré-enregistrement
  (nside 2048, spectre Planck PR3, masque commun, sims FFP10), avec le même
  code.
- **La sensibilité dépend de la résolution de la grille de centres** : en
  deçà de nside_centers≈16 pour un rayon de 0,05 rad, les points tombent
  entre les centres et l'instrument est aveugle par construction (mesuré :
  fraction 0,25 à amplitude 8σ avec nside_centers=4). La grille de production
  doit résoudre le rayon d'injection gelé.
- **Les amplitudes An et al. (~2-4σ locaux)** sont sous le seuil de 50 % de
  cette config jouet : un nul jouet ne contraint PAS ces candidats. C'est
  précisément l'information que la porte G3 exige de publier avec tout
  résultat nul (`strength_50`/`strength_90` dans le rapport JSON).
