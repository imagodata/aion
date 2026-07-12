---
name: aion-etat-implementation
description: "État réel d'implémentation du repo AION (6/6 questions codées au 2026-07-12, suite 155 tests verte) + reste à faire"
metadata: 
  node_type: memory
  type: project
  originSessionId: c94d06c7-d28a-4e03-8a8e-8ed3b8c762f2
---

Au 2026-07-12, AION est **complet côté instrument** : les 6 questions sont
codées et testées (155 tests verts, ~68 s). Toujours en phase construction
d'instrument : aucun prereg gelé, aucun passage sur données réelles.

**Implémenté (✅ tout)** : socle `stats.py`/`prereg.py` (+ `create_git_tag`
qui pose réellement le tag annoté), métriques d'origine, nullmodels
(gravity/surrogates/skies), pipeline, et les 6 questions — Q1
`experiments/dimensionality.py`, Q2 `cosmology/ccc.py` + `blackholes.py`,
Q3 `predictive.py`, Q4 `holography.py`, Q5 `reflexivity.py` +
`observer/selfobservation.py`, Q6 `metrics/embodiment.py`.
`examples/extended_tour.py` = démo hors-ligne des 6 questions (~10 s).

**Corrections de la session 2026-07-12** : (1) bug Φ résolu —
`stochastic_interaction_phi` est désormais la vraie interaction stochastique
d'Ay/Barrett-Seth (somme d'entropies conditionnelles, ≥ 0, MIP bipartitions ;
+1,99 sur le système couplé du test) ; (2) biais rho leave-one-out corrigé
dans `bayesian_retro_predictive` (paires lag-1 artificielles à travers le
trou du pli) ; (3) items d'audit 1/2/3/4/6 clos — suivi tracé dans
`docs/AUDIT.md` §F.

**Subtilités à connaître avant de toucher `ccc.py`** : normalisation
**leave-one-out** des sims (sans elle, biais d'ordre 1 → PTE données
systématiquement au plancher même sur ciel gaussien pur) ; statistique de
queue Meissner A⁻ avec exposant borné b=min(10000, N_directions) ;
`coincidence_test` apparie les top-K candidats. `hawking_point_scan` suppose
le `cl` fourni cohérent avec la carte (beam/pixwin dans la config gelée).

**Environnement** : l'anaconda d'antan n'existe plus — venv uv à la racine
(`.venv/`, python 3.12, numpy/scipy/pytest/healpy 1.19/astropy).
Tests : `PYTHONPATH=src .venv/bin/python -m pytest tests/ -q`.
`.claude/` (research + memory) est versionné dans le repo ; resynchroniser
`.claude/memory/` après toute mise à jour de la mémoire projet.

**Porte G3 + CI (même session, 2ᵉ cycle)** :
`experiments/calibration.py` + `scripts/calibrate_ccc.py` = courbe
d'efficacité par injection du scan CCC. Échelle jouet mesurée (docs/
CALIBRATION.md) : détectable à 50 % ≈ 5,7σ, à 90 % ≈ 6,3σ ; les amplitudes
An et al. (~2-4σ) sont SOUS le seuil jouet ; nside_centers doit résoudre le
rayon d'injection (aveugle à nside_centers=4). CI 2 vitesses
(.github/workflows/ci.yml) : push = `-m "not slow"` (~12 s), nightly =
suite complète + calibration archivée en artefact.

**Veille G1 (2026-07-12, docs/VEILLE.md)** : 8 claims re-vérifiés
adversarialement. C1-C5 confirmés (originalité du test de coïncidence
Planck×WMAP INTACTE — personne ne l'a publié). ÉVOLUÉ appliqué :
J0348+0432 révisé à 1,806±0,037 (Saffer 2025, timing CHIME — biais optique
sur un pulsar « propre ») ; théorème des aires désormais 99,999 % sur
GW250114 (LVK, PRL 135, 111403) ; extensions IPC non-i.i.d. documentées
dans embodiment.py. Revérifier C5 (mémoire cosmologique, papier jeune) à la
prochaine veille.

**Cycle W2/G5 + nul décisif (2026-07-12, 4ᵉ cycle)** :
`ccc.shared_sky_coincidence_null` = LE nul décisif du test de coïncidence
(ciel gaussien PARTAGÉ + bruits indépendants → 2 scans identiques → comptage
top-K) ; mesuré : il attend ~2,8 coïncidences là où le nul
positions-aléatoires en attend 0,13 — le nul naïf sous-estime ×20. Banc de
sims interne PARTAGÉ entre les 2 scans (nécessaire à petit n_sims, neutre en
production — documenté). Bruit blanc = mode mock ; production = FFP10/sims
WMAP. Aussi : `data/manifest.py` (build/save/verify, checksums, chemins
relatifs) + `prereg.run_card` (config+manifeste+commit git+seed, refuse
l'arbre sale) — le protocole prereg est désormais en 5 étapes.

**Reste à faire (voir [[aion-research-ops-roadmap]])** : trancher les
décisions ouvertes (blinding, granularité prereg, cycle in-silico), geler le
premier prereg (Q2 d'abord — test de coïncidence Planck/WMAP jamais fait),
passage sur données réelles. Ne PAS cristalliser RESEARCH_OPS.md sans
Simon (brainstorm à poursuivre — préférence enregistrée).

**Why:** point de reprise factuel pour ne pas re-explorer le repo à chaque
session ; consigne les pièges numériques découverts pendant l'implémentation.
**How to apply:** vérifier l'état avant d'affirmer quoi que ce soit sur les
modules ; ne pas « simplifier » la normalisation LOO de ccc.py ni le contrôle
inertie AR d'embodiment.py sans relire les rapports d'agents. Voir
[[aion-extension-six-questions]] pour le contexte scientifique.
