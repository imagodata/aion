# AION — Anticipatory & Integrated Organisation across cosmic eras

> *Chercher des signatures de vie, d'organisation intégrée et de comportement
> anticipatif dans les structures cosmiques — étoiles, galaxies, filaments —
> à travers toute l'histoire de l'univers.*

AION est un framework d'investigation scientifique ouvert. Il ne présuppose pas
que les galaxies sont conscientes ; il opérationnalise la question en signatures
mesurables et falsifiables, puis les teste contre des modèles nuls purement
physiques. Le nom fait référence aux éons de la Conformal Cyclic Cosmology de
Roger Penrose.

## Hypothèses de travail (falsifiables)

1. **H-Fractale** — Les structures cosmiques présentent une auto-similarité
   (dimension fractale, lacunarité) qui dévie des prédictions des modèles
   purement gravitationnels (ΛCDM + simulations N-corps) à certaines échelles
   ou époques.
2. **H-Intégration** — Certains systèmes (galaxies, amas, environnements de
   trous noirs) montrent une intégration informationnelle : l'état global porte
   plus d'information que la somme de ses parties (proxies inspirés de l'IIT).
3. **H-Anticipation** — Critère le plus fort : un système « vivant » prédit son
   environnement au lieu de le subir. Signature : des corrélations où l'état
   présent du système contient de l'information sur l'état *futur* de son
   environnement, au-delà de ce que la dynamique gravitationnelle explique.

## Le protocole en trois étapes

```
(1) MODÈLE NUL      Modéliser le comportement « mort » attendu
                    (simulations IllustrisTNG / EAGLE, champs gaussiens,
                    relaxation gravitationnelle pure)
        │
(2) RÉSIDUS         Mesurer les écarts : dimension fractale, corrélations
                    longue portée, complexité maintenue hors équilibre,
                    information mutuelle multi-échelle
        │
(3) ANTICIPATION    Tester si les résidus ont une structure prédictive
                    (entropie de transfert, causalité de Granger,
                    calibrer sur le passé → prédire les époques récentes)
```

## La distance comme machine à remonter le temps

On ne verra jamais une galaxie évoluer. Mais en échantillonnant des millions de
galaxies à tous les redshifts, on reconstruit statistiquement le « comportement »
de la population à tous ses âges — comme reconstituer une vie humaine en
photographiant des milliers de personnes de 0 à 100 ans.

| Redshift z | Âge de l'univers | Lookback time |
|-----------:|-----------------:|--------------:|
| 0.0        | 13.8 Gyr         | 0             |
| 0.5        | ~8.6 Gyr         | ~5.2 Gyr      |
| 1.0        | ~5.9 Gyr         | ~7.9 Gyr      |
| 2.0        | ~3.3 Gyr         | ~10.5 Gyr     |
| 6.0        | ~0.9 Gyr         | ~12.9 Gyr     |
| 10+        | < 0.5 Gyr        | JWST frontier |

## Structure du repository

```
aion/
├── src/aion/
│   ├── data/          # Accès catalogues (SDSS, Gaia, simulations)
│   │   └── catalogs.py
│   ├── metrics/       # Les signatures
│   │   ├── fractal.py        # box-counting, dimension de corrélation, lacunarité
│   │   ├── integration.py    # information mutuelle, proxies Φ (IIT)
│   │   └── anticipation.py   # entropie de transfert, tests prédictifs
│   ├── nullmodels/    # Modèles « morts » de référence
│   │   └── gravity.py        # champs gaussiens, mocks, randomisation
│   └── pipeline.py    # Orchestration : binner par époque, mesurer, comparer
├── docs/
│   ├── PROTOCOL.md           # Protocole scientifique détaillé
│   └── DATA_SOURCES.md       # Guide des données ouvertes
├── examples/
│   └── quickstart.py         # Pipeline minimal de bout en bout
└── tests/
```

## Installation

```bash
git init aion && cd aion
python -m venv .venv && source .venv/bin/activate
pip install -e ".[full]"
```

## Quickstart

```python
from aion.pipeline import EpochSurvey

survey = EpochSurvey(z_bins=[(0.0, 0.1), (0.4, 0.6), (0.9, 1.1)])
survey.load_sdss(limit=50_000)          # positions + redshifts
report = survey.run()                    # fractal + intégration + anticipation
report.summary()                         # signatures par époque cosmique
```

## Garde-fous épistémiques

- **Biais de sélection** : à grand z on ne voit que les objets brillants
  (biais de Malmquist). Toute comparaison inter-époques doit être corrigée
  (volumes limités, matching en masse stellaire).
- **Pareidolie statistique** : avec assez de métriques, on trouve toujours des
  « anomalies ». Pré-enregistrer les hypothèses, corriger pour les comparaisons
  multiples, exiger la réplication sur catalogues indépendants.
- **Le silence est un résultat** : si toutes les signatures sont compatibles
  avec les modèles nuls, c'est une contrainte scientifique réelle sur la
  distribution de l'organisation complexe dans le cosmos.

## Licence

MIT — la question de savoir si l'univers se regarde lui-même appartient à tout le monde.
