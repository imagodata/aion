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

## Les six questions étendues

Le programme initial (trois hypothèses ci-dessus) s'étend à six questions
cosmologiques/métaphysiques, chacune opérationnalisée en signatures mesurables
testées contre un modèle nul explicite :

| Question | En une ligne | Modules |
|----------|--------------|---------|
| **Conscience et dimensions** | La capacité d'un réseau causal local à intégrer, transmettre et mémoriser de l'information dépend-elle de la dimension d de l'espace ? | `experiments/dimensionality.py` |
| **CCC et trous noirs** | Le CMB porte-t-il des traces d'un éon précédent (points de Hawking de Penrose), et le théorème des aires tient-il sur les données GWOSC ? | `cosmology/ccc.py`, `cosmology/blackholes.py` |
| **Univers prédictif** | La dynamique cosmique a-t-elle une mémoire non-markovienne et de l'information prédictive thermodynamiquement utile (Still et al.) ? | `cosmology/predictive.py` |
| **Holographie** | L'organisation des structures croît-elle comme une aire ou comme un volume (extensivité de l'entropie de configuration) ? | `cosmology/holography.py` |
| **Réflexivité** | Deux systèmes astrophysiques couplés forment-ils une boucle de rétroaction bidirectionnelle effective — « se regardent-ils » ? | `metrics/reflexivity.py`, `observer/selfobservation.py` |
| **Cognition incarnée** | La « forme » d'un système (magnétosphère, morphologie galactique) effectue-t-elle une computation mesurable au-delà de sa simple inertie physique ? | `metrics/embodiment.py` |

Le contrat interprétatif complet — ce qu'un résultat positif implique et
n'implique **pas**, les pièges propres à chaque question, le registre des
quantités non testables (NOT_A_TEST) — est dans [docs/THEORY.md](docs/THEORY.md).

### Politique de batterie statistique

Aucun module ne conclut seul. Chaque signature rapporte une probabilité de
dépassement (PTE) contre son modèle nul et s'enregistre dans
`aion.stats.SignatureRegistry`, le registre global de la batterie AION :
correction de multiplicité Benjamini-Hochberg appliquée à l'ensemble des tests
inter-modules, séparation des modes exploratoire/confirmatoire, exclusion des
quantités étiquetées NOT_A_TEST, et claim ladder attaché à chaque résultat.
Les configurations d'analyse sont gelées via `aion.prereg` (hash sha256)
avant tout passage sur données réelles.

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
│   │   ├── anticipation.py   # entropie de transfert, tests prédictifs
│   │   ├── reflexivity.py    # couplage bidirectionnel effectif (R-index, S-index)
│   │   └── embodiment.py     # computation morphologique, capacité de réservoir (IPC)
│   ├── cosmology/     # Questions cosmologiques opérationnalisées
│   │   ├── ccc.py            # points de Hawking, cercles à faible variance (CCC de Penrose)
│   │   ├── holography.py     # extensivité de l'entropie de configuration (aire vs volume)
│   │   ├── blackholes.py     # théorème des aires (GWOSC), postérieure M_max (Smolin)
│   │   └── predictive.py     # mémoire non-markovienne, frontières de Markov, thermo prédictive
│   ├── experiments/   # Expériences computationnelles
│   │   └── dimensionality.py # Φ, fidélité de Huygens, capacité mémoire vs dimension d
│   ├── observer/      # L'observateur dans le système
│   │   └── selfobservation.py # chronologie de l'auto-observation (NOT_A_TEST)
│   ├── nullmodels/    # Modèles « morts » de référence
│   │   ├── gravity.py        # champs gaussiens, mocks, randomisation
│   │   ├── surrogates.py     # phase aléatoire, IAAFT, time-slides, sign-flips par blocs
│   │   └── skies.py          # ciels gaussiens HEALPix, injection de points de Hawking
│   ├── stats.py       # PTE, look-elsewhere, FDR, claim ladders, SignatureRegistry
│   ├── prereg.py      # pré-enregistrement gelé (config JSON + sha256)
│   └── pipeline.py    # Orchestration : binner par époque, mesurer, comparer
├── docs/
│   ├── PROTOCOL.md           # Protocole scientifique détaillé
│   ├── THEORY.md             # Contrat interprétatif des six questions étendues
│   ├── CALIBRATION.md        # Puissance par injection (porte G3) — méthode + chiffres
│   ├── VEILLE.md             # Registre horodaté des verdicts de veille (porte G1)
│   └── DATA_SOURCES.md       # Guide des données ouvertes
├── examples/
│   ├── quickstart.py         # Pipeline minimal de bout en bout
│   └── extended_tour.py      # Tour guidé hors-ligne des six questions (< 2 min)
├── scripts/
│   └── calibrate_ccc.py      # Campagne de calibration du scan CCC (nightly CI)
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
