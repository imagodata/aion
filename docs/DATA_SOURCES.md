# DATA_SOURCES.md — Données ouvertes pour AION

## Catalogues de galaxies (la machine à remonter le temps)

| Source | Contenu | Accès | Usage AION |
|--------|---------|-------|------------|
| **SDSS DR18** | ~4M spectres, photométrie de millions de galaxies, z ≲ 0.7 (et quasars au-delà) | `astroquery.sdss`, CasJobs SQL | Distribution 3D, dimension fractale par tranche de z |
| **DESI DR1** | Dizaines de millions de redshifts | data.desi.lbl.gov | Réplication indépendante, grande profondeur |
| **Euclid** | Cartographie d'un tiers du ciel, lentillage faible → matière noire | ESA Euclid Science Archive | Le « câblage invisible » : topologie de la toile sombre |
| **Rubin/LSST** | Film du ciel sur 10 ans, alertes transitoires | data previews, brokers (Fink, ALeRCE) | Séries temporelles massives → tests d'anticipation |
| **JWST (MAST)** | Galaxies à z > 10, univers < 500 Myr | archive.stsci.edu, `astroquery.mast` | Les premières structures : état « initial » des signatures |
| **Gaia DR3** | ~1.8 milliard d'étoiles, astrométrie, variabilité | `astroquery.gaia`, archives ESA | Dynamique fine de la Voie lactée comme système intégré |

## Séries temporelles stellaires (les « sens » des étoiles)

| Source | Contenu | Usage AION |
|--------|---------|------------|
| **Kepler/K2** | Courbes de lumière haute précision, astérosismologie | Information mutuelle intra-stellaire, oscillations |
| **TESS** | Photométrie quasi tout le ciel | Cycles d'activité, complexité statistique des courbes |
| **Mount Wilson HK** | Cycles magnétiques type solaire sur des décennies | Anomalies vs dynamo standard |
| **SOHO/SDO** | Le Soleil comme système de référence le mieux observé | Calibration des métriques d'intégration |

## Simulations (les modèles nuls)

| Source | Contenu | Usage AION |
|--------|---------|------------|
| **IllustrisTNG** | Simulations magnéto-hydro cosmologiques, API publique www.tng-project.org | Référence « univers mort » principale |
| **EAGLE** | Simulation indépendante (modèles sous-grille différents) | Contrôle de robustesse du modèle nul |
| **Quijote** | 44 000+ simulations N-corps | Statistique massive pour les distributions nulles |
| **CAMELS** | Milliers de simulations à paramètres variés | Marginaliser sur l'incertitude des modèles |

## Fonds et événements

| Source | Usage AION |
|--------|------------|
| **Planck (CMB)** | Spectre de puissance initial → calibration des champs gaussiens nuls |
| **LIGO/Virgo/KAGRA (GWOSC)** | Ondes gravitationnelles : le « signal » entre nœuds massifs |
| **Event Horizon Telescope** | Données publiques M87*/Sgr A* : l'horizon comme membrane informationnelle |

## Outils Python recommandés

```
astropy, astroquery          # accès et manipulation
lightkurve                   # courbes de lumière Kepler/TESS
illustris_python             # API TNG
giotto-tda / ripser          # homologie persistante (topologie de la toile)
nolds, antropy               # dimensions fractales, entropies de séries temporelles
pyinform / IDTxl             # entropie de transfert, information mutuelle
halotools, Corrfunc          # fonctions de corrélation rapides
```

## Volumétrie et stratégie

Commencer petit et local : un sous-échantillon SDSS (10⁵ galaxies, fichiers
FITS de quelques Go) suffit pour valider tout le pipeline de métriques.
Monter en charge ensuite via les serveurs de calcul des archives (CasJobs,
TNG JupyterLab) plutôt que de rapatrier les pétaoctets.
