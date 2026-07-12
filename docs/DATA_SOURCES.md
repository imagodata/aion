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

## CMB épinglé : Planck PR3 et WMAP DR5

Les fichiers sont **épinglés par version** (suffixes `R3.00`/`R3.01` = PR3) ;
le nom de fichier exact entre dans la configuration gelée (`aion.prereg`)
avant tout passage sur données réelles.

| Produit | Fichier (version épinglée) | Accès | Usage AION |
|---------|----------------------------|-------|------------|
| **Planck PR3 — carte SMICA** | `COM_CMB_IQU-smica_2048_R3.00_full.fits` (variantes NILC/SEVEM/Commander idem) | `http://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=COM_CMB_IQU-smica_2048_R3.00_full.fits` ; miroir IRSA `https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/` ; lecture `healpy.read_map` | Carte T (I_STOKES) pour `cosmology/ccc.py` ; la robustesse inter-méthodes (SMICA vs SEVEM vs 70 GHz) est un test en soi |
| **Planck PR3 — masque commun** | `COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits` | `http://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits` ; miroir IRSA (même répertoire) | Masquage **identique** des données et des simulations — composante obligatoire du modèle nul |
| **Planck PR3 — spectre best-fit** | `COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt` | PLA `https://pla.esac.esa.int` (rubrique Cosmology, fichier texte : colonnes ℓ, D_ℓ TT/TE/EE ; conversion C_ℓ = 2π D_ℓ/(ℓ(ℓ+1))) | Réalisations gaussiennes via `hp.synfast` — cœur du nul de `nullmodels/skies.py` |
| **Planck FFP10 (simulations)** | `dx12_v3_*_mc_*.fits` (1000 réalisations CMB lensées + 300 de bruit) | PLA rubrique Simulations ; aussi au NERSC (portail Planck public) | Nul « de luxe » : beam effectif, scan, bruit anisotrope, lensing — la version acceptée par les deux camps du débat CCC |
| **WMAP DR5 (9 ans)** | Cartes de température par bande, notamment W 94 GHz | LAMBDA `https://lambda.gsfc.nasa.gov/product/wmap/dr5/` (FITS HEALPix direct) | Croisement inter-expériences des candidats (`ccc.coincidence_test`) — l'argument restant d'An et al. est la coïncidence Planck/WMAP |

## Ondes gravitationnelles et objets compacts

| Source | Contenu | Accès | Usage AION |
|--------|---------|-------|------------|
| **GWOSC / GWTC-3** | Strain public LIGO/Virgo O1-O3, catalogue GWTC-3 et échantillons postérieurs (m1, m2, χ, M_f, χ_f) | `https://gwosc.org` (HDF5/GWF, API REST, anonyme) ; release GWTC-3 sur Zenodo | `blackholes.area_theorem_test` (Isi et al. 2021) ; corrélations de bruit H1-L1 avec nul par time-slides (`nullmodels/surrogates.time_slides`) |
| **ATNF Pulsar Catalogue** | Masses de pulsars et paramètres associés | `https://www.atnf.csiro.au/research/pulsar/psrcat/` (web + `psrqpy`) — **version datée obligatoire** : noter le numéro de version du catalogue (page « catalogue version history ») dans la config gelée `aion.prereg` | `blackholes.smolin_mmax_posterior` : postérieure P(M_max) avec/sans mesures contestées (PSR J0740+6620 2.08±0.07 M☉ ; J0952-0607 2.35±0.17 M☉, contestée) |

## Séries temporelles multi-bandes (réflexivité, cognition incarnée)

| Source | Contenu | Accès | Usage AION |
|--------|---------|-------|------------|
| **Fermi-LAT Light Curve Repository** | 1525 sources variables 4FGL, binning 3/7/30 jours, flux + indices photon | `https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/` (CSV/JSON par source, API HTTP) | Bande gamma des paires AGN/blazars — cible principale du R-index (`metrics/reflexivity.py`) |
| **OVRO 40m blazar monitoring** | ~1800 blazars à 15 GHz, 2 obs./semaine depuis 2008 | **Accès restreint** : releases partielles publiques par publication ; jeu complet sur demande sous Data Usage Policy (Caltech) | Bande radio des mêmes blazars (croisement 4FGL/CGRaBS). **Mode dégradé documenté** : sans OVRO, se rabattre sur les paires gamma (Fermi LCR) × optique (ASAS-SN Sky Patrol, `https://asas-sn.osu.edu`, public) et sur les releases partielles publiées |
| **OMNIWeb (NASA SPDF)** | Vent solaire (Bz, V, n, pression) + indices géomagnétiques Dst, Kp, AE, SYM-H — horaire/5 min/1 min depuis 1963 | `https://omniweb.gsfc.nasa.gov` (formulaire + FTP/HTTPS, CSV/ASCII) ; aussi via CDAWeb | Calibration **négative** du R-index (couplage fort quasi unidirectionnel soleil→Terre, TE retour ≈ 0) ; driver/état du « corps » magnétosphérique pour `metrics/embodiment.py` (IPC, MC_W) |
| **Kp/ap (GFZ Potsdam) & Dst/AE (WDC Kyoto)** | Indices géomagnétiques de référence | `https://kp.gfz-potsdam.de/en/data` ; `https://wdc.kugi.kyoto-u.ac.jp` (libre) | Sources alternatives/croisées à OMNIWeb pour réplication indépendante |
| **Galaxy Zoo (GZ2, GZ DECaLS)** | Vecteurs morphologiques (spirale/elliptique/barre, concentration) | `https://data.galaxyzoo.org` (GZ2, Hart et al. 2016) ; catalogues GZ-DECaLS (Walmsley 2022) / Zoobot | `embodiment.morphology_environment_information` : information morphologie↔environnement (relation de Dressler 1980 = contrôle positif connu) |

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
