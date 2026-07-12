# THEORY.md — Le contrat interprétatif d'AION

> Ce document est le contrat entre les questions métaphysiques d'origine du
> projet et ce que le code mesure réellement. Il dit, pour chaque question :
> ce qu'on a opérationnalisé, ce qu'un résultat positif implique et — surtout —
> ce qu'il N'IMPLIQUE PAS, ce qu'un résultat négatif contraint, et où sont les
> pièges. Toute interprétation d'une sortie d'AION qui dépasse ce contrat est
> une surinterprétation, par définition du projet.

Ce document complète [PROTOCOL.md](PROTOCOL.md) (protocole en trois étapes,
niveaux d'interprétation 0-3) et s'appuie sur six recherches vérifiées
adversarialement (`.claude/research/*.json`) : chaque affirmation factuelle
citée ici a survécu — ou non, et c'est dit — à une tentative active de
réfutation contre la littérature jusqu'à mi-2026.

---

## 1. La politique de verdict du projet

Avant les questions elles-mêmes, les règles qui s'appliquent à toutes.

### 1.1 PTE contre un nul explicite, jamais « compatible avec l'hypothèse »

Aucun module AION ne conclut « les données sont compatibles avec X ». Toute
hypothèse est compatible avec presque tout ; ce qui se mesure, c'est l'écart à
un modèle nul **explicite et publié avec le résultat**. Le verdict d'un module
est une *probability to exceed* (PTE) calculée par `aion.stats.pte` avec
l'estimateur conservateur (1 + #{nul ≥ données}) / (1 + n_sims) — jamais zéro,
jamais de p-value paramétrique sur une distribution supposée.

### 1.2 Look-elsewhere par construction

Quand un module balaie plusieurs échelles, lags ou seuils, la significativité
est calculée par la max-statistique **par réalisation du nul**
(`aion.stats.lookelsewhere_pte`) : pour chaque simulation, on retient le
maximum sur toutes les échelles, et la PTE globale compare le maximum des
données à cette distribution. La correction de l'effet « look-elsewhere »
n'est pas une option appliquée après coup ; elle est dans la structure de la
statistique. C'est la leçon directe du débat CCC (§ 8).

### 1.3 Exploratoire vs confirmatoire, et la batterie FDR

AION accumule des dizaines de signatures. À α = 5 %, une batterie de ~24 tests
produit 1 à 2 « détections » fortuites *par construction*. La parade :

- Chaque résultat est un `aion.stats.SignatureResult` étiqueté
  `mode="exploratoire"` ou `mode="confirmatoire"`.
- Un résultat exploratoire ne peut **jamais** être annoncé comme signal. Il ne
  peut que motiver un test confirmatoire, dont la configuration (échelles,
  lags, seuils, rayons d'appariement) est gelée par `aion.prereg.freeze` —
  hash SHA-256, tag git `aion-prereg-<sha256[:8]>` — **avant** le premier
  passage sur données réelles. Le repo est le registre.
- La correction de multiplicité inter-modules est faite au niveau de la
  batterie entière par `aion.stats.SignatureRegistry.battery_fdr`
  (Benjamini-Hochberg sur les résultats `is_test=True` du mode confirmatoire).
  Aucun module ne contrôle son erreur seul dans son coin.

### 1.4 Réplication avant « signal »

Toute déviation significative doit être répliquée sur un second jeu de données
indépendant (seconde carte CMB, second catalogue, seconde simulation) avant
d'être étiquetée « signal » où que ce soit. Une anomalie sur une seule carte
Planck (SMICA mais pas SEVEM/NILC/Commander) est un artefact de séparation de
composantes jusqu'à preuve du contraire.

### 1.5 Un nul sans puissance déclarée est ininterprétable

Un résultat négatif ne contraint rien si le test était sous-puissant. Chaque
module observationnel expose une injection de signal synthétique (par exemple
`aion.nullmodels.skies.inject_hawking_points`) et publie sa courbe
d'efficacité de détection via `aion.stats.detection_efficiency` (force
minimale détectable à 50 % et 90 %). « Pas de détection » se lit alors :
« pas de signal au-dessus de telle amplitude », ce qui est un résultat.

### 1.6 Le claim ladder

Chaque sortie riche porte un champ `claim_ladder` (`aion.stats.ClaimLadder`)
machine-readable : question d'origine, proxy réellement mesuré, ce qu'un
positif implique / n'implique pas, ce qu'un négatif implique, puissance du
test, et le drapeau `is_test`. Les sections 2 à 7 ci-dessous sont la version
humaine de ces claim ladders. Le § 9 recense les quantités `is_test=False`
(NOT_A_TEST), qui ne participent pas à la batterie statistique.

---

## 2. Q1 — La conscience à différents niveaux de dimensions de l'espace-temps

**Question métaphysique.** La conscience (ou tout traitement intégré
d'information) peut-elle exister dans un espace-temps de dimensionnalité
autre que 3+1 ? Le 3+1 est-il privilégié, et pourquoi ?

**Décomposition opérationnelle.** On ne peut observer aucun autre univers, et
il n'existe aucune vérité-terrain de la conscience. La question est donc
remplacée par une question structurelle mesurable : *la capacité d'un substrat
local à intégrer, retenir et transmettre de l'information dépend-elle de la
dimension d'immersion ?* — sur des réseaux causaux et géométriques générés de
façon reproductible, à degré moyen fixé entre dimensions.

**Proxys mesurés** (`aion.experiments.dimensionality`) :

| Proxy | Fonction | Ce qu'il mesure réellement |
|---|---|---|
| Intégration Φ(d) | `aion.experiments.dimensionality.phi_vs_dimension` (via `aion.metrics.integration.stochastic_interaction_phi`) | interaction stochastique de Barrett-Seth sur des sous-systèmes ≤ 8 nœuds, par dimension |
| Fidélité de canal | `aion.experiments.dimensionality.huygens_channel_fidelity` | netteté du front d'onde et énergie de traîne, noyaux de Green analytiques |
| Mémoire de travail | `aion.experiments.dimensionality.memory_capacity_vs_dimension` | capacité mémoire reservoir (Jaeger) d'un réseau d-dimensionnel |
| Câblabilité | `aion.experiments.dimensionality.percolation_window` | fenêtre de densité entre percolation et sur-connexion |
| Dimension effective | `aion.experiments.dimensionality.spectral_dimension` | dimension spectrale par marche aléatoire — pont vers les dimensions non entières et `aion.metrics.fractal` |

**Les arguments analytiques, cités sans simulation.** Deux contraintes
dimensionnelles relèvent du théorème, pas de l'expérience numérique, et le
module les documente sans prétendre les retester :

- **d_t ≠ 1 est exclu analytiquement** : avec plusieurs dimensions de temps,
  les équations de champ deviennent ultrahyperboliques et le problème de
  Cauchy est mal posé (Courant-Hilbert ; Tegmark 1997) — perte de
  prédictibilité, donc pas de substrat capable d'anticiper quoi que ce soit.
  Notons que même Scargill, le critique principal de l'argument anthropique
  spatial, juge la partie temporelle de l'argument convaincante.
- **d_s > 3 déstabilise orbites et atomes** (Ehrenfest 1917 ; force en
  1/r^(d-1), pas d'orbite circulaire stable pour d ≥ 4, pas d'états liés
  atomiques) : la chimie complexe n'a pas de support stable.

Le module ne SIMULE que ce qui se mesure : la dépendance en d des proxys
d'intégration/mémoire/transmission, pour d spatial entier (et non entier via
la dimension spectrale).

**Un positif (courbe Φ(d), MC(d) ou fidélité(d) non triviale) implique :**
la géométrie dimensionnelle d'un substrat local affecte mesurablement ses
capacités de traitement d'information, au-delà du simple degré moyen — à
condition que l'effet survive au nul par rewiring (même séquence de degrés,
plongement détruit).

**Il N'IMPLIQUE PAS :** que la conscience exige d = 3 ; que les univers
d ≠ 3+1 sont inhabités ; que Φ_SI mesure la conscience. Il n'existe aucune
vérité-terrain de la conscience : toute conclusion porte sur l'intégration,
la mémoire et la transmission, jamais sur l'expérience subjective.

**Un négatif (courbes plates ou monotones triviales) implique :** à ce niveau
de description (réseaux à localité contrainte, dynamique tanh/VAR), la
dimension n'apporte rien au-delà de la densité de connexions. C'est une vraie
contrainte sur les arguments anthropiques « structurels » : ils devraient
alors reposer entièrement sur la physique (stabilité, Huygens), pas sur la
théorie de l'information.

**Pièges spécifiques** (verdicts adversariaux) :

1. **L'optimum à d = 3 est plausiblement un artefact** — verdict adversarial :
   *confirmé* (au sens où le scepticisme est fondé). Aucune étude n'établit un
   optimum robuste de Φ à d = 3 ; à degré fixé la tendance attendue est
   monotone, et la fragilité de Φ aux choix de normalisation est documentée
   (Barrett & Mediano 2019 : Φ « pas bien défini » pour des systèmes
   généraux). D'où l'exigence : balayage de protocoles pré-enregistré, avec et
   sans normalisation, plusieurs proxys — sinon on *fabrique* l'optimum.
2. **Huygens ne fait pas loi de vie ou de mort** — verdict : *confirmé comme
   surinterprétation*. Le principe de Huygens fort (front net, sans traîne) ne
   vaut qu'en dimension spatiale impaire ≥ 3 — c'est le seul test du module
   fondé sur un théorème exact, auto-validé contre les noyaux de Green
   analytiques. Mais la traîne en d pair *dégrade* la signalisation
   (interférence inter-symboles), elle ne l'*interdit* pas : le front
   d'arrivée reste net, le canal est égalisable, le débit résiduel est non
   nul. `huygens_channel_fidelity` rapporte une fidélité et une énergie de
   queue, pas un verdict d'habitabilité.
3. **L'unicité du 3+1 (Tegmark) est contestée** — verdict : *confirmé comme
   contesté*. Scargill (2019-2020) exhibe une gravité scalaire 2+1 avec limite
   newtonienne et des graphes planaires dotés des propriétés (small-world,
   modularité hiérarchique) jugées essentielles aux réseaux neuronaux.
   Conséquence pour AION : d < 3 se teste, il ne s'exclut pas a priori.
4. **Les proxys gaussiens ne bornent pas le vrai Φ** — verdict : *confirmé
   (doublement contesté)*. Φ_SI et la TE gaussienne n'ont aucune relation
   prouvée avec le Φ de l'IIT pour des systèmes non gaussiens ; et l'IIT
   elle-même est accusée de non-falsifiabilité (lettre des 124 chercheurs,
   2023). Les sorties du module sont des proxys d'intégration, point.

---

## 3. Q2 — Trous noirs et univers de Penrose : vérifiables ?

**Question métaphysique.** Les trous noirs et la cosmologie cyclique conforme
(CCC) de Penrose sont-ils vérifiables ? L'univers actuel porte-t-il des traces
d'un éon précédent ?

**Décomposition opérationnelle.** La question se scinde en deux volets au
statut épistémique opposé, et c'est volontaire :

- **Les trous noirs : la science qui marche.** Le théorème des aires de
  Hawking a été réellement testé (Isi et al. 2021, GW150914 : confiance
  > 95 %) sur données publiques GWOSC. La prédiction de Smolin (sélection
  naturelle cosmologique : pas d'étoile à neutrons au-delà de ~2 M☉) est une
  vraie prédiction falsifiable — et elle est aujourd'hui fortement défavorisée.
- **La CCC : la science en litige.** Les prédictions observationnelles
  (cercles à faible variance, points de Hawking) ont toutes été réfutées ou
  ramenées à la non-significativité par des groupes indépendants ; le point de
  friction est, à chaque fois, le modèle nul et la marginalisation des choix
  d'échelle. AION rend ces deux éléments natifs.

**Proxys mesurés :**

| Volet | Fonction | Ce qu'elle mesure |
|---|---|---|
| Théorème des aires | `aion.cosmology.blackholes.area_theorem_test` (avec `aion.cosmology.blackholes.kerr_horizon_area`) | P(A_finale > A_1 + A_2) sur postérieurs GWTC |
| Smolin M_max | `aion.cosmology.blackholes.smolin_mmax_posterior` | postérieure P(M_max) avec/sans mesures contestées |
| Points de Hawking | `aion.cosmology.ccc.hawking_point_scan` (pentes via `aion.cosmology.ccc.ring_slopes`, échelles `aion.cosmology.ccc.DEFAULT_SCALES`) | PTE look-elsewhere des pentes annulaires, données et sims dans le même pipeline |
| Cercles G&P | `aion.cosmology.ccc.ring_variance_scan` | variance annulaire avec nul position-dépendant + contre-vérification clipping Bodnia |
| Coïncidence Planck/WMAP | `aion.cosmology.ccc.coincidence_test` | appariement de candidats entre cartes vs nul à positions aléatoires — paramètres gelés via `aion.prereg.freeze` |
| Polarisation | `aion.cosmology.ccc.stack_profiles` | profil T/E empilé aux positions candidates |

**Un positif implique :**

- *Théorème des aires* : la cohérence de la relativité générale
  semi-classique sur un événement de plus — résultat attendu, le contrepoint
  « science qui marche ».
- *CCC* : un excès de structures annulaires survivant au look-elsewhere, à la
  réplication sur les quatre cartes Planck (SMICA, NILC, SEVEM, Commander), à
  la variation de masque et au clipping des pixels brillants. Cela
  n'impliquerait PAS la CCC : avant-plans galactiques, systématiques de
  séparation de composantes et autres cosmologies à rebond (Nelson &
  Wilson-Ewing 2011 : la signature circulaire n'est pas exclusive à la CCC)
  passent en premier. Niveau 1-2 du protocole, pas plus.

**Il N'IMPLIQUE PAS :** que l'éon précédent existe ; que le crossover conforme
a eu lieu (non testable, § 9) ; pour Smolin, qu'une masse > 2 M☉ « réfute » la
sélection naturelle cosmologique en bloc — elle réfute la chaîne incluant
l'équation d'état de Bethe-Brown, c'est-à-dire la prédiction telle que Smolin
l'a lui-même reformulée en 2012 (< 2,0 M☉).

**Un négatif implique :** pour la CCC, une contrainte sur les paramètres
An-Meissner-Nurowski-Penrose *tels que gelés dans la config pré-enregistrée*
(amplitude, rayon ≤ 0,035 rad, cut-off 0,08 rad), avec efficacité de détection
publiée. Pour le théorème des aires, une violation serait une anomalie majeure
(niveau 3) à épuiser d'abord par toutes les explications instrumentales.

**Pièges spécifiques** (verdicts adversariaux — tous *confirmés*) :

1. **Le look-elsewhere annule le signal points de Hawking.** Jow & Scott
   (JCAP 2020) reproduisent exactement le 99,98 % d'An et al. sur SMICA 2018,
   puis marginalisent sur 52 échelles d'anneaux : PTE 13 % (~1σ). Un tiers du
   signal vient d'un *seul* point à 4,8σ en (l, b) = (137,8°, 78,3°), et
   l'empilement en polarisation E est vide. D'où : `hawking_point_scan`
   intègre la marginalisation par construction, et un diagnostic leave-one-out
   spatial est obligatoire pour tout candidat dominant.
2. **Aucune réanalyse indépendante ne confirme** (Bodnia v3 2024 → mi-2026 :
   rien), et Meissner & Penrose 2025 ne répondent pas au look-elsewhere tout
   en ajoutant une explication a posteriori (époque d'ondes gravitationnelles)
   pour des spots deux fois trop grands.
3. **Les cercles de 2010 venaient d'un nul défectueux** (trois réfutations
   indépendantes en 2011), et Bodnia et al. montrent que quelques pixels
   anormalement brillants ou sombres fabriquent des régions « riches en
   cercles ». D'où la contre-vérification clipping |T| > 5σ dans
   `ring_variance_scan`, et le nul position-dépendant (normalisation par
   centre et par rayon sur les sims).
4. **L'argument de coïncidence Planck/WMAP n'a jamais été testé contre le bon
   nul.** C'est le claim résiduel le plus fort d'An et al., et il n'a jamais
   été évalué en tenant compte du fait que les deux cartes observent le *même
   ciel* : des extrêmes gaussiens communs coïncident nécessairement.
   `coincidence_test` est conçu pour ce test — décisif, jamais fait — avec
   rayon d'appariement et statistique gelés avant de regarder les données
   (deux degrés de liberté qui suffisent à fabriquer ou détruire le résultat).
5. **Smolin : jamais un booléen « réfuté ».** Les masses des pulsars « veuves
   noires » sont dépendantes du modèle d'éclairement du compagnon (B1957+20
   est passée de 2,40 ± 0,12 à 1,81 ± 0,07 M☉ après réanalyse par éclipses
   gamma). `smolin_mmax_posterior` livre la postérieure P(M_max) **avec et
   sans** les mesures contestées (J0952-0607 : 2,35 ± 0,17, contestée ;
   J0740+6620 : 2,08 ± 0,07, robuste). Le verdict adversarial confirme que la
   prédiction est fortement défavorisée même sans les veuves noires — mais la
   sortie du module reste une distribution, pas une sentence.

---

## 4. Q3 — L'univers prédit-il ce qu'il doit générer ?

**Question métaphysique.** L'univers anticipe-t-il, encode-t-il, « apprend »-il
ce qu'il génère — au sens de Friston (inférence active), Vanchurin (univers
auto-apprenant), ou de l'« autodidactic universe » ?

**Décomposition opérationnelle.** « Prédire » se traduit en quatre quantités
distinctes et mesurables, du plus faible au plus exigeant : (i) un terme de
mémoire non-markovien dans l'évolution des structures ; (ii) un avantage
prédictif out-of-sample d'un modèle augmenté contre un modèle physique ;
(iii) une structure d'écran (frontière de Markov) entre un système et son
environnement ; (iv) une efficacité thermodynamique de la prédiction (Still
et al. 2012 : l'information retenue inutile à la prédiction est de la
dissipation évitable).

**Proxys mesurés** (`aion.cosmology.predictive`) :

| Proxy | Fonction | Ce qu'il mesure |
|---|---|---|
| Évidence rétro-prédictive | `aion.cosmology.predictive.bayesian_retro_predictive` (renforce `aion.metrics.anticipation.retro_predictive_test`) | ΔBIC physique vs augmenté + validation croisée leave-one-epoch-out ; ΔBIC > 10 requis pour « fort » |
| Mémoire non-markovienne | `aion.cosmology.predictive.nonmarkov_memory_test` | AR(1) vs noyau mémoire, comparaison BIC |
| Écran de frontière | `aion.cosmology.predictive.markov_boundary_test` (réutilise la CMI gaussienne de `aion.metrics.anticipation`) | I(interne ; externe \| frontière) ≈ 0 ⇒ structure de couverture de Markov |
| Thermodynamique de la prédiction | `aion.cosmology.predictive.prediction_thermodynamics` | I_mem − I_pred (inefficacité prédictive, Still et al. 2012) |
| Indice d'assemblage | `aion.cosmology.predictive.assembly_proxy` | complexité par compression — **mode exploratoire uniquement** |

**Un positif implique :** une structure statistique réelle — mémoire longue,
avantage prédictif, écran conditionnel — *au-delà du nul gravitationnel
explicite* (mocks N-corps Quijote/TNG, surrogates). L'ordre d'interprétation
est imposé par le niveau 1 du protocole : un noyau mémoire dans la croissance
des structures est de la **physique manquante** (baryons, feedback,
neutrinos) AVANT d'être de l'« apprentissage ». Si le terme mémoire gagne
aussi sur les mocks ΛCDM purs, c'est de la dynamique gravitationnelle
ordinaire et l'hypothèse est morte.

**Il N'IMPLIQUE PAS :** que l'univers « infère », « apprend » ou « veut »
quoi que ce soit. On peut falsifier « les galaxies forment des frontières de
Markov plus nettes que la gravité pure » ; on ne peut PAS falsifier
« l'univers fait de l'inférence active » — c'est une interprétation, pas une
observable. La distinction est affichée dans chaque claim ladder du module.

**Un négatif implique :** une contrainte quantitative sur l'amplitude de tout
terme de mémoire/apprentissage compatible avec les données — rejoignant le
résultat nul existant (contrainte 2026 sur la mémoire cosmologique
dissipative : ajustement identique à ΛCDM, critères d'information en faveur
de ΛCDM). C'est le scénario le plus probable et il est publiable tel quel.

**Pièges spécifiques** (verdicts adversariaux) :

1. **Aucune signature d'apprentissage cosmique n'a jamais été validée** —
   verdict : *confirmé*. Vanchurin et l'« autodidactic universe » sont des
   cadres conceptuels sans prédiction quantitative testée ; Vanchurin
   reconnaît lui-même le problème de falsifiabilité (tout phénomène se modèle
   par un réseau de neurones). Voir § 9 : NOT_A_TEST.
2. **Le FEP ne s'applique pas à toute frontière de Markov** — verdict :
   *confirmé*. Aguilera et al. (2021) et Biehl et al. (2021) montrent que les
   conditions du principe d'énergie libre ne tiennent que sur un espace de
   paramètres étroit, hors-équilibre. `markov_boundary_test` quantifie donc la
   *fréquence* des vraies structures d'écran, en s'attendant à ce qu'elles
   soient rares — et un écran trouvé reste un fait de structure de covariance,
   pas une preuve d'inférence.
3. **L'indice d'assemblage est contesté** — verdict adversarial : *contesté*
   (un des deux seuls verdicts non tranchés du corpus, à respecter comme
   tel). Zenil et al. (2024) prouvent que l'indice équivaut pratiquement à la
   compression LZ / entropie de Shannon (corrélation confirmée en pratique,
   Ozelim et al.) ; les auteurs originaux ripostent en 2025 avec des
   contre-exemples publiés. Le débat est réellement ouvert entre experts.
   Conséquence dans AION : `assembly_proxy` est étiqueté exploratoire en
   permanence, sa docstring déclare la corrélation connue avec l'entropie de
   Shannon, et il ne peut pas entrer dans la batterie confirmatoire.
4. **La borne de Lloyd n'est pas un test** (§ 9) : rapporter I_obs/I_Lloyd
   discrimine en pratique « observé vs N-corps », jamais « calcul vs
   non-calcul ».

---

## 5. Q4 — Liens avec l'univers holographique

**Question métaphysique.** L'information de l'univers est-elle encodée sur des
surfaces plutôt que dans des volumes ? Vivons-nous dans un univers
holographique ?

**Décomposition opérationnelle.** La borne de Bousso (S ≤ A/4 sur les feuilles
lumière) est inattaquable par les données de galaxies : l'entropie observable
est sous-saturée d'un facteur ~10^18 (Egan & Lineweaver 2010 : ~10^104 k_B de
trous noirs supermassifs contre ~10^122 pour l'horizon). Ce qu'on PEUT
mesurer, c'est l'**extensivité** de l'organisation : l'entropie de
configuration et l'information mutuelle des champs cosmiques croissent-elles
en volume (L³, prédiction ΛCDM) ou en aire (L²) ?

**Proxys mesurés** (`aion.cosmology.holography`) :

| Proxy | Fonction | Ce qu'il mesure |
|---|---|---|
| Extensivité | `aion.cosmology.holography.configuration_entropy_scaling` | exposant α du fit S(L) ~ L^α, évidence AIC α=2 vs α=3, plage dynamique en L réellement disponible |
| Loi d'aire de l'IM | `aion.cosmology.holography.gaussian_mi_area_law` | exposant du scaling de l'IM gaussienne sous-cube/complément |
| Recensement d'entropie | `aion.cosmology.holography.entropy_budget_census` | NOT_A_TEST — bornes pédagogiques de la littérature (§ 9) |

Séquence obligatoire : mocks log-normaux → simulations Quijote → données.
Aucun passage sur données réelles avant que la plage dynamique en L des mocks
ait montré que L² et L³ sont *discriminables* avec le volume du survey.

**Un positif (scaling anormal, IM saturée ou α < 3 robuste) implique :** une
organisation du champ de densité dominée par la surface — une découverte
majeure de statistique cosmique, à confronter d'abord aux distorsions en
espace de redshift, au biais des galaxies, à la fonction de sélection et à la
géométrie du masque, tous forward-modélisés dans le nul.

**Il N'IMPLIQUE PAS — et c'est écrit en toutes lettres dans la docstring du
module :** un scaling en volume de l'entropie de configuration des galaxies ne
réfute PAS le principe holographique. La borne de Bousso porte sur l'entropie
totale d'une feuille lumière (degrés de liberté fondamentaux, gravité
quantique), pas sur les statistiques coarse-grained des galaxies. Le module
mesure l'extensivité de l'organisation, pas la validité de l'holographie.
Symétriquement, une loi d'aire de l'IM ne « confirme » pas l'holographie :
pour tout champ à corrélations intégrables et résolution fixée, une loi
d'aire est quasi automatique (verdict adversarial : portée discriminante
limitée), et l'IM d'un champ continu est UV-divergente — le résultat n'a de
sens qu'à lissage fixé, ce que le module impose et rapporte.

**Un négatif (extensivité confirmée, α ≈ 3) implique :** ΛCDM se comporte
comme prévu ; la mesure établit pour la première fois sur catalogues réels la
loi d'aire/volume de l'IM extrapolée du théorème de Wolf-Verstraete-
Hastings-Cirac — extrapolation jamais vérifiée numériquement à ce jour
(verdict adversarial : *confirmé*, c'est précisément le créneau du module).

**Pièges spécifiques** (verdicts adversariaux) :

1. **Le fit holographique sur Planck est un match nul, pas une victoire** —
   *confirmé* : χ² = 824,0 (holographique) vs 824,5 (ΛCDM) pour l ≥ 30, échec
   sous l < 30 où la QFT duale devient non-perturbative, et aucun refit sur
   Planck PR4/ACT DR6 depuis. Citer ce résultat comme « l'holographie fitte
   aussi bien que ΛCDM » sans la clause l < 30 est une surinterprétation type.
2. **L'énergie sombre holographique originale est défavorisée** — *confirmé*
   (re-vérifié 2026-07-12, cf. docs/VEILLE.md C3) : exclusion bayésienne par
   ACT DR6 + DESI DR2 + DESY5 (tension > 10σ pour la variante Ricci),
   désormais publiée en revue (Wu et al., Chinese Physics C 50, 045105, 2026)
   et sans contre-analyse à ce jour. Périmètre exact : le HDE de Li (échelle
   IR = horizon futur) et le Ricci-DE — PAS les variantes à cutoff alternatif
   (Hubble, Barrow/Tsallis…), champ distinct toujours actif. La préférence
   DESI pour une énergie sombre dynamique (renforcée par la forêt Lyman-α
   DR2, mais contestée sur des systématiques inter-pipelines BAO) ne sauve
   pas la forme holographique particulière.
3. **Le Holometer a tué les modèles de Hogan, pas le principe** — *confirmé* :
   exclusions à 4,6σ (translationnel) et η < 0,25 t_P (rotationnel) ; le
   modèle « géontropique » de Verlinde-Zurek prédit un spectre différent,
   testé par GQuEST à partir de ~2026. Généraliser ces exclusions au principe
   holographique entier serait faux ; les ignorer aussi.
4. **AdS/CFT n'est pas testable** (§ 9) : dualité mathématique, et notre
   univers quasi-de Sitter n'a aucun dual holographique consensuel.

---

## 6. Q5 — Une conscience émerge et regarde en arrière : deux consciences qui se regardent ?

**Question métaphysique.** Si une conscience émerge dans l'univers et se
retourne pour l'observer — l'univers participatif de Wheeler, l'œil du
diagramme en U — y a-t-il alors deux « consciences » qui se regardent ?
L'univers se regarde-t-il lui-même ?

**Décomposition opérationnelle.** La version forte n'est pas testable : il
n'existe qu'une réalisation de l'univers, pas d'ensemble statistique, pas de
contrefactuel. Trois fragments le sont ou se documentent honnêtement :

1. *La co-modélisation entre sous-systèmes contemporains* : deux systèmes « se
   regardent » au sens opérationnel si chacun contient de l'information
   prédictive sur le futur de l'autre, au-delà de l'autoprédiction et du
   spectre. C'est un couplage bidirectionnel effectif — vocabulaire
   strictement physique, imposé par la critique de complétude du projet.
2. *La chronologie du budget informationnel* : quand l'auto-observation
   est-elle devenue physiquement possible ? — un calcul de bornes, pas un
   test (§ 9).
3. *Le volet temporel « regarder en arrière »* : son unique ancrage
   expérimental est l'expérience à choix retardé de Wheeler (§ 10).

**Proxys mesurés :**

| Proxy | Fonction | Ce qu'il mesure |
|---|---|---|
| R-index | `aion.metrics.reflexivity.r_index` (TE via `aion.metrics.anticipation.transfer_entropy`, surrogates via `aion.nullmodels.surrogates.iaaft`) | min(z_X→Y, z_Y→X) contre surrogates directionnels ; mutuel si les DEUX z > 3 (seuil pré-enregistré) |
| S-index | `aion.metrics.reflexivity.s_index` | synergie PID de co-modélisation, deux variantes (redondance MMI gaussienne + I_min de Williams-Beer discrétisé) |
| Contrôle positif | `aion.metrics.reflexivity.toy_mutual_system` | deux AR couplés bidirectionnellement |
| Contrôle négatif | `aion.metrics.reflexivity.toy_driven_system` | maître → esclave pur — analogue physique : vent solaire → magnétosphère |
| Chronologie | `aion.observer.selfobservation.mu_of_z`, `aion.observer.selfobservation.first_possible_observers` | NOT_A_TEST — bornes documentées (§ 9) |
| Choix retardé | `aion.observer.selfobservation.delayed_choice_context` | NOT_A_TEST — note documentaire (§ 10) |

**Le contexte théorique, et son désamorçage.** Le théorème de Wolpert
(Physica D 2008) — vérifié sur le texte formel — démontre qu'aucune réalité ne
peut contenir deux « dispositifs d'inférence forte » qui se prédisent
mutuellement avec certitude (et la preuve n'exige même pas que les
dispositifs soient distinguables). Deux « consciences » qui se regarderaient
parfaitement sont donc formellement impossibles ; ce que mesure le R-index
est nécessairement une réflexivité *partielle* — ce qui le rend intéressant,
pas mystique. Réserve de portée : le théorème vaut pour l'inférence certaine ;
pour des prédicteurs probabilistes, seul un compromis quantitatif
(ε₁·ε₂ ≤ 1/4) est établi.

**Un positif (R-index élevé, `is_mutual=True`) implique :** une boucle de
rétroaction intégrée entre les deux sous-systèmes — par exemple, entre taux
d'accrétion d'un trou noir et état du gaz du halo, la boucle de feedback AGN
documentée. Rien de plus. Un R-index élevé entre AGN et halo signifie un
couplage bidirectionnel effectif, pas une conscience, ni deux.

**Il N'IMPLIQUE PAS :** que l'un ou l'autre système « observe », « modélise »
ou « ressent » ; que la thèse participative de Wheeler est étayée (elle n'a
aucune prédiction discriminante par rapport à la mécanique quantique
standard) ; que l'asymétrie de TE prouve une causalité (confondants,
échantillonnage irrégulier — d'où la TE effective, les surrogates IAAFT
*directionnels* et le conditionnement anti-lag-commun).

**Un négatif implique :** le couplage étudié est unidirectionnel ou absent —
comme la calibration négative vent solaire → magnétosphère (verdict
adversarial *confirmé* : TE retour négligeable, lags physiques 10-30 min pour
Bz → AE/SYM-H), qui doit donner R ≈ 0 pour que le pipeline soit valide.

**Pièges spécifiques :**

1. **Circularité du contrôle positif TNG.** Détecter la boucle AGN-halo dans
   IllustrisTNG, où le feedback est codé en dur, valide la MÉTHODE, pas une
   propriété de l'univers réel. Le pont observationnel (courbes de lumière
   Fermi-LAT, accès public confirmé par verdict adversarial ; OVRO en mode
   dégradé — accès restreint, confirmé) est l'étape 2 obligatoire, sinon le
   module reste un test de simulation déguisé en test cosmologique.
2. **La non-unicité du PID.** Les axiomes de redondance restent mutuellement
   incompatibles (résultats d'inconsistance, déc. 2025). `s_index` rapporte
   donc DEUX variantes et seule l'intersection robuste (même signe de
   conclusion) est affirmable.
3. **Le glissement sémantique est le piège principal.** « Réflexivité »,
   « auto-observation » : les noms mêmes réintroduisent ce que la doc exclut.
   Le claim ladder de chaque sortie répète : couplage bidirectionnel
   effectif, jamais conscience.

---

## 7. Q6 — Cognition corporelle / incarnée

**Question métaphysique.** Le corps est-il constitutif de la cognition — et si
oui, des structures astrophysiques (héliosphère, galaxies) peuvent-elles
« calculer avec leur corps » ?

**Décomposition opérationnelle.** Trois cadres quantitatifs existent et
s'implémentent : la capacité de traitement d'information (IPC, Dambre et al.
2012, robustifiée par Kubota et al. 2021), la computation morphologique
(Zahedi & Ay 2013), et l'information morphologie ↔ environnement. Tout le
contenu falsifiable est dans la COMPARAISON à un nul mort apparié — jamais
dans la valeur absolue.

**Proxys mesurés** (`aion.metrics.embodiment`) :

| Proxy | Fonction | Ce qu'il mesure |
|---|---|---|
| IPC | `aion.metrics.embodiment.information_processing_capacity` | capacités mémoire (degré 1) et non-linéaire (degré ≥ 2) sur cibles de Legendre, seuil surrogate de Kubota |
| Profil mémoire | `aion.metrics.embodiment.memory_capacity` | C₁(τ) et capacité mémoire totale |
| Computation morphologique | `aion.metrics.embodiment.morphological_computation` | MC_W = I(W ; W′ \| A) et MC_A = I(A ; W′ \| W), avec contrôle inertie AR obligatoire |
| Morphologie ↔ environnement | `aion.metrics.embodiment.morphology_environment_information` | IM gaussienne + z-score par permutation ; contrôle positif connu : relation morphologie-densité (Dressler 1980) |

Calibration documentée : Soleil/vent solaire (driver) ↔ indices géomagnétiques
Dst/Kp/AE (états du « corps » magnétosphérique), données horaires publiques
OMNIWeb.

**Un positif (capacité non-linéaire ou MC_W en excès du nul) implique :** une
richesse dynamique du système au-delà d'un filtre linéaire de même
autocorrélation — le système transforme son entrée, il ne se contente pas de
la propager. C'est une contrainte quantitative sur la « richesse
computationnelle » d'un système astrophysique relativement à un nul physique.

**Il N'IMPLIQUE PAS :** une cognition, une sentience, une « expérience » du
corps. Le vocabulaire incarné n'ajoute AUCUN contenu falsifiable au-delà des
mesures d'information. Une IPC élevée démontre une dynamique riche, pas un
esprit.

**Un négatif implique :** le système est informationnellement équivalent à son
nul mort apparié — le « silence est un résultat » du README s'applique
pleinement ici, et c'est le résultat attendu pour la plupart des systèmes.

**Pièges spécifiques** (verdicts adversariaux) :

1. **Le piège pancomputationnaliste.** Tout système dynamique a une IPC non
   nulle et un MC_W non nul (Miłkowski 2018). Un test absolu est donc VIDE ;
   seul le test comparatif — observé > /dev/null mort apparié, répliqué,
   pré-enregistré — a un contenu falsifiable. C'est la première phrase de la
   docstring du module.
2. **La borne IPC ne tient que pour une entrée i.i.d.** — verdict :
   *confirmé*. Sur données observées (entrée autocorrélée, non contrôlée), la
   borne capacité ≤ rang des états et l'orthonormalité des cibles de Legendre
   ne tiennent plus strictement : on mesure une « capacité de réservoir
   effective », conditionnelle au driver choisi, pas l'IPC canonique de
   Dambre. La transformation par rangs aide, le seuil surrogate protège des
   faux positifs, rien ne protège de la surinterprétation — sauf ce contrat.
3. **MC_W peut capter de l'inertie physique** — verdict adversarial :
   *contesté*, le plus sévère du thème. Les propres auteurs de la mesure
   (Ghazi-Zahedi & Ay 2015) ont montré que I(W ; W′ \| A) prend des valeurs
   positives dans des cas contre-intuitifs et l'ont remplacée par
   l'information unique du PID ; Müller & Hoffmann (2017) soutiennent que la
   plupart des cas de « computation morphologique » ne sont que de la
   dynamique passive requalifiée. AION répond par le **contrôle inertie
   obligatoire** : MC_W est recalculée contre un nul AR linéaire multivarié
   calibré sur W (un « corps mort » de même autocorrélation), et seul
   l'*excès* par rapport à ce nul est rapporté comme candidat computation.
   Sans cet excès, MC_W ne vaut rien.
4. **La lecture « couverture de Markov » des frontières astrophysiques est
   contestée** — verdict : *contesté*. Une frontière géométrique n'est pas
   automatiquement un écran d'indépendance conditionnelle (« Pearl blankets »
   vs « Friston blankets ») ; l'héliopause est perméable, le rayon de viriel
   est une convention (le splashback est la frontière physique), et
   l'advection viole l'écran. Ne jamais présenter cette lecture comme
   acquise — elle est exactement ce que
   `aion.cosmology.predictive.markov_boundary_test` doit tester, partitions
   aléatoires à l'appui.
5. **Le résidu morphologie ↔ grande échelle est fragile.** L'IM conditionnelle
   au-delà de la masse et de la densité locale est rapportée par un seul
   groupe, avec un plancher systématique d'échantillonnage fini ; la
   littérature sur la « conformité galactique » montre que ce genre de signal
   peut être un artefact. Réplication GZ2 vs DECaLS et nul TNG obligatoires.

---

## 8. L'historique épistémique de la CCC — pourquoi la traçabilité EST le résultat

La prédiction observationnelle de la CCC a glissé trois fois, à chaque fois
*après* la réfutation de la version précédente :

| Période | Prédiction | Sort |
|---|---|---|
| 2010 | cercles concentriques à faible variance (Gurzadyan & Penrose, ~6σ revendiqués) | réfutée trois fois en 2011 (Moss-Scott-Zibin, Wehus-Eriksen, Hajian) : modèle nul défectueux |
| 2013 | « triples » concentriques | présents au même taux dans les ciels gaussiens (DeAbreu et al. 2015) |
| 2018 | points de Hawking, 99,98 % (An et al.) | PTE 13 % après marginalisation look-elsewhere (Jow & Scott 2020) ; résultats nuls indépendants (Fernández-Cobos 2020, Lopez 2021, Bodnia 2022-2024) |
| 2025 | spots « 2× trop grands », expliqués a posteriori par une époque d'ondes gravitationnelles dont la durée est ajustée sur l'observation | pas de réponse au look-elsewhere ; aucune analyse indépendante |

L'échelle exacte des signatures n'a jamais été fixée *avant* l'analyse. Chaque
claim individuel est falsifiable (et de fait non confirmé) ; la théorie
globale, elle, devient difficilement falsifiable au sens strict — non parce
qu'elle serait fausse, mais parce que sa cible bouge.

La leçon n'est pas « la CCC a tort ». La leçon est méthodologique, et elle
fonde trois choix structurels d'AION :

1. **Pré-enregistrer les échelles** (`aion.prereg.freeze` + tag git) avant le
   premier passage sur données réelles — y compris le cut-off de 0,08 rad de
   Meissner-Penrose, testé tel quel comme prédiction chiffrée.
2. **Imposer la marginalisation look-elsewhere par construction**
   (`aion.stats.lookelsewhere_pte`), pas comme correction négociable.
3. **Appliquer le pipeline bit-à-bit identiquement aux données et au nul**, et
   archiver chaque run confirmatoire (config hashée + seed + version de
   données + résultat).

Un historique de tests pré-enregistrés, datés, opposables — qui empêche toute
hypothèse, la nôtre comprise, de glisser silencieusement — est le produit
scientifique principal du projet. La traçabilité pré-enregistrée EST le
résultat.

---

## 9. Le registre NOT_A_TEST

Certaines quantités du projet sont des bornes pédagogiques ou des notes
documentaires, pas des tests d'hypothèse. Elles portent `is_test=False` dans
leur claim ladder et **ne participent jamais** à la batterie FDR de
`aion.stats.SignatureRegistry`. Les inclure dans la batterie gonflerait le
dénominateur avec des non-tests et fausserait la correction de multiplicité ;
les présenter comme des tests serait pire.

| Item | Où | Pourquoi non testable |
|---|---|---|
| **Le crossover conforme de la CCC** | contexte de `aion.cosmology.ccc` | Aucun calcul publié de C_ell ou de n_s dérivé de la dynamique de l'éon précédent : la CCC ne peut pas être confrontée au fit global Planck comme l'est l'inflation. Le « mass fade-out » et l'identité des erebons (ni taux de désintégration ni spectre d'impulsion prédits) sont dans le même cas. On teste des signatures *locales* gelées, pas la transition elle-même. |
| **Vanchurin / univers auto-apprenant** | contexte de `aion.cosmology.predictive` | Compatible avec toute observation — tout phénomène se modèle par un réseau de neurones, ce que Vanchurin reconnaît lui-même. Aucune signature distinctive validée ; le test direct le plus proche (mémoire dissipative, 2026) est un résultat nul. On teste un terme de mémoire ; on ne teste pas « l'univers apprend ». |
| **La borne de Lloyd** | `aion.observer.selfobservation.mu_of_z` | ~10^120 opérations / ~10^90-10^120 bits : une borne thermodynamique solide est un *majorant*, pas une prédiction. Rien ne peut la violer observationnellement à 18 ordres de grandeur de la saturation. μ(z) est une chronologie de bornes encadrantes (Lloyd, Bekenstein, Landauer), affichée comme telle. |
| **L'ontologie de Wheeler (it-from-bit, univers participatif)** | contexte de `aion.observer.selfobservation` | Aucune prédiction discriminante par rapport à la mécanique quantique standard. La question « l'univers se regarde-t-il » au sens fort n'a ni ensemble statistique ni contrefactuel : une seule réalisation. Voir § 10 pour le seul ancrage expérimental existant. |
| **AdS/CFT** | contexte de `aion.cosmology.holography` | Dualité mathématique, pas hypothèse empirique ; précise en espace anti-de Sitter, alors que notre univers quasi-de Sitter n'a aucun dual holographique consensuel (dS/CFT et DSSYK restent spéculatifs). Rien à mesurer. |
| **Recensement d'entropie vs A/4** | `aion.cosmology.holography.entropy_budget_census` | Constantes de la littérature (TN supermassifs ~10^104 k_B, CMB ~10^89, borne d'horizon ~10^122) : quantifie pourquoi la borne ne « mord » jamais aux échelles observables. Pédagogique. |
| **Premiers observateurs possibles** | `aion.observer.selfobservation.first_possible_observers` | Bornes de possibilité (premières étoiles z~20-30, fenêtre thermique de Loeb), pas des détections. |
| **Note choix retardé** | `aion.observer.selfobservation.delayed_choice_context` | Note documentaire, voir § 10. |

La règle générale : un module qui ne peut pas perdre n'est pas un test. Les
items ci-dessus ne peuvent pas perdre ; on les garde parce qu'ils donnent
l'échelle et le contexte, et on les étiquette pour qu'ils ne contaminent
jamais la statistique.

---

## 10. Note — le choix retardé de Wheeler (sans rétrocausalité)

La question 5 contient un volet temporel : « une conscience émerge et regarde
*en arrière* ». Sa seule opérationnalisation expérimentale existante est
l'expérience de pensée du choix retardé de Wheeler, **réellement réalisée**
par Jacques et al. (Science, 2007) : un interféromètre dont le second
séparateur de faisceau est inséré ou retiré *après* que le photon a passé le
premier, le choix étant fait par un générateur quantique aléatoire, hors du
cône de lumière de l'entrée du photon. Des versions à l'échelle cosmique
(photons distants, Ma et al.) ont suivi.

Le résultat, et c'est tout le point de cette note : les données sont
**exactement** celles que prédit la mécanique quantique standard. Aucune
rétrocausalité n'est requise ni mise en évidence ; le formalisme quantique
n'attribue simplement pas de trajectoire définie au photon avant la mesure.
La formule imagée de Wheeler (« l'observation présente participe à la genèse
du passé ») est une *interprétation* du résultat, pas son contenu.

Conséquences pour AION :

- `aion.observer.selfobservation.delayed_choice_context` documente ce point
  comme l'unique ancrage expérimental de l'« univers participatif », avec
  `is_test=False`.
- Aucun module AION ne cherche de rétrocausalité : le test rétro-prédictif
  (`aion.metrics.anticipation.retro_predictive_test`,
  `aion.cosmology.predictive.bayesian_retro_predictive`) porte sur la
  prédictibilité inter-époques de signatures statistiques, dans le sens
  ordinaire du temps. Le préfixe « rétro » désigne la direction de la
  *validation* (calibrer sur le passé lointain, prédire le passé récent),
  pas une causalité inversée.

---

## 11. Tableau récapitulatif

| Q | Question d'origine | Modules | Le mot interdit |
|---|---|---|---|
| 1 | conscience et dimensions de l'espace-temps | `aion.experiments.dimensionality` | « optimum de conscience » |
| 2 | trous noirs et univers de Penrose vérifiables ? | `aion.cosmology.blackholes`, `aion.cosmology.ccc` | « la CCC est confirmée/réfutée » |
| 3 | l'univers prédit-il ce qu'il doit générer ? | `aion.cosmology.predictive` | « l'univers apprend » |
| 4 | univers holographique | `aion.cosmology.holography` | « la borne holographique est testée » |
| 5 | deux consciences qui se regardent | `aion.metrics.reflexivity`, `aion.observer.selfobservation` | « réflexivité consciente » |
| 6 | cognition incarnée | `aion.metrics.embodiment` | « ce système cognise » |

Infrastructure transverse : `aion.stats` (PTE, look-elsewhere, FDR de
batterie, claim ladders, efficacité de détection), `aion.prereg` (configs
gelées, hash, tags git), `aion.nullmodels.surrogates` et
`aion.nullmodels.skies` (les nuls partagés).

Le niveau 3 du protocole — « anticipation répliquée et robuste » — reste
volontairement presque inatteignable. Si ce document devait se résumer en une
phrase : **AION ne mesure jamais la conscience ; il mesure des écarts
répliqués à des nuls explicites, et il consigne d'avance ce qu'il aura le
droit d'en dire.**
