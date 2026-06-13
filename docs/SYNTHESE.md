# SYNTHÈSE — AION, ce qu'est ce dépôt et les questions qu'il pose

> Document de survol transversal. Il résume le **but**, le **contenu**, l'**état
> réel** du dépôt, et — dans sa dernière partie — les **questions ouvertes**
> qu'il soulève, scientifiques, méthodologiques et épistémiques. Pour le détail,
> voir [README.md](../README.md), [PROTOCOL.md](PROTOCOL.md),
> [THEORY.md](THEORY.md) et [DATA_SOURCES.md](DATA_SOURCES.md).

---

## 1. Le but en une page

AION (*Anticipatory & Integrated Organisation across cosmic eras*) est un
**framework d'investigation scientifique ouvert** dont l'objet est une question
ordinairement réputée métaphysique : *l'univers, ou ses structures (étoiles,
galaxies, filaments), porte-t-il une forme d'organisation intégrée, anticipatrice,
voire « auto-observatrice » ?*

La thèse fondatrice du projet n'est pas une réponse mais une **méthode** : la
question n'est traitée que dans la mesure où on sait la **rendre falsifiable**.
Chaque interrogation métaphysique est donc :

1. **décomposée** en une ou plusieurs *signatures statistiques* mesurables sur
   des données réelles ou des simulations ;
2. **opposée** à un *modèle nul explicite et purement physique* (« l'univers
   mort ») publié avec le résultat ;
3. **encadrée** par un *contrat interprétatif* qui fixe d'avance ce qu'un
   résultat positif implique — et surtout ce qu'il **n'implique pas**.

Le nom renvoie aux *éons* de la *Conformal Cyclic Cosmology* de Roger Penrose.
La phrase qui résume tout le projet (THEORY.md §11) :

> **AION ne mesure jamais la conscience ; il mesure des écarts répliqués à des
> nuls explicites, et il consigne d'avance ce qu'il aura le droit d'en dire.**

Le résultat scientifique revendiqué n'est même pas une détection : c'est la
**traçabilité pré-enregistrée elle-même** — un historique de tests datés et
opposables qui empêche toute hypothèse (la sienne comprise) de « glisser »
silencieusement après réfutation, comme l'a fait la CCC (THEORY.md §8).

---

## 2. Le squelette conceptuel

### 2.1 Le protocole en trois étapes (PROTOCOL.md)

```
(1) MODÈLE NUL   → modéliser le comportement « mort » attendu
                   (IllustrisTNG/EAGLE, champs gaussiens, relaxation pure)
(2) RÉSIDUS      → mesurer les écarts (dimension fractale, IM multi-échelle,
                   complexité maintenue hors équilibre)
(3) ANTICIPATION → tester si les résidus ont une structure *prédictive*
                   (entropie de transfert, calibrer sur le passé → prédire
                   les époques récentes)
```

Trois propriétés, nécessaires mais non suffisantes, calquées sur la vie
terrestre : **hors-équilibre maintenu** (métabolisme), **intégration** (système
nerveux), **anticipation** (perception). Cette dernière est le critère
discriminant : *un système mort réagit, un système vivant prédit.*

### 2.2 L'interprétation graduée (niveaux 0–3)

| Niveau | Résultat | Lecture prudente |
|---|---|---|
| 0 | tout compatible avec le nul | contrainte sur l'organisation cosmique — **publiable en soi** |
| 1 | résidus fractals/complexité robustes | *physique manquante* (baryons, feedback), pas « vie » |
| 2 | intégration informationnelle anormale | système auto-organisé non trivial |
| 3 | anticipation répliquée et robuste | anomalie majeure — épuiser d'abord tout le conventionnel |

Le niveau 3 est *volontairement presque inatteignable*. **« Le silence est un
résultat »** : un niveau 0 généralisé est une vraie contrainte scientifique sur
la distribution de l'organisation complexe dans le cosmos.

### 2.3 La distance comme machine à remonter le temps

On ne verra jamais une galaxie évoluer ; mais en échantillonnant des millions de
galaxies à tous les redshifts, on reconstruit *statistiquement* le comportement
de la population à tous ses âges — comme reconstituer une vie humaine en
photographiant des milliers de personnes de 0 à 100 ans.

---

## 3. Les six questions étendues

Le programme initial (trois hypothèses : fractale, intégration, anticipation)
s'est étendu à **six questions** cosmologiques/métaphysiques, chacune
opérationnalisée et adossée à une recherche vérifiée adversarialement
(`.claude/research/*.json`).

| Q | Question d'origine | Proxy réellement mesuré | « Mot interdit » |
|---|---|---|---|
| **Q1** | conscience & dimensions de l'espace-temps | dépendance en `d` de Φ, mémoire reservoir, fidélité de canal de Huygens, dimension spectrale | « optimum de conscience » |
| **Q2** | trous noirs & univers de Penrose vérifiables ? | théorème des aires (GWOSC), postérieure M_max (Smolin), points de Hawking / cercles (CCC) sous look-elsewhere | « la CCC est confirmée/réfutée » |
| **Q3** | l'univers prédit-il ce qu'il génère ? | mémoire non-markovienne, avantage rétro-prédictif (ΔBIC), frontière de Markov, thermo de la prédiction (Still 2012) | « l'univers apprend » |
| **Q4** | univers holographique | **extensivité** de l'entropie de configuration : scaling aire (L²) vs volume (L³), loi d'aire de l'IM | « la borne holographique est testée » |
| **Q5** | deux consciences qui se regardent | R-index / S-index : couplage bidirectionnel effectif (TE + surrogates IAAFT + PID) | « réflexivité consciente » |
| **Q6** | cognition incarnée | IPC, computation morphologique MC_W (contrôle inertie obligatoire), info morphologie↔environnement | « ce système cognise » |

Chaque question a son **claim ladder** (THEORY.md §2–7) : question d'origine,
proxy, ce qu'un positif/négatif implique, puissance du test, drapeau `is_test`.

---

## 4. L'infrastructure statistique (le vrai cœur)

Le parti pris du projet : *l'infrastructure d'abord, les détecteurs ensuite.*
Aucun module ne conclut seul. Tout passe par :

- **`aion.stats`** (≈ 520 lignes) — `pte` (estimateur conservateur
  `(1+#{nul≥data})/(1+n_sims)`, jamais zéro, jamais de p paramétrique),
  `lookelsewhere_pte` (max-statistique *par réalisation du nul* : la correction
  look-elsewhere est dans la **structure** de la statistique, pas appliquée après
  coup), `detection_efficiency` (un nul sans puissance déclarée est
  ininterprétable), `ClaimLadder`, et le `SignatureRegistry` qui applique un
  **Benjamini-Hochberg inter-modules** sur l'ensemble de la batterie.
- **`aion.prereg`** (≈ 180 lignes) — gel des configurations d'analyse (JSON +
  hash SHA-256 + tag git `aion-prereg-<sha256[:8]>`) **avant** tout passage sur
  données réelles. *Le repo est le registre.*
- **Modèles nuls partagés** — `nullmodels/gravity.py` (Poisson, log-normal,
  shuffles contraints), `nullmodels/surrogates.py` (phase aléatoire, IAAFT,
  time-slides, sign-flips), `nullmodels/skies.py` (ciels gaussiens HEALPix,
  injection de points de Hawking).

Garde-fous transverses : séparation **exploratoire / confirmatoire** (un
exploratoire ne peut jamais être annoncé comme signal), **réplication** sur jeu
indépendant exigée avant le mot « signal », registre **NOT_A_TEST**
(`is_test=False`) pour les bornes pédagogiques qui « ne peuvent pas perdre » et
ne doivent donc pas contaminer la correction de multiplicité.

---

## 5. État réel du dépôt (important)

La documentation décrit les **six** questions comme si tout était en place. Le
code, lui, est à **mi-parcours** : le socle et 3 questions sur 6 sont
implémentés ; les 3 autres n'existent qu'au stade *recherche + spécification*.

| Brique | Fichier attendu | État |
|---|---|---|
| Socle stats | `stats.py` (~522 l.) | ✅ implémenté |
| Pré-enregistrement | `prereg.py` (~178 l.) | ✅ implémenté |
| Métriques d'origine | `fractal.py`, `integration.py`, `anticipation.py` | ✅ implémenté |
| Nuls | `gravity.py`, `surrogates.py`, `skies.py` | ✅ implémenté |
| Pipeline | `pipeline.py` (`EpochSurvey`) | ✅ implémenté |
| **Q3** univers prédictif | `cosmology/predictive.py` (~688 l.) | ✅ implémenté |
| **Q4** holographie | `cosmology/holography.py` (~687 l.) | ✅ implémenté |
| **Q5** réflexivité | `metrics/reflexivity.py` (~549 l.), `observer/selfobservation.py` (~607 l.) | ✅ implémenté |
| **Q1** dimensionnalité | `experiments/dimensionality.py` | ⛔ **non écrit** (recherche `dimensionnalite.json` prête) |
| **Q2** CCC + trous noirs | `cosmology/ccc.py`, `cosmology/blackholes.py` | ⛔ **non écrit** (recherche `ccc-penrose.json` prête) |
| **Q6** cognition incarnée | `metrics/embodiment.py` | ⛔ **non écrit** (recherche `cognition-incarnee.json` prête) |

- ~5 400 lignes de source, ~1 400 lignes de tests (`tests/test_*.py`), 8 fichiers
  de tests présents.
- `.claude/research/` contient les **6 recherches JSON** + `critique.json`
  (critique de complétude) + `SPEC.md` (document maître d'implémentation : un
  agent = un module + ses tests). La feuille de route des 3 questions manquantes
  est donc entièrement spécifiée, code à écrire.
- Cœur minimal en `numpy + scipy` uniquement ; extras (`healpy`, `astropy`,
  `lightkurve`, `giotto-tda`…) optionnels, importés à l'intérieur des fonctions.
- Aucun tag git de pré-enregistrement n'existe encore : aucun run confirmatoire
  sur données réelles n'a été gelé à ce jour. Le projet est en phase
  **construction d'instrument**, pas encore en phase mesure.

> En clair : le dépôt est aujourd'hui un **banc de test méthodologique** mûr
> (socle + 3 détecteurs + démo synthétique hors-ligne via
> `EpochSurvey.load_synthetic`), pas encore une campagne d'observation aboutie.

---

## 6. Les questions que ce projet pose

### 6.1 Questions scientifiques (les hypothèses elles-mêmes)

- **Y a-t-il des résidus à la gravité pure ?** Le spectre multifractal, la
  lacunarité ou la dimension de corrélation des catalogues dévient-ils des mocks
  ΛCDM à masse et époque égales — et cet écart *évolue-t-il avec le redshift* ?
- **L'univers a-t-il une mémoire ?** Existe-t-il un terme non-markovien dans la
  croissance des structures qui batte ΛCDM en évidence bayésienne *même sur les
  mocks purs* (auquel cas ce n'est que de la physique manquante) ?
- **L'organisation cosmique est-elle surfacique ou volumique ?** L'entropie de
  configuration scale-t-elle en L² ou L³ — et la plage dynamique des surveys
  permet-elle seulement de **discriminer** les deux ?
- **Des sous-systèmes astrophysiques « se regardent-ils » ?** Une boucle de
  feedback AGN↔halo produit-elle un couplage bidirectionnel effectif mesurable
  (R-index mutuel) au-delà du pur maître→esclave ?
- **La dimensionnalité conditionne-t-elle le traitement d'information ?** Φ,
  mémoire et transmission dépendent-ils de `d` au-delà du simple degré moyen ?

Le scénario **le plus probable, et explicitement assumé comme publiable**, est
le niveau 0 : tout compatible avec le nul.

### 6.2 Questions méthodologiques (la part la plus aboutie)

- **Comment empêcher la pareidolie statistique ?** Avec assez de métriques on
  trouve toujours une « anomalie » ; à α = 5 %, une batterie de ~24 tests fournit
  1–2 fausses détections *par construction*. La réponse d'AION : pré-enregistrement
  gelé, look-elsewhere natif, FDR de batterie inter-modules, réplication exigée.
- **Comment éviter qu'une hypothèse « glisse » ?** Le cas CCC (prédiction
  redéfinie trois fois *après* réfutation, THEORY.md §8) est le repoussoir
  fondateur : les échelles sont gelées par hash + tag git avant analyse.
- **Un nul négatif est-il interprétable ?** Seulement si sa puissance est
  déclarée (injection de signal + courbe d'efficacité). « Pas de détection » doit
  se lire « pas de signal au-dessus de telle amplitude ».
- **Comment corriger les biais d'observation ?** Malmquist (à grand z on ne voit
  que le brillant), distorsions en espace de redshift, masque, fonction de
  sélection — tous à forward-modéliser dans le nul.

### 6.3 Questions épistémiques (le contrat interprétatif)

- **Où s'arrête la mesure et où commence la projection ?** Le danger central est
  le **glissement sémantique** : « réflexivité », « auto-observation »,
  « apprentissage » réintroduisent dans les mots ce que la méthode exclut. D'où
  le claim ladder qui, à chaque sortie, répète : *couplage bidirectionnel
  effectif, jamais conscience.*
- **Que reste-t-il par principe hors d'atteinte ?** Le registre **NOT_A_TEST**
  l'énumère : le crossover conforme de la CCC, l'univers auto-apprenant de
  Vanchurin (compatible avec *toute* observation), la borne de Lloyd, l'ontologie
  participative de Wheeler, AdS/CFT. *Un module qui ne peut pas perdre n'est pas
  un test.*
- **Les proxys mesurent-ils vraiment ce qu'ils prétendent ?** Honnêteté affichée
  dans THEORY.md : Φ gaussien n'a aucun lien prouvé avec le Φ de l'IIT
  (elle-même accusée de non-falsifiabilité) ; l'indice d'assemblage est
  quasi équivalent à la compression LZ (débat ouvert) ; MC_W peut capter de la
  simple inertie physique (d'où le contrôle inertie obligatoire) ; une loi d'aire
  de l'IM est quasi automatique pour tout champ à corrélations intégrables.

### 6.4 Questions philosophiques (assumées, non tranchées)

- L'univers peut-il « se regarder lui-même » ? Le théorème de Wolpert (2008)
  prouve que **deux dispositifs d'inférence forte ne peuvent se prédire
  mutuellement avec certitude** : toute réflexivité réelle est nécessairement
  *partielle* — ce qui la rend intéressante, pas mystique.
- Le 3+1 est-il privilégié pour le traitement d'information ? Argument
  partiellement *théorémique* (Cauchy mal posé si d_t≠1 ; orbites/atomes
  instables si d_s>3) mais l'unicité « structurelle » de Tegmark est **contestée**
  (Scargill : une gravité 2+1 viable existe). AION teste, il n'exclut pas a priori.
- Le « regard en arrière » implique-t-il une rétrocausalité ? **Non** : le choix
  retardé de Wheeler, réellement réalisé (Jacques 2007), donne *exactement* la
  prédiction quantique standard. Aucun module AION ne cherche de rétrocausalité ;
  le « rétro » des tests désigne la direction de la *validation* (calibrer sur le
  passé lointain → prédire le passé récent), pas une causalité inversée.

### 6.5 Question pratique, propre à l'état du dépôt

- **Le projet ira-t-il jusqu'aux données ?** L'instrument méthodologique est en
  grande partie construit ; restent à coder 3 questions sur 6 (Q1, Q2, Q6), puis
  à franchir le pas décisif — geler un pré-enregistrement et passer du mode démo
  synthétique aux catalogues réels (SDSS/DESI, Planck, GWOSC, OMNIWeb). Tant que
  ce gel n'a pas eu lieu, AION démontre une *manière de poser la question* ; il
  n'y a pas encore répondu.

---

## 7. En une phrase

AION est une tentative rigoureuse de faire entrer des questions « interdites »
(vie, conscience, auto-observation cosmiques) dans le domaine du falsifiable —
en investissant d'abord, et massivement, dans l'appareil statistique et le
contrat interprétatif qui décident *à l'avance* de ce qu'on aura le droit de
conclure ; le dépôt en est au stade où l'instrument est presque prêt et où la
première vraie mesure reste à geler.
