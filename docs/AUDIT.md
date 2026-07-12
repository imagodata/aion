# AUDIT — AION face à l'état de l'art : protocoles & but

> Audit indépendant du dépôt, conduit en (1) lisant l'intégralité du code source
> et en **exécutant la suite de tests**, (2) extrayant l'état de l'art compilé
> dans `.claude/research/*.json`, et (3) **revérifiant les claims critiques
> directement dans la littérature** (arXiv/journaux, juin 2026) pour ne pas
> auditer le projet seulement contre lui-même. Trois volets :
> **A. comparaison à l'état de l'art**, **B. audit des protocoles**,
> **C. audit du but**. Verdicts priorisés en §D.
>
> Complément de [SYNTHESE.md](SYNTHESE.md). Sévérités : **BLOQUANT / MAJEUR /
> MINEUR / OK**.

---

## A. Comparaison à l'état de l'art

### A.0 Vérification indépendante de la veille du projet

Quatre claims-pivots des recherches internes ont été recoupés directement dans
la littérature de juin 2026. **Tous confirmés**, ce qui établit que la veille du
dépôt est exacte et à jour — un point fort souvent absent des projets de ce type :

| Claim du projet | Vérification indépendante | Verdict |
|---|---|---|
| Points de Hawking : An et al. 99,98 % → ~1σ après look-elsewhere (Jow & Scott 2020), pas de confirmation indépendante, Meissner-Penrose 2025 ignore le look-elsewhere | Confirmé : Jow & Scott (arXiv:1909.09672), Meissner & Penrose (arXiv:2503.24263) existe et ne traite pas la marginalisation | **OK** |
| Énergie sombre holographique exclue par ACT DR6 + DESI DR2, tension >10σ pour Ricci-DE | Confirmé : Wu et al. (arXiv:2509.02945, publié Chinese Phys. C 2026), « decisively disfavors HDE/RDE », >10σ | **OK** |
| Assembly index ≈ entropie de Shannon / compression LZ (débat ouvert) | Confirmé : Zenil et al. (PLOS Complex Systems 2024, arXiv:2408.15108) ; réplique des auteurs AT — débat réellement non tranché | **OK** |
| Terme mémoire cosmologique → résultat nul, ΛCDM préféré (2026) | Confirmé : contrainte sur la mémoire dissipative BAO+Pantheon+ (arXiv:2606.00227) ; favorise ΛCDM | **OK** |

> **Constat A.0.** La recherche adversariale du projet (24 claims, 21 *confirmé*
> / 3 *contesté* / 0 *réfuté*) tient à l'épreuve d'une revérification externe.
> La qualité de l'état de l'art compilé est de niveau recherche.

### A.1 Positionnement question par question

Pour chaque question : où en est le champ, et **qu'apporterait réellement AION**
au-delà de l'existant.

**Q1 — Conscience & dimensionnalité.** *État de l'art :* le volet temporel
(d_t≠1 ⇒ Cauchy mal posé, Tegmark 1997) et la stabilité (Ehrenfest 1917) sont
des théorèmes ; l'unicité « structurelle » du 3+1 est **contestée** (Scargill
2019-2020 : gravité 2+1 viable + graphes neuronaux planaires). Aucune étude
n'établit d'optimum de Φ à d=3 ; la tendance attendue à degré fixé est monotone.
*Apport AION :* transformer un argument anthropique qualitatif en courbes
mesurables Φ(d)/mémoire(d)/Huygens(d) est légitime et original — **mais** le seul
test adossé à un théorème exact est la fidélité de Huygens ; les proxys Φ sont
contestés (pas de lien prouvé au Φ IIT, IIT elle-même accusée de
non-falsifiabilité). *Verdict :* terrain vierge, valeur **conditionnée** au
pré-enregistrement du balayage de protocoles (sinon l'optimum est fabriqué).

**Q2 — CCC & trous noirs.** *État de l'art :* CCC non confirmée — toutes les
analyses indépendantes sont nulles dès marginalisation look-elsewhere ; le
théorème des aires de Hawking est, lui, déjà vérifié (Isi et al. 2021, GW150914,
>95 %). *Apport AION :* deux choses réelles — (i) le **test de coïncidence
Planck/WMAP contre un nul à ciel commun**, jamais fait, et c'est le claim
résiduel le plus fort d'An et al. ; (ii) un pipeline look-elsewhere gelé
appliqué bit-à-bit aux données et au nul. Le théorème des aires serait une
**réplication** (utile, pas neuf). *Verdict :* meilleur potentiel de
contribution décisive du projet — **mais le code n'existe pas** (voir B.4).

**Q3 — Univers prédictif.** *État de l'art :* la seule prédiction nettement
falsifiable (Smolin M_max≈2,0 M⊙) est **défavorisée** (J0740+6620 = 2,08±0,07,
robuste) ; le test direct d'une mémoire cosmologique est un **résultat nul**
(arXiv:2606.00227) ; « l'univers apprend » (Vanchurin) est non falsifiable.
*Apport AION :* la postérieure P(M_max) avec/sans mesures contestées (et non un
booléen) est la bonne forme ; la thermodynamique de la prédiction (Still et al.
2012) est une opérationnalisation plus discriminante que la TE seule. *Verdict :*
solide et **implémenté** ; rejoindra très probablement le résultat nul — ce qui
est publiable (niveau 0).

**Q4 — Holographie.** *État de l'art :* cosmologie holographique = match nul
(χ²=824,0 vs 824,5, ℓ≥30) ; HDE exclue ; le principe lui-même non testable par
saturation (sous-saturation ~18 ordres). *Apport AION :* la loi d'aire de l'IM
(extrapolation Wolf-Verstraete-Hastings-Cirac) **n'a jamais été vérifiée sur
catalogues réels** — créneau authentique. *Limite de portée :* pour tout champ à
corrélations intégrables, une loi d'aire est quasi automatique (faible pouvoir
discriminant vis-à-vis de l'holographie), et l'IM est UV-divergente (sens
conditionnel au lissage). *Verdict :* contribution méthodologique réelle mais
modeste ; **implémenté** et honnête sur ses limites.

**Q5 — Réflexivité.** *État de l'art :* programme de Wheeler heuristique (le
choix retardé confirme la MQ standard, pas l'ontologie participative) ; théorème
de Wolpert 2008 : deux inférences fortes ne peuvent se prédire mutuellement avec
certitude ⇒ toute réflexivité est *partielle*. *Apport AION :* le R-index
(couplage bidirectionnel effectif, TE + surrogates IAAFT + PID) est de la
méthode standard ; son application AGN↔halo est intéressante. *Piège majeur :* le
contrôle positif (boucle AGN-halo dans IllustrisTNG, feedback codé en dur)
valide la *méthode*, pas l'univers réel — le pont observationnel Fermi-LAT est
obligatoire, sinon c'est un test de simulation déguisé. *Verdict :*
**implémenté**, rigoureux, mais sa valeur cosmologique dépend d'un pont
observationnel non encore franchi.

**Q6 — Cognition incarnée.** *État de l'art :* trois corpus établis (IPC,
computation morphologique, FEP) mais **aucune littérature appliquant cela aux
structures cosmiques** ; 2 verdicts *contestés* sur 4 (MC_W peut capter de
l'inertie — abandonnée par ses propres auteurs ; frontière astrophysique ≠
couverture de Markov). *Apport AION :* le test comparatif (observé vs nul mort
apparié) est la seule voie à contenu falsifiable, et le contrôle inertie AR est
la bonne réponse au verdict contesté. *Verdict :* question la plus fragile
épistémiquement, reconnue comme telle ; **le code n'existe pas**.

### A.2 Synthèse du positionnement

AION **ne se positionne pas en découvreur** mais en *re-testeur rigoureux* et en
*constructeur d'infrastructure méta*. Sa contribution potentielle réelle, par
ordre de force : (1) test de coïncidence Planck/WMAP à ciel commun (Q2, décisif,
jamais fait) ; (2) loi d'aire de l'IM sur catalogues réels (Q4, neuf mais peu
discriminant) ; (3) postérieure Smolin et thermo de la prédiction (Q3) ; (4)
courbes Φ/Huygens(d) pré-enregistrées (Q1). Les détecteurs eux-mêmes sont
standards ; **l'originalité est dans l'appareil méta** (claim ladder, registre
NOT_A_TEST, look-elsewhere natif, prereg gelé) — voir C.

---

## B. Audit des protocoles

### B.1 Socle statistique — **OK (qualité recherche)**

Vérifié par lecture + exécution des tests (95 passés / 1 échec, cf. B.5) :

- **PTE conservateur** `(1+#{nul≥data})/(1+n_sims)` correct, trois tails justes,
  NaN écartés, jamais zéro (`stats.py:145-153`). Aucune p-value paramétrique
  cachée dans le module.
- **Look-elsewhere** par max-statistique **par réalisation du nul**
  (`stats.py:156-226`, `max_null = q.max(axis=1)`) — c'est bien structurel, pas
  une correction post-hoc. Contrôle négatif d'uniformité calibré.
- **FDR de batterie** Benjamini-Hochberg correct, **exclut bien les
  `is_test=False`** et **sépare exploratoire/confirmatoire** (`stats.py:348-379`).
- **`detection_efficiency`** calcule réellement les forces minimales détectables
  à 50/90 %, renvoie NaN si jamais atteint — aveu de sous-puissance honnête
  (`stats.py:412-497`).

> C'est le cœur du projet, et il **tient parole**. Les revendications
> méthodologiques nobles de THEORY.md §1.1-1.6 sont réellement implémentées là
> où le code existe.

### B.2 Modèles nuls — **OK**

- **IAAFT** correct (marginale exacte, spectre approché ~0,994 — compromis
  standard Schreiber-Schmitz, honnêtement déclaré), `surrogates.py:80-125`.
- **Surrogates directionnels** ne tuent que la direction testée (vérifié par
  test calibré) ; time-slides et sign-flips par blocs détruisent ce qu'ils
  doivent.
- **Entropie de transfert** = CMI gaussienne, **hypothèse gaussienne
  explicitement déclarée** + caveat de biais positif `O(k/T)`. Le `max(0,·)` au
  retour introduit un léger biais positif annulé dans le z-score (données et nul
  partagent le traitement). Pas d'estimateur KSG/binning — limitation déclarée,
  pas un défaut caché.

### B.3 Pré-enregistrement — **MINEUR** (garantie non automatisée)

`prereg.freeze` produit un JSON canonique + SHA-256 reproductible + immutabilité
(`prereg.py:102-137`). **Mais** `git_tag` ne *retourne qu'un nom de tag* — il ne
crée pas le tag. « Le repo est le registre » repose donc sur une **discipline
manuelle** (`git tag … && git push`), non appliquée par l'outil. Aucun tag
`aion-prereg-*` n'existe : cohérent avec un projet pré-données, mais la garantie
d'antériorité — argument central du projet (THEORY.md §8) — n'est pas verrouillée
techniquement.

### B.4 BLOQUANT — la moitié des modules revendiqués n'existe pas

THEORY.md et README décrivent comme **opérationnels** des modules **absents du
code** :

| Module documenté | Question | Réalité |
|---|---|---|
| `experiments/dimensionality.py` | Q1 | ⛔ absent (`experiments/` = `__init__` seul) |
| `cosmology/ccc.py`, `cosmology/blackholes.py` | Q2 | ⛔ absents |
| `metrics/embodiment.py` | Q6 | ⛔ absent |

C'est central : ces modules sont précisément ceux censés porter le **pipeline
CCC look-elsewhere identique données/nul** — l'argument phare du projet. Le
contrôle positif `skies.inject_hawking_points` existe **mais n'a aucun estimateur
`ring_slopes` à alimenter**. Le tableau récapitulatif de THEORY.md référence donc
une infrastructure à ~50 % fictive. *La doc surreprésente significativement
l'état réel.*

### B.5 MAJEUR — un bug réel et des trous de couverture

- **Bug confirmé (test rouge)** : `stochastic_interaction_phi`
  (`integration.py:40-68`) implémente `I(passé;présent) − max_partition Σ I(parties)`,
  ce qui **n'est pas** l'interaction stochastique de Barrett-Seth citée (laquelle
  est ≥0 par construction) et **devient négative** sur un système couplé
  redondant. `test_phi_positive_for_coupled_system` **échoue** (−0,89 au lieu de
  >0 ; la définition correcte donnerait +1,99). Écart docstring↔code **et** erreur
  de signe qui invalide l'interprétation « le tout intègre plus que les parties ».
- **Couverture de tests partielle** : `test_holography.py` est **vide (0 octet)** ;
  **aucun test** pour `predictive.py` (Q3, cœur du projet : ΔBIC/LOO/Still) ni
  `anticipation.py`/`fractal.py`. Les générateurs d'injection pour les calibrer
  existent pourtant (`inject_memory_term`, `surface_concentrated_points`). Les
  modules bien testés (stats, prereg, surrogates, reflexivity, selfobservation,
  skies) le sont **excellemment** (contrôles positifs ET négatifs calibrés).

### B.6 Conformité fine — **OK** là où le code existe

`reflexivity` exige bien les **deux** z>3 et rapporte **deux** variantes PID ;
`holography` impose un lissage fixe et calcule la **discriminabilité L²/L³ avant
verdict** ; `predictive` applique ΔBIC>10, un vrai leave-one-epoch-out, et force
`assembly_proxy` en exploratoire permanent ; les `claim_ladder` sont attachés et
les NOT_A_TEST réellement exclus de la batterie. La fidélité méthodologique du
code *présent* est élevée.

> **Note de maturité du code : 6,5/10.** Noyau statistique ~9/10 ; ramené à 6,5
> par (B.4) modules manquants, (B.5) bug Φ + trous de tests. Combler les modules
> ou rééquilibrer la doc, et tester predictive/holography avec leurs injecteurs
> déjà écrits, porterait l'ensemble à ~8,5 sans toucher au cœur, qui est sain.

---

## C. Audit du but

### C.1 Cohérence du but — **forte**

Le but — *rendre falsifiable ce qui est réputé métaphysique, et faire de la
traçabilité pré-enregistrée le produit scientifique* — est épistémiquement
cohérent et bien servi par l'architecture (infrastructure d'abord, détecteurs
ensuite ; verdict toujours par PTE contre un nul explicite ; NOT_A_TEST pour ce
qui « ne peut pas perdre »). La phrase-contrat (« AION ne mesure jamais la
conscience ; il mesure des écarts répliqués à des nuls explicites ») est tenue
par le code là où il existe.

### C.2 Originalité réelle — **dans le méta, pas dans les détecteurs**

Les signatures (TE, Φ gaussien, dimension fractale, IPC, loi d'aire IM) sont
**standards**. La contribution distinctive d'AION est l'**appareil méta** :
claim ladder machine-readable, registre NOT_A_TEST excluant structurellement les
non-tests de la correction de multiplicité, look-elsewhere natif, FDR
inter-modules, prereg gelé. *C'est là qu'est la valeur* — et c'est précisément la
partie la mieux implémentée. Le projet a correctement identifié que, sur ces
questions, **la méthode est le résultat**.

### C.3 Faisabilité — le pas décisif n'est pas franchi

Le dépôt est en phase **construction d'instrument**, pas mesure : aucun
pré-enregistrement gelé, aucun passage sur données réelles, mode démo synthétique
hors-ligne (`EpochSurvey.load_synthetic`). Obstacles concrets restants : coder
Q1/Q2/Q6 ; geler un prereg ; accès données partiellement **dégradé** (OVRO 40m
sans données publiques depuis mars 2025, flux Fermi-LAT LCR erronés en faible
exposition). La faisabilité est réelle mais conditionnée à un effort
d'implémentation encore conséquent.

### C.4 Risques sur le but

- **MAJEUR — écart promesse/réalité.** La documentation décrit comme *fait* ce
  qui est *spécifié* (B.4). Pour un projet dont le but **est** l'honnêteté
  épistémique, c'est un risque réputationnel interne : la doc devrait s'appliquer
  à elle-même le standard qu'elle impose aux données (distinguer « testé » de
  « prévu »). *Recommandation : marquer Q1/Q2/Q6 « spécifié, non implémenté ».*
- **MAJEUR — glissement sémantique structurel.** Les noms mêmes (« réflexivité »,
  « auto-observation », « apprentissage », « cognition ») réintroduisent ce que
  la méthode exclut. Bien mitigé par les claim ladders, mais le risque est
  permanent : tout lecteur pressé surinterprétera. C'est le danger n°1 du projet,
  reconnu et géré, jamais éliminable.
- **MINEUR — pouvoir discriminant inégal.** Plusieurs signatures « ne peuvent
  presque pas gagner » au sens fort (loi d'aire quasi automatique, Q4 ; proxys Φ
  contestés, Q1 ; pancomputationnalisme, Q6). Le résultat le plus probable de
  l'ensemble est le niveau 0 — ce que le projet **assume explicitement** comme
  publiable, ce qui désamorce le risque sans le supprimer.
- **OK — pas de dérive rétrocausale.** Aucun module ne cherche de rétrocausalité ;
  le « rétro » désigne la direction de validation. Le choix retardé de Wheeler
  est correctement classé NOT_A_TEST.

### C.5 Limite philosophique assumée

Le théorème de Wolpert (2008) borne l'ambition même : deux dispositifs
d'inférence forte ne peuvent se prédire mutuellement avec certitude, donc toute
« réflexivité » mesurable est nécessairement **partielle**. Le projet l'intègre
comme désamorçage plutôt que de le contourner — honnêteté à porter à son crédit.

---

## D. Findings consolidés et priorisés

| # | Sévérité | Finding | Localisation | Recommandation |
|---|---|---|---|---|
| 1 | **BLOQUANT** | Modules Q1/Q2/Q6 documentés comme opérationnels mais absents (dont le pipeline CCC, argument phare) | `experiments/`, `cosmology/ccc.py`+`blackholes.py`, `metrics/embodiment.py` | Implémenter (specs prêtes dans `.claude/research/`) **ou** marquer la doc « non implémenté » |
| 2 | **MAJEUR** | Bug de signe/définition dans `stochastic_interaction_phi` (test rouge, formule ≠ référence citée) | `integration.py:40-68` | Réimplémenter en somme d'entropies conditionnelles (≥0) ou corriger docstring + retirer réf. Barrett-Seth |
| 3 | **MAJEUR** | Couverture de tests absente pour `predictive.py` (Q3) et `holography.py` (test vide) | `tests/test_holography.py` (0 o), pas de `test_predictive.py` | Tester avec les injecteurs déjà écrits (contrôles +/−) |
| 4 | **MAJEUR** | Écart promesse/réalité dans la doc — contraire au but du projet | README.md, THEORY.md | Appliquer à la doc le standard « testé vs prévu » |
| 5 | **MAJEUR** | Glissement sémantique structurel (noms) | transverse | Maintenir/renforcer claim ladders ; envisager renommage neutre des indices publics |
| 6 | **MINEUR** | `prereg.git_tag` n'automatise pas le tag → garantie d'antériorité manuelle | `prereg.py:90-99` | Créer effectivement le tag (subprocess) ou documenter la procédure obligatoire |
| 7 | **MINEUR** | Pouvoir discriminant intrinsèquement faible de certaines signatures (Q1/Q4/Q6) | transverse | Déjà assumé ; expliciter dans chaque claim ladder concerné |
| 8 | **MINEUR** | `n_surrogates`=200 → plancher PTE ~0,005, limite après FDR sur ~24 tests | `stats.py` défauts | Augmenter en mode confirmatoire |

---

## E. Verdict global

**Sur l'état de l'art :** AION est **exact, à jour et lucide** — sa veille résiste
à une revérification externe, et il se positionne correctement comme re-testeur
rigoureux plutôt que découvreur. Sa meilleure contribution potentielle (test de
coïncidence Planck/WMAP à ciel commun) est réelle et inédite — mais non codée.

**Sur les protocoles :** le **noyau statistique est de qualité recherche** et
tient ses promesses méthodologiques là où il existe (PTE conservateur,
look-elsewhere natif, FDR de batterie, efficacité de détection, claim ladders,
NOT_A_TEST). Il est entamé par un bug réel, des trous de tests, et surtout par
l'absence de la moitié des modules thématiques. **Maturité du code : 6,5/10.**

**Sur le but :** **cohérent, original dans son appareil méta, honnête sur ses
limites philosophiques** — mais exposé à deux risques majeurs propres à un projet
d'épistémologie : l'**écart entre ce que la doc promet et ce que le code livre**,
et le **glissement sémantique** inhérent au vocabulaire. Le premier est
réparable immédiatement (rééquilibrer la doc) ; le second est géré, jamais clos.

**En une phrase :** AION est une excellente *idée d'instrument* dont le cœur de
mesure est déjà solide, mais qui doit (a) finir d'écrire la moitié manquante,
(b) corriger un bug et tester ses deux modules cosmologiques existants, et (c)
faire en sorte que sa documentation s'applique à elle-même la rigueur qu'elle
exige des données — avant de pouvoir geler son premier pré-enregistrement et
devenir une campagne de mesure plutôt qu'un banc de test.

---

### Sources externes vérifiées

- Jow & Scott, *Re-evaluating evidence for Hawking points in the CMB*, JCAP 2020 — [arXiv:1909.09672](https://arxiv.org/abs/1909.09672)
- Meissner & Penrose, *The Physics of Conformal Cyclic Cosmology*, 2025 — [arXiv:2503.24263](https://arxiv.org/abs/2503.24263)
- Wu et al., *Observational challenges to holographic and Ricci dark energy … ACT DR6 and DESI DR2*, 2025/2026 — [arXiv:2509.02945](https://arxiv.org/abs/2509.02945)
- Zenil et al., *Assembly Theory … Reduced to Shannon Entropy … LZ compression*, PLOS Complex Systems 2024 — [arXiv:2408.15108](https://arxiv.org/abs/2408.15108)
- *Constraints on … Dissipative Cosmological Memory from BAO (BOSS + DESI 2024) and Pantheon+*, 2026 — [arXiv:2606.00227](https://arxiv.org/html/2606.00227)

---

## F. Suivi des recommandations — 2026-07-12

Traçabilité des verdicts (la règle que ce dépôt s'impose) : état de chaque
item du tableau D après la session d'implémentation du 12 juillet 2026.

| # | Item | État | Détail |
|---|------|------|--------|
| 1 | Modules Q1/Q2/Q6 absents | **RÉSOLU** | `cosmology/ccc.py` (scan Hawking + look-elsewhere natif + `coincidence_test` Planck/WMAP), `cosmology/blackholes.py` (théorème des aires + postérieure Smolin), `experiments/dimensionality.py`, `metrics/embodiment.py` — chacun avec tests calibrés (contrôles +/−) |
| 2 | Bug de signe dans `stochastic_interaction_phi` | **RÉSOLU** | Réimplémenté en somme d'entropies conditionnelles (interaction stochastique d'Ay/Barrett-Seth, ≥ 0 par construction, MIP sur bipartitions) ; le système couplé du test donne +1,99 comme attendu ; tests métamorphiques ajoutés (non-négativité, indépendance → ≈ 0) |
| 3 | Tests absents pour `predictive.py` / `holography.py` | **RÉSOLU** | `tests/test_holography.py` (7 tests) et `tests/test_predictive.py` (12 tests), contrôles calibrés avec les injecteurs existants ; au passage, biais subtil corrigé dans le rho leave-one-out de `bayesian_retro_predictive` (paires lag-1 artificielles à travers le trou du pli) |
| 4 | Écart promesse/réalité dans la doc | **RÉSOLU** (par le code) | Les modules que README/THEORY décrivaient sont désormais tous implémentés et testés ; `examples/extended_tour.py` fournit la démonstration exécutable hors-ligne |
| 5 | Glissement sémantique (noms) | **OUVERT** | Géré par claim ladders, jamais clos par construction |
| 6 | `git_tag` n'automatise pas le tag | **RÉSOLU** | `prereg.create_git_tag` crée réellement le tag annoté (immutabilité : jamais de déplacement), testé sur dépôt jetable |
| 7 | Pouvoir discriminant faible (Q1/Q4/Q6) | **OUVERT** | Assumé et documenté dans les claim ladders des nouveaux modules |
| 8 | Plancher PTE à n_surrogates=200 | **OUVERT** | À augmenter en mode confirmatoire (décision de campagne, pas de code) |

Toujours vrai après cette session : **aucun prereg gelé, aucun passage sur
données réelles** — le dépôt reste en phase construction d'instrument, mais
l'instrument est maintenant complet (6/6 questions codées, suite verte).

**Revue adversariale pré-commit (2026-07-12, Opus)** — 2 corrections majeures
appliquées : (M1) le nul de `coincidence_test` est désormais tiré dans
l'EMPREINTE du masque (nouveau paramètre `mask`) — sans quoi deux jeux de
candidats indépendants confinés au même footprint étaient déclarés
coïncidents (PTE 5e-4 mesurée sur un cas sans aucune association réelle) ;
(M2) `stochastic_interaction_phi` est robuste aux canaux exactement
colinéaires (covariance singulière → renvoyait ±inf) et valide `lag`.
Gardes ajoutés : `n_sims >= 3` dans `ring_variance_scan`, dénominateur
quasi dégénéré rejeté dans `ring_slopes`. Les asymétries résiduelles de la
normalisation leave-one-out de `hawking_point_scan` ont été MESURÉES de
direction conservatrice (PTE des données biaisée vers le haut, jamais de
faux positif induit) et sont documentées dans le code. Trois tests de
régression couvrent M1/M2.
