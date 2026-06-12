# PROTOCOL.md — Protocole d'investigation AION

## 0. Cadre conceptuel

La question « une étoile ou une galaxie peut-elle porter une forme
d'organisation vivante ou proto-consciente ? » est inopérable telle quelle.
On la décompose en trois propriétés mesurables, chacune nécessaire mais non
suffisante, par analogie avec la vie terrestre :

| Propriété         | Analogue biologique           | Observable cosmique candidate                       |
|-------------------|-------------------------------|-----------------------------------------------------|
| Hors-équilibre maintenu | métabolisme             | structures dissipatives anormalement stables        |
| Intégration       | système nerveux               | information mutuelle multi-échelle, proxies Φ       |
| Anticipation      | perception / prédiction       | entropie de transfert dirigée système → futur env.  |

## 1. Étape 1 — Modèles nuls (« l'univers mort »)

Avant de chercher l'anomalie, modéliser exhaustivement ce que la physique
connue prédit :

1. **Simulations cosmologiques** : IllustrisTNG, EAGLE, Millennium —
   distribution de matière, morphologies, clustering attendus sous ΛCDM.
2. **Champs gaussiens aléatoires** calibrés sur le spectre de puissance
   observé (Planck) : la référence « structure sans organisation ».
3. **Randomisations contraintes** : mélanger les positions/temps en
   conservant les fonctions de corrélation à 2 points — détruit l'ordre
   supérieur, conserve le clustering trivial.
4. Pour les étoiles : modèles MHD standard de la dynamo solaire,
   astérosismologie théorique (oscillations p et g).

**Règle : aucune signature n'est intéressante si le modèle nul la reproduit.**

## 2. Étape 2 — Mesure des résidus

### 2.1 Signatures fractales
- **Dimension de box-counting** D₀ et spectre multifractal D(q) de la
  distribution des galaxies par tranche de redshift.
- **Dimension de corrélation** D₂ via l'intégrale de corrélation
  (Grassberger–Procaccia) sur les catalogues 3D (RA, Dec, z).
- **Lacunarité** Λ(r) : texture des vides — deux ensembles de même D peuvent
  avoir des organisations radicalement différentes.
- **Transition vers l'homogénéité** : à quelle échelle D₂ → 3 ?
  (littérature : ~70–150 Mpc/h ; une déviation systématique avec l'époque
  serait notable).
- Question clé : le spectre multifractal observé dévie-t-il de celui des
  simulations à masse et époque égales ?

### 2.2 Signatures d'intégration
- **Information mutuelle** I(X;Y) entre sous-régions d'un même système
  (bras spiraux d'une même galaxie, hémisphères d'une étoile via
  l'astérosismologie Kepler/TESS).
- **Proxy Φ (IIT)** : Φ_G ou stochastic interaction sur les séries
  temporelles multivariées (cycles magnétiques, courbes de lumière
  multi-bandes). On ne calcule pas le vrai Φ (intractable) ; on utilise les
  bornes pratiques de la littérature (Barrett & Seth 2011).
- **Complexité statistique** (Lopez-Ruiz / Crutchfield) : produit
  entropie × déséquilibre — maximale ni dans l'ordre ni dans le chaos.
- **Persistance hors équilibre** : durée de vie des structures cohérentes
  vs temps de relaxation gravitationnel/dissipatif prédit.

### 2.3 Cibles prioritaires
1. **Étoiles à activité « anormale »** : cycles magnétiques non expliqués
   par la dynamo standard (données Kepler, TESS, Mount Wilson HK).
2. **Galaxies** : morphologie fine vs environnement — la galaxie
   « répond »-elle à son environnement plus vite que le temps dynamique ?
3. **Filaments cosmiques** : topologie (homologie persistante via
   `giotto-tda` ou DisPerSE) comparée aux simulations.
4. **Environnements de trous noirs supermassifs** : corrélations
   AGN feedback ↔ état du halo — boucles de rétroaction = candidat le plus
   plausible d'« intégration » à grande échelle (déjà documentées, la
   question est leur degré d'intégration).

## 3. Étape 3 — Tests d'anticipation

Le critère discriminant. Un système mort réagit ; un système vivant prédit.

- **Entropie de transfert** TE(système → environnement_futur) vs
  TE(environnement → système). Une asymétrie où l'état présent du système
  informe sur l'état futur de l'environnement AU-DELÀ de ce que l'histoire
  de l'environnement explique elle-même = signature anticipative.
- **Causalité de Granger multivariée** sur les séries temporelles
  (courbes de lumière AGN, cycles stellaires vs perturbations connues).
- **Test rétro-prédictif inter-époques** : calibrer un modèle d'évolution
  des signatures sur z ∈ [2, 6], prédire z ∈ [0, 1], comparer un modèle
  purement physique vs un modèle augmenté d'un terme « apprentissage ».
  Sélection par évidence bayésienne (pas juste le fit).

## 4. Contrôles obligatoires

1. **Pré-enregistrement** des hypothèses et seuils avant analyse
   (le repo lui-même sert de registre, via git tags datés).
2. **Correction des comparaisons multiples** (FDR Benjamini–Hochberg).
3. **Réplication croisée** : toute signature trouvée dans SDSS doit se
   répliquer dans DESI/Euclid avant d'être considérée.
4. **Biais de Malmquist** : échantillons limités en volume, matching en
   masse stellaire entre tranches de z.
5. **Effet de l'instrument** : toute signature doit survivre au changement
   de pipeline de réduction.

## 5. Interprétation graduée

| Niveau | Résultat | Interprétation prudente |
|--------|----------|-------------------------|
| 0 | Tout compatible avec les modèles nuls | Contrainte sur l'organisation cosmique — résultat publiable en soi |
| 1 | Résidus fractals/complexité robustes | Physique manquante (baryons, feedback) — intéressant mais pas « vie » |
| 2 | Intégration informationnelle anormale | Système auto-organisé non trivial — étude approfondie |
| 3 | Anticipation répliquée et robuste | Anomalie majeure — toutes les explications conventionnelles d'abord |

La barre du niveau 3 est volontairement très haute. C'est le prix pour que
la question reste de la science et non de la projection.
