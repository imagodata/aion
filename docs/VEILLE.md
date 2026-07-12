# VEILLE.md — registre horodaté des verdicts de veille (porte G1)

> Rôle : empêcher AION de reproduire le défaut qu'il dénonce chez la CCC —
> le glissement silencieux des positions après coup. Chaque position
> scientifique dont dépend un module est un « claim de veille » listé ici,
> avec sa dernière date de vérification et son verdict. **Les entrées datées
> ne se modifient jamais** : un changement de position = une nouvelle entrée
> datée qui référence l'ancienne. Le repo est le registre.

## Protocole

1. Avant toute campagne (porte G1) et périodiquement entre elles, chaque
   claim est re-vérifié par recherche ADVERSARIALE (on cherche ce qui nous
   contredit, pas ce qui nous conforte).
2. Verdicts possibles : **CONFIRMÉ** (position inchangée), **ÉVOLUÉ**
   (position tenable mais contexte modifié — préciser), **CONTREDIT**
   (position à réviser — ouvrir une entrée d'amendement et lister les
   modules/docs impactés).
3. Toute conséquence sur le code ou la doc est notée dans l'entrée, avec le
   commit qui l'applique.

## Claims surveillés

| # | Claim | Modules dépendants | Dernière vérif. | Verdict |
|---|-------|--------------------|-----------------|---------|
| C1 | Les détections de points de Hawking ne survivent pas au look-elsewhere (Jow & Scott 2020) | `cosmology/ccc.py` | 2026-07-12 | CONFIRMÉ |
| C2 | La coïncidence Planck×WMAP d'An et al. n'a jamais été testée contre un nul approprié (originalité d'AION) | `cosmology/ccc.py` (coincidence_test) | 2026-07-12 | CONFIRMÉ |
| C3 | L'énergie noire holographique (Li, horizon futur) et le Ricci-DE sont exclus >10σ par ACT DR6 + DESI DR2 | contexte de `cosmology/holography.py` | 2026-07-12 | CONFIRMÉ (périmètre précisé) |
| C4 | L'indice d'assemblage est corrélé à Shannon/LZ en pratique (Zenil et al. 2024) → assembly_proxy exploratoire only | `cosmology/predictive.py` | 2026-07-12 | CONFIRMÉ |
| C5 | Mémoire cosmologique dissipative : résultat nul (BAO+Pantheon+, 2026) | `cosmology/predictive.py` | 2026-07-12 | CONFIRMÉ (papier jeune, à revérifier) |
| C6 | Masses de référence M_max : J0740+6620 2,08±0,07 solide ; J0952-0607 contestée ; **J0348+0432 révisée à 1,806±0,037** | `cosmology/blackholes.py` | 2026-07-12 | **ÉVOLUÉ** (appliqué) |
| C7 | Meilleure vérification du théorème des aires : **GW250114 (LVK 2025, 99,999 %)**, Isi 2021 = première preuve | `cosmology/blackholes.py` | 2026-07-12 | **ÉVOLUÉ** (appliqué) |
| C8 | IPC Dambre 2012 + seuil surrogate Kubota 2021 = socle ; extensions non-i.i.d. et critique des valeurs absolues parues | `metrics/embodiment.py` | 2026-07-12 | **ÉVOLUÉ** (documenté) |

## Entrées

### 2026-06-13 — état de référence (audit initial)

Veille vérifiée indépendamment lors de l'audit (docs/AUDIT.md, sources en
annexe) : Jow & Scott (look-elsewhere) confirmé ; HDE exclue ACT DR6 + DESI
DR2 >10σ (arXiv:2509.02945) ; Assembly ≈ Shannon/LZ (arXiv:2408.15108) ;
mémoire cosmologique nulle (arXiv:2606.00227) ; masses de pulsars et Isi 2021
tels que codés ensuite dans `blackholes.py`.

### 2026-07-12 — re-vérification adversariale (4 agents web indépendants)

Méthode : recherche web + API arXiv + graphe de citations INSPIRE-HEP, en
cherchant activement ce qui contredit nos positions. Conséquences appliquées
dans le commit portant cette entrée.

**C1 — CONFIRMÉ.** Aucun papier observationnel CCC 2025-2026 (les seuls
nouveaux sont théoriques : Bengtsson arXiv:2507.06634, Nurowski
arXiv:2503.12364, Gurzadyan arXiv:2502.02864). Aucune réponse d'An et al. ou
de Meissner-Penrose au look-elsewhere de Jow & Scott depuis 2022 ; personne
n'a appliqué HawkingNet ou équivalent à ACT DR6/SPT-3G.

**C2 — CONFIRMÉ.** Aucune publication 2020-2026 n'évalue la coïncidence
Planck×WMAP des candidats contre un nul à ciel partagé. Le silence de la
littérature sur ce test décisif est LE résultat de cette veille :
l'originalité du pipeline Q2 d'AION est intacte, la priorité de campagne est
inchangée.

**C3 — CONFIRMÉ, périmètre précisé.** L'exclusion est désormais
peer-reviewed (Wu et al., Chinese Physics C 50, 045105, 2026 ;
arXiv:2509.02945 v2), sans contre-analyse. Elle porte sur le HDE de Li
(IR = horizon futur) et le Ricci-DE — pas sur les variantes à cutoff
alternatif (Hubble, Barrow/Tsallis…), champ distinct actif. Contexte w0wa
mouvant : évidence dynamique renforcée par la forêt Lyα DESI DR2
(arXiv:2510.21976) mais contestée sur des systématiques inter-pipelines BAO
(arXiv:2602.11936) — ne pas présenter la « DE dynamique » comme acquise.
→ Précision appliquée à docs/THEORY.md (piège n°2 de la question 4).

**C4 — CONFIRMÉ.** La « réponse » de l'équipe AT (Kempes et al., npj
Complexity 2:27, 2025) est la republication d'un texte antérieur
(arXiv:2406.12176, juin 2024) à la critique de Zenil et n'y répond pas ;
Zenil réaffirme (déc. 2025) l'absence de réponse adéquate. Nouvelle
candidature AT à fort enjeu (biosignatures d'exo-atmosphères pour HWO,
arXiv:2603.11086, non revue) sans verdict indépendant. → `assembly_proxy`
reste exploratoire strict ; prudence renforcée.

**C5 — CONFIRMÉ, avec réserve de fraîcheur.** arXiv:2606.00227 (résultat
nul, ε < 0,05 à 95 %) : version unique, zéro citation (~6 semaines), aucune
réplique. Programme concurrent « Quantum Memory Matrix » (Neukart et al.,
MDPI Astronomy 2025) revendiquant un signal : cadre différent, moins
contraint, sans réplication indépendante — concurrent à surveiller, pas une
réfutation. → Revérifier C5 à la prochaine veille.

**C6 — ÉVOLUÉ (appliqué à `blackholes.py`).** PSR J0348+0432 révisé de
2,01±0,04 à **1,806±0,037 M☉** par timing radio pur CHIME (Saffer et al.
2025, ApJL 983, L20, arXiv:2412.02850) — biais de modélisation optique de la
naine blanche dans la mesure de 2013 (~5σ d'écart). Leçon : le biais de
modèle n'est pas circonscrit aux veuves noires ; le drapeau `contested`
borne le risque connu, pas l'inconnu — d'où les deux variantes de postérieure
toujours rapportées. PSR J0952-0607 resserré à 2,35±0,11 (Romani et al.
2025, arXiv:2512.05099), toujours CONTESTÉ (dépendance au modèle
d'irradiation reconnue par les auteurs). Aucune nouvelle étoile à neutrons
> 2,2 M☉ propre ; consensus M_TOV ~2,2-2,3 M☉ stable.
→ `REFERENCE_PULSAR_MASSES` mis à jour ; la postérieure `without_contested`
est désormais dominée par J0740+6620.

**C7 — ÉVOLUÉ (appliqué à `blackholes.py`).** Meilleure vérification du
théorème des aires : **GW250114** (LVK 2025, PRL 135, 111403,
arXiv:2509.08054) — confiance 99,999 %, SNR réseau 80, overtone de Kerr à
4,1σ. Confirmation indépendante hors-collaboration : Tang et al. 2026
(Science Bulletin, arXiv:2509.03480, GW230814 ≳ 99,5 % sur GWTC-4.0).
GWTC-4.0 publié (arXiv:2508.18082), GWTC-5.0 soumis (arXiv:2605.27225) —
postérieurs publics disponibles pour étendre `area_theorem_test` au-delà de
GW150914. → Docstrings et champ `reference` mis à jour ; aucune modification
de code (fonctions génériques sur postérieurs fournis).

**C8 — ÉVOLUÉ (documenté dans `embodiment.py`).** Le socle Dambre/Kubota
tient, mais : Ramachandran & Massar 2026 (arXiv:2605.19152) étendent l'IPC
aux entrées stationnaires corrélées (adresse partiellement notre caveat
i.i.d.) ; Saito 2025 (arXiv:2502.15769) corrige le biais à données finies ;
Ballarin, Grigoryeva & Ortega (JMLR 2024 ; arXiv:2502.04832) établissent
indépendamment que les valeurs absolues de capacité mémoire sont peu
informatives — corrobore notre règle « contrastes calibrés uniquement ».
Controverse computation morphologique : inchangée (pas de réponse à
Müller-Hoffmann). → Note de veille ajoutée à l'en-tête du module ;
l'extension non-i.i.d. est une amélioration candidate pour une future
version de `information_processing_capacity`.
