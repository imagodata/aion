---
name: aion-research-ops-roadmap
description: "Brainstorm AION sur l'appareil opérationnel de recherche — modèle de portes, workflows, décisions ouvertes, priorités"
metadata: 
  node_type: memory
  type: project
  originSessionId: e8ce6403-3bbf-4d17-a367-ba10c29b4f85
---

Brainstorm (juin 2026) sur la gestion de TOUS les aspects de recherche au-delà des 6 questions et du socle stats. Pas encore figé en doc (l'utilisateur veut continuer le brainstorm avant de cristalliser).

**Colonne vertébrale proposée — cycle de vie d'un claim, portes G0→G7** : G0 opérationnalisation (claim ladder) · G1 état de l'art à jour · G2 détecteur implémenté + tests +/− · G3 calibration/puissance (discriminabilité prouvée sur mocks AVANT données) · G4 prereg gelé (hash + tag git réel) · G5 run confirmatoire (pipeline identique données/nul, look-elsewhere, archivé) · G6 réplication 2ᵉ jeu → entrée batterie FDR · G7 publication. Règle : aucune porte sautée ni franchie à rebours.

**9 workflows** : W1 veille adversariale · W2 ingestion/versionnage données (manifeste+checksums) · W3 reproductibilité/CI · W4 implémentation modules manquants · W5 calibration/puissance · W6 gouvernance batterie FDR · W7 réplication croisée · W8 anti-surinterprétation (red-team sémantique) · W9 critique de complétude récurrente. Candidats à des Workflows multi-agents : W1, W4 (worktree/module), W8, W9.

**2 idées transversales fortes (les plus rentables)** :
1. **Analyse en aveugle (blind analysis)** — grand absent ; standard cosmo/HEP. Les données réelles ne deviennent accessibles qu'après G4 (salage / données brouillées IAAFT / séparation physique). Rend « le repo est le registre » réellement défendable. Reconfigure G3/G4.
2. **Traçabilité des changements** — changelog horodaté des verdicts de veille + protocole d'amendement de prereg (nouveau tag référençant l'ancien, jamais d'écrasement). Empêche AION de reproduire le glissement de cible de la CCC qu'il dénonce.

**Décisions OUVERTES (à trancher avec l'utilisateur)** : (a) adopter le blinding ? lequel ? (b) granularité prereg : par signature ou par campagne (impacte l'honnêteté du dénominateur FDR) ? (c) un cycle de portes unique avec variante « in silico » (Q1 n'a pas de données : nul = rewiring, on pré-enregistre le balayage de protocoles) ou deux cycles distincts ?

**Points de conception notés** : run-card = {config_hash, code_commit_sha, data_manifest_hash, seed} — geler le CODE aussi, pas que la config. Tests sans oracle → tests **métamorphiques** (un système redondant doit augmenter Φ, pas devenir négatif = aurait attrapé le bug) + property-based (Hypothesis) + non-régression à seed fixe ; CI à 2 vitesses (rapide/commit, sims/nightly). Gate commun = calibration contre la littérature (théorème des aires → confiance >95% sur GW150914 d'Isi 2021 ; Huygens → noyaux de Green). Q2 a un contrôle positif PROPRE (`skies.inject_hawking_points`, pas de circularité) → idéal pour étrenner le cycle complet ; Q6 a un contrôle positif circulaire (TNG feedback codé en dur) → fragile.

**Priorités choisies par l'utilisateur** (toutes retenues, Q2 d'abord car test Planck/WMAP décisif jamais fait) : verrouiller prereg G4 · CI+tests manquants G2/G3 · modules Q1/Q2/Q6 · veille adversariale G1.

**Why:** capture le travail de conception (non présent dans le repo) pour reprendre le brainstorm/l'implémentation sans repartir de zéro.
**How to apply:** reprendre par les décisions ouvertes (a/b/c) avant de coder le process ; livrable envisagé = `docs/RESEARCH_OPS.md`. Voir [[aion-etat-implementation]] pour l'état du code.
