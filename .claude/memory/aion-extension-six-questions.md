---
name: aion-extension-six-questions
description: AION (~/dev/aion) étendu le 2026-06-12 pour opérationnaliser 6 questions conscience/cosmologie ; recherches vérifiées dans .claude/research/
metadata: 
  node_type: memory
  type: project
  originSessionId: bd9a3e8e-1752-4b32-8d7e-ce61d4792264
---

AION est le framework de Simon qui opérationnalise des questions
métaphysiques/cosmologiques en signatures falsifiables testées contre des
modèles nuls (protocole : nul → résidus → anticipation, voir docs/PROTOCOL.md).

Le 2026-06-12, extension majeure pour couvrir six questions posées par Simon :
(1) conscience à différents niveaux de dimensions de l'espace-temps,
(2) vérifiabilité des trous noirs et de la CCC de Penrose (points de Hawking),
(3) l'univers comme processus prédictif, (4) univers holographique,
(5) réflexivité « deux consciences qui se regardent », (6) cognition incarnée
(ajoutée par Simon en cours de route — IPC de Dambre, MC_W de Zahedi-Ay).

**Artefacts clés** : `.claude/research/*.json` = 6 recherches web vérifiées
adversarialement (~31 agents) + `critique.json` (lacunes/recommandations) +
`SPEC.md` (spécification d'implémentation complète, style et API). Ces fichiers
sont la source de vérité méthodologique — les relire avant toute reprise.

**Décisions structurantes** : infrastructure transverse d'abord (aion/stats.py
= look-elsewhere natif + SignatureRegistry avec FDR de batterie + ClaimLadder ;
aion/prereg.py = configs gelées hashées) ; vocabulaire strictement physique
(jamais « conscience » dans les sorties) ; étiquette NOT_A_TEST pour le non
falsifiable ; verdicts = PTE vs nul explicite, jamais de booléen « réfuté »
(Smolin = distribution postérieure). healpy installé dans l'anaconda base
(tests CMB réels, nside réduit).
