"""aion.stats — Politique de verdict : PTE, look-elsewhere, FDR de batterie.

Infrastructure statistique transverse d'AION. Tous les modules thématiques
(ccc, holography, reflexivity, predictive, ...) rapportent leurs résultats à
travers les helpers de ce module : c'est ici que vit la politique de verdict
du projet, en réponse directe aux lacunes n°5 (multiplicité globale de la
batterie) et n°6 (absence d'analyses de puissance par injection) de la
critique de complétude.

Politique de verdict (contrat) :
  1. Un module ne conclut JAMAIS « compatible avec l'hypothèse ». Il rapporte
     une PTE (probability to exceed) par rapport à un modèle nul EXPLICITE,
     via l'estimateur conservateur ``(1 + k) / (1 + n)`` qui ne vaut jamais
     zéro (Davison & Hinkley 1997, Phipson & Smyth 2010).
  2. Toute recherche multi-échelles passe par `lookelsewhere_pte` : la
     max-statistique, appliquée IDENTIQUEMENT aux données et à chaque
     réalisation nulle, corrige le look-elsewhere PAR CONSTRUCTION — le
     facteur d'essais est déjà dans la distribution nulle du maximum
     (cf. Gross & Vitells 2010 pour l'alternative analytique).
  3. La batterie AION entière (~24 signatures sur plusieurs modules) contrôle
     son taux de fausses découvertes via `SignatureRegistry.battery_fdr`
     (Benjamini & Hochberg 1995), avec séparation stricte des modes
     exploratoire / confirmatoire : à α = 5 %, une batterie non corrigée
     produit 1 à 2 « détections » fortuites attendues par construction.
  4. Un résultat nul sans puissance déclarée est ininterprétable : on ne sait
     pas si la théorie est défavorisée ou si le test est sous-puissant.
     Chaque module observationnel publie donc sa courbe
     d'injection-récupération via `detection_efficiency` (force minimale
     détectable à 50 % et 90 %).
  5. Chaque résultat riche porte un `ClaimLadder` : le contrat
     machine-readable question d'origine → proxy mesuré → ce qu'un positif
     implique / N'IMPLIQUE PAS → ce qu'un négatif implique. Les quantités non
     falsifiables (bornes pédagogiques, notes documentaires) sont étiquetées
     ``is_test=False`` (NOT_A_TEST) et ne participent pas à la batterie.

Ce que ce module NE fait PAS : il ne valide pas les modèles nuls eux-mêmes.
Une PTE basse signale une incompatibilité avec CE nul précis — avant-plans,
systématiques instrumentales ou nul mal spécifié produisent des PTE basses
sans aucune physique nouvelle. Aucune détection ne vaut « signal » sans
réplication sur un jeu de données indépendant.

Références : Benjamini & Hochberg 1995 (FDR) ; Davison & Hinkley 1997 §4.2
et Phipson & Smyth 2010 (p-value de permutation conservatrice) ; Gross &
Vitells 2010 (look-elsewhere) ; Lyons 2008 (politiques de découverte en
physique des particules, transposées ici à la cosmologie).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_MODES = ("exploratoire", "confirmatoire")
_TAILS = ("greater", "less", "two-sided")


# ---------------------------------------------------------------------------
# Claim ladder : le contrat interprétatif machine-readable
# ---------------------------------------------------------------------------

@dataclass
class ClaimLadder:
    """Échelle de revendication : ce qu'un résultat implique — et n'implique pas.

    Garde-fou central contre la dérive interprétative (recommandation n°11 de
    la critique) : chaque sortie riche d'AION relie formellement la question
    métaphysique d'origine au proxy réellement mesuré, et borne explicitement
    ce qu'un résultat positif ou négatif autorise à conclure. Sans ce contrat
    dans les sorties elles-mêmes, les noms des indices (« réflexivité »,
    « auto-observation ») réintroduisent la surinterprétation que la
    documentation prétend exclure.

    ``is_test=False`` étiquette les quantités NOT_A_TEST (bornes
    pédagogiques, recensements documentaires) : elles sont exclues de la
    batterie statistique par `SignatureRegistry.battery_fdr`.
    """

    question_origine: str          # la question métaphysique d'origine
    proxy_mesure: str              # ce que le module mesure réellement
    positif_implique: str
    positif_n_implique_pas: str    # ex. « ne mesure PAS la conscience »
    negatif_implique: str
    puissance_du_test: str         # description ou « non calibrée »
    is_test: bool = True           # False => NOT_A_TEST

    def to_dict(self) -> dict:
        """Représentation dict (sérialisable JSON) du contrat complet."""
        return {
            "question_origine": self.question_origine,
            "proxy_mesure": self.proxy_mesure,
            "positif_implique": self.positif_implique,
            "positif_n_implique_pas": self.positif_n_implique_pas,
            "negatif_implique": self.negatif_implique,
            "puissance_du_test": self.puissance_du_test,
            "is_test": self.is_test,
        }

    def summary(self) -> str:
        """Contrat interprétatif lisible (multilignes, en français)."""
        tag = "" if self.is_test else "  [NOT_A_TEST — hors batterie statistique]"
        return (
            f"Question d'origine  : {self.question_origine}{tag}\n"
            f"Proxy mesuré        : {self.proxy_mesure}\n"
            f"Un positif implique : {self.positif_implique}\n"
            f"  mais N'IMPLIQUE PAS : {self.positif_n_implique_pas}\n"
            f"Un négatif implique : {self.negatif_implique}\n"
            f"Puissance du test   : {self.puissance_du_test}"
        )


# ---------------------------------------------------------------------------
# PTE conservatrice et correction look-elsewhere
# ---------------------------------------------------------------------------

def pte(stat_data: float, stat_null: np.ndarray, tail: str = "greater") -> float:
    """PTE conservatrice de `stat_data` face à une distribution nulle simulée.

    Estimateur ``(1 + #{nul ≥ data}) / (1 + n_sims)`` (Davison & Hinkley
    1997 ; Phipson & Smyth 2010) : la réalisation observée compte comme un
    tirage du nul, donc la PTE ne vaut JAMAIS zéro — on ne peut pas déclarer
    une signification au-delà de la résolution offerte par n_sims.

    Paramètres
    ----------
    stat_data : statistique mesurée sur les données.
    stat_null : statistiques mesurées sur les réalisations nulles (les NaN
        sont écartés silencieusement, n_sims est ajusté en conséquence).
    tail : « greater » (queue droite), « less » (queue gauche) ou
        « two-sided » (= min(1, 2·min(p_droite, p_gauche))).

    Retour : PTE ∈ (0, 1].
    """
    if tail not in _TAILS:
        raise ValueError(f"tail doit être dans {_TAILS}, reçu {tail!r}.")
    if not np.isfinite(stat_data):
        raise ValueError("stat_data doit être fini.")
    null = np.asarray(stat_null, dtype=float).ravel()
    null = null[np.isfinite(null)]
    n = null.size
    if n == 0:
        raise ValueError("stat_null ne contient aucune valeur finie.")

    if tail == "greater":
        k = int(np.sum(null >= stat_data))
    elif tail == "less":
        k = int(np.sum(null <= stat_data))
    else:  # two-sided
        p_g = (1 + np.sum(null >= stat_data)) / (1 + n)
        p_l = (1 + np.sum(null <= stat_data)) / (1 + n)
        return float(min(1.0, 2.0 * min(p_g, p_l)))
    return float((1 + k) / (1 + n))


def lookelsewhere_pte(data_by_scale: np.ndarray,
                      null_by_scale: np.ndarray,
                      tail: str = "greater") -> dict:
    """PTE globale par max-statistique : look-elsewhere corrigé PAR CONSTRUCTION.

    Quand on cherche un excès sur n_scales échelles (52 anneaux CCC, grilles
    de lags, ...), la plus significative des n_scales PTE locales est biaisée
    par sélection : c'est le piège du look-elsewhere (lacune n°5 de la
    critique). Le remède : la statistique globale est le MAXIMUM sur les
    échelles, calculé IDENTIQUEMENT sur les données et sur chaque réalisation
    nulle. La distribution nulle du maximum contient déjà le facteur
    d'essais — aucune correction a posteriori n'est nécessaire (équivalent
    Monte-Carlo de Gross & Vitells 2010).

    PRÉREQUIS : les échelles doivent être COMPARABLES entre elles (mêmes
    unités, même calibration). Si les distributions nulles diffèrent d'une
    échelle à l'autre, normaliser EN AMONT chaque échelle par la moyenne et
    l'écart-type de son nul — en appliquant la même transformation aux
    données et aux simulations (cf. `aion.cosmology.ccc.hawking_point_scan`).

    Paramètres
    ----------
    data_by_scale : (n_scales,) statistique observée à chaque échelle.
    null_by_scale : (n_sims, n_scales) la même statistique sur chaque
        réalisation nulle — le MÊME pipeline, bit à bit.
    tail : « greater », « less », ou « two-sided » (écart absolu à la
        moyenne nulle par échelle). En interne les statistiques sont
        réorientées pour que la queue d'intérêt soit toujours la droite.

    Retour (dict)
    -------------
    - « pte_global » : PTE conservatrice du max observé face aux max nuls —
      LA valeur à rapporter ;
    - « pte_per_scale » : (n_scales,) PTE locales NON corrigées (diagnostic
      seulement, jamais un verdict) ;
    - « best_scale_index » : indice de l'échelle qui réalise le max observé ;
    - « max_data » : max observé (dans la convention réorientée) ;
    - « max_null » : (n_sims,) max par réalisation nulle (pour tracer la
      distribution nulle du maximum).
    """
    if tail not in _TAILS:
        raise ValueError(f"tail doit être dans {_TAILS}, reçu {tail!r}.")
    data = np.asarray(data_by_scale, dtype=float).ravel()
    null = np.atleast_2d(np.asarray(null_by_scale, dtype=float))
    if null.shape[1] != data.size:
        raise ValueError(
            f"null_by_scale a {null.shape[1]} échelles, data_by_scale en a "
            f"{data.size} — les pipelines données/nul doivent être identiques.")
    if not np.all(np.isfinite(data)) or not np.all(np.isfinite(null)):
        raise ValueError("data_by_scale et null_by_scale doivent être finis.")

    if tail == "greater":
        d, q = data, null
    elif tail == "less":
        d, q = -data, -null
    else:  # two-sided : écart absolu à la moyenne nulle, échelle par échelle
        center = null.mean(axis=0)
        d, q = np.abs(data - center), np.abs(null - center)

    n_sims = q.shape[0]
    best = int(np.argmax(d))
    max_data = float(d[best])
    max_null = q.max(axis=1)
    pte_global = float((1 + np.sum(max_null >= max_data)) / (1 + n_sims))
    pte_per_scale = (1 + np.sum(q >= d[None, :], axis=0)) / (1 + n_sims)

    return {"pte_global": pte_global,
            "pte_per_scale": pte_per_scale,
            "best_scale_index": best,
            "max_data": max_data,
            "max_null": max_null}


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Procédure de Benjamini-Hochberg (1995) : contrôle du FDR à alpha.

    Step-up classique : trier les p-values, trouver le plus grand k tel que
    p_(k) ≤ k·alpha/n, rejeter les k plus petites. Sous indépendance (ou
    dépendance positive, Benjamini & Yekutieli 2001), la proportion attendue
    de fausses découvertes parmi les rejets est ≤ alpha.

    Retour : masque booléen aligné sur l'ORDRE D'ENTRÉE (True = rejet du nul).
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    n = p.size
    rejected = np.zeros(n, dtype=bool)
    if n == 0:
        return rejected
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Les p-values doivent être finies et dans [0, 1].")
    order = np.argsort(p, kind="stable")
    thresholds = alpha * np.arange(1, n + 1) / n
    below = p[order] <= thresholds
    if below.any():
        k = int(np.max(np.nonzero(below)[0]))
        rejected[order[: k + 1]] = True
    return rejected


# ---------------------------------------------------------------------------
# Registre de batterie : multiplicité INTER-modules
# ---------------------------------------------------------------------------

@dataclass
class SignatureResult:
    """Une signature testée, prête à entrer dans la batterie AION.

    `mode` sépare strictement l'exploration (libre, jamais un verdict) du
    confirmatoire (analyse pré-enregistrée via `aion.prereg`, seule à pouvoir
    produire une « détection » de batterie). `is_test=False` marque les
    entrées NOT_A_TEST, comptabilisées mais exclues de la correction FDR ;
    leur PTE peut alors être NaN.
    """

    module: str
    signature: str
    pte: float
    mode: str = "exploratoire"     # ou "confirmatoire"
    is_test: bool = True
    details: dict = field(default_factory=dict)
    claim_ladder: dict | None = None

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"mode doit être dans {_MODES}, reçu {self.mode!r}.")
        p = float(self.pte)
        if self.is_test:
            if not np.isfinite(p) or not (0.0 <= p <= 1.0):
                raise ValueError(
                    f"PTE invalide ({self.pte!r}) : un résultat is_test=True "
                    "exige une PTE finie dans [0, 1].")
        self.pte = p

    @property
    def name(self) -> str:
        """Identifiant unique « module.signature » dans la batterie."""
        return f"{self.module}.{self.signature}"

    def to_dict(self) -> dict:
        """Représentation dict sérialisable JSON (arrays numpy converties)."""
        return _jsonify({
            "module": self.module,
            "signature": self.signature,
            "pte": self.pte,
            "mode": self.mode,
            "is_test": self.is_test,
            "details": self.details,
            "claim_ladder": self.claim_ladder,
        })

    def summary(self) -> str:
        """Une ligne lisible — jamais un verdict, juste la PTE et le statut."""
        if not self.is_test:
            return f"[{self.mode:<13}] {self.name:<42} NOT_A_TEST (hors batterie)"
        return f"[{self.mode:<13}] {self.name:<42} PTE = {self.pte:.4g}"


class SignatureRegistry:
    """Registre global de la batterie AION — multiplicité inter-modules.

    Réponse à la lacune n°5 de la critique : chaque module corrige son
    look-elsewhere INTERNE (via `lookelsewhere_pte`), mais à l'échelle du
    projet (~24 signatures), α = 5 % par test produit mécaniquement 1 à 2
    fausses « détections ». Ce registre collecte tous les `SignatureResult`
    et applique Benjamini-Hochberg sur l'ensemble des tests d'un même mode
    (`battery_fdr`), en excluant les entrées NOT_A_TEST.

    Conventions :
    - une nouvelle entrée de même (module, signature, mode) REMPLACE
      l'ancienne — relancer une analyse ne gonfle pas la batterie ;
    - seul le mode « confirmatoire » (analyses pré-enregistrées, cf.
      `aion.prereg`) peut produire des détections opposables ; le mode
      « exploratoire » sert à générer des hypothèses, jamais des verdicts.
    """

    def __init__(self) -> None:
        self.results: list[SignatureResult] = []

    def __len__(self) -> int:
        return len(self.results)

    def add(self, result: SignatureResult) -> None:
        """Enregistre un résultat (remplace l'entrée homonyme du même mode)."""
        if not isinstance(result, SignatureResult):
            raise TypeError("add() attend un SignatureResult.")
        key = (result.module, result.signature, result.mode)
        for i, existing in enumerate(self.results):
            if (existing.module, existing.signature, existing.mode) == key:
                self.results[i] = result
                return
        self.results.append(result)

    def battery_fdr(self, alpha: float = 0.05,
                    mode: str = "confirmatoire") -> dict:
        """Correction FDR de Benjamini-Hochberg sur la batterie du mode demandé.

        Seuls les résultats ``is_test=True`` du mode demandé entrent dans la
        procédure ; les NOT_A_TEST et l'autre mode sont comptés mais exclus.

        Retour (dict) : « mode », « alpha », « n_tests », « n_detections »,
        « signatures » (noms), « pte » (liste), « rejected » (liste de bool
        alignée sur « signatures »), « n_excluded_not_a_test »,
        « n_excluded_other_mode », « note » (rappel de réplication).
        """
        if mode not in _MODES:
            raise ValueError(f"mode doit être dans {_MODES}, reçu {mode!r}.")
        in_mode = [r for r in self.results if r.mode == mode]
        tests = [r for r in in_mode if r.is_test]
        pvals = np.array([r.pte for r in tests], dtype=float)
        rejected = benjamini_hochberg(pvals, alpha=alpha)
        return {
            "mode": mode,
            "alpha": alpha,
            "n_tests": len(tests),
            "n_detections": int(rejected.sum()),
            "signatures": [r.name for r in tests],
            "pte": pvals.tolist(),
            "rejected": rejected.tolist(),
            "n_excluded_not_a_test": len(in_mode) - len(tests),
            "n_excluded_other_mode": len(self.results) - len(in_mode),
            "note": ("Une détection FDR n'est pas un signal : exiger la "
                     "réplication sur un jeu de données indépendant et le "
                     "claim_ladder de la signature avant toute annonce."),
        }

    def summary(self) -> str:
        """Tableau lisible de la batterie + bilan FDR confirmatoire."""
        lines = [f"=== Batterie AION — {len(self.results)} signature(s) "
                 f"enregistrée(s) ==="]
        for r in self.results:
            lines.append(r.summary())
        fdr = self.battery_fdr()
        lines.append(
            f"FDR confirmatoire (BH, alpha={fdr['alpha']}) : "
            f"{fdr['n_detections']} détection(s) / {fdr['n_tests']} test(s).")
        lines.append("Rappel : aucune détection ne vaut « signal » sans "
                     "réplication indépendante (politique de verdict AION).")
        return "\n".join(lines)

    def to_json(self, path) -> None:
        """Sérialise la batterie complète (résultats + bilans FDR par mode)."""
        payload = {
            "n_results": len(self.results),
            "results": [r.to_dict() for r in self.results],
            "battery_fdr": {m: _jsonify(self.battery_fdr(mode=m))
                            for m in _MODES},
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8")


# ---------------------------------------------------------------------------
# Courbe d'efficacité de détection (injection-récupération)
# ---------------------------------------------------------------------------

def detection_efficiency(injection_strengths: np.ndarray,
                         detected: np.ndarray,
                         n_bins: int = 8) -> dict:
    """Courbe d'efficacité de détection à partir de campagnes d'injection.

    Réponse à la lacune n°6 de la critique : sans calibration par injection
    de signaux synthétiques, un résultat nul est ININTERPRÉTABLE — on ne sait
    pas si la théorie est défavorisée ou si le test est sous-puissant. Chaque
    module observationnel injecte des signaux de force croissante (points de
    Hawking artificiels, couplages simulés, ...), relance son pipeline de
    détection à l'identique, et publie cette courbe avec tout résultat nul
    (pratique standard des recherches LIGO/Virgo et des quêtes de signaux
    rares).

    Paramètres
    ----------
    injection_strengths : (n,) force de chaque signal injecté (amplitude en
        sigma, couplage, ...). La plage doit être non dégénérée.
    detected : (n,) booléens — l'injection a-t-elle été détectée par le
        pipeline (selon le critère PRÉ-ENREGISTRÉ du module) ?
    n_bins : nombre de bins linéaires sur la plage des forces.

    Retour (dict)
    -------------
    - « bin_edges », « bin_centers » : binning des forces ;
    - « efficiency » : fraction détectée par bin (NaN si bin vide) ;
    - « efficiency_err » : erreur binomiale sqrt(p(1-p)/n) par bin ;
    - « n_per_bin » : effectifs ;
    - « strength_50 », « strength_90 » : force minimale détectable à 50 % et
      90 % d'efficacité (interpolation linéaire au premier franchissement ;
      NaN si jamais atteinte — à publier tel quel : c'est l'aveu de
      sous-puissance).
    """
    s = np.asarray(injection_strengths, dtype=float).ravel()
    d = np.asarray(detected, dtype=bool).ravel()
    if s.size == 0 or s.size != d.size:
        raise ValueError("injection_strengths et detected doivent être non "
                         "vides et de même taille.")
    if not np.all(np.isfinite(s)):
        raise ValueError("injection_strengths doit être fini.")
    if int(n_bins) < 2:
        raise ValueError("n_bins doit être >= 2.")
    if np.ptp(s) == 0:
        raise ValueError("Plage d'injection dégénérée : injecter plusieurs "
                         "forces distinctes pour tracer une courbe.")

    edges = np.linspace(s.min(), s.max(), n_bins + 1)
    idx = np.clip(np.digitize(s, edges) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    efficiency = np.full(n_bins, np.nan)
    err = np.full(n_bins, np.nan)
    n_per_bin = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = idx == b
        n_per_bin[b] = int(mask.sum())
        if n_per_bin[b] > 0:
            p = float(d[mask].mean())
            efficiency[b] = p
            err[b] = float(np.sqrt(p * (1.0 - p) / n_per_bin[b]))

    return {"bin_edges": edges,
            "bin_centers": centers,
            "efficiency": efficiency,
            "efficiency_err": err,
            "n_per_bin": n_per_bin,
            "strength_50": _first_crossing(centers, efficiency, 0.5),
            "strength_90": _first_crossing(centers, efficiency, 0.9)}


def _first_crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """Premier x où y franchit `level` (interpolation linéaire ; NaN sinon)."""
    valid = np.isfinite(y)
    xv, yv = np.asarray(x, float)[valid], np.asarray(y, float)[valid]
    if xv.size == 0:
        return float("nan")
    above = yv >= level
    if not above.any():
        return float("nan")
    i = int(np.argmax(above))
    if i == 0:
        return float(xv[0])
    x0, x1, y0, y1 = xv[i - 1], xv[i], yv[i - 1], yv[i]
    if y1 == y0:
        return float(x1)
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


# ---------------------------------------------------------------------------
# Utilitaires de sérialisation
# ---------------------------------------------------------------------------

def _jsonify(obj):
    """Convertit récursivement numpy → types Python JSON-compatibles.

    Les flottants non finis deviennent None (le JSON strict n'a pas de NaN).
    """
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    return obj
