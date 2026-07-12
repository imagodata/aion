"""aion.metrics.reflexivity — Couplage bidirectionnel effectif (R-index, S-index).

« Deux consciences qui se regardent » : le programme de Wheeler (1990,
« it from bit », l'univers participatif et son diagramme en U — l'œil qui
regarde l'univers qui l'a engendré) demande si l'univers contient des
sous-systèmes qui se modélisent MUTUELLEMENT. Le théorème de Wolpert (2008,
Physica D 237:1257, arXiv:0708.1362 — texte formel vérifié adversarialement)
borne la question par l'impossibilité : son théorème 3 (« no two devices can
strongly infer each other ») interdit que deux « dispositifs d'inférence
forte » se prédisent mutuellement avec certitude — sans même requérir la
distinguabilité des dispositifs ; il s'ensuit qu'aucune réalité ne peut
contenir plus d'un dispositif universel (« monotheism theorem »). Pour les
prédicteurs probabilistes ne subsiste qu'une borne quantitative
(epsilon_1 · epsilon_2 <= 1/4, Prop. 6). La réflexivité PARFAITE étant exclue
par théorème, ce module mesure la seule chose qui puisse exister : une
réflexivité PARTIELLE, opérationnalisée en couplage bidirectionnel effectif.

Deux indices :
  1. ``r_index`` — R = min(z_xy, z_yx), z-scores des deux entropies de
     transfert (Schreiber 2000 ; estimateur gaussien RÉUTILISÉ de
     aion.metrics.anticipation.transfer_entropy) contre des surrogates
     DIRECTIONNELS (aion.nullmodels.surrogates) : on surrogate la SOURCE de
     la direction testée — x pour x→y, y pour y→x — la cible restant
     intacte. Les DEUX directions doivent dépasser le nul pour parler de
     boucle ; le z-score contre surrogates joue le rôle de la correction de
     biais de la TE effective (Marschinski & Kantz 2002) puisque données et
     nul partagent le même biais de petit échantillon.
  2. ``s_index`` — synergie de co-modélisation : PID (Williams & Beer 2010)
     avec pour cible le futur JOINT (x_{t+1}, y_{t+1}). La mesure de
     redondance du PID n'étant pas unique (résultats d'inconsistance,
     arXiv:2512.16662), DEUX variantes sont rapportées — redondance MMI
     gaussienne en forme fermée (Barrett 2015) et I_min de Williams-Beer
     sur données discrétisées — et seule l'intersection ROBUSTE aux deux
     variantes peut être affirmée (critique.json, recommandation n°9).

DÉSESCALADE INTERPRÉTATIVE (obligatoire — recommandation n°9) : ce module
mesure un COUPLAGE BIDIRECTIONNEL EFFECTIF entre séries temporelles, PAS une
conscience, PAS une perception, PAS une « réflexivité » au sens fort. Un
R-index élevé entre le taux d'accrétion d'un AGN et l'état du gaz de son
halo signifie une boucle de rétroaction intégrée (chaotic cold accretion,
Gaspari et al. 2016-2026) — rien de plus. L'asymétrie de TE n'établit pas
davantage la causalité : confondants, facteur commun et échantillonnage
irrégulier produisent des TE dirigées sans influence physique.

Calibrations physiques (vérifiées adversarialement, reflexivite.json) :
  - négative : vent solaire → magnétosphère (Wing et al. 2016 ; Manshour,
    Balasis et al. 2021) — couplage fort mais quasi unidirectionnel, TE
    retour négligeable, lags ~10-30 min ; analogue jouet :
    ``toy_driven_system``.
  - positive attendue : boucle AGN-halo dans IllustrisTNG (rétroaction
    implémentée par construction) ; analogue jouet : ``toy_mutual_system``.
Le paramètre ``coupling`` des deux systèmes jouets sert de force d'injection
pour les courbes de puissance (aion.stats.detection_efficiency).

Caveat PID : avec une cible JOINTE (x', y'), même deux séries INDÉPENDANTES
donnent Red = Syn = min(I_x, I_y) sous MMI (artefact connu : la mesure
confond « même quantité » et « même contenu ») — ne JAMAIS interpréter une
synergie absolue ; seules les comparaisons à des contrôles appariés
(systèmes jouets, paires croisées, surrogates) ont un sens. L'estimateur
plug-in de la variante Williams-Beer est par ailleurs biaisé vers le haut
quand n_bins^4 approche le nombre d'échantillons : réduire ``n_bins`` (4-5)
pour des séries de quelques milliers de points.

Références : Wheeler 1990 ; Wolpert 2008 (Physica D 237:1257) ; Schreiber
2000 (TE) ; Marschinski & Kantz 2002 (TE effective) ; Schreiber & Schmitz
2000 (surrogates IAAFT) ; Williams & Beer 2010 (PID, I_min) ; Barrett 2015
(PID gaussien MMI) ; Wing et al. 2016 et Manshour, Balasis et al. 2021
(calibration soleil-Terre).
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .anticipation import transfer_entropy
from .integration import mutual_information
from ..nullmodels.surrogates import surrogate_distribution
from ..stats import ClaimLadder, pte

#: Seuil pré-enregistré (z-score) au-delà duquel une direction de TE est
#: déclarée au-dessus du nul — le même seuil conservateur que
#: aion.metrics.anticipation.AnticipationResult.is_significant.
MUTUAL_Z_THRESHOLD: float = 3.0


# ---------------------------------------------------------------------------
# Utilitaires internes
# ---------------------------------------------------------------------------

def _standardized_pair(x: np.ndarray, y: np.ndarray,
                       min_len: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Validation commune : deux séries 1D, tronquées à la longueur commune,
    standardisées (moyenne 0, écart-type 1).

    La TE gaussienne et les discrétisations par quantiles sont invariantes
    par transformation affine par variable : la standardisation ne change
    pas les indices, elle stabilise seulement la numérique.
    """
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = min(x.size, y.size)
    if n < min_len:
        raise ValueError(f"Séries trop courtes ({n} < {min_len}).")
    x, y = x[:n].copy(), y[:n].copy()
    for name, v in (("x", x), ("y", y)):
        sd = v.std()
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Série {name} constante ou non finie : "
                             "couplage indéfini.")
    return (x - x.mean()) / x.std(), (y - y.mean()) / y.std()


def _quantile_bins(v: np.ndarray, n_bins: int) -> np.ndarray:
    """Discrétisation par quantiles : indices entiers dans [0, n_bins-1].

    Bins équipeuplés (aux ex æquo près) — invariante par transformation
    monotone, la convention standard pour les estimateurs PID discrets.
    """
    edges = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    return np.searchsorted(edges, v, side="right")


def _joint_counts(a: np.ndarray, b: np.ndarray,
                  n_a: int, n_b: int) -> np.ndarray:
    """Table de contingence (n_a, n_b) des paires (a_t, b_t)."""
    return np.bincount(a * n_b + b, minlength=n_a * n_b
                       ).reshape(n_a, n_b).astype(float)


def _discrete_mi(joint: np.ndarray) -> float:
    """Information mutuelle plug-in (nats) d'une table de contingence."""
    p = joint / joint.sum()
    p_a = p.sum(axis=1, keepdims=True)
    p_b = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (p_a * p_b)[nz])))


def _specific_information(joint: np.ndarray) -> np.ndarray:
    """Information spécifique I(Z=z ; A) de Williams-Beer, par état cible.

    joint : table (n_a, n_z). Retour : (n_z,) en nats —
    I(Z=z ; A) = somme_a p(a|z) · ln[ p(a|z) / p(a) ].
    """
    p = joint / joint.sum()
    p_z = p.sum(axis=0)
    p_a = p.sum(axis=1)
    i_spec = np.zeros(p.shape[1])
    for j in range(p.shape[1]):
        if p_z[j] <= 0:
            continue
        col = p[:, j]
        nz = col > 0
        a_given_z = col[nz] / p_z[j]
        i_spec[j] = float(np.sum(a_given_z * np.log(a_given_z / p_a[nz])))
    return i_spec


def _pid_atoms(i_x: float, i_y: float, i_xy: float,
               redundancy: float) -> dict:
    """Les quatre atomes PID à deux sources, pour une redondance donnée."""
    unique_x = i_x - redundancy
    unique_y = i_y - redundancy
    synergy = i_xy - i_x - i_y + redundancy
    return {
        "mi_x": float(i_x),
        "mi_y": float(i_y),
        "total_mi": float(i_xy),
        "redundancy": float(redundancy),
        "unique_x": float(unique_x),
        "unique_y": float(unique_y),
        "synergy": float(synergy),
        "synergy_fraction": float(synergy / i_xy) if i_xy > 0 else float("nan"),
    }


def _r_index_claim_ladder(lag: int, n_surrogates: int, method: str
                          ) -> ClaimLadder:
    """Contrat interprétatif du R-index (vocabulaire strictement physique)."""
    return ClaimLadder(
        question_origine=("L'univers contient-il des sous-systèmes qui se "
                          "modélisent mutuellement — « deux consciences qui "
                          "se regardent » (Wheeler) ?"),
        proxy_mesure=(f"Couplage bidirectionnel effectif : R = min des "
                      f"z-scores des deux entropies de transfert gaussiennes "
                      f"(lag={lag}) contre {n_surrogates} surrogates "
                      f"directionnels « {method} » par direction."),
        positif_implique=("Une boucle de rétroaction informationnelle "
                          "effective entre les deux séries, au-delà d'un "
                          "processus linéaire de même spectre et même "
                          "marginale (le nul surrogate)."),
        positif_n_implique_pas=("Ne mesure PAS une conscience, une perception "
                                "ni une « réflexivité » au sens fort ; "
                                "n'établit pas la causalité — confondants, "
                                "facteur commun et échantillonnage irrégulier "
                                "produisent des TE dirigées sans influence "
                                "physique."),
        negatif_implique=("Aucun couplage bidirectionnel détectable à cette "
                          "puissance contre CE nul ; compatible avec un "
                          "couplage unidirectionnel (type vent "
                          "solaire→magnétosphère) ou un découplage."),
        puissance_du_test=("Calibrable par injection : balayer le paramètre "
                           "coupling de toy_mutual_system et passer les "
                           "détections (is_mutual) à "
                           "aion.stats.detection_efficiency."),
        is_test=True,
    )


def _s_index_claim_ladder(lag: int, n_bins: int) -> ClaimLadder:
    """Contrat interprétatif du S-index (synergie de co-modélisation)."""
    return ClaimLadder(
        question_origine=("La « modélisation mutuelle » entre deux "
                          "sous-systèmes dépasse-t-elle la simple redondance "
                          "d'un facteur commun ?"),
        proxy_mesure=(f"Synergie PID vers le futur joint (x_t+{lag}, "
                      f"y_t+{lag}) : variante MMI gaussienne (forme fermée) "
                      f"ET variante I_min de Williams-Beer discrétisée "
                      f"({n_bins} bins par quantiles)."),
        positif_implique=("Le futur joint n'est bien prédit que par la "
                          "COMBINAISON des deux passés — co-modélisation "
                          "effective au sens PID, SI les deux variantes "
                          "concordent face à un contrôle apparié."),
        positif_n_implique_pas=("Ne mesure PAS une conscience ni une "
                                "intentionnalité ; une synergie ABSOLUE n'est "
                                "pas interprétable (artefact MMI : séries "
                                "indépendantes → Red = Syn = min(I_x, I_y)) ; "
                                "la redondance PID n'est pas unique — seule "
                                "l'intersection robuste MMI/Williams-Beer "
                                "compte."),
        negatif_implique=("Pas de part synergique détectable au-delà du "
                          "contrôle : l'information croisée est redondante "
                          "ou unique, compatible avec un facteur commun ou "
                          "une chaîne unidirectionnelle."),
        puissance_du_test=("Non calibrée en absolu (mesure comparative) : "
                           "à étalonner sur toy_mutual_system vs "
                           "toy_driven_system à paramètres appariés."),
        is_test=True,
    )


# ---------------------------------------------------------------------------
# R-index : TE bidirectionnelle contre surrogates directionnels
# ---------------------------------------------------------------------------

@dataclass
class ReflexivityResult:
    """Résultat du R-index — couplage bidirectionnel effectif.

    ``r_index = min(z_xy, z_yx)`` : les DEUX directions doivent dépasser le
    nul pour qu'une boucle soit déclarée — une seule TE forte (vent
    solaire→magnétosphère) donne un R faible. ``is_mutual`` applique le
    seuil pré-enregistré MUTUAL_Z_THRESHOLD aux deux z-scores.
    """

    te_xy: float                      # TE(x→y) gaussienne (nats)
    te_yx: float                      # TE(y→x) gaussienne (nats)
    z_xy: float                       # z-score vs surrogates de x (source)
    z_yx: float                       # z-score vs surrogates de y (source)
    r_index: float                    # min(z_xy, z_yx)
    is_mutual: bool                   # les deux z > MUTUAL_Z_THRESHOLD
    claim_ladder: dict
    pte_xy: float = float("nan")      # PTE conservatrice direction x→y
    pte_yx: float = float("nan")      # PTE conservatrice direction y→x
    asymmetry: float = float("nan")   # (TE_xy - TE_yx)/(TE_xy + TE_yx) ∈ [-1,1]

    @property
    def regime(self) -> str:
        """Classification opérationnelle : bidirectionnel / unidirectionnel / découplé."""
        sig_xy = self.z_xy > MUTUAL_Z_THRESHOLD
        sig_yx = self.z_yx > MUTUAL_Z_THRESHOLD
        if sig_xy and sig_yx:
            return "couplage bidirectionnel effectif (à répliquer !)"
        if sig_xy:
            return ("couplage unidirectionnel x→y "
                    "(type vent solaire→magnétosphère)")
        if sig_yx:
            return "couplage unidirectionnel y→x"
        return "découplé (aucune direction au-dessus du nul)"

    def summary(self) -> str:
        return (f"TE(x→y) = {self.te_xy:.4f} (z = {self.z_xy:.2f}) | "
                f"TE(y→x) = {self.te_yx:.4f} (z = {self.z_yx:.2f}) | "
                f"R = {self.r_index:.2f}, Δ = {self.asymmetry:+.2f} "
                f"→ {self.regime}")


def r_index(x: np.ndarray, y: np.ndarray, lag: int = 1,
            n_surrogates: int = 200, method: str = "iaaft",
            rng: np.random.Generator | None = None) -> ReflexivityResult:
    """R-index : couplage bidirectionnel effectif par TE + surrogates directionnels.

    Estime TE(x→y) et TE(y→x) (estimateur gaussien de
    aion.metrics.anticipation.transfer_entropy), puis fabrique pour CHAQUE
    direction une distribution nulle DIRECTIONNELLE : on surrogate la SOURCE
    de la direction testée (x pour x→y, y pour y→x) en gardant la cible
    intacte — le nul détruit exactement le couplage dirigé testé et rien
    d'autre. Le z-score contre cette distribution corrige le biais de petit
    échantillon de la TE (rôle de la TE effective de Marschinski-Kantz :
    données et nul partagent le même biais).

    R = min(z_xy, z_yx) : interprétation à la Wolpert — la réflexivité
    parfaite étant impossible par théorème, R quantifie la réflexivité
    PARTIELLE, et il suffit qu'UNE direction soit morte pour que R s'effondre
    (cas vent solaire→magnétosphère, TE retour négligeable).

    Paramètres
    ----------
    x, y         : séries 1D (tronquées à la longueur commune,
                   standardisées en interne).
    lag          : horizon de prédiction de la TE (en pas).
    n_surrogates : taille de la distribution nulle PAR direction.
    method       : méthode de surrogate de aion.nullmodels.surrogates
                   ("iaaft" recommandé : conserve spectre ET marginale ;
                   "phase", "shift", "sign_flip" disponibles).
    rng          : générateur numpy (défaut : graine fixe 23).

    Retour : ReflexivityResult (z-scores, R, is_mutual, PTE conservatrices,
    asymétrie Δ, claim_ladder).
    """
    rng = rng or np.random.default_rng(23)
    if int(lag) < 1:
        raise ValueError(f"lag={lag} doit être >= 1.")
    if int(n_surrogates) < 2:
        raise ValueError(f"n_surrogates={n_surrogates} doit être >= 2.")
    x, y = _standardized_pair(x, y)

    te_xy = transfer_entropy(x, y, lag=lag)
    te_yx = transfer_entropy(y, x, lag=lag)

    # Surrogates DIRECTIONNELS : la source de la direction testée est
    # surrogatée, la cible reste intacte (x pour x→y, y pour y→x).
    null_xy = surrogate_distribution(
        lambda s: transfer_entropy(s, y, lag=lag),
        x, n=n_surrogates, method=method, rng=rng)
    null_yx = surrogate_distribution(
        lambda s: transfer_entropy(s, x, lag=lag),
        y, n=n_surrogates, method=method, rng=rng)

    z_xy = float((te_xy - null_xy.mean()) / max(null_xy.std(), 1e-12))
    z_yx = float((te_yx - null_yx.mean()) / max(null_yx.std(), 1e-12))
    r = float(min(z_xy, z_yx))
    is_mutual = bool(z_xy > MUTUAL_Z_THRESHOLD and z_yx > MUTUAL_Z_THRESHOLD)

    denom = te_xy + te_yx
    asym = float((te_xy - te_yx) / denom) if denom > 0 else 0.0

    return ReflexivityResult(
        te_xy=float(te_xy), te_yx=float(te_yx),
        z_xy=z_xy, z_yx=z_yx,
        r_index=r, is_mutual=is_mutual,
        claim_ladder=_r_index_claim_ladder(lag, n_surrogates, method).to_dict(),
        pte_xy=pte(te_xy, null_xy, tail="greater"),
        pte_yx=pte(te_yx, null_yx, tail="greater"),
        asymmetry=asym)


# ---------------------------------------------------------------------------
# S-index : synergie PID de co-modélisation (deux variantes de redondance)
# ---------------------------------------------------------------------------

def s_index(x: np.ndarray, y: np.ndarray, lag: int = 1,
            n_bins: int = 8) -> dict:
    """S-index : synergie de co-modélisation vers le futur JOINT (x', y').

    Sources = passés x_t et y_t ; cible = futur joint (x_{t+lag}, y_{t+lag}).
    La synergie PID est la part d'information sur le futur joint qui n'existe
    QUE dans la combinaison des deux passés — la signature la plus exigeante
    d'une co-modélisation, insensible à la simple redondance d'un facteur
    commun.

    La redondance PID n'étant pas unique (axiomes mutuellement incompatibles,
    arXiv:2512.16662), DEUX variantes sont rapportées et seule leur
    intersection robuste peut être affirmée (critique.json, rec. n°9) :
      - « mmi » : redondance MMI gaussienne en forme fermée (Barrett 2015),
        Red = min(I_x, I_y) sur les IM gaussiennes — d'où
        Syn = I_xy - max(I_x, I_y) >= 0 par construction ;
      - « williams_beer » : I_min original (Williams & Beer 2010) sur les
        données discrétisées en ``n_bins`` quantiles par variable (la cible
        jointe a donc n_bins² états).

    Caveats (cf. docstring du module) : (1) une synergie ABSOLUE n'est pas
    interprétable — même des séries indépendantes donnent
    Red = Syn = min(I_x, I_y) sous MMI avec une cible jointe ; comparer
    TOUJOURS à un contrôle apparié (toy_driven_system, paires croisées).
    (2) L'estimateur plug-in Williams-Beer est biaisé vers le haut quand
    n_bins^4 approche le nombre d'échantillons : préférer n_bins = 4-5 pour
    quelques milliers de points.

    Paramètres
    ----------
    x, y   : séries 1D (tronquées à la longueur commune, standardisées).
    lag    : horizon du futur joint (en pas).
    n_bins : nombre de bins par quantiles pour la variante Williams-Beer.

    Retour (dict)
    -------------
    - « mmi », « williams_beer » : atomes PID complets par variante
      (mi_x, mi_y, total_mi, redundancy, unique_x, unique_y, synergy,
      synergy_fraction) — en nats ;
    - « synergy_mmi », « synergy_wb » : raccourcis vers les deux synergies ;
    - « variants_agree_on_dominance » : True si les deux variantes
      s'accordent sur le signe de (synergie - redondance) — la seule
      conclusion de « dominance » affirmable ;
    - « lag », « n_bins », « n_samples », « claim_ladder », « note ».
    """
    if int(lag) < 1:
        raise ValueError(f"lag={lag} doit être >= 1.")
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError(f"n_bins={n_bins} doit être >= 2.")
    x, y = _standardized_pair(x, y, min_len=max(32, 4 * n_bins))

    x_past, y_past = x[:-lag], y[:-lag]
    x_fut, y_fut = x[lag:], y[lag:]
    target = np.column_stack([x_fut, y_fut])
    n_samples = len(x_past)

    # --- Variante 1 : PID MMI gaussien (Barrett 2015), forme fermée --------
    i_x = mutual_information(x_past, target)
    i_y = mutual_information(y_past, target)
    i_xy = mutual_information(np.column_stack([x_past, y_past]), target)
    mmi = _pid_atoms(i_x, i_y, i_xy, redundancy=min(i_x, i_y))

    # --- Variante 2 : I_min de Williams-Beer sur données discrétisées ------
    bx = _quantile_bins(x_past, n_bins)
    by = _quantile_bins(y_past, n_bins)
    bz = _quantile_bins(x_fut, n_bins) * n_bins + _quantile_bins(y_fut, n_bins)
    n_z = n_bins * n_bins
    joint_xz = _joint_counts(bx, bz, n_bins, n_z)
    joint_yz = _joint_counts(by, bz, n_bins, n_z)
    joint_xyz = _joint_counts(bx * n_bins + by, bz, n_z, n_z)

    i_x_d = _discrete_mi(joint_xz)
    i_y_d = _discrete_mi(joint_yz)
    i_xy_d = _discrete_mi(joint_xyz)
    p_z = joint_xz.sum(axis=0) / joint_xz.sum()
    red_wb = float(np.sum(p_z * np.minimum(_specific_information(joint_xz),
                                           _specific_information(joint_yz))))
    wb = _pid_atoms(i_x_d, i_y_d, i_xy_d, redundancy=red_wb)

    agree = bool((mmi["synergy"] >= mmi["redundancy"])
                 == (wb["synergy"] >= wb["redundancy"]))

    return {
        "mmi": mmi,
        "williams_beer": wb,
        "synergy_mmi": mmi["synergy"],
        "synergy_wb": wb["synergy"],
        "variants_agree_on_dominance": agree,
        "lag": int(lag),
        "n_bins": n_bins,
        "n_samples": int(n_samples),
        "claim_ladder": _s_index_claim_ladder(lag, n_bins).to_dict(),
        "note": ("PID non unique : n'affirmer que l'intersection robuste "
                 "MMI/Williams-Beer, et uniquement par COMPARAISON à un "
                 "contrôle apparié — jamais en valeur absolue."),
    }


# ---------------------------------------------------------------------------
# Contrôles jouets : analogues physiques calibrés
# ---------------------------------------------------------------------------

def toy_mutual_system(T: int = 4000, coupling: float = 0.5,
                      rng: np.random.Generator | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Contrôle POSITIF : deux AR(1) couplés bidirectionnellement.

        x_{t+1} = a·x_t + coupling·y_t + ε_t
        y_{t+1} = a·y_t + coupling·x_t + η_t      (a = 0.4, bruits N(0,1))

    Chaque série contient de l'information prédictive sur le futur de
    l'autre : TE significative dans LES DEUX directions, donc
    ``is_mutual=True`` attendu pour coupling suffisant. Analogue physique
    visé : la boucle de rétroaction AGN-halo (condensation → accrétion →
    chauffage → arrêt de condensation), la boucle fermée astrophysique la
    mieux documentée (Gaspari et al.).

    Le paramètre ``coupling`` sert de FORCE D'INJECTION pour la calibration
    de puissance : balayer coupling, compter les détections (is_mutual) et
    passer le tout à aion.stats.detection_efficiency.

    Paramètres
    ----------
    T        : longueur des séries.
    coupling : gain croisé c ; stabilité exigée |a| + |c| < 1 (c < 0.6).
    rng      : générateur numpy (défaut : graine fixe 29).

    Retour : (x, y), deux séries de longueur T.
    """
    rng = rng or np.random.default_rng(29)
    T = int(T)
    if T < 2:
        raise ValueError(f"T={T} doit être >= 2.")
    a = 0.4
    if abs(a) + abs(coupling) >= 1.0:
        raise ValueError(
            f"coupling={coupling} instable : il faut |a| + |coupling| < 1 "
            f"(a={a}), soit |coupling| < {1.0 - abs(a):.2f}.")
    x = np.zeros(T)
    y = np.zeros(T)
    eps_x = rng.normal(size=T)
    eps_y = rng.normal(size=T)
    for t in range(T - 1):
        x[t + 1] = a * x[t] + coupling * y[t] + eps_x[t]
        y[t + 1] = a * y[t] + coupling * x[t] + eps_y[t]
    return x, y


def toy_driven_system(T: int = 4000, coupling: float = 0.5,
                      rng: np.random.Generator | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Contrôle NÉGATIF : couplage maître → esclave PUR (pas de retour).

        x_{t+1} = 0.7·x_t + ε_t                       (maître autonome)
        y_{t+1} = 0.4·y_t + coupling·x_t + η_t        (esclave piloté)

    Analogue physique du contrôle négatif : le couplage vent solaire →
    magnétosphère — transfert d'information FORT et dirigé (lags ~10-30 min
    pour Bz→AE/SYM-H) mais TE retour magnétosphère→vent solaire NÉGLIGEABLE
    (Wing et al. 2016 ; Manshour, Balasis et al. 2021 — vérifié
    adversarialement, verdict « confirme » dans reflexivite.json). Un bon
    indice de réflexivité doit voir z_xy élevé, z_yx ~ 0, donc
    ``is_mutual=False`` : réflexivité attendue — NON. Avec coupling=0, les
    deux séries sont indépendantes (contrôle « découplé »).

    Paramètres
    ----------
    T        : longueur des séries.
    coupling : gain du forçage x→y (force d'injection pour la calibration
               du canal unidirectionnel).
    rng      : générateur numpy (défaut : graine fixe 31).

    Retour : (x, y) — x le maître (vent solaire), y l'esclave (magnétosphère).
    """
    rng = rng or np.random.default_rng(31)
    T = int(T)
    if T < 2:
        raise ValueError(f"T={T} doit être >= 2.")
    a_master, a_slave = 0.7, 0.4
    x = np.zeros(T)
    y = np.zeros(T)
    eps_x = rng.normal(size=T)
    eps_y = rng.normal(size=T)
    for t in range(T - 1):
        x[t + 1] = a_master * x[t] + eps_x[t]
        y[t + 1] = a_slave * y[t] + coupling * x[t] + eps_y[t]
    return x, y
