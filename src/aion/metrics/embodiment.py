"""aion.metrics.embodiment — Cognition incarnée appliquée aux corps astrophysiques.

Question scientifique : un « corps » physique (magnétosphère pilotée par le vent
solaire, morphologie d'une galaxie dans son environnement) TRAITE-t-il de
l'information — le substrat est-il constitutif du calcul, pas un simple support
passif ? Deux corpus établis sont opérationnalisés ici :

  1. Reservoir computing physique et Information Processing Capacity (IPC) de
     Dambre, Verstraeten, Schrauwen & Massar (2012, Sci. Rep. 2:514), rendue
     robuste aux données finies par le seuil surrogate de Kubota, Takahashi &
     Nakajima (2021, PRR 3:043135) : la dynamique interne du corps est-elle une
     RESSOURCE de calcul, décomposée en mémoire linéaire (degré 1) et calcul
     non-linéaire (degrés >= 2), bornée par le nombre de variables d'état ?
  2. Computation morphologique de Zahedi & Ay (2013, Entropy 15(5):1887) :
     MC_W = I(W ; W' | A), la part du futur du corps que son propre état
     explique AU-DELÀ du driver A.

Ce que ce module NE mesure PAS — garde-fous interprétatifs EXPLICITES :

  (1) PIÈGE PANCOMPUTATIONNALISTE (Miłkowski 2018). Tout système dynamique a une
      IPC et une MC_W non nulles : une valeur ABSOLUE n'a aucun contenu
      falsifiable. Seule la COMPARAISON à un nul « mort » apparié (AR linéaire
      calibré, surrogate à phase aléatoire) — répliquée et pré-enregistrée — dit
      quelque chose. Une IPC ou une MC_W élevée démontre une richesse dynamique,
      PAS une cognition ni une sentience.

  (2) MC_W PEUT CAPTER DE L'INERTIE PHYSIQUE (verdict adversarial « contesté » :
      Müller & Hoffmann 2017 ; Ghazi-Zahedi & Ay 2015 montrent que I(W;W'|A)
      « prend des valeurs positives dans des cas contre-intuitifs »). D'où le
      CONTRÔLE INERTIE obligatoire : MC_W est recalculée contre un corps « mort »
      AR de même autocorrélation, et seul l'EXCÈS sur ce nul est rapporté comme
      candidat computation.

  (3) IPC CANONIQUE ⇒ ENTRÉE i.i.d. Sur des séries observées (entrée non
      contrôlée, autocorrélée), la borne stricte total <= rang et
      l'orthonormalité conjointe des cibles de Legendre ne tiennent plus (Hülser
      et al. 2022 : la capacité mémoire peut dépasser la taille du réservoir sous
      dépendances d'entrée). On mesure alors une « capacité de réservoir
      EFFECTIVE » conditionnelle au driver choisi, pas l'IPC de Dambre. La
      transformation par rang uniformise la marginale mais ne blanchit pas
      l'autocorrélation ; le seuil surrogate protège des faux positifs, pas de la
      sur-interprétation.

  (4) La lecture « couverture de Markov » des frontières astrophysiques (FEP,
      Kirchhoff et al. 2018) est CONTESTÉE — l'advection viole l'écran
      d'indépendance conditionnelle (Bruineberg et al. ; Aguilera et al. 2022 :
      les écoulements hors-équilibre non symétriques n'écrantent pas
      génériquement). Ce module ne la présente pas comme acquise et n'implémente
      que les deux mesures réellement testables (IPC, MC_W) plus l'information
      morphologie <-> environnement.

Calibration documentée (données publiques, hors ligne dans les tests) :
  - Soleil / vent solaire = DRIVER (Bz, vitesse V, densité n, pression), état du
    corps = indices géomagnétiques Dst / Kp / AE / ap. Données horaires libres
    OMNIWeb (NASA SPDF, omniweb.gsfc.nasa.gov), > 500 000 points depuis 1963.
  - Morphologie <-> environnement : Galaxy Zoo x densité locale (Sigma_5), avec
    la relation morphologie-densité de Dressler (1980) comme CONTRÔLE POSITIF
    connu.

Références clés : Dambre et al. 2012 ; Kubota et al. 2021 ; Zahedi & Ay 2013 ;
Hauser et al. 2011 ; Müller & Hoffmann 2017 ; Miłkowski 2018 ; Nakajima 2020.

Mise à jour de veille (2026-07-12, cf. docs/VEILLE.md C8) :
  - le caveat « borne stricte garantie seulement pour entrée i.i.d. » est
    désormais partiellement adressé par la littérature : Ramachandran & Massar
    2026 (arXiv:2605.19152) étendent le cadre IPC aux entrées stationnaires
    corrélées, avec estimation efficace en données ; Saito 2025
    (arXiv:2502.15769) corrige le biais à données finies (complémentaire du
    seuil surrogate, qui protège de la significativité, pas du biais) ;
  - Ballarin, Grigoryeva & Ortega (JMLR 2024, arXiv:2305.01457 ;
    arXiv:2502.04832) montrent indépendamment que les valeurs ABSOLUES de
    capacité mémoire sont peu informatives (quasi maximales par construction
    en linéaire, dépendantes de l'échelle d'entrée en non-linéaire) — ce qui
    corrobore la règle de ce module : ne lire que des CONTRASTES calibrés
    (vs nul mort apparié, vs surrogates), jamais une valeur brute.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations, product

import numpy as np
from scipy.special import eval_legendre
from scipy.stats import rankdata

from .anticipation import _conditional_mi
from .integration import mutual_information
from ..nullmodels.surrogates import iaaft
from ..stats import ClaimLadder, pte


# ===========================================================================
# Signature 1 — IPC observée (Dambre 2012 + seuil surrogate Kubota 2021)
# ===========================================================================

def _rank_uniformize(x: np.ndarray) -> np.ndarray:
    """Entrée uniformisée par rangs : u = 2*F̂(x) - 1, dans (-1, 1).

    F̂ = CDF empirique par rang moyen (gère les ex aequo). Rend la marginale
    approximativement uniforme sur [-1, 1] — condition d'orthonormalité des
    polynômes de Legendre. NE blanchit PAS l'autocorrélation temporelle (cf.
    caveat (3) de l'en-tête) : c'est le seuil surrogate qui contrôle les faux
    positifs qui en découlent.
    """
    x = np.asarray(x, float).ravel()
    if x.size < 4:
        raise ValueError(f"input_series trop court ({x.size} < 4).")
    if np.ptp(x) == 0:
        raise ValueError("input_series constante : pas d'information à traiter.")
    ranks = rankdata(x)                       # 1..T, ex aequo moyennés
    return 2.0 * (ranks - 0.5) / x.size - 1.0


def _legendre_table(u: np.ndarray, max_degree: int) -> dict[int, np.ndarray]:
    """Table des polynômes de Legendre NORMALISÉS P̄_d(u) = sqrt(2d+1)·P_d(u).

    La normalisation assure E[P̄_d(U)^2] = 1 pour U ~ Uniforme[-1, 1] (car
    ∫_{-1}^{1} P_d^2 dx = 2/(2d+1)), et E[P̄_d(U)] = 0 pour d >= 1. Les produits
    sur des délais i.i.d. sont donc de variance ~1 et de moyenne ~0 : cibles
    orthonormales, condition de la borne total <= rang.
    """
    return {d: np.sqrt(2 * d + 1) * eval_legendre(d, u)
            for d in range(1, max_degree + 1)}


def _enumerate_targets(max_delay: int, max_degree: int,
                       max_active_delays: int) -> list[tuple[tuple[int, int], ...]]:
    """Énumère les multi-index de cibles (délai, degré).

    Une cible = produit ∏_i P̄_{d_i}(u_{t-τ_i}) sur ses délais actifs. Règles
    (Dambre 2012) : délais τ_i distincts dans {0..max_delay} ; degré par délai
    d_i >= 1 ; degré total Σd_i <= max_degree ; nombre de délais simultanément
    actifs <= max_active_delays. Les délais sont pris en combinaisons (non
    ordonnées) mais les degrés en produit ordonné : (τ_a d=1, τ_b d=2) et
    (τ_a d=2, τ_b d=1) sont deux cibles DISTINCTES.

    Choix de conception : énumération EXHAUSTIVE du sous-espace borné plutôt que
    la troncature adaptative « arrêter sous le seuil » de Kubota — les bornes
    explicites (max_delay, max_degree, max_active_delays) de l'API rendent
    l'espace fini et petit, et l'énumération complète est reproductible.
    """
    delays = range(max_delay + 1)
    targets: list[tuple[tuple[int, int], ...]] = []
    for n_active in range(1, max_active_delays + 1):
        for delay_combo in combinations(delays, n_active):
            for degs in product(range(1, max_degree + 1), repeat=n_active):
                if sum(degs) <= max_degree:
                    targets.append(tuple(zip(delay_combo, degs)))
    return targets


def _capacity(y: np.ndarray, X: np.ndarray, M: np.ndarray) -> float:
    """Capacité d'une cible = R^2 de la régression ridge des états X sur y.

    y est centrée (le biais de X absorbe le reste) ; ŷ = X (X^T X + ζI)^{-1} X^T y
    est précalculée via M = (X^T X + ζI)^{-1} X^T. C = 1 - Σ(y-ŷ)^2/Σy^2,
    tronquée à [0, +) (un R^2 négatif = aucune capacité).
    """
    y = y - y.mean()
    denom = float(y @ y)
    if denom <= 1e-12:
        return 0.0
    resid = y - X @ (M @ y)
    c = 1.0 - float(resid @ resid) / denom
    return c if c > 0.0 else 0.0


def information_processing_capacity(states: np.ndarray,
                                    input_series: np.ndarray,
                                    max_delay: int = 20, max_degree: int = 3,
                                    max_active_delays: int = 2,
                                    n_surrogates: int = 100, ridge: float = 1e-6,
                                    rng: np.random.Generator | None = None) -> dict:
    """IPC d'un corps astrophysique (Dambre 2012, robustifiée Kubota 2021).

    Décompose la capacité d'un corps à RETENIR (mémoire, degré 1) et à
    TRANSFORMER non-linéairement (degrés >= 2) le flux d'information d'un driver
    externe, via projection des cibles de Legendre sur la lecture linéaire des
    états. Pipeline (voir methode signature 1 du JSON de recherche) :

      1) entrée uniformisée par rangs : u = 2*F̂(x) - 1 ;
      2) cibles = produits de Legendre normalisés (sqrt(2d+1)·P_d) sur délais
         <= max_delay, degré total <= max_degree, <= max_active_delays délais
         simultanément actifs ;
      3) régression ridge des états sur chaque cible, C[y] = R^2 ;
      4) SEUIL SURROGATE (Kubota) : C recalculée sur n_surrogates versions de la
         cible permutées dans le temps ; seuil = MAX de la distribution nulle ;
         C < seuil => C = 0 (élimine les capacités fortuites sur données finies) ;
      5) agrégation par degré et par délai.

    Paramètres
    ----------
    states : (T, N) états observés du corps (Dst, Kp, AE, ... standardisés ou
        non — la régression est invariante par échelle).
    input_series : (T,) canal de driver externe identifié (Bz, V du vent
        solaire, ...).
    max_delay : délai maximal τ (0 = présent) sondé pour la mémoire/le calcul.
    max_degree : degré total maximal des cibles de Legendre.
    max_active_delays : nombre maximal de délais simultanément actifs par cible.
    n_surrogates : tirages de permutation temporelle pour le seuil de Kubota.
    ridge : régularisation ζ de la régression (Tikhonov).
    rng : générateur numpy (défaut : graine fixe 29).

    Retour (dict)
    -------------
    « memory_capacity » (degré 1), « nonlinear_capacity » (degrés >= 2),
    « total », « per_degree » (dict degré->capacité), « per_delay » (profil
    mémoire C_1(τ), array de longueur max_delay+1), « bound » (= rang de states),
    « nonlinear_ratio » (Σ_{d>=2} C_d / C_1), « bound_respected »,
    « n_targets », « caveat », « claim_ladder ».

    CAVEAT (verdict adversarial) : sur entrée OBSERVÉE non i.i.d., la borne
    total <= bound et l'orthonormalité conjointe des cibles ne tiennent plus
    strictement — cette quantité est une CAPACITÉ DE RÉSERVOIR EFFECTIVE
    conditionnelle au driver choisi, pas l'IPC canonique de Dambre. Seule sa
    comparaison à un nul mort apparié a un contenu falsifiable.
    """
    rng = rng or np.random.default_rng(29)
    states = np.asarray(states, float)
    if states.ndim == 1:
        states = states[:, None]
    u = _rank_uniformize(input_series)
    T = min(len(states), len(u))
    states, u = states[:T], u[:T]
    max_delay = int(max_delay)
    if max_delay < 0:
        raise ValueError("max_delay doit être >= 0.")

    T_eff = T - max_delay
    N = states.shape[1]
    if T_eff <= N + 1:
        raise ValueError(
            f"Trop peu d'échantillons alignés (T_eff={T_eff} <= N+1={N + 1}) : "
            "réduire max_delay ou allonger les séries.")

    # États alignés + colonne de biais ; opérateur ridge précalculé une fois.
    Xs = states[max_delay:]                                   # (T_eff, N)
    X = np.column_stack([Xs, np.ones(T_eff)])                 # + biais
    A_inv = np.linalg.inv(X.T @ X + ridge * np.eye(N + 1))
    M = A_inv @ X.T                                           # (N+1, T_eff)

    legendre = _legendre_table(u, max_degree)
    targets = _enumerate_targets(max_delay, max_degree, max_active_delays)

    per_degree: dict[int, float] = defaultdict(float)
    per_delay = np.zeros(max_delay + 1)
    total = 0.0
    for target in targets:
        y = np.ones(T_eff)
        for delay, deg in target:
            y = y * legendre[deg][max_delay - delay: T - delay]
        c = _capacity(y, X, M)
        # Seuil surrogate de Kubota : permutations temporelles de LA cible.
        null = np.array([_capacity(rng.permutation(y), X, M)
                         for _ in range(int(n_surrogates))])
        threshold = float(null.max()) if null.size else 0.0
        c_thr = c if c >= threshold else 0.0
        degree = sum(d for _, d in target)
        per_degree[degree] += c_thr
        total += c_thr
        if degree == 1:                       # cible mono-délai de degré 1
            (delay, _), = target
            per_delay[delay] = c_thr

    memory = per_degree.get(1, 0.0)
    nonlinear = sum(v for d, v in per_degree.items() if d >= 2)
    bound = float(np.linalg.matrix_rank(Xs))
    if memory > 0.0:
        ratio = nonlinear / memory
    else:
        ratio = float("inf") if nonlinear > 0.0 else 0.0

    ladder = ClaimLadder(
        question_origine="Un corps astrophysique traite-t-il de l'information "
                         "(le substrat est-il constitutif du calcul) ?",
        proxy_mesure="Capacité de réservoir effective : mémoire linéaire (deg 1) "
                     "et calcul non-linéaire (deg >= 2) reconstructibles par "
                     "lecture linéaire des états, seuil surrogate de Kubota.",
        positif_implique="La dynamique du corps porte une capacité de traitement "
                         "riche relativement au driver choisi.",
        positif_n_implique_pas="ne mesure PAS une cognition, ni l'IPC canonique "
                               "(entrée observée non i.i.d.) ; toute dynamique a "
                               "une capacité > 0 (pancomputationnalisme).",
        negatif_implique="capacité compatible avec un filtre linéaire trivial "
                         "après seuillage.",
        puissance_du_test="non calibrée en absolu ; interpréter uniquement en "
                          "excès sur un nul mort apparié (AR/phase aléatoire).",
    )

    return {
        "memory_capacity": float(memory),
        "nonlinear_capacity": float(nonlinear),
        "total": float(total),
        "per_degree": {int(d): float(v) for d, v in sorted(per_degree.items())},
        "per_delay": per_delay,
        "bound": bound,
        "nonlinear_ratio": float(ratio),
        "bound_respected": bool(total <= bound + 1e-9),
        "n_targets": len(targets),
        "caveat": "Capacité de réservoir EFFECTIVE, pas l'IPC canonique : sur "
                  "entrée observée autocorrélée la borne total<=rang et "
                  "l'orthonormalité de Legendre ne tiennent plus strictement. "
                  "N'a de sens qu'en comparaison à un nul mort apparié.",
        "claim_ladder": ladder.to_dict(),
    }


def memory_capacity(states: np.ndarray, input_series: np.ndarray,
                    max_delay: int = 20, **kw) -> dict:
    """Capacité mémoire (Dambre degré 1) : profil C_1(τ) et total.

    Cas restreint de `information_processing_capacity` à max_degree=1,
    max_active_delays=1 : chaque cible reconstruit u_{t-τ} par lecture linéaire.
    Le profil C_1(τ) décroît quand la mémoire évanescente du corps s'épuise ; la
    capacité mémoire totale est bornée par le rang des états (borne de Jaeger,
    stricte pour entrée i.i.d. seulement — cf. caveat de l'en-tête).

    Retour (dict) : « memory_profile » (C_1(τ), longueur max_delay+1),
    « delays », « total », « bound », « caveat », « claim_ladder ».
    """
    kw.pop("max_degree", None)
    kw.pop("max_active_delays", None)
    res = information_processing_capacity(
        states, input_series, max_delay=max_delay,
        max_degree=1, max_active_delays=1, **kw)
    return {
        "memory_profile": res["per_delay"],
        "delays": np.arange(max_delay + 1),
        "total": res["memory_capacity"],
        "bound": res["bound"],
        "caveat": res["caveat"],
        "claim_ladder": res["claim_ladder"],
    }


# ===========================================================================
# Signature 2 — Computation morphologique MC_W (Zahedi & Ay 2013)
# ===========================================================================

def _as_body(a: np.ndarray, name: str) -> np.ndarray:
    """Force une série en matrice (T, k) float."""
    arr = np.asarray(a, float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} doit être 1D ou 2D, reçu ndim={arr.ndim}.")
    if arr.shape[0] < 8:
        raise ValueError(f"{name} trop court ({arr.shape[0]} < 8).")
    return arr


def _fit_var(W: np.ndarray, order: int):
    """Ajuste un VAR(order) linéaire multivarié à W par moindres carrés.

    Retourne (B, Sigma) : B (k*order+1, k) empile les matrices de coefficients
    des `order` retards puis l'intercept ; Sigma (k, k) est la covariance des
    résidus. C'est le « corps mort » de même autocorrélation que W (contrôle
    inertie de la réponse à Müller-Hoffmann).
    """
    T, k = W.shape
    rows = T - order
    Xd = np.empty((rows, k * order + 1))
    for j in range(1, order + 1):            # retard j -> bloc [(j-1)k, jk)
        Xd[:, (j - 1) * k: j * k] = W[order - j: T - j]
    Xd[:, -1] = 1.0
    Y = W[order:]
    B, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    resid = Y - Xd @ B
    Sigma = np.atleast_2d(np.cov(resid, rowvar=False))
    return B, Sigma


def _simulate_var(B: np.ndarray, Sigma: np.ndarray, order: int,
                  seed_W: np.ndarray, T_out: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Simule le corps mort AR : mêmes coefficients, innovations gaussiennes.

    Amorcé sur les `order` premières valeurs réelles de W puis propagé avec des
    innovations ~ N(0, Sigma). Le corps mort est généré INDÉPENDAMMENT du driver
    A : conditionner MC_W sur un A décorrélé revient à ne pas conditionner, si
    bien que MC_W du nul mesure l'auto-prédiction linéaire pure du corps.
    """
    k = seed_W.shape[1]
    innov = rng.multivariate_normal(np.zeros(k), Sigma, size=T_out)
    out = np.zeros((T_out, k))
    out[:order] = seed_W[:order]
    for t in range(order, T_out):
        r = np.empty(k * order + 1)
        for j in range(1, order + 1):
            r[(j - 1) * k: j * k] = out[t - j]
        r[-1] = 1.0
        out[t] = r @ B + innov[t]
    return out


def morphological_computation(body: np.ndarray, driver: np.ndarray,
                              lag: int = 1, n_surrogates: int = 200,
                              rng: np.random.Generator | None = None) -> dict:
    """Computation morphologique de Zahedi & Ay (2013) avec contrôle inertie.

    Sur la boucle sensorimotrice (driver A_t, corps W_t, futur W'_t = W_{t+lag}) :

      MC_W = I(W ; W' | A)   part du futur du corps expliquée par le corps
                             au-delà du driver (contribution de la morphologie) ;
      MC_A = I(A ; W' | W)   contribution du driver.

    Estimateur gaussien `_conditional_mi` RÉUTILISÉ de aion.metrics.anticipation.

    Deux nuls appariés (verdict adversarial « contesté » : MC_W brute capte de
    l'inertie — Müller-Hoffmann 2017, Ghazi-Zahedi & Ay 2015) :

      * significativité — surrogates IAAFT de CHAQUE canal du driver (conservent
        son autocorrélation, détruisent son couplage dirigé) : z-score et PTE ;
      * CONTRÔLE INERTIE (obligatoire) — MC_W recalculée sur un corps « mort »
        AR linéaire multivarié de même autocorrélation que W. Seul l'EXCÈS de
        MC_W sur ce nul est rapporté comme candidat computation. Mécanisme : un
        relais passif W = A a MC_W ~ 0 (conditionner sur A l'efface) mais un nul
        AR de MC_W > 0 -> excès NÉGATIF ; un corps à mémoire interne masquée par
        le driver a MC_W élevée révélée par le conditionnement -> excès POSITIF.

    Paramètres
    ----------
    body : (T, kw) état du corps W (indices géomagnétiques, ...).
    driver : (T, ka) action/driver A (vent solaire, ...).
    lag : décalage de W' = W_{t+lag}.
    n_surrogates : tirages pour les deux nuls (IAAFT et AR).
    rng : générateur numpy (défaut : graine fixe 23).

    Retour (dict) : « mc_w », « mc_a », « mc_w_normalized » (MC_W / I(W;W')),
    « i_w_wprime », « z_score », « pte », « null_iaaft_mean/std »,
    « ar_null_mean/std », « excess_over_ar », « excess_is_positive », « lag »,
    « caveat », « claim_ladder ».
    """
    rng = rng or np.random.default_rng(23)
    if int(lag) < 1:
        raise ValueError("lag doit être >= 1.")
    lag = int(lag)
    W_full = _as_body(body, "body")
    A_full = _as_body(driver, "driver")
    T = min(len(W_full), len(A_full))
    if T - lag < 8:
        raise ValueError("Séries trop courtes pour ce lag.")
    W_full, A_full = W_full[:T], A_full[:T]

    W = W_full[:T - lag]
    Wp = W_full[lag:T]
    A = A_full[:T - lag]

    mc_w = _conditional_mi(Wp, W, A)          # I(W ; W' | A)
    mc_a = _conditional_mi(Wp, A, W)          # I(A ; W' | W)
    i_ww = mutual_information(W, Wp)          # pour la normalisation

    # Nul 1 : surrogates IAAFT du driver (significativité directionnelle).
    ka = A_full.shape[1]
    null_iaaft = np.empty(int(n_surrogates))
    for i in range(int(n_surrogates)):
        A_surr = np.column_stack(
            [iaaft(A_full[:, c], rng=rng) for c in range(ka)])[:T - lag]
        null_iaaft[i] = _conditional_mi(Wp, W, A_surr)
    mu_i, sd_i = float(null_iaaft.mean()), max(float(null_iaaft.std()), 1e-12)
    z_score = (mc_w - mu_i) / sd_i
    p_val = pte(mc_w, null_iaaft, tail="greater")

    # Nul 2 : corps mort AR de même autocorrélation (contrôle inertie).
    order = max(2, lag + 1)
    B, Sigma = _fit_var(W_full, order)
    null_ar = np.empty(int(n_surrogates))
    for i in range(int(n_surrogates)):
        W_ar = _simulate_var(B, Sigma, order, W_full, T, rng)
        if not np.all(np.isfinite(W_ar)):     # VAR instable : tirage écarté
            null_ar[i] = np.nan
            continue
        null_ar[i] = _conditional_mi(W_ar[lag:T], W_ar[:T - lag], A)
    ar_mean = float(np.nanmean(null_ar))
    ar_std = float(np.nanstd(null_ar))
    excess = mc_w - ar_mean

    ladder = ClaimLadder(
        question_origine="La morphologie du corps est-elle constitutive de son "
                         "propre traitement (computation morphologique) ?",
        proxy_mesure="MC_W = I(W;W'|A) et son EXCÈS sur un corps mort AR de même "
                     "autocorrélation (contrôle inertie).",
        positif_implique="le corps contribue à sa dynamique future au-delà du "
                         "driver ET au-delà d'une inertie linéaire appariée.",
        positif_n_implique_pas="ne mesure PAS une cognition ; MC_W brute peut "
                               "capter de l'inertie physique (verdict contesté) "
                               "— seul l'excès sur le nul AR est un candidat.",
        negatif_implique="corps compatible avec un substrat passif / une inertie "
                         "linéaire (excès <= 0).",
        puissance_du_test="calibrable par injection ; z-score vs IAAFT du driver "
                          "et excès vs nul AR rapportés conjointement.",
    )

    return {
        "mc_w": float(mc_w),
        "mc_a": float(mc_a),
        "mc_w_normalized": float(mc_w / i_ww) if i_ww > 1e-12 else float("nan"),
        "i_w_wprime": float(i_ww),
        "z_score": float(z_score),
        "pte": float(p_val),
        "null_iaaft_mean": mu_i,
        "null_iaaft_std": sd_i,
        "ar_null_mean": ar_mean,
        "ar_null_std": ar_std,
        "excess_over_ar": float(excess),
        "excess_is_positive": bool(excess > 0.0),
        "lag": lag,
        "caveat": "MC_W brute peut refléter de l'inertie physique (Müller-"
                  "Hoffmann 2017) : n'interpréter comme candidat computation que "
                  "l'EXCÈS positif sur le nul AR apparié, et jamais comme une "
                  "cognition.",
        "claim_ladder": ladder.to_dict(),
    }


# ===========================================================================
# Information morphologie <-> environnement (contrôle positif Dressler 1980)
# ===========================================================================

def morphology_environment_information(morphology: np.ndarray,
                                       environment: np.ndarray,
                                       n_surrogates: int = 200,
                                       rng: np.random.Generator | None = None) -> dict:
    """IM gaussienne morphologie <-> environnement + nul par permutation.

    Réutilise `aion.metrics.integration.mutual_information` (IM gaussienne entre
    blocs) pour tester si un vecteur morphologique porte de l'information sur son
    environnement. Le nul détruit l'appariement par PERMUTATION aléatoire des
    lignes de l'environnement (chaque morphologie reçoit un environnement au
    hasard) : z-score et PTE conservatrice.

    Application documentée : Galaxy Zoo (p_spiral, p_elliptical, concentration,
    Sérsic n, ...) x densité locale Sigma_5 — la relation morphologie-densité de
    Dressler (1980) est un CONTRÔLE POSITIF connu (l'IM doit être significative).
    Garde-fou : une IM significative reflète une corrélation morphologie-
    environnement ; distinguer pré-processing gravitationnel « mort » d'un
    encodage réellement anticipatif exige un nul de simulation (TNG) et le
    contrôle de la masse — hors périmètre de cette mesure de premier crible.

    Paramètres
    ----------
    morphology : (n, km) vecteurs morphologiques (une ligne par objet).
    environment : (n, ke) descripteurs d'environnement (mêmes objets).
    n_surrogates : nombre de permutations pour la distribution nulle.
    rng : générateur numpy (défaut : graine fixe 31).

    Retour (dict) : « mutual_information », « null_mean », « null_std »,
    « z_score », « pte », « n_samples », « caveat », « claim_ladder ».
    """
    rng = rng or np.random.default_rng(31)
    M = _as_body(morphology, "morphology")
    E = _as_body(environment, "environment")
    n = min(len(M), len(E))
    M, E = M[:n], E[:n]

    mi = mutual_information(M, E)
    null = np.array([mutual_information(M, E[rng.permutation(n)])
                     for _ in range(int(n_surrogates))])
    mu, sd = float(null.mean()), max(float(null.std()), 1e-12)
    z = (mi - mu) / sd

    ladder = ClaimLadder(
        question_origine="La morphologie encode-t-elle de l'information sur son "
                         "environnement (corps informatif, non substrat passif) ?",
        proxy_mesure="IM gaussienne I(Morphologie ; Environnement), nul par "
                     "permutation de l'appariement.",
        positif_implique="la morphologie et l'environnement partagent de "
                         "l'information (relation morphologie-densité).",
        positif_n_implique_pas="ne distingue PAS un encodage anticipatif d'un "
                               "pré-processing gravitationnel « mort » ; n'implique "
                               "aucune cognition. Exige un nul TNG + contrôle masse.",
        negatif_implique="morphologie et environnement informationnellement "
                         "indépendants au niveau gaussien.",
        puissance_du_test="non calibrée ; z-score et PTE relatifs au nul de "
                          "permutation.",
    )

    return {
        "mutual_information": float(mi),
        "null_mean": mu,
        "null_std": sd,
        "z_score": float(z),
        "pte": float(pte(mi, null, tail="greater")),
        "n_samples": int(n),
        "caveat": "IM gaussienne de premier crible : une valeur significative "
                  "capte la relation morphologie-densité (Dressler 1980), pas un "
                  "encodage anticipatif ni une cognition.",
        "claim_ladder": ladder.to_dict(),
    }
