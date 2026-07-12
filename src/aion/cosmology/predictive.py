"""aion.cosmology.predictive — L'univers prédit-il ce qu'il génère ?

Question d'origine : l'évolution cosmique contient-elle un ingrédient
« prédictif/génératif » — mémoire, inférence, apprentissage — au-delà de la
dynamique gravitationnelle ΛCDM ? Cadres motivants : principe d'énergie
libre (Friston 2010), univers auto-apprenant (Vanchurin 2020, Entropy 22 ;
« The Autodidactic Universe », Alexander, Cunningham, Lanier, Smolin et al.
2021, arXiv:2104.03902), théorie de l'assemblage (Sharma, Czégel, Lachmann,
Kempes, Walker, Cronin 2023, Nature 622), capacité de calcul de l'univers
(Lloyd 2002, PRL 88).

Opérationnalisation en cinq proxys, du plus au moins falsifiable :

  1. `bayesian_retro_predictive` — renforce le test rétro-prédictif existant
     (`aion.metrics.anticipation.retro_predictive_test`) par une évidence
     BIC (approximation de Laplace sur les moindres carrés, Schwarz 1978 ;
     échelle de Kass & Raftery 1995 : ΔBIC > 10 requis pour « fort ») et une
     validation croisée leave-one-epoch-out.
  2. `nonmarkov_memory_test` — noyau mémoire AR(p) contre dynamique
     markovienne AR(1), tranché par BIC. Un noyau mémoire dans la croissance
     des structures est de la PHYSIQUE MANQUANTE avant d'être de
     l'« apprentissage » (niveau 1 du protocole AION).
  3. `markov_boundary_test` — écrantage conditionnel I(interne ; externe |
     frontière) ≈ 0, la précondition de couverture de Markov du principe
     d'énergie libre (FEP). Caveat : Aguilera, Millidge, Tschantz & Buckley
     (2021, Phys. Life Rev. 40) et Biehl, Pollock & Kanai (2021, Entropy 23)
     montrent que les conditions du FEP ne tiennent que sur un espace de
     paramètres étroit — une vraie frontière de Markov devrait être RARE.
  4. `prediction_thermodynamics` — Still, Sivak, Bell & Crooks (2012, PRL
     109, 120604) : l'information non prédictive I_mem − I_pred retenue par
     un système piloté est proportionnelle à la dissipation ÉVITABLE.
     C'est l'opérationnalisation physique la plus discriminante du thème :
     elle transforme « le système prédit » en mesure d'efficacité dissipative.
  5. `assembly_proxy` — proxy d'indice d'assemblage par compression.
     Verdict adversarial CONTESTÉ : en pratique l'indice se réduit à
     l'entropie de Shannon / compression LZ (Ozelim, Abrahão, Zenil et coll.
     2024, arXiv:2408.15108 ; PLOS Complex Systems) — mode exploratoire
     UNIQUEMENT, jamais une détection.

Ce que ce module NE mesure PAS : ni « apprentissage », ni « inférence », ni
intentionnalité cosmique. Chaque fonction rapporte une structure statistique
(mémoire, écrantage, efficacité prédictive) relative à un modèle nul
EXPLICITE, jamais « compatible avec l'hypothèse ». Le nul décisif est
toujours une simulation purement gravitationnelle (Quijote/IllustrisTNG) :
si le terme mémoire « gagne » aussi sur les mocks, c'est de la dynamique
ordinaire. État de l'art 2026 : aucune signature observationnelle
d'apprentissage cosmique n'a été validée ; la recherche directe d'une
mémoire cosmologique dissipative (BAO BOSS/DESI + Pantheon+) est un
résultat NUL (amplitude < 0,05 à 95 % CL, ΔBIC favorisant ΛCDM).
"""
from __future__ import annotations

import zlib

import numpy as np

from ..metrics.anticipation import _conditional_mi, retro_predictive_test
from ..metrics.integration import mutual_information
from ..stats import ClaimLadder

#: Seuil de Kass & Raftery (1995) : ΔBIC > 10 = évidence « très forte ».
DELTA_BIC_STRONG = 10.0


# ---------------------------------------------------------------------------
# Utilitaires : BIC de Laplace, AR(1), mise en forme des blocs
# ---------------------------------------------------------------------------

def _bic_least_squares(rss: float, n: int, k: int) -> float:
    """BIC par approximation de Laplace sur les moindres carrés gaussiens.

    Pour un modèle gaussien à k paramètres ajusté par moindres carrés sur n
    points, l'approximation de Laplace de l'évidence marginale autour du
    maximum de vraisemblance donne −2 ln Z ≈ BIC = k·ln(n) − 2·ln(L̂)
    (Schwarz 1978), avec ln(L̂) = −n/2·[ln(2π·σ̂²) + 1] et σ̂² = RSS/n.
    Comparer deux BIC exige le MÊME n — les fonctions de ce module alignent
    systématiquement les échantillons effectifs des modèles comparés.
    """
    n = int(n)
    if n < 2:
        raise ValueError("BIC indéfini pour n < 2 points.")
    sigma2 = max(float(rss) / n, 1e-300)   # garde-fou ajustement parfait
    loglik = -0.5 * n * (np.log(2.0 * np.pi * sigma2) + 1.0)
    return float(k * np.log(n) - 2.0 * loglik)


def _ar1_coefficient(resid: np.ndarray) -> float:
    """Coefficient AR(1) des résidus par moindres carrés conditionnels."""
    r = np.asarray(resid, dtype=float).ravel()
    if r.size < 3:
        return 0.0
    denom = float(np.dot(r[:-1], r[:-1]))
    if denom <= 1e-300:
        return 0.0
    rho = float(np.dot(r[:-1], r[1:]) / denom)
    return float(np.clip(rho, -0.999, 0.999))


def _as_block(a: np.ndarray, name: str) -> np.ndarray:
    """Met une série (T,) ou un bloc (T, k) au format 2D (T, k)."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 8:
        raise ValueError(f"{name} doit être (T,) ou (T, k) avec T >= 8.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contient des valeurs non finies.")
    return arr


# ---------------------------------------------------------------------------
# 1. Test rétro-prédictif renforcé : évidence BIC + leave-one-epoch-out
# ---------------------------------------------------------------------------

def bayesian_retro_predictive(epochs_z: np.ndarray, signatures: np.ndarray,
                              z_split: float = 1.0,
                              max_degree: int = 3) -> dict:
    """Évidence bayésienne pour un terme mémoire dans une signature(z).

    Renforce `aion.metrics.anticipation.retro_predictive_test` (réutilisé
    tel quel pour le volet hold-out) sur trois points exigés par la
    recherche adversariale :

      1. ÉVIDENCE — BIC par approximation de Laplace sur les moindres
         carrés : modèle « physique » M0 (polynôme en x = ln(1+z), degré
         choisi par BIC parmi 1..max_degree) contre modèle « augmenté » M1
         (M0 + processus AR(1) sur les résidus en ordre temporel). Les deux
         BIC partagent le même n. ΔBIC = BIC_physique − BIC_augmenté ;
         ΔBIC > 10 requis pour « fort » (Kass & Raftery 1995).
      2. GÉNÉRALISATION — validation croisée leave-one-epoch-out : chaque
         époque est retirée, les deux modèles réajustés, l'époque prédite ;
         la mémoire AR n'est créditée que de ce qu'elle prédit HORS
         échantillon (le sur-ajustement ne survit pas au LOO).
      3. HOLD-OUT rétro-prédictif — l'appel historique calibré sur z >
         z_split, prédisant z <= z_split (None si trop peu d'époques).

    Un ΔBIC élevé sur les DONNÉES seules ne signifie rien : la même
    statistique doit être calculée sur des mocks purement gravitationnels
    (Quijote/TNG). Si le terme mémoire gagne aussi sur les mocks, c'est de
    la dynamique ordinaire, pas de l'« apprentissage ».

    Paramètres
    ----------
    epochs_z : (n,) redshifts des époques (n >= 8, ordre quelconque).
    signatures : (n,) signature mesurée à chaque époque (D2, sigma8, ...).
    z_split : séparation train/test du volet hold-out historique.
    max_degree : degré polynomial maximal exploré pour le modèle physique.

    Retour (dict) : « bic_physical », « bic_augmented », « delta_bic »,
    « loo_mse_physical », « loo_mse_augmented », « interpretation », plus
    « polynomial_degree », « ar_coefficient », « n_epochs », « holdout »
    (sortie de retro_predictive_test ou None), « loo_wins_augmented »,
    « claim_ladder ».
    """
    z = np.asarray(epochs_z, dtype=float).ravel()
    sig = np.asarray(signatures, dtype=float).ravel()
    if z.size != sig.size:
        raise ValueError("epochs_z et signatures doivent avoir la même taille.")
    n = z.size
    if n < 8:
        raise ValueError("Au moins 8 époques sont requises (K >= 8).")
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(sig))):
        raise ValueError("epochs_z et signatures doivent être finis.")

    order = np.argsort(-z)                  # du plus ancien au plus récent
    z_t, sig_t = z[order], sig[order]
    x = np.log1p(z_t)

    # --- modèle physique M0 : degré polynomial choisi par BIC -------------
    best = None
    for deg in range(1, min(int(max_degree), n - 4) + 1):
        coef = np.polyfit(x, sig_t, deg=deg)
        rss = float(np.sum((sig_t - np.polyval(coef, x)) ** 2))
        bic = _bic_least_squares(rss, n, k=deg + 2)   # coeffs + sigma
        if best is None or bic < best[0]:
            best = (bic, deg, coef)
    bic_physical, deg, coef = best
    resid = sig_t - np.polyval(coef, x)

    # --- modèle augmenté M1 : M0 + AR(1) sur les résidus -------------------
    rho = _ar1_coefficient(resid)
    innov = resid[1:] - rho * resid[:-1]
    rss_aug = float(resid[0] ** 2 + np.sum(innov ** 2))   # même n que M0
    bic_augmented = _bic_least_squares(rss_aug, n, k=deg + 3)
    delta_bic = float(bic_physical - bic_augmented)

    # --- validation croisée leave-one-epoch-out ---------------------------
    loo_p = np.empty(n)
    loo_a = np.empty(n)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        coef_i = np.polyfit(x[keep], sig_t[keep], deg=deg)
        pred = float(np.polyval(coef_i, x[i]))
        loo_p[i] = (sig_t[i] - pred) ** 2
        # rho du pli sur les paires lag-1 CONTIGUËS n'impliquant pas l'époque
        # i : retirer i du tableau de résidus collerait i-1 et i+1 comme faux
        # voisins temporels (paire artificielle séparée de 2 pas en réalité)
        r_i = sig_t - np.polyval(coef_i, x)
        pair_ok = np.ones(n - 1, dtype=bool)     # paire t = (r[t], r[t+1])
        pair_ok[max(i - 1, 0):min(i + 1, n - 1)] = False
        prev, nxt = r_i[:-1][pair_ok], r_i[1:][pair_ok]
        denom = float(np.dot(prev, prev))
        if prev.size < 2 or denom <= 1e-300:
            rho_i = 0.0
        else:
            rho_i = float(np.clip(np.dot(prev, nxt) / denom, -0.999, 0.999))
        if i == 0:                          # pas de passé : repli physique
            pred_aug = pred
        else:
            r_prev = float(sig_t[i - 1] - np.polyval(coef_i, x[i - 1]))
            pred_aug = pred + rho_i * r_prev
        loo_a[i] = (sig_t[i] - pred_aug) ** 2
    loo_mse_physical = float(loo_p.mean())
    loo_mse_augmented = float(loo_a.mean())

    # --- volet hold-out historique (réutilisation, pas duplication) -------
    try:
        holdout = retro_predictive_test(z, sig, z_split=z_split)
    except ValueError:
        holdout = None

    if delta_bic > DELTA_BIC_STRONG:
        interpretation = (
            "Évidence FORTE (ΔBIC > 10) pour le modèle augmenté (mémoire) — "
            "ne vaut rien sans la même statistique sur mocks N-corps "
            "(Quijote/TNG) et réplication multi-catalogues.")
    elif delta_bic > 6.0:
        interpretation = ("Évidence substantielle mais sous le seuil « fort » "
                          "(6 < ΔBIC <= 10) : exploratoire seulement.")
    elif delta_bic > 2.0:
        interpretation = ("Évidence faible (2 < ΔBIC <= 6) : "
                          "indiscernable d'une fluctuation.")
    else:
        interpretation = ("Pas d'évidence pour un terme mémoire : le modèle "
                          "physique suffit (ΔBIC <= 2).")

    ladder = ClaimLadder(
        question_origine="L'évolution cosmique contient-elle un terme "
                         "mémoire/apprentissage au-delà de la dynamique ?",
        proxy_mesure="ΔBIC (Laplace/moindres carrés) et MSE leave-one-epoch-"
                     "out entre tendance polynomiale et tendance + AR(1) sur "
                     "une signature(z).",
        positif_implique="Une corrélation temporelle résiduelle que le "
                         "modèle physique choisi n'explique pas — de la "
                         "physique manquante, à confronter aux mocks N-corps.",
        positif_n_implique_pas="Ne démontre NI apprentissage NI inférence "
                               "cosmique : un noyau mémoire gravitationnel "
                               "ordinaire produit le même signal.",
        negatif_implique="Aucun terme mémoire détectable à cette puissance "
                         "dans cette signature et ce binning en z.",
        puissance_du_test="À calibrer par injection via inject_memory_term "
                          "+ aion.stats.detection_efficiency.",
    )

    return {"bic_physical": float(bic_physical),
            "bic_augmented": float(bic_augmented),
            "delta_bic": delta_bic,
            "loo_mse_physical": loo_mse_physical,
            "loo_mse_augmented": loo_mse_augmented,
            "interpretation": interpretation,
            "polynomial_degree": int(deg),
            "ar_coefficient": float(rho),
            "n_epochs": int(n),
            "holdout": holdout,
            "loo_wins_augmented": bool(loo_mse_augmented < loo_mse_physical),
            "claim_ladder": ladder.to_dict()}


def inject_memory_term(epochs_z: np.ndarray, signatures: np.ndarray,
                       rho: float = 0.85, amplitude: float = 1.0,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """Injecte un terme mémoire AR(1) synthétique dans une signature(z).

    Contrôle positif et calibration de puissance (règle d'injection AION) :
    ajoute, en ordre temporel (z décroissant), un processus AR(1) de
    coefficient `rho` et d'écart-type stationnaire `amplitude`, puis rend la
    série dans l'ordre d'entrée. Utiliser avec `bayesian_retro_predictive`
    et `aion.stats.detection_efficiency` pour publier la force minimale
    détectable — sans cette courbe, un résultat nul est ininterprétable.
    """
    rng = rng or np.random.default_rng(2027)
    z = np.asarray(epochs_z, dtype=float).ravel()
    sig = np.array(signatures, dtype=float).ravel()
    if z.size != sig.size:
        raise ValueError("epochs_z et signatures doivent avoir la même taille.")
    if not (-1.0 < rho < 1.0):
        raise ValueError("rho doit être dans (-1, 1).")
    order = np.argsort(-z)
    n = z.size
    ar = np.zeros(n)
    innov_std = abs(amplitude) * np.sqrt(max(1.0 - rho ** 2, 1e-12))
    eps = rng.normal(scale=max(innov_std, 1e-300), size=n)
    ar[0] = rng.normal(scale=max(abs(amplitude), 1e-300))
    for t in range(1, n):
        ar[t] = rho * ar[t - 1] + eps[t]
    out = sig.copy()
    out[order] = sig[order] + ar
    return out


# ---------------------------------------------------------------------------
# 2. Mémoire non markovienne : AR(1) contre noyau mémoire AR(p)
# ---------------------------------------------------------------------------

def nonmarkov_memory_test(series: np.ndarray, max_lag: int = 5) -> dict:
    """Dynamique markovienne AR(1) contre noyau mémoire AR(max_lag), par BIC.

    Si l'évolution d'une grandeur (résidus de croissance des structures,
    f·sigma8(z) − ΛCDM, ...) n'est PAS markovienne, un modèle à noyau
    mémoire AR(p) doit battre l'AR(1) après pénalisation bayésienne. Les
    deux modèles sont ajustés par moindres carrés conditionnels sur le MÊME
    échantillon effectif (les max_lag premiers points sont écartés pour les
    deux), ce qui rend les BIC directement comparables.

    Garde-fou interprétatif : un noyau mémoire dans la croissance des
    structures est de la PHYSIQUE MANQUANTE avant d'être de
    l'« apprentissage » (niveau 1 du protocole AION). Le verdict décisif
    vient de la comparaison aux simulations ΛCDM exactes (Quijote) : la
    contrainte 2026 sur la mémoire cosmologique dissipative est un résultat
    nul (ΔBIC = +9,9 en faveur de ΛCDM).

    Paramètres
    ----------
    series : (T,) série en ordre temporel (T > max_lag + 10).
    max_lag : profondeur du noyau mémoire testé (p de l'AR(p)).

    Retour (dict) : « bic_markov », « bic_memory », « delta_bic » (> 0 ⇒
    mémoire favorisée), « memory_favored », « ar1_coefficient »,
    « memory_kernel » (coefficients AR(p)), « n_effective », « max_lag »,
    « interpretation », « claim_ladder ».
    """
    x = np.asarray(series, dtype=float).ravel()
    max_lag = int(max_lag)
    if max_lag < 2:
        raise ValueError("max_lag doit être >= 2 (sinon rien à comparer).")
    if x.size <= max_lag + 10:
        raise ValueError("Série trop courte : il faut T > max_lag + 10.")
    if not np.all(np.isfinite(x)):
        raise ValueError("series contient des valeurs non finies.")
    x = x - x.mean()

    T = x.size
    y = x[max_lag:]
    n_eff = y.size
    design = np.column_stack([x[max_lag - l: T - l] for l in
                              range(1, max_lag + 1)])

    # AR(1) markovien : première colonne seulement — même y, même n_eff
    beta1, *_ = np.linalg.lstsq(design[:, :1], y, rcond=None)
    rss_markov = float(np.sum((y - design[:, :1] @ beta1) ** 2))
    bic_markov = _bic_least_squares(rss_markov, n_eff, k=2)

    # AR(max_lag) à noyau mémoire
    beta_p, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss_memory = float(np.sum((y - design @ beta_p) ** 2))
    bic_memory = _bic_least_squares(rss_memory, n_eff, k=max_lag + 1)

    delta_bic = float(bic_markov - bic_memory)
    favored = bool(delta_bic > 0.0)
    if delta_bic > DELTA_BIC_STRONG:
        interpretation = ("Noyau mémoire FORTEMENT favorisé (ΔBIC > 10) : "
                          "physique manquante avant d'être « apprentissage » "
                          "— comparer à la dispersion des mocks ΛCDM.")
    elif favored:
        interpretation = "Mémoire faiblement favorisée (0 < ΔBIC <= 10)."
    else:
        interpretation = ("La dynamique markovienne AR(1) suffit : "
                          "pas de noyau mémoire détectable.")

    ladder = ClaimLadder(
        question_origine="La croissance des structures contient-elle un "
                         "noyau mémoire non markovien (univers « apprenant ») ?",
        proxy_mesure="ΔBIC entre AR(1) et AR(p) ajustés par moindres carrés "
                     "conditionnels sur le même échantillon effectif.",
        positif_implique="Une dépendance au passé au-delà du dernier état — "
                         "équation effective non locale en temps.",
        positif_n_implique_pas="N'implique PAS un univers qui apprend : "
                               "toute physique à variables cachées ou "
                               "coarse-graining produit de la mémoire "
                               "effective (formalisme de Mori-Zwanzig).",
        negatif_implique="Pas de mémoire au-delà de l'AR(1) à cette "
                         "profondeur de lag et cette longueur de série.",
        puissance_du_test="Croît avec T ; à calibrer par injection d'AR(p) "
                          "synthétiques de coefficients croissants.",
    )

    return {"bic_markov": float(bic_markov),
            "bic_memory": float(bic_memory),
            "delta_bic": delta_bic,
            "memory_favored": favored,
            "ar1_coefficient": float(beta1[0]),
            "memory_kernel": beta_p.astype(float),
            "n_effective": int(n_eff),
            "max_lag": max_lag,
            "interpretation": interpretation,
            "claim_ladder": ladder.to_dict()}


# ---------------------------------------------------------------------------
# 3. Frontière de Markov : écrantage conditionnel
# ---------------------------------------------------------------------------

def markov_boundary_test(internal: np.ndarray, boundary: np.ndarray,
                         external: np.ndarray, lag: int = 1) -> dict:
    """Écrantage conditionnel I(interne ; externe | frontière), gaussien.

    Le principe d'énergie libre (Friston) suppose qu'un système « qui infère
    son monde » possède une couverture de Markov : ses états internes sont
    conditionnellement indépendants de l'environnement externe étant donné
    la frontière. Test direct : la CMI gaussienne I(interne_t ; externe_t |
    frontière_t) — réutilise `aion.metrics.anticipation._conditional_mi` —
    et sa version décalée I(interne_{t+lag} ; externe_t | frontière_t).
    Une CMI ≈ 0 alors que l'IM inconditionnelle I(interne ; externe) > 0
    signale que la frontière écrante (structure de couverture de Markov).

    Garde-fous : (1) l'écrantage est une propriété STATISTIQUE — il
    n'implique aucune « inférence active » du système ; (2) Aguilera et al.
    2021 et Biehl et al. 2021 montrent que les conditions du FEP ne
    tiennent que sur un espace de paramètres étroit hors équilibre : une
    vraie frontière de Markov devrait être RARE, et sa fréquence est la
    quantité à rapporter ; (3) le verdict exige la comparaison au même test
    sur galaxies de simulation (TNG) — un écrantage égal à celui de la
    gravité pure n'est que de la gravité.

    Paramètres
    ----------
    internal, boundary, external : (T,) ou (T, k) blocs de variables
        alignés temporellement (interne / frontière-halo / grande échelle).
    lag : décalage temporel de la version retardée (externe au temps t,
        interne au temps t + lag, frontière au temps t).

    Retour (dict) : « cmi_instantaneous », « cmi_lagged »,
    « mi_unconditional », « mi_unconditional_lagged »,
    « screening_fraction » (1 − CMI/IM, dans [0, 1], NaN si IM ≈ 0),
    « lag », « n_samples », « interpretation », « claim_ladder ».
    """
    iv = _as_block(internal, "internal")
    bv = _as_block(boundary, "boundary")
    ev = _as_block(external, "external")
    T = min(iv.shape[0], bv.shape[0], ev.shape[0])
    iv, bv, ev = iv[:T], bv[:T], ev[:T]
    lag = int(lag)
    if not (0 < lag < T - 4):
        raise ValueError("lag doit être dans [1, T - 5].")

    cmi_now = max(0.0, float(_conditional_mi(iv, ev, bv)))
    mi_now = max(0.0, float(mutual_information(iv, ev)))
    cmi_lag = max(0.0, float(_conditional_mi(iv[lag:], ev[:-lag], bv[:-lag])))
    mi_lag = max(0.0, float(mutual_information(iv[lag:], ev[:-lag])))

    screening = float("nan")
    if mi_now > 1e-10:
        screening = float(np.clip(1.0 - cmi_now / mi_now, 0.0, 1.0))

    if mi_now <= 1e-10:
        interpretation = ("IM inconditionnelle ≈ 0 : interne et externe sont "
                          "déjà indépendants, l'écrantage est indécidable.")
    elif np.isfinite(screening) and screening > 0.9:
        interpretation = ("La frontière écrante (CMI ≈ 0, IM > 0) : structure "
                          "de couverture de Markov — propriété statistique, "
                          "PAS une preuve d'inférence ; comparer aux mocks.")
    else:
        interpretation = ("Écrantage incomplet : l'interne et l'externe "
                          "partagent de l'information NON médiée par la "
                          "frontière — pas de couverture de Markov ici.")

    ladder = ClaimLadder(
        question_origine="Les structures cosmiques forment-elles des "
                         "frontières de Markov (précondition du FEP) ?",
        proxy_mesure="CMI gaussienne I(interne ; externe | frontière), "
                     "instantanée et décalée, contre l'IM inconditionnelle.",
        positif_implique="La frontière médie statistiquement l'échange "
                         "interne/externe à cet instant et ce lag.",
        positif_n_implique_pas="N'implique PAS d'inférence active ni de "
                               "« vie » : une chaîne causale passive X→B→Y "
                               "écrante exactement de la même façon ; "
                               "l'advection peut violer l'écran (lecture "
                               "FEP des frontières astrophysiques contestée).",
        negatif_implique="Pas de structure de couverture de Markov pour "
                         "CETTE partition de variables — conforme à la "
                         "rareté prédite par Aguilera et al. 2021.",
        puissance_du_test="Dépend de T et de la dimension des blocs ; "
                          "estimateur gaussien biaisé positivement à T fini.",
    )

    return {"cmi_instantaneous": cmi_now,
            "cmi_lagged": cmi_lag,
            "mi_unconditional": mi_now,
            "mi_unconditional_lagged": mi_lag,
            "screening_fraction": screening,
            "lag": lag,
            "n_samples": int(T),
            "interpretation": interpretation,
            "claim_ladder": ladder.to_dict()}


# ---------------------------------------------------------------------------
# 4. Thermodynamique de la prédiction (Still et al. 2012)
# ---------------------------------------------------------------------------

def prediction_thermodynamics(system: np.ndarray, environment: np.ndarray,
                              lag: int = 1) -> dict:
    """Inefficacité prédictive I_mem − I_pred (Still, Sivak, Bell & Crooks 2012).

    Pour un système piloté par son environnement, Still et al. (PRL 109,
    120604) démontrent une égalité exacte : l'information NON prédictive
    retenue par le système, I_mem − I_pred, est proportionnelle au travail
    dissipé ÉVITABLE. « Prédire son environnement » devient ainsi une
    quantité thermodynamique : un système efficace ne mémorise que les
    degrés de liberté utiles à la prédiction ; un système qui mémorise du
    bruit instantané dissipe davantage. C'est l'opérationnalisation physique
    la plus discriminante du thème « univers prédictif » (plus que la TE
    seule) : elle pénalise la mémoire INUTILE, pas seulement l'absence de
    couplage.

    Estimation gaussienne (réutilise `aion.metrics.integration.
    mutual_information`) sur le même sous-échantillon de longueur T − lag :
      I_mem  = I(s_t ; e_t)       (information mémorisée sur le présent)
      I_pred = I(s_t ; e_{t+lag}) (information prédictive sur le futur)

    Garde-fous : I_pred <= I_mem n'est garanti que si le système ne dépend
    de l'environnement futur qu'à travers le présent (inégalité de
    traitement de l'information) ; à T fini l'estimateur peut violer
    marginalement la borne — l'efficacité est tronquée à [0, 1]. Si
    I_mem < 1e-3 nats, le système ne mémorise rien de mesurable et
    l'efficacité est rapportée à 0 (ratio 0/0 non informatif). La fonction
    ne mesure PAS une dissipation en joules : seulement la part
    informationnelle évitable, à calibrer sur le système étudié.

    Paramètres
    ----------
    system : (T,) ou (T, k) état(s) du système piloté.
    environment : (T,) ou (T, k) état(s) de l'environnement pilote.
    lag : horizon de prédiction (en pas d'échantillonnage).

    Retour (dict) : « i_memory », « i_predictive »,
    « nonpredictive_information » (∝ dissipation évitable),
    « efficiency » (I_pred/I_mem ∈ [0, 1]), « lag », « n_samples »,
    « interpretation », « claim_ladder ».
    """
    s = _as_block(system, "system")
    e = _as_block(environment, "environment")
    T = min(s.shape[0], e.shape[0])
    s, e = s[:T], e[:T]
    lag = int(lag)
    if not (0 < lag < T - 4):
        raise ValueError("lag doit être dans [1, T - 5].")

    s_now = s[: T - lag]
    i_memory = max(0.0, float(mutual_information(s_now, e[: T - lag])))
    i_predictive = max(0.0, float(mutual_information(s_now, e[lag:])))
    nonpredictive = float(i_memory - i_predictive)

    if i_memory < 1e-3:
        efficiency = 0.0
        interpretation = ("Le système ne mémorise rien de mesurable sur son "
                          "environnement (I_mem ≈ 0) : efficacité nulle par "
                          "convention.")
    else:
        efficiency = float(np.clip(i_predictive / i_memory, 0.0, 1.0))
        interpretation = (
            f"Le système convertit {100 * efficiency:.1f} % de sa mémoire en "
            "pouvoir prédictif ; le reste (I_mem − I_pred = "
            f"{nonpredictive:.4f} nats) est de l'information non prédictive, "
            "proportionnelle à la dissipation évitable (Still et al. 2012). "
            "Comparer au même ratio sur un système nul apparié.")

    ladder = ClaimLadder(
        question_origine="Les structures cosmiques sont-elles des "
                         "prédicteurs efficaces de leur environnement ?",
        proxy_mesure="I_mem = I(s_t ; e_t) et I_pred = I(s_t ; e_{t+lag}) "
                     "gaussiennes ; inefficacité = I_mem − I_pred.",
        positif_implique="Une efficacité prédictive élevée : le système "
                         "retient surtout les degrés de liberté utiles au "
                         "futur de son environnement.",
        positif_n_implique_pas="N'implique NI inférence NI vie : un simple "
                               "filtre linéaire passe-bas atteint une "
                               "efficacité élevée ; seule la COMPARAISON à "
                               "un nul apparié a un contenu falsifiable.",
        negatif_implique="Le système mémorise surtout du bruit non "
                         "prédictif — dissipation évitable élevée.",
        puissance_du_test="Estimateur gaussien : exact pour processus "
                          "linéaires, borne inférieure sinon ; biais "
                          "positif O(k/T).",
    )

    return {"i_memory": i_memory,
            "i_predictive": i_predictive,
            "nonpredictive_information": nonpredictive,
            "efficiency": efficiency,
            "lag": lag,
            "n_samples": int(T),
            "interpretation": interpretation,
            "claim_ladder": ladder.to_dict()}


# ---------------------------------------------------------------------------
# 5. Proxy d'indice d'assemblage par compression — CONTESTÉ, exploratoire
# ---------------------------------------------------------------------------

def assembly_proxy(signal: np.ndarray, n_bins: int = 16) -> dict:
    """Proxy d'indice d'assemblage par compression (zlib sur symbolisation).

    CAVEAT OBLIGATOIRE — verdict adversarial « CONTESTÉ » : la théorie de
    l'assemblage (Sharma, Czégel, Lachmann, Kempes, Walker, Cronin 2023,
    Nature 622) propose l'indice d'assemblage comme mesure de « sélection »
    physique, mais Ozelim, Abrahão, Hernández-Orozco, Kiani, Zenil et coll.
    (2024, arXiv:2408.15108 ; PLOS Complex Systems) montrent qu'en pratique
    l'indice se réduit à la taille d'une grammaire compressante de type LZ
    et corrèle avec l'entropie de Shannon — les auteurs originaux contestent
    (npj Complexity 2025) et le débat n'est PAS tranché. Conséquences ici :

      1. cette fonction est un proxy par compression ASSUMÉ comme tel
         (bits par symbole après zlib ≈ taille de grammaire LZ), pas un
         « vrai » indice d'assemblage ;
      2. mode EXPLORATOIRE uniquement : jamais une détection de batterie ;
      3. le seul nul honnête n'est pas « signal aléatoire » mais des mocks
         de simulation appariés (IllustrisTNG) ET des surrogates à phases
         randomisées — si l'indice observé n'excède ni l'un ni l'autre, il
         ne mesure que la compressibilité (confirme la critique) ;
      4. l'entropie de Shannon des symboles est retournée CÔTE À CÔTE pour
         rendre la corrélation proxy/entropie vérifiable par l'utilisateur.

    Paramètres
    ----------
    signal : (T,) signal à symboliser (T >= 8).
    n_bins : nombre de symboles (bins uniformes sur [min, max], <= 256).

    Retour (dict) : « assembly_index_proxy » (bits par symbole après
    compression — borne supérieure du taux d'entropie), « compressed_size »,
    « raw_size » (octets), « compression_ratio », « shannon_entropy_bits »,
    « shannon_entropy_norm », « n_bins », « n_samples »,
    « mode » = « exploratoire », « caveat », « claim_ladder ».
    """
    x = np.asarray(signal, dtype=float).ravel()
    n_bins = int(n_bins)
    if not (2 <= n_bins <= 256):
        raise ValueError("n_bins doit être dans [2, 256] (symboles sur 1 octet).")
    if x.size < 8:
        raise ValueError("signal doit contenir au moins 8 échantillons.")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contient des valeurs non finies.")

    span = float(np.ptp(x))
    if span == 0.0:
        symbols = np.zeros(x.size, dtype=np.uint8)
    else:
        idx = np.floor((x - x.min()) / span * n_bins).astype(np.int64)
        symbols = np.clip(idx, 0, n_bins - 1).astype(np.uint8)

    raw = symbols.tobytes()
    compressed = zlib.compress(raw, level=9)
    bits_per_symbol = 8.0 * len(compressed) / symbols.size

    counts = np.bincount(symbols, minlength=n_bins).astype(float)
    p = counts / counts.sum()
    p_nz = p[p > 0]
    h_bits = float(-np.sum(p_nz * np.log2(p_nz)))
    h_norm = h_bits / np.log2(n_bins)

    caveat = ("Verdict adversarial CONTESTÉ (Ozelim/Zenil et coll. 2024 vs "
              "Sharma et coll. 2023) : ce proxy se réduit en pratique à la "
              "compressibilité LZ / entropie de Shannon. Mode exploratoire "
              "uniquement ; nul honnête = mocks de simulation appariés, pas "
              "l'aléatoire.")

    ladder = ClaimLadder(
        question_origine="Les structures cosmiques portent-elles la marque "
                         "d'un processus génératif à mémoire (théorie de "
                         "l'assemblage hors chimie) ?",
        proxy_mesure="Bits par symbole après compression zlib d'une "
                     "symbolisation uniforme — proxy LZ de l'indice "
                     "d'assemblage, rapporté avec l'entropie de Shannon.",
        positif_implique="Le signal est moins compressible que le nul "
                         "apparié choisi — davantage de motifs non "
                         "réutilisés à cette symbolisation.",
        positif_n_implique_pas="Ne mesure PAS la « sélection » ni un "
                               "processus génératif : l'indice se confond "
                               "en pratique avec l'entropie de Shannon "
                               "(critique d'Ozelim/Zenil, contestée mais "
                               "non levée).",
        negatif_implique="Compressibilité indiscernable du nul — aucune "
                         "structure d'assemblage revendicable.",
        puissance_du_test="Non calibrée — quantité exploratoire, jamais une "
                          "détection de batterie.",
    )

    return {"assembly_index_proxy": float(bits_per_symbol),
            "compressed_size": int(len(compressed)),
            "raw_size": int(len(raw)),
            "compression_ratio": float(len(compressed) / len(raw)),
            "shannon_entropy_bits": h_bits,
            "shannon_entropy_norm": float(h_norm),
            "n_bins": n_bins,
            "n_samples": int(x.size),
            "mode": "exploratoire",
            "caveat": caveat,
            "claim_ladder": ladder.to_dict()}
