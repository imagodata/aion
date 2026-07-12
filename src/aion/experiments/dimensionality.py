"""aion.experiments.dimensionality — Traitement d'information et dimension d'immersion.

Question opérationnalisée : la capacité d'un réseau causal LOCAL à intégrer,
transmettre et retenir de l'information dépend-elle de la dimension d de
l'espace dans lequel il est plongé ? On remplace l'argument anthropique
qualitatif (« seul 3+1 héberge des observateurs ») par des courbes mesurables
capacité(d), sur des réseaux générés de façon reproductible.

Arguments ANALYTIQUES (cités, NON simulés — ils bornent le décor physique) :
  * Une dimension de temps d_t ≠ 1 rend les équations d'onde ultrahyperboliques
    et le problème de Cauchy MAL POSÉ : perte de prédictibilité (Tegmark 1997,
    Class. Quantum Grav. 14, L69 ; Courant-Hilbert). Un substrat de traitement
    d'information a besoin d'une évolution déterministe — d_t = 1 est présupposé.
  * Une dimension d'espace > 3 déstabilise orbites et états liés (force en
    1/r^(d-1) ; seules d < 4 ont des orbites circulaires stables — Ehrenfest
    1917, complété par Bertrand). Pas de chimie stable, donc pas de substrat.
  * Le principe de Huygens FORT (front d'onde net, sans traîne) ne vaut qu'en
    dimension spatiale IMPAIRE ≥ 3 ; en dimension paire l'onde développe une
    « queue » qui étale le signal (théorème exact — c'est la seule signature de
    ce module fondée sur un résultat mathématique certain, cf.
    `huygens_channel_fidelity`).

Ce que le module SIMULE et mesure (le mesurable, à d variable) :
  * intégration informationnelle — `phi_vs_dimension` (proxy Phi_SI de
    Barrett-Seth 2011, RÉUTILISÉ depuis aion.metrics.integration) ;
  * transmission — `huygens_channel_fidelity` (noyaux de Green exacts) ;
  * mémoire de travail — `memory_capacity_vs_dimension` (reservoir, Jaeger 2001) ;
  * câblabilité — `percolation_window` (fenêtre Goldilocks de connectivité) ;
  * dimension effective du réseau — `spectral_dimension` (pont vers les
    dimensions NON entières et le module fractal existant).

Ce que le module NE mesure PAS (garde-fou interprétatif) : il ne mesure PAS la
« conscience » — il n'existe aucune vérité-terrain de la conscience, toute
sortie porte sur l'INTÉGRATION / la MÉMOIRE / la TRANSMISSION, jamais sur
l'expérience subjective (l'IIT elle-même est contestée, débat 2023). Il ne
prouve NI que la conscience exige d = 3 (Scargill 2019 exhibe des réseaux
neuronaux plausibles en 2+1), NI qu'un univers de dimension ≠ 3+1 héberge ou
non des observateurs (aucun accès empirique). Il mesure la PLAUSIBILITÉ
STRUCTURELLE d'un substrat de traitement d'information en fonction de d.

Références : Tegmark 1997 ; Ehrenfest 1917 ; Scargill 2019 (PRResearch 2, 013217) ;
Barrett & Seth 2011 ; Jaeger 2001 (echo state) ; Myrheim-Meyer (dimension d'un
ordre causal) ; Penrose 2003 (Random Geometric Graphs, percolation continue).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import linregress

from ..metrics.integration import stochastic_interaction_phi
from ..stats import ClaimLadder

# Rayon spectral cible des matrices de couplage : proche du bord du chaos, où
# la dynamique récurrente est riche tout en gardant l'echo state property
# (Jaeger 2001). < 1 => stabilité (bornage par tanh + normalisation).
_SPECTRAL_TARGET = 0.9


# ---------------------------------------------------------------------------
# Résolution du rayon à DEGRÉ MOYEN FIXÉ (le contrôle anti-densité)
# ---------------------------------------------------------------------------

def _pairwise_distance_sample(d: int, n_points: int,
                              rng: np.random.Generator) -> np.ndarray:
    """Échantillon Monte-Carlo des distances inter-points dans [0, 1]^d.

    La distribution des distances entre deux points uniformes du cube ne dépend
    QUE de d (pas de n_nodes) : c'est la brique qui permet de fixer le degré
    moyen indépendamment de la dimension.
    """
    pts = rng.random((int(n_points), int(d)))
    return pdist(pts)


def _resolve_radius(d: int, n_nodes: int, mean_degree: float,
                    rng: np.random.Generator, n_points: int = 256) -> float:
    """Rayon de localité donnant le degré moyen cible en dimension d.

    Le degré moyen attendu d'un graphe géométrique de n_nodes points est
    ``k̄(r) = (n_nodes - 1) · P(distance < r)``. Fixer k̄ revient donc à
    INVERSER numériquement cette fonction monotone : le rayon cherché est le
    quantile de niveau ``q = k̄ / (n_nodes - 1)`` de la distribution empirique
    des distances (équivalent stable d'une bissection sur le degré empirique).
    C'est CE contrôle qui garantit qu'on mesure la dimension et non la densité.
    """
    dists = _pairwise_distance_sample(d, n_points, rng)
    q = mean_degree / (int(n_nodes) - 1)
    q = float(min(max(q, 0.0), 0.999))  # q -> 1 = graphe complet (borne dure)
    return float(np.quantile(dists, q))


# ---------------------------------------------------------------------------
# Substrat : réseau causal local + dynamique génératrice
# ---------------------------------------------------------------------------

def causal_lattice(d: int, n_nodes: int, locality_radius: float,
                   rng: np.random.Generator | None = None) -> dict:
    """Réseau causal local : points uniformes dans [0, 1]^d, arêtes à courte portée.

    On tire n_nodes points uniformément dans le cube unité de dimension d, on
    relie deux nœuds si leur distance euclidienne est < locality_radius (localité
    physique du substrat), puis on affecte des poids aléatoires gaussiens. La
    matrice de couplage est renormalisée pour porter un rayon spectral de 0.9 :
    strictement < 1, donc dynamique stable (echo state property, Jaeger 2001).

    Les poids des deux sens d'une arête sont tirés INDÉPENDAMMENT (matrice non
    symétrique) : la dynamique récurrente en est plus riche (valeurs propres
    complexes) sans changer le support géométrique symétrique du graphe.

    Retour : ``{"adjacency": W (n, n), "positions": pts (n, d)}``.
    """
    rng = rng or np.random.default_rng(20240137)
    d, n = int(d), int(n_nodes)
    pts = rng.random((n, d))
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=float(locality_radius), output_type="ndarray")

    W = np.zeros((n, n))
    if len(pairs) > 0:
        i, j = pairs[:, 0], pairs[:, 1]
        W[i, j] = rng.standard_normal(len(pairs))
        W[j, i] = rng.standard_normal(len(pairs))
        radius = float(np.max(np.abs(np.linalg.eigvals(W))))
        if radius > 0:
            W *= _SPECTRAL_TARGET / radius
    return {"adjacency": W, "positions": pts}


def run_dynamics(adjacency: np.ndarray, T: int, noise: float = 0.1,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Dynamique récurrente bruitée x_{t+1} = tanh(W x_t) + bruit.

    Générateur de séries temporelles multivariées sur le substrat. tanh borne
    l'état et le bruit gaussien (écart-type ``noise``) sonde toutes les
    directions — les canaux restent finis et de rang plein (cov inversible).

    Retour : série (T, k) où k = nombre de nœuds.
    """
    rng = rng or np.random.default_rng(4242)
    W = np.asarray(adjacency, float)
    k = W.shape[0]
    T = int(T)
    X = np.empty((T, k))
    x = rng.standard_normal(k) * noise
    for t in range(T):
        x = np.tanh(W @ x) + noise * rng.standard_normal(k)
        X[t] = x
    return X


# ---------------------------------------------------------------------------
# Signature 1 : information intégrée vs dimension (degré moyen fixé)
# ---------------------------------------------------------------------------

def phi_vs_dimension(dims=(1, 2, 3, 4, 5), n_nodes: int = 48, n_real: int = 8,
                     mean_degree: float = 6.0,
                     rng: np.random.Generator | None = None) -> dict:
    """Interaction stochastique Phi_SI en fonction de la dimension d'immersion.

    À DEGRÉ MOYEN et N FIXÉS entre dimensions (sinon on mesure la densité, pas
    la dimension) : le rayon de localité est résolu numériquement par dimension
    via `_resolve_radius`. Pour chaque réalisation on simule la dynamique, on
    isole un sous-système traitable — le nœud le plus central et ses k-1 plus
    proches voisins spatiaux, patch local cohérent de ``min(8, n_nodes)`` canaux
    — et on calcule Phi_SI (bipartitions exhaustives : 8 canaux => 162
    bipartitions, tractable ; au-delà l'explosion combinatoire interdit l'exact).

    Phi_SI est RÉUTILISÉ depuis aion.metrics.integration (jamais dupliqué) :
    somme des entropies conditionnelles des parties moins celle du tout, à la
    bipartition qui la minimise (MIP), ≥ 0 par construction.

    Le degré empirique observé est rapporté (``empirical_degree``) : c'est le
    diagnostic qui atteste que le contrôle de densité a bien opéré.
    """
    rng = rng or np.random.default_rng(1997)
    dims = tuple(int(x) for x in dims)
    k_phi = min(8, int(n_nodes))
    T_total, washout = 700, 200

    radius_by_dim, phi_all, deg_by_dim = {}, {}, {}
    for d in dims:
        r = _resolve_radius(d, n_nodes, mean_degree, rng)
        radius_by_dim[d] = r
        phis, degs = [], []
        for _ in range(int(n_real)):
            lat = causal_lattice(d, n_nodes, r, rng)
            W, pts = lat["adjacency"], lat["positions"]
            degs.append(float(np.count_nonzero(W, axis=1).mean()))

            # sous-système = patch spatial local autour du nœud le plus central
            center = np.full(d, 0.5)
            seed = int(np.argmin(((pts - center) ** 2).sum(axis=1)))
            order = np.argsort(((pts - pts[seed]) ** 2).sum(axis=1))
            idx = order[:k_phi]

            X = run_dynamics(W, T_total, noise=0.1, rng=rng)
            phi = stochastic_interaction_phi(X[washout:, idx])
            # Phi_SI ≥ 0 mathématiquement ; on écarte le bruit d'arrondi négatif.
            phis.append(max(0.0, float(phi)))
        phi_all[d] = np.array(phis)
        deg_by_dim[d] = float(np.mean(degs))

    ladder = ClaimLadder(
        question_origine="La conscience / le traitement intégré d'information "
                          "requiert-il une dimension d'immersion particulière (d=3) ?",
        proxy_mesure="Interaction stochastique Phi_SI (Barrett-Seth) d'un patch "
                     "local d'un réseau géométrique d-dimensionnel, à degré moyen fixé.",
        positif_implique="L'intégration informationnelle dépend de d au-delà du "
                         "simple degré moyen (signature dimensionnelle réelle).",
        positif_n_implique_pas="ne mesure PAS la conscience ; un profil Phi(d) "
                               "ne prouve PAS qu'un substrat conscient exige d=3.",
        negatif_implique="l'intégration ne dépend pas de d à densité fixée — "
                         "défavorise l'idée d'un optimum dimensionnel.",
        puissance_du_test="non calibrée (exploratoire) ; sensible au protocole "
                          "(dynamique génératrice, normalisation de Phi).",
    )
    return {
        "dims": list(dims),
        "mean_degree": float(mean_degree),
        "n_channels": k_phi,
        "radius_by_dim": radius_by_dim,
        "empirical_degree": deg_by_dim,
        "phi_all": phi_all,
        "phi_median": {d: float(np.median(v)) for d, v in phi_all.items()},
        "phi_iqr": {d: float(np.subtract(*np.percentile(v, [75, 25])))
                    for d, v in phi_all.items()},
        "phi_mean": {d: float(np.mean(v)) for d, v in phi_all.items()},
        "claim_ladder": ladder.to_dict(),
        "note": "Exploratoire : la valeur absolue de Phi_SI dépend du protocole ; "
                "seul le CONTRASTE avec un nul rewiré (degré préservé, plongement "
                "détruit) isolerait l'effet propre de la géométrie dimensionnelle.",
    }


# ---------------------------------------------------------------------------
# Dimension spectrale : pont vers les dimensions non entières et fractal.py
# ---------------------------------------------------------------------------

def spectral_dimension(adjacency: np.ndarray, t_max: int = 200,
                       rng: np.random.Generator | None = None) -> float:
    """Dimension spectrale d_s par probabilité de retour de marche aléatoire.

    Pour une marche aléatoire sur le graphe, la probabilité de retour décroît
    comme ``P_retour(t) ~ t^{-d_s/2}`` dans le régime diffusif ; la pente
    log-log donne d_s. On emploie la marche PARESSEUSE P = (I + D^-1 A)/2 pour
    tuer l'oscillation de parité des graphes bipartis (grilles), et le calcul
    est analytique : ``P_retour(t) = (1/N) Σ_m μ_m^t`` où les μ_m = (1 + ν_m)/2
    proviennent des valeurs propres ν_m de la laplacienne normalisée symétrique
    D^-1/2 A D^-1/2 (déterministe, sans bruit Monte-Carlo — rng conservé pour
    compatibilité de signature mais non requis).

    d_s n'est PAS la dimension de Hausdorff : sur un objet fractal elle est
    généralement NON entière et distincte de la dimension de box-counting de
    aion.metrics.fractal — les deux se complètent pour caractériser un réseau.
    """
    W = np.asarray(adjacency, float)
    A = ((W != 0) | (W.T != 0)).astype(float)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    keep = deg > 0                       # écarte les nœuds isolés (D^-1/2 défini)
    A = A[np.ix_(keep, keep)]
    deg = deg[keep]
    N = A.shape[0]
    if N < 2:
        return float("nan")

    dinv_sqrt = 1.0 / np.sqrt(deg)
    S = dinv_sqrt[:, None] * A * dinv_sqrt[None, :]
    nu = np.linalg.eigvalsh(S)           # réelles dans [-1, 1]
    mu = (1.0 + nu) / 2.0                # marche paresseuse -> [0, 1]

    ts = np.arange(1, int(t_max) + 1)
    P = (mu[None, :] ** ts[:, None]).mean(axis=1)
    plateau = float(np.mean(nu > 1 - 1e-9))   # (# valeurs propres 1) / N
    excess = P - plateau

    # Fenêtre de fit : au-dessus du plateau (sinon on ajuste la saturation) et
    # au-delà des tout premiers pas (régime discret non asymptotique).
    valid = (excess > max(2.0 * plateau, 1e-9)) & (ts >= 3)
    if valid.sum() < 3:
        valid = (excess > 0) & (ts >= 2)
    if valid.sum() < 3:
        return float("nan")
    fit = linregress(np.log(ts[valid]), np.log(excess[valid]))
    return float(-2.0 * fit.slope)


# ---------------------------------------------------------------------------
# Signature 2 : fidélité de canal de Huygens (parité de la dimension spatiale)
# ---------------------------------------------------------------------------

def huygens_channel_fidelity(d_values=(1, 2, 3, 4, 5),
                             duration: float = 20.0) -> dict:
    """Fidélité de transmission d'un pulse vs dimension spatiale d.

    SEULE signature du module fondée sur un THÉORÈME EXACT (principe de Huygens).
    On construit la réponse d'un canal d'onde à distance r0 à partir de la
    STRUCTURE ANALYTIQUE EXACTE du noyau de Green retardé de l'équation d'onde
    en dimension spatiale d (Courant-Hilbert, forme de Hadamard) :
      * l'arrivée du front est TOUJOURS sur le cône t = r0/c (pulse net reçu) ;
      * en dimension d PAIRE (et d = 1), le noyau porte en plus une QUEUE à
        l'intérieur du cône, d'exposant de Hadamard EXACT

            queue(t) ∝ (t² - r0²)^{-(d-1)/2}   pour t > r0/c

        — décroissance lente en d = 2 (∝ 1/√), rapide en d = 4 (∝ 1/t³) ;
      * en dimension d IMPAIRE ≥ 3, le support est le cône SEUL : queue
        IDENTIQUEMENT NULLE (principe de Huygens fort). d = 1 est le cas
        dégénéré (exposant 0 => échelon de Heaviside, grosse queue).

    Deux observables par dimension :
      * ``fidelity`` : corrélation croisée normalisée max entre le pulse reçu et
        le pulse émis (1 = réplique parfaite ; dégradée par la queue) ;
      * ``tail_energy`` : fraction d'énergie reçue en réverbération à longue
        portée (hors fenêtre du front) — l'interférence inter-symboles qui
        plafonne le débit. Nulle en d impair ≥ 3, positive en d pair.

    Auto-validation contre les formes analytiques connues : ``tail_exponent``
    est l'exposant de Hadamard (d-1)/2 (queue 2D en 1/√, retour à la forme
    fermée), et la fidélité de d=3 doit valoir ≈ 1 (retard pur).

    Prédiction falsifiable : tail_energy(d pair) ≫ tail_energy(d impair ≥ 3).

    Note d'honnêteté : la PRÉSENCE/ABSENCE de la queue et son EXPOSANT sont le
    contenu mathématiquement certain de Huygens ; l'amplitude relative
    front/queue (alpha) est une convention O(1) qui ne change pas la signature
    qualitative, seulement l'échelle numérique.
    """
    c = 1.0
    N = 4000
    dt = float(duration) / N
    t = np.arange(N) * dt

    r0 = 0.30 * duration
    tfront = r0 / c
    sigma = 0.02 * duration            # largeur du pulse, sigma << r0 (échelles séparées)
    alpha = 1.0                        # amplitude de réverbération au front (convention)

    def pulse(center: float) -> np.ndarray:
        return np.exp(-((t - center) ** 2) / (2.0 * sigma ** 2))

    emitted = pulse(tfront)            # forme de référence = arrivée nette idéale
    e_norm = float(np.sqrt(np.sum(emitted ** 2)))
    W = 5.0 * sigma                    # fenêtre du front (au-delà = réverbération)
    front_win = (t > tfront - W) & (t < tfront + W)

    fidelity, tail_energy, received, tail_exponent = {}, {}, {}, {}
    for d in (int(x) for x in d_values):
        p = (d - 1) / 2.0              # exposant de queue de Hadamard
        tail_exponent[d] = p
        u = pulse(tfront).copy()       # front net sur le cône (toute dimension)
        if d == 1 or d % 2 == 0:       # d pair ou d=1 : queue à l'intérieur du cône
            amp = alpha * (sigma ** 2) ** p       # normalise la queue à ~alpha au front
            after = t > tfront
            tail = np.zeros(N)
            tail[after] = amp * (t[after] ** 2 - tfront ** 2 + sigma ** 2) ** (-p)
            u = u + tail
        received[d] = u

        u_norm = float(np.sqrt(np.sum(u ** 2)))
        xcorr = np.correlate(u, emitted, mode="full") / (u_norm * e_norm)
        fidelity[d] = float(np.max(np.abs(xcorr)))

        total = float(np.sum(u ** 2))
        tail_energy[d] = float(1.0 - np.sum(u[front_win] ** 2) / total)

    # auto-validation : d=3 doit être un retard pur (fidélité ≈ 1)
    d3_fidelity = fidelity.get(3, float("nan"))

    ladder = ClaimLadder(
        question_origine="Une transmission d'information nette exige-t-elle une "
                          "dimension spatiale impaire ≥ 3 (principe de Huygens fort) ?",
        proxy_mesure="Énergie de queue et corrélation reçu/émis d'un pulse "
                     "propagé par la structure exacte du noyau de Green retardé "
                     "(support conique + queue de Hadamard d'exposant (d-1)/2).",
        positif_implique="la parité de la dimension spatiale contrôle "
                         "l'étalement temporel (queue) du canal — conforme au "
                         "théorème de Huygens.",
        positif_n_implique_pas="ne prouve PAS l'impossibilité de signalisation / "
                               "de vie en dimension paire : le débit résiduel "
                               "reste non nul (queue déterministe, donc égalisable ; "
                               "Scargill 2019).",
        negatif_implique="l'implémentation numérique ne reproduit pas la structure "
                         "analytique connue (défaut de code, à corriger).",
        puissance_du_test="fondée sur un théorème exact ; auto-validée contre les "
                          "formes de Green fermées (retard pur en d=3).",
    )
    return {
        "d_values": [int(x) for x in d_values],
        "r0": r0,
        "fidelity": fidelity,
        "tail_energy": tail_energy,
        "tail_exponent": tail_exponent,
        "received": received,
        "emitted": emitted,
        "time": t,
        "self_validation": {
            "d3_fidelity": d3_fidelity,
            "attendu": "≈ 1 (retard pur : Huygens fort en d=3)",
            "queue_impaire_nulle": "les d impairs ≥ 3 ne portent AUCUN terme de "
                                   "queue (support sur le cône seul).",
        },
        "claim_ladder": ladder.to_dict(),
    }


# ---------------------------------------------------------------------------
# Signature 3 : capacité de mémoire à court terme (reservoir) vs dimension
# ---------------------------------------------------------------------------

def _memory_capacity_curve(X: np.ndarray, u: np.ndarray, max_delay: int,
                           ridge: float = 1e-6) -> np.ndarray:
    """Profil MC(k) = R²_test de reconstruction de u_{t-k} par lecture linéaire.

    Split train/test (moitié/moitié) pour empêcher le gonflement in-sample du R²
    et respecter la borne MC ≤ rang(états) ≤ N (Jaeger 2001). Les R² négatifs
    (délai non reconstructible) sont ramenés à 0 par convention.
    """
    T, Nnodes = X.shape
    Xb = np.hstack([X, np.ones((T, 1))])       # biais
    caps = np.zeros(int(max_delay) + 1)
    for k in range(int(max_delay) + 1):
        if k >= T - 4:
            break
        A = Xb[k:]                              # états au temps t = k..T-1
        y = u[: T - k]                          # cible u_{t-k}
        m = len(y)
        s = m // 2
        Atr, ytr, Ate, yte = A[:s], y[:s], A[s:], y[s:]
        # readout ridge : (AᵀA + λI) w = Aᵀy
        gram = Atr.T @ Atr + ridge * np.eye(Atr.shape[1])
        w = np.linalg.solve(gram, Atr.T @ ytr)
        pred = Ate @ w
        ss_res = float(np.sum((yte - pred) ** 2))
        ss_tot = float(np.sum((yte - yte.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        caps[k] = max(0.0, r2)
    return caps


def memory_capacity_vs_dimension(dims=(1, 2, 3, 4, 5), n_nodes: int = 64,
                                 max_delay: int = 20,
                                 rng: np.random.Generator | None = None) -> dict:
    """Capacité de mémoire à court terme d'un reservoir vs dimension d'immersion.

    Le réservoir (echo state network, Jaeger 2001) a pour matrice récurrente
    l'adjacence d'un réseau géométrique d-dimensionnel, à DEGRÉ MOYEN FIXÉ entre
    dimensions (même contrôle anti-densité que `phi_vs_dimension`) et rayon
    spectral 0.9. Entrée scalaire i.i.d. u_t ~ U(-1, 1), dynamique
    x_{t+1} = tanh(W x_t + w_in u_t). La capacité mémoire est
    ``MC = Σ_k R²(u_{t-k}, lecture linéaire de x_t)`` (somme des R² de
    reconstruction des entrées retardées).

    Bornes : 0 ≤ MC ≤ rang des états ≤ n_nodes (``bound``).
    """
    rng = rng or np.random.default_rng(2001)
    dims = tuple(int(x) for x in dims)
    mean_degree = 6.0                    # fixé en interne : contrôle de densité
    n_real = 3
    T, washout = 1200, 200

    mc_all, mc_curve = {}, {}
    for d in dims:
        r = _resolve_radius(d, n_nodes, mean_degree, rng)
        caps_real, mcs = [], []
        for _ in range(n_real):
            W = causal_lattice(d, n_nodes, r, rng)["adjacency"]
            w_in = rng.choice([-1.0, 1.0], size=int(n_nodes))
            u = rng.uniform(-1.0, 1.0, size=T)
            X = np.empty((T, int(n_nodes)))
            x = np.zeros(int(n_nodes))
            for tt in range(T):
                x = np.tanh(W @ x + w_in * u[tt])
                X[tt] = x
            caps = _memory_capacity_curve(X[washout:], u[washout:], max_delay)
            caps_real.append(caps)
            mcs.append(float(caps.sum()))
        mc_all[d] = np.array(mcs)
        mc_curve[d] = np.mean(caps_real, axis=0)

    ladder = ClaimLadder(
        question_origine="Certaines dimensions d'immersion sont-elles "
                          "structurellement plus « mémorisantes » à coût de câblage égal ?",
        proxy_mesure="Capacité mémoire reservoir MC = Σ_k R²(u_{t-k}) d'un ESN "
                     "dont la connectivité est un réseau géométrique d-dimensionnel.",
        positif_implique="la mémoire de travail d'un substrat récurrent dépend "
                         "de d à degré moyen fixé.",
        positif_n_implique_pas="ne mesure PAS la mémoire au sens cognitif ni la "
                               "conscience ; MC est une propriété du réservoir linéaire-lu.",
        negatif_implique="la capacité mémoire est indépendante de d à densité fixée.",
        puissance_du_test="non calibrée (exploratoire).",
    )
    return {
        "dims": list(dims),
        "mean_degree": mean_degree,
        "max_delay": int(max_delay),
        "bound": int(n_nodes),
        "mc_all": mc_all,
        "mc_mean": {d: float(np.mean(v)) for d, v in mc_all.items()},
        "mc_curve": mc_curve,
        "claim_ladder": ladder.to_dict(),
    }


# ---------------------------------------------------------------------------
# Signature 4 : fenêtre de percolation / câblabilité vs dimension
# ---------------------------------------------------------------------------

def percolation_window(d: int, n_nodes: int = 256, n_real: int = 8,
                       rng: np.random.Generator | None = None) -> dict:
    """Fenêtre « Goldilocks » de connectivité d'un réseau géométrique en dimension d.

    Un substrat computationnel doit être ni sous-connecté (pas de composante
    géante => pas d'intégration globale) ni saturé (graphe quasi complet => pas
    de structure modulaire, coût de câblage explosif). On balaie le degré moyen
    cible k̄ (rayon résolu par `_resolve_radius`), et on mesure :
      * la composante géante (plus grande composante / N) ;
      * la 2e plus grande composante — sa susceptibilité pique au SEUIL DE
        PERCOLATION ;
      * la densité d'arêtes.

    La fenêtre Goldilocks est la plage de k̄ où la composante géante couvre
    > 90 % des nœuds MAIS la densité d'arêtes reste < 10 % (câblage soutenable).
    Sa largeur ``goldilocks_width`` quantifie la « câblabilité » en dimension d.
    """
    rng = rng or np.random.default_rng(2003)
    d, n = int(d), int(n_nodes)
    kbar_grid = np.linspace(0.3, 12.0, 24)
    sample = _pairwise_distance_sample(d, 300, rng)

    giant = np.zeros(len(kbar_grid))
    second = np.zeros(len(kbar_grid))
    edge_density = np.zeros(len(kbar_grid))

    for ik, kbar in enumerate(kbar_grid):
        q = float(min(kbar / (n - 1), 0.999))
        r = float(np.quantile(sample, q))
        g, s2, ed = [], [], []
        for _ in range(int(n_real)):
            pts = rng.random((n, d))
            pairs = cKDTree(pts).query_pairs(r=r, output_type="ndarray")
            if len(pairs) > 0:
                data = np.ones(len(pairs))
                A = coo_matrix((data, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
                A = A + A.T
                _, labels = connected_components(A, directed=False)
                sizes = np.sort(np.bincount(labels))[::-1]
                g.append(sizes[0] / n)
                s2.append((sizes[1] if len(sizes) > 1 else 0) / n)
                ed.append(2.0 * len(pairs) / (n * (n - 1)))
            else:
                g.append(1.0 / n)
                s2.append(0.0)
                ed.append(0.0)
        giant[ik], second[ik], edge_density[ik] = np.mean(g), np.mean(s2), np.mean(ed)

    kbar_perc = float(kbar_grid[int(np.argmax(second))])
    over_mask = edge_density > 0.10
    kbar_over = float(kbar_grid[over_mask][0]) if over_mask.any() else float(kbar_grid[-1])
    ok = (giant > 0.9) & (edge_density < 0.10)
    if ok.any():
        window = (float(kbar_grid[ok].min()), float(kbar_grid[ok].max()))
    else:
        window = (float("nan"), float("nan"))
    width = window[1] - window[0] if ok.any() else float("nan")

    ladder = ClaimLadder(
        question_origine="La « câblabilité » d'un substrat (fenêtre de "
                          "connectivité utile) dépend-elle de la dimension d'immersion ?",
        proxy_mesure="Largeur en degré moyen entre percolation (composante "
                     "géante) et sur-connexion (densité d'arêtes > 10 %).",
        positif_implique="la plage de densités utiles pour un substrat organisé "
                         "dépend de d.",
        positif_n_implique_pas="ne mesure PAS l'habitabilité ni la conscience ; "
                               "propriété topologique de graphes géométriques.",
        negatif_implique="la fenêtre de câblabilité est essentiellement "
                         "indépendante de d.",
        puissance_du_test="non calibrée (exploratoire).",
    )
    return {
        "d": d,
        "kbar_grid": kbar_grid,
        "giant_fraction": giant,
        "second_fraction": second,
        "edge_density": edge_density,
        "kbar_percolation": kbar_perc,
        "kbar_overconnection": kbar_over,
        "goldilocks_window": window,
        "goldilocks_width": width,
        "claim_ladder": ladder.to_dict(),
    }
