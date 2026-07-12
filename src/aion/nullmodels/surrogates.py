"""aion.nullmodels.surrogates — Surrogates partagés pour séries temporelles.

Question : une statistique mesurée sur une (ou deux) série(s) — entropie de
transfert, corrélation croisée, indice de réflexivité — est-elle un vrai
signal, ou un artefact que reproduit déjà un processus linéaire de même
spectre ? Les surrogates fabriquent la distribution nulle qui permet de
trancher : ils CONSERVENT les propriétés non informatives (spectre de
puissance, marginale, autocorrélation locale) et DÉTRUISENT la propriété
testée (couplage dirigé, coïncidence temporelle, cohérence inter-détecteurs).

Cinq familles standard :
  1. phase_randomized — phases de Fourier aléatoires (Theiler et al. 1992) ;
     conserve le spectre de puissance, gaussianise la marginale. Factorise,
     à l'identique, le surrogate inline de aion.metrics.anticipation.
  2. iaaft           — Iterative Amplitude Adjusted Fourier Transform
     (Schreiber & Schmitz 1996) : conserve le spectre ET la distribution
     marginale exacte, par itérations alternées spectre/rangs.
  3. circular_shift  — permutation circulaire aléatoire : conserve tout le
     contenu interne de la série, détruit l'alignement temporel absolu.
  4. time_slides     — paires (x, y décalé) à décalages déterministes : le
     nul standard des corrélations inter-détecteurs (recherches de fond
     stochastique LIGO, p. ex. Abbott et al. 2004 ; Was et al. 2010).
  5. block_sign_flips — inversion de signe par blocs : conserve
     l'autocorrélation intra-bloc, détruit la cohérence à longue portée
     avec un canal commun (méthode compagne des time-slides, cf.
     critique.json recommandation n°5).

Ce que ce module NE fait PAS : il ne mesure rien et ne conclut rien. Une
statistique qui « survit » aux surrogates n'est pas pour autant un signal —
les systématiques partagées (environnement commun, non-stationnarité,
artefacts d'instrument) survivent aussi. Les surrogates testent UNE classe
d'hypothèses nulles à la fois ; le choix de la classe fait partie du
protocole pré-enregistré (aion.prereg).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np


def _as_series(x: np.ndarray, min_len: int = 4) -> np.ndarray:
    """Validation commune : série 1D float de longueur suffisante."""
    arr = np.asarray(x, float).ravel()
    if arr.size < min_len:
        raise ValueError(f"Série trop courte ({arr.size} < {min_len}).")
    return arr


def phase_randomized(x: np.ndarray,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Surrogate à phase aléatoire (Theiler et al. 1992).

    Conserve le spectre de puissance (amplitudes de Fourier), remplace les
    phases par des tirages uniformes — la phase du mode continu (DC) est
    fixée à 0 pour préserver la moyenne. Détruit toute structure portée par
    les phases : non-linéarités, couplages dirigés, transitoires localisés.

    Comportement identique au surrogate inline historique de
    aion.metrics.anticipation.anticipation_index (factorisation, pas
    réécriture) : pour une longueur paire, la phase de Nyquist est elle
    aussi tirée au hasard, ce qui module marginalement l'amplitude de ce
    seul mode.

    Paramètres
    ----------
    x   : série 1D.
    rng : générateur numpy (défaut : graine fixe 7, comme anticipation.py).

    Retour : surrogate de même longueur que ``x``.
    """
    rng = rng or np.random.default_rng(7)
    x = _as_series(x)
    f = np.fft.rfft(x)
    phases = rng.uniform(0, 2 * np.pi, len(f))
    phases[0] = 0.0
    return np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=len(x))


def iaaft(x: np.ndarray, n_iter: int = 100,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """Surrogate IAAFT (Schreiber & Schmitz 1996).

    Itère deux ajustements alternés jusqu'à convergence :
      a) ajustement du spectre : les amplitudes de Fourier du surrogate
         courant sont remplacées par celles de ``x`` (phases conservées) ;
      b) ajustement de la marginale : les valeurs sont remplacées, rang à
         rang, par les valeurs triées de ``x``.
    L'itération s'arrête quand le réordonnancement par rangs n'évolue plus
    (point fixe) ou après ``n_iter`` itérations. La sortie a EXACTEMENT la
    marginale de ``x`` (mêmes valeurs, réordonnées) et un spectre de
    puissance approché à haute précision.

    C'est le nul de référence pour « processus linéaire stationnaire de
    même spectre et même distribution » — il détruit les couplages dirigés
    et les asymétries temporelles non linéaires.

    Paramètres
    ----------
    x      : série 1D.
    n_iter : nombre maximal d'itérations (100 suffit largement en pratique).
    rng    : générateur numpy (défaut : graine fixe 11) — utilisé pour la
             permutation initiale.

    Retour : surrogate de même longueur que ``x``.
    """
    rng = rng or np.random.default_rng(11)
    x = _as_series(x)
    n = len(x)
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    s = rng.permutation(x)
    prev_ranks: np.ndarray | None = None
    for _ in range(max(1, int(n_iter))):
        # a) ajustement du spectre : amplitudes cibles, phases courantes
        f = np.fft.rfft(s)
        s = np.fft.irfft(target_amp * np.exp(1j * np.angle(f)), n=n)
        # b) ajustement de la marginale par rangs
        ranks = np.argsort(np.argsort(s))
        s = sorted_x[ranks]
        if prev_ranks is not None and np.array_equal(ranks, prev_ranks):
            break  # point fixe atteint (convergence Schreiber-Schmitz)
        prev_ranks = ranks
    return s


def circular_shift(x: np.ndarray, min_shift: int | None = None,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Permutation circulaire aléatoire de la série.

    Conserve intégralement le contenu de la série (spectre, marginale,
    autocorrélation — au raccord près) mais détruit son alignement temporel
    absolu : c'est le nul minimal pour toute statistique de coïncidence
    avec un autre canal. Le décalage est tiré uniformément dans
    [min_shift, n - min_shift] pour rester loin de l'identité (décalage 0
    ou n).

    Paramètres
    ----------
    x         : série 1D.
    min_shift : décalage minimal ; doit dépasser le temps d'autocorrélation
                de la série pour que le nul soit honnête. Défaut :
                max(1, n // 10).
    rng       : générateur numpy (défaut : graine fixe 13).

    Retour : ``np.roll(x, shift)`` avec shift aléatoire.
    """
    rng = rng or np.random.default_rng(13)
    x = _as_series(x)
    n = len(x)
    if min_shift is None:
        min_shift = max(1, n // 10)
    min_shift = int(min_shift)
    if min_shift < 1 or 2 * min_shift > n:
        raise ValueError(
            f"min_shift={min_shift} invalide : il faut 1 <= min_shift <= n/2 "
            f"(n={n}).")
    shift = int(rng.integers(min_shift, n - min_shift + 1))
    return np.roll(x, shift)


def time_slides(x: np.ndarray, y: np.ndarray, n_slides: int,
                min_shift: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Time-slides déterministes : paires (x, y décalé circulairement).

    Le nul standard des corrélations inter-détecteurs (recherches de fond
    stochastique et de transitoires LIGO) : on rejoue l'analyse sur des
    paires où ``y`` est décalé d'un retard non physique ; tout excès de
    corrélation des données réelles est alors mesuré contre la distribution
    de ces paires décalées. Les décalages sont DÉTERMINISTES (pas de rng) :
    ``n_slides`` entiers distincts, régulièrement espacés dans
    [min_shift, n - min_shift], pour une couverture reproductible de la
    plage de retards.

    Caveat (le même que pour les vraies recherches LIGO) : les time-slides
    ne détruisent PAS les systématiques communes à bande très large ni les
    artefacts simultanés persistants — d'où les sign-flips compagnons
    (``block_sign_flips``) et les vetos environnementaux exigés par
    critique.json (recommandation n°5).

    Paramètres
    ----------
    x, y      : séries 1D (tronquées à la longueur commune).
    n_slides  : nombre de paires à produire.
    min_shift : décalage minimal, à choisir AU-DELÀ du temps de cohérence
                physique attendu entre les deux canaux.

    Génère : ``n_slides`` tuples (x, np.roll(y, shift)).
    """
    x = _as_series(x)
    y = _as_series(y)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    min_shift = int(min_shift)
    if min_shift < 1 or 2 * min_shift > n:
        raise ValueError(
            f"min_shift={min_shift} invalide : il faut 1 <= min_shift <= n/2 "
            f"(n={n}).")
    max_shift = n - min_shift
    n_available = max_shift - min_shift + 1
    if n_slides < 1 or n_slides > n_available:
        raise ValueError(
            f"n_slides={n_slides} hors plage : {n_available} décalages "
            f"distincts disponibles dans [{min_shift}, {max_shift}].")
    if n_slides == 1:
        shifts = np.array([min_shift])
    else:
        shifts = np.round(
            np.linspace(min_shift, max_shift, n_slides)).astype(int)
    for shift in shifts:
        yield x, np.roll(y, int(shift))


def block_sign_flips(x: np.ndarray, block_size: int,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Inversion de signe par blocs contigus.

    Chaque bloc de ``block_size`` échantillons est multiplié par ±1 tiré au
    hasard. Conserve la marginale au signe près, le spectre de puissance en
    moyenne et l'autocorrélation INTRA-bloc ; détruit la cohérence de phase
    à longue portée — donc toute corrélation persistante avec un canal
    commun. Méthode compagne des time-slides dans les recherches de fond
    stochastique (critique.json, recommandation n°5).

    Paramètres
    ----------
    x          : série 1D.
    block_size : longueur des blocs ; à choisir AU-DELÀ du temps
                 d'autocorrélation pour que le nul conserve la structure
                 locale (le dernier bloc peut être partiel).
    rng        : générateur numpy (défaut : graine fixe 17).

    Retour : série de même longueur, signes retournés par blocs.
    """
    rng = rng or np.random.default_rng(17)
    x = _as_series(x)
    n = len(x)
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError(f"block_size={block_size} doit être >= 1.")
    n_blocks = -(-n // block_size)  # plafond
    signs = rng.choice(np.array([-1.0, 1.0]), size=n_blocks)
    return x * np.repeat(signs, block_size)[:n]


_METHOD_ALIASES: dict[str, str] = {
    "iaaft": "iaaft",
    "phase": "phase", "phase_randomized": "phase",
    "shift": "shift", "circular": "shift", "circular_shift": "shift",
    "sign_flip": "sign_flip", "sign_flips": "sign_flip",
    "block_sign_flips": "sign_flip",
}


def surrogate_distribution(stat_fn: Callable[[np.ndarray], float],
                           x: np.ndarray, n: int = 200,
                           method: str = "iaaft",
                           rng: np.random.Generator | None = None,
                           **method_kwargs) -> np.ndarray:
    """Distribution nulle d'une statistique sous surrogates.

    Génère ``n`` surrogates de ``x`` par la méthode demandée et évalue
    ``stat_fn`` sur chacun. C'est la brique commune des tests AION : la
    PTE s'obtient ensuite via aion.stats.pte(stat_data, distribution).

    Paramètres
    ----------
    stat_fn : fonction surrogate -> float (p. ex.
              ``lambda s: transfer_entropy(s, y, lag=2)``).
    x       : série 1D dont on fabrique les surrogates.
    n       : nombre de surrogates.
    method  : "iaaft" (défaut), "phase", "shift" (alias "circular",
              "circular_shift") ou "sign_flip" (alias "sign_flips",
              "block_sign_flips").
    rng     : générateur numpy (défaut : graine fixe 19) — partagé par
              tous les tirages, donc la suite complète est reproductible.
    method_kwargs : transmis à la méthode (p. ex. ``n_iter`` pour iaaft,
              ``min_shift`` pour shift, ``block_size`` pour sign_flip ;
              défaut sign_flip : block_size = max(1, n_échantillons // 16)).

    Retour : tableau (n,) des valeurs de la statistique sous le nul.
    """
    rng = rng or np.random.default_rng(19)
    x = _as_series(x)
    key = _METHOD_ALIASES.get(str(method).lower())
    if key is None:
        raise ValueError(
            f"Méthode de surrogate inconnue : {method!r} "
            f"(choix : {sorted(set(_METHOD_ALIASES))}).")

    if key == "iaaft":
        def make(): return iaaft(x, rng=rng, **method_kwargs)
    elif key == "phase":
        def make(): return phase_randomized(x, rng=rng, **method_kwargs)
    elif key == "shift":
        def make(): return circular_shift(x, rng=rng, **method_kwargs)
    else:  # sign_flip
        kw = dict(method_kwargs)
        kw.setdefault("block_size", max(1, len(x) // 16))
        def make(): return block_sign_flips(x, rng=rng, **kw)

    return np.array([float(stat_fn(make())) for _ in range(int(n))])
