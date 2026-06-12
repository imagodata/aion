"""aion.metrics.anticipation — Le critère discriminant (H-Anticipation).

Un système mort réagit ; un système vivant prédit. Ces fonctions testent si
l'état présent d'un système contient de l'information sur l'état FUTUR de
son environnement, au-delà de ce que l'histoire de l'environnement explique
elle-même.

Trois outils :
  1. transfer_entropy        — TE gaussien dirigé X -> Y
  2. anticipation_index      — asymétrie TE(sys -> env_futur) vs baseline
  3. retro_predictive_test   — calibrer sur les époques anciennes,
                               prédire les récentes, comparer modèle
                               physique vs modèle augmenté.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .integration import _entropy_gaussian


def _conditional_mi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """I(X;Y|Z) gaussien = H(X,Z) + H(Y,Z) - H(Z) - H(X,Y,Z)."""
    def H(*arrs):
        m = np.hstack([np.atleast_2d(a.T).T for a in arrs])
        return _entropy_gaussian(np.cov(m, rowvar=False))
    return H(x, z) + H(y, z) - H(z) - H(x, y, z)


def transfer_entropy(source: np.ndarray, target: np.ndarray,
                     lag: int = 1, k_history: int = 1) -> float:
    """Entropie de transfert gaussienne TE(source -> target).

    TE = I(target_futur ; source_passé | target_passé).
    Mesure l'information que la source apporte sur le futur de la cible,
    en plus de ce que la cible sait déjà d'elle-même.
    """
    s = np.asarray(source, float).ravel()
    t = np.asarray(target, float).ravel()
    n = min(len(s), len(t)) - lag - k_history + 1
    fut = t[k_history + lag - 1: k_history + lag - 1 + n]
    t_hist = np.column_stack([t[i: i + n] for i in range(k_history)])
    s_hist = np.column_stack([s[i: i + n] for i in range(k_history)])
    return max(0.0, _conditional_mi(fut, s_hist, t_hist))


@dataclass
class AnticipationResult:
    te_sys_to_env: float
    te_env_to_sys: float
    null_mean: float
    null_std: float
    z_score: float

    @property
    def is_significant(self) -> bool:
        return self.z_score > 3.0  # seuil conservateur, pré-enregistré

    def summary(self) -> str:
        verdict = "SIGNAL anticipatif (à répliquer !)" if self.is_significant \
                  else "compatible avec un système réactif"
        return (f"TE(sys→env futur) = {self.te_sys_to_env:.4f} | "
                f"TE(env→sys) = {self.te_env_to_sys:.4f} | "
                f"z = {self.z_score:.2f} vs null → {verdict}")


def anticipation_index(system: np.ndarray, environment: np.ndarray,
                       lag: int = 1, n_surrogates: int = 200,
                       rng: np.random.Generator | None = None
                       ) -> AnticipationResult:
    """Teste l'anticipation par TE + surrogates à phase aléatoire.

    Les surrogates (IAAFT simplifié : permutation circulaire + phase
    randomisée) conservent l'autocorrélation mais détruisent le couplage
    dirigé — ils forment la distribution nulle.
    """
    rng = rng or np.random.default_rng(7)
    sys_ = np.asarray(system, float).ravel()
    env = np.asarray(environment, float).ravel()

    te_fwd = transfer_entropy(sys_, env, lag=lag)
    te_bwd = transfer_entropy(env, sys_, lag=lag)

    null = np.empty(n_surrogates)
    for i in range(n_surrogates):
        # surrogate à phase aléatoire (conserve le spectre de puissance)
        f = np.fft.rfft(sys_)
        phases = rng.uniform(0, 2 * np.pi, len(f))
        phases[0] = 0.0
        surrogate = np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=len(sys_))
        null[i] = transfer_entropy(surrogate, env, lag=lag)

    mu, sd = null.mean(), max(null.std(), 1e-12)
    return AnticipationResult(te_sys_to_env=te_fwd, te_env_to_sys=te_bwd,
                              null_mean=mu, null_std=sd,
                              z_score=(te_fwd - mu) / sd)


def retro_predictive_test(epochs_z: np.ndarray,
                          signatures: np.ndarray,
                          z_split: float = 1.0) -> dict:
    """Test rétro-prédictif inter-époques (le test ultime du README).

    Calibre deux modèles d'évolution des signatures sur les époques
    anciennes (z > z_split), prédit les récentes (z <= z_split) :
      - modèle "physique" : tendance polynomiale simple (relaxation)
      - modèle "augmenté" : + terme auto-régressif (le passé de la
        signature elle-même informe son futur = mémoire/apprentissage)

    Retourne les erreurs out-of-sample. Si le modèle augmenté gagne
    systématiquement ET sur catalogues indépendants, c'est le niveau 3
    du protocole.
    """
    z = np.asarray(epochs_z, float)
    sig = np.asarray(signatures, float)
    order = np.argsort(-z)                    # du plus ancien au plus récent
    z, sig = z[order], sig[order]
    train = z > z_split
    test = ~train
    if train.sum() < 4 or test.sum() < 2:
        raise ValueError("Pas assez d'époques de part et d'autre de z_split.")

    # modèle physique : polynôme deg 2 en log(1+z)
    x = np.log1p(z)
    coef = np.polyfit(x[train], sig[train], deg=2)
    pred_phys = np.polyval(coef, x[test])
    err_phys = float(np.mean((sig[test] - pred_phys) ** 2))

    # modèle augmenté : physique + AR(1) sur les résidus d'entraînement
    resid = sig[train] - np.polyval(coef, x[train])
    rho = 0.0
    if len(resid) > 2 and np.var(resid[:-1]) > 0:
        rho = float(np.cov(resid[:-1], resid[1:])[0, 1] / np.var(resid[:-1]))
    last_resid = resid[-1]
    pred_aug = pred_phys.copy()
    carry = last_resid
    for i in range(len(pred_aug)):
        carry *= rho
        pred_aug[i] += carry
    err_aug = float(np.mean((sig[test] - pred_aug) ** 2))

    return {"mse_physical": err_phys, "mse_augmented": err_aug,
            "ar_coefficient": rho,
            "augmented_wins": err_aug < err_phys,
            "note": "Une victoire isolée ne prouve rien : exiger la "
                    "réplication multi-catalogues + évidence bayésienne."}
