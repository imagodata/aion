"""aion.metrics.fractal — Signatures fractales des structures cosmiques.

Dimension de box-counting, dimension de corrélation (Grassberger-Procaccia),
spectre multifractal et lacunarité, applicables aux catalogues de galaxies
(nuages de points 3D en coordonnées comobiles) ou aux champs 2D (cartes).
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.spatial import cKDTree
from scipy.stats import linregress


@dataclass
class FractalReport:
    dimension: float
    stderr: float
    scales: np.ndarray
    counts: np.ndarray
    method: str

    def summary(self) -> str:
        return (f"[{self.method}] D = {self.dimension:.3f} ± {self.stderr:.3f} "
                f"sur {len(self.scales)} échelles "
                f"[{self.scales.min():.2g}, {self.scales.max():.2g}]")


def box_counting_dimension(points: np.ndarray,
                           n_scales: int = 12,
                           scale_range: tuple[float, float] | None = None
                           ) -> FractalReport:
    """Dimension de box-counting D0 d'un nuage de points (N, dim).

    points : coordonnées (ex. comobiles Mpc/h) shape (N, 2) ou (N, 3).
    """
    points = np.asarray(points, dtype=float)
    mins, maxs = points.min(axis=0), points.max(axis=0)
    extent = float(np.max(maxs - mins))
    if scale_range is None:
        # éviter les échelles plus petites que la séparation typique
        n = len(points)
        eps_min = extent / max(8, int(n ** (1 / points.shape[1])))
        scale_range = (eps_min, extent / 4)

    scales = np.geomspace(scale_range[0], scale_range[1], n_scales)
    counts = np.empty(n_scales)
    for i, eps in enumerate(scales):
        idx = np.floor((points - mins) / eps).astype(np.int64)
        counts[i] = len(np.unique(idx, axis=0))

    fit = linregress(np.log(1.0 / scales), np.log(counts))
    return FractalReport(dimension=fit.slope, stderr=fit.stderr,
                         scales=scales, counts=counts, method="box-counting D0")


def correlation_dimension(points: np.ndarray,
                          n_scales: int = 15,
                          scale_range: tuple[float, float] | None = None,
                          max_pairs: int = 2_000_000,
                          rng: np.random.Generator | None = None
                          ) -> FractalReport:
    """Dimension de corrélation D2 (Grassberger-Procaccia).

    C(r) ~ r^D2 où C(r) est la fraction de paires séparées de moins de r.
    C'est la statistique historique des études de fractalité de la
    distribution des galaxies (Pietronero et al.).
    """
    rng = rng or np.random.default_rng(42)
    points = np.asarray(points, dtype=float)
    n = len(points)

    # sous-échantillonner les paires si nécessaire
    if n * (n - 1) // 2 > max_pairs:
        k = int((2 * max_pairs) ** 0.5) + 1
        points = points[rng.choice(n, size=min(k, n), replace=False)]
        n = len(points)

    tree = cKDTree(points)
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    if scale_range is None:
        d_typ = extent / n ** (1 / points.shape[1])
        scale_range = (2 * d_typ, extent / 4)

    scales = np.geomspace(scale_range[0], scale_range[1], n_scales)
    n_pairs_total = n * (n - 1) / 2
    cr = np.array([tree.count_neighbors(tree, r) - n for r in scales]) / 2
    cr = np.clip(cr / n_pairs_total, 1e-12, None)

    fit = linregress(np.log(scales), np.log(cr))
    return FractalReport(dimension=fit.slope, stderr=fit.stderr,
                         scales=scales, counts=cr, method="correlation D2")


def multifractal_spectrum(points: np.ndarray,
                          q_values: np.ndarray | None = None,
                          n_scales: int = 10) -> dict:
    """Spectre des dimensions généralisées D(q).

    Un monofractal a D(q) constant ; une déviation (D(q) décroissant) signale
    une organisation multi-échelle non triviale. Comparer D(q) observé au D(q)
    des simulations est un test central de H-Fractale.
    """
    if q_values is None:
        q_values = np.array([-4, -2, -1, 0, 1.0001, 2, 4], dtype=float)
    points = np.asarray(points, dtype=float)
    mins = points.min(axis=0)
    extent = float(np.max(points.max(axis=0) - mins))
    n = len(points)
    eps_min = extent / max(8, int(n ** (1 / points.shape[1])))
    scales = np.geomspace(eps_min, extent / 4, n_scales)

    Dq = {}
    for q in q_values:
        logs, vals = [], []
        for eps in scales:
            idx = np.floor((points - mins) / eps).astype(np.int64)
            _, counts = np.unique(idx, axis=0, return_counts=True)
            p = counts / n
            if abs(q - 1.0) < 1e-3:  # limite q -> 1 (dimension d'information)
                tau = np.sum(p * np.log(p))
            else:
                tau = np.log(np.sum(p ** q)) / (q - 1.0)
            logs.append(np.log(eps))
            vals.append(tau)
        fit = linregress(logs, vals)
        Dq[float(q)] = fit.slope
    return {"q": list(Dq.keys()), "Dq": list(Dq.values()),
            "is_multifractal_hint": (max(Dq.values()) - min(Dq.values())) > 0.15}


def lacunarity(points: np.ndarray, n_scales: int = 10) -> dict:
    """Lacunarité Λ(r) par gliding-box sur grille d'occupation.

    Deux distributions de même dimension fractale peuvent avoir des textures
    de vides très différentes — la lacunarité capture cette différence.
    """
    points = np.asarray(points, dtype=float)
    mins = points.min(axis=0)
    extent = float(np.max(points.max(axis=0) - mins))
    n = len(points)
    eps_min = extent / max(8, int(n ** (1 / points.shape[1])))
    scales = np.geomspace(eps_min, extent / 3, n_scales)

    lam = []
    for eps in scales:
        idx = np.floor((points - mins) / eps).astype(np.int64)
        _, counts = np.unique(idx, axis=0, return_counts=True)
        m1, m2 = counts.mean(), (counts ** 2).mean()
        lam.append(m2 / m1 ** 2 if m1 > 0 else np.nan)
    return {"scales": scales.tolist(), "lacunarity": lam}
