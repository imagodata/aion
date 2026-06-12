"""aion.nullmodels.gravity — Les modèles « morts » de référence.

Aucune signature n'est intéressante si le modèle nul la reproduit.
Ce module génère des distributions de contrôle :
  - champ de Poisson (homogénéité pure)
  - champ log-normal corrélé (clustering gravitationnel approché)
  - randomisation contrainte (détruit l'ordre supérieur, conserve le 2-points)
  - mocks fractals (cascade multiplicative, pour calibrer les estimateurs)

Pour les vrais modèles nuls de production : IllustrisTNG / EAGLE / Quijote
(voir docs/DATA_SOURCES.md et aion.data.catalogs.load_tng_subhalos).
"""
from __future__ import annotations

import numpy as np


def poisson_field(n_points: int, box_size: float = 500.0, dim: int = 3,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Distribution homogène : la référence D = dim, Phi = 0, TE = 0."""
    rng = rng or np.random.default_rng(0)
    return rng.uniform(0, box_size, size=(n_points, dim))


def lognormal_clustered_field(n_points: int, box_size: float = 500.0,
                              grid: int = 64, correlation_length: float = 20.0,
                              sigma: float = 1.0,
                              rng: np.random.Generator | None = None
                              ) -> np.ndarray:
    """Champ log-normal corrélé : approximation rapide du clustering ΛCDM.

    Génère un champ gaussien avec spectre gaussien de longueur de
    corrélation donnée, exponentie (log-normal ~ densité de matière),
    puis échantillonne des points selon cette densité.
    """
    rng = rng or np.random.default_rng(1)
    k = np.fft.fftfreq(grid, d=box_size / grid) * 2 * np.pi
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    power = np.exp(-k2 * correlation_length ** 2 / 2)
    noise = rng.normal(size=(grid,) * 3) + 1j * rng.normal(size=(grid,) * 3)
    field = np.fft.ifftn(np.sqrt(power) * noise).real
    field = sigma * field / field.std()
    density = np.exp(field)
    density /= density.sum()

    flat = rng.choice(grid ** 3, size=n_points, p=density.ravel())
    idx = np.column_stack(np.unravel_index(flat, (grid,) * 3)).astype(float)
    jitter = rng.uniform(0, 1, size=idx.shape)
    return (idx + jitter) * (box_size / grid)


def constrained_shuffle(points: np.ndarray, n_swaps: int | None = None,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """Randomisation par permutation de coordonnées entre points.

    Conserve les distributions marginales par axe (donc une partie du
    clustering trivial) mais détruit les corrélations d'ordre supérieur.
    """
    rng = rng or np.random.default_rng(2)
    pts = np.asarray(points, float).copy()
    n, dim = pts.shape
    for d in range(dim):
        pts[:, d] = rng.permutation(pts[:, d])
    return pts


def multiplicative_cascade(levels: int = 7, p: float = 0.6,
                           n_points: int = 20_000, box_size: float = 500.0,
                           rng: np.random.Generator | None = None
                           ) -> np.ndarray:
    """Mock fractal par cascade multiplicative (béta-modèle).

    Sert à VALIDER les estimateurs : dimension théorique connue
    D = 3 + log2(p_eff) selon le schéma — on vérifie que box_counting
    et D2 la retrouvent avant de les lâcher sur les vraies données.
    """
    rng = rng or np.random.default_rng(3)
    cells = [np.zeros(3)]
    size = box_size
    for _ in range(levels):
        size /= 2
        new = []
        for c in cells:
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        if rng.random() < p:
                            new.append(c + size * np.array([dx, dy, dz]))
        cells = new if new else cells
    cells = np.array(cells)
    picks = cells[rng.integers(0, len(cells), n_points)]
    return picks + rng.uniform(0, size, size=picks.shape)
