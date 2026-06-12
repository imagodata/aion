"""aion.pipeline — Orchestration : binner par époque, mesurer, comparer au nul.

Usage minimal :

    from aion.pipeline import EpochSurvey
    survey = EpochSurvey(z_bins=[(0.02, 0.08), (0.08, 0.15), (0.15, 0.25)])
    survey.load_sdss(limit=30_000)
    report = survey.run()
    report.summary()
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from .metrics.fractal import (box_counting_dimension, correlation_dimension,
                              multifractal_spectrum, lacunarity)
from .metrics.anticipation import retro_predictive_test
from .nullmodels.gravity import lognormal_clustered_field, constrained_shuffle


@dataclass
class EpochResult:
    label: str
    z_center: float
    n_galaxies: int
    d0: float
    d2: float
    d2_null: float
    multifractal_span: float
    lacunarity_mean: float

    def line(self) -> str:
        flag = " ←residu" if abs(self.d2 - self.d2_null) > 0.1 else ""
        return (f"{self.label:<42} N={self.n_galaxies:>7} | "
                f"D0={self.d0:.2f} D2={self.d2:.2f} (nul {self.d2_null:.2f}) | "
                f"ΔDq={self.multifractal_span:.2f} | Λ̄={self.lacunarity_mean:.2f}"
                f"{flag}")


@dataclass
class SurveyReport:
    epochs: list[EpochResult] = field(default_factory=list)
    retro_test: dict | None = None

    def summary(self):
        print("=" * 100)
        print("AION — Signatures par époque cosmique (du plus ancien au plus récent)")
        print("=" * 100)
        for e in sorted(self.epochs, key=lambda e: -e.z_center):
            print(e.line())
        if self.retro_test:
            print("-" * 100)
            rt = self.retro_test
            verdict = ("le modèle augmenté (mémoire) prédit mieux — À RÉPLIQUER"
                       if rt["augmented_wins"] else
                       "le modèle purement physique suffit (niveau 0 du protocole)")
            print(f"Test rétro-prédictif : MSE_phys={rt['mse_physical']:.4g} "
                  f"vs MSE_aug={rt['mse_augmented']:.4g} → {verdict}")
        print("=" * 100)


class EpochSurvey:
    def __init__(self, z_bins: list[tuple[float, float]]):
        self.z_bins = z_bins
        self.samples = []

    # ---------- chargement ----------
    def load_sdss(self, limit: int = 30_000):
        from .data.catalogs import fetch_sdss_sample
        for z0, z1 in self.z_bins:
            self.samples.append(fetch_sdss_sample(z0, z1, limit=limit))
        return self

    def load_synthetic(self, n_points: int = 20_000, seed: int = 0):
        """Mode démo hors-ligne : époques synthétiques (clustering croissant
        avec le temps, comme le prédit la croissance des structures)."""
        rng = np.random.default_rng(seed)
        from .data.catalogs import EpochSample
        for i, (z0, z1) in enumerate(self.z_bins):
            zc = (z0 + z1) / 2
            sigma = 0.4 + 0.8 / (1 + zc)   # plus structuré aujourd'hui
            pts = lognormal_clustered_field(n_points, sigma=sigma,
                                            rng=np.random.default_rng(seed + i))
            s = EpochSample(z_min=z0, z_max=z1)
            s._xyz = pts  # injection directe pour la démo
            s.z = rng.uniform(z0, z1, n_points)
            self.samples.append(s)
        return self

    # ---------- analyse ----------
    def run(self) -> SurveyReport:
        report = SurveyReport()
        z_centers, d2_values = [], []

        for s in self.samples:
            xyz = getattr(s, "_xyz", None)
            if xyz is None:
                xyz = s.comoving_xyz()
            zc = (s.z_min + s.z_max) / 2

            d0 = box_counting_dimension(xyz).dimension
            d2 = correlation_dimension(xyz).dimension
            mf = multifractal_spectrum(xyz)
            lac = lacunarity(xyz)

            # modèle nul : même nombre de points, clustering 2-pts conservé
            null_pts = constrained_shuffle(xyz)
            d2_null = correlation_dimension(null_pts).dimension

            try:
                label = s.lookback_label  # nécessite astropy
            except Exception:
                label = f"z∈[{s.z_min},{s.z_max}]"

            report.epochs.append(EpochResult(
                label=label, z_center=zc, n_galaxies=len(xyz),
                d0=d0, d2=d2, d2_null=d2_null,
                multifractal_span=max(mf["Dq"]) - min(mf["Dq"]),
                lacunarity_mean=float(np.nanmean(lac["lacunarity"])),
            ))
            z_centers.append(zc)
            d2_values.append(d2)

        if len(z_centers) >= 6:
            try:
                report.retro_test = retro_predictive_test(
                    np.array(z_centers), np.array(d2_values),
                    z_split=float(np.median(z_centers)))
            except ValueError:
                pass
        return report
