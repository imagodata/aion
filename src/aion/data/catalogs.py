"""aion.data.catalogs — Accès aux catalogues ouverts et binning par époque.

Nécessite : astropy, astroquery (pip install astropy astroquery).
Les requêtes lourdes (DESI, Euclid, TNG) sont documentées dans
docs/DATA_SOURCES.md ; ici on fournit le chemin SDSS + conversion en
coordonnées comobiles, suffisant pour valider tout le pipeline.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class EpochSample:
    """Un échantillon de galaxies dans une tranche de redshift."""
    z_min: float
    z_max: float
    ra: np.ndarray = field(default=None)
    dec: np.ndarray = field(default=None)
    z: np.ndarray = field(default=None)

    @property
    def lookback_label(self) -> str:
        from astropy.cosmology import Planck18
        t = Planck18.lookback_time((self.z_min + self.z_max) / 2)
        return f"z∈[{self.z_min},{self.z_max}] (~{t.value:.1f} Gyr en arrière)"

    def comoving_xyz(self) -> np.ndarray:
        """Convertit (RA, Dec, z) en coordonnées comobiles cartésiennes Mpc."""
        from astropy.cosmology import Planck18
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        d = Planck18.comoving_distance(self.z)
        c = SkyCoord(ra=self.ra * u.deg, dec=self.dec * u.deg, distance=d)
        cart = c.cartesian
        return np.column_stack([cart.x.value, cart.y.value, cart.z.value])


def fetch_sdss_sample(z_min: float, z_max: float, limit: int = 50_000,
                      mag_limit: float = 17.77) -> EpochSample:
    """Galaxies spectroscopiques SDSS dans une tranche de z.

    mag_limit : coupe en magnitude r pour un échantillon ~volume-limité
    (corriger correctement le biais de Malmquist reste à la charge de
    l'analyse — voir docs/PROTOCOL.md §4).
    """
    from astroquery.sdss import SDSS
    query = f"""
        SELECT TOP {limit} s.ra, s.dec, s.z
        FROM SpecObj AS s
        JOIN PhotoObj AS p ON s.bestobjid = p.objid
        WHERE s.class = 'GALAXY'
          AND s.zWarning = 0
          AND s.z BETWEEN {z_min} AND {z_max}
          AND p.petroMag_r < {mag_limit}
    """
    table = SDSS.query_sql(query)
    if table is None or len(table) == 0:
        raise RuntimeError("Requête SDSS vide — vérifier les bornes de z.")
    return EpochSample(z_min=z_min, z_max=z_max,
                       ra=np.array(table["ra"]),
                       dec=np.array(table["dec"]),
                       z=np.array(table["z"]))


def fetch_lightcurve_tess(tic_id: int):
    """Courbe de lumière TESS pour une étoile (tests intégration/anticipation).

    Nécessite lightkurve. Retourne (temps, flux) nettoyés.
    """
    import lightkurve as lk
    res = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
    lc = res.download_all().stitch().remove_nans().remove_outliers()
    return np.asarray(lc.time.value), np.asarray(lc.flux.value)


def load_tng_subhalos(snapshot: int, api_key: str, limit: int = 100_000):
    """Positions des subhalos IllustrisTNG (le modèle nul de production).

    Voir https://www.tng-project.org/data/docs/api/ pour obtenir une clé.
    """
    import requests
    base = "https://www.tng-project.org/api/TNG100-1"
    headers = {"api-key": api_key}
    url = f"{base}/snapshots/{snapshot}/subhalos/?limit={limit}&order_by=-mass"
    r = requests.get(url, headers=headers, timeout=120)
    r.raise_for_status()
    results = r.json()["results"]
    # les positions détaillées demandent un appel par subhalo ou le cutout ;
    # pour la production, préférer les fichiers de groupe HDF5 complets.
    return results
