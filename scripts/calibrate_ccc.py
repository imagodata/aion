#!/usr/bin/env python3
"""Campagne de calibration du scan de points de Hawking (porte G3).

Exécute `aion.experiments.calibration.ccc_injection_efficiency` et écrit le
rapport JSON (courbe d'efficacité, taux de faux positifs, config complète).
Usage typique (nightly CI ou poste de travail) :

    PYTHONPATH=src python scripts/calibrate_ccc.py --trials 10 \
        --out calibration_ccc.json

Les paramètres par défaut sont l'échelle JOUET (nside 32, spectre analytique) :
ils prouvent la discriminabilité de l'instrument, pas la puissance de la
campagne réelle — celle-ci se recalibre aux paramètres gelés du
pré-enregistrement (nside 2048, spectre Planck PR3, masque commun, FFP10).
"""
from __future__ import annotations

import argparse
import json
import sys


def _to_jsonable(obj):
    """Convertit récursivement les types numpy en types JSON natifs."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--amplitudes", type=float, nargs="+",
                        default=[0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
                        help="amplitudes d'injection en sigma (inclure 0 "
                             "pour le taux de faux positifs)")
    parser.add_argument("--trials", type=int, default=10,
                        help="essais par amplitude")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--lmax", type=int, default=95)
    parser.add_argument("--nside-centers", type=int, default=16)
    parser.add_argument("--n-sims", type=int, default=19,
                        help="réalisations nulles par scan (plancher de PTE "
                             "= 1/(n_sims+1))")
    parser.add_argument("--detection-pte", type=float, default=0.05)
    parser.add_argument("--n-points", type=int, default=8)
    parser.add_argument("--radius-rad", type=float, default=0.05)
    parser.add_argument("--fsky", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--out", default=None,
                        help="chemin du rapport JSON (défaut : stdout only)")
    args = parser.parse_args(argv)

    import numpy as np

    from aion.experiments.calibration import ccc_injection_efficiency

    res = ccc_injection_efficiency(
        amplitudes=args.amplitudes, n_trials=args.trials, nside=args.nside,
        lmax=args.lmax, n_points=args.n_points, radius_rad=args.radius_rad,
        nside_centers=args.nside_centers, n_sims=args.n_sims,
        fsky=args.fsky, detection_pte=args.detection_pte,
        rng=np.random.default_rng(args.seed))

    print(f"Calibration CCC — {res['n_scans']} scans, critère "
          f"PTE <= {res['detection_pte']}")
    print(f"  faux positifs (amplitude 0) : {res['false_positive_rate']:.2f}")
    for row in res["per_amplitude"]:
        bar = "#" * round(20 * row["fraction"])
        print(f"  amplitude {row['amplitude']:>4.1f}σ : "
              f"{row['n_detected']:>2}/{row['n']} détectés "
              f"({row['fraction']:.2f}) {bar}")
    eff = res["efficiency"]
    if eff is not None:
        print(f"  amplitude minimale détectable : "
              f"50 % -> {eff['strength_50']:.2f}σ, "
              f"90 % -> {eff['strength_90']:.2f}σ")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(_to_jsonable(res), fh, indent=2, ensure_ascii=False)
        print(f"Rapport écrit : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
