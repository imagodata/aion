"""Tests de aion.experiments.calibration — porte G3 (puissance par injection).

Comportements calibrables vérifiés :
  - une injection FORTE est détectée plus souvent qu'aucune injection
    (discriminabilité de l'instrument, à échelle jouet) ;
  - la structure du rapport est complète et NOT_A_TEST (jamais en batterie) ;
  - les garde-fous d'API (plancher de PTE, amplitudes) lèvent proprement.

Marqué `slow` : ~10-20 s de scans healpy — exclu du job CI rapide.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("healpy")

from aion.experiments.calibration import ccc_injection_efficiency  # noqa: E402


@pytest.mark.slow
def test_forte_injection_detectee_plus_souvent_que_rien():
    # nside_centers doit résoudre le rayon d'injection : à 16, l'espacement
    # de la grille (~3,7°) est comparable au rayon (3,4°) — en deçà, les
    # points tombent entre les centres et l'instrument est aveugle par
    # construction (vérifié : nside_centers=4 → fraction ~0,25 à amplitude 8)
    res = ccc_injection_efficiency(
        amplitudes=(0.0, 8.0), n_trials=4, nside=32, lmax=63,
        n_points=10, radius_rad=0.06,
        scales=[(0.02, 0.02), (0.04, 0.03)], nside_centers=16,
        n_sims=9, detection_pte=0.2,
        rng=np.random.default_rng(11))
    frac = {row["amplitude"]: row["fraction"] for row in res["per_amplitude"]}
    assert 0.0 <= frac[0.0] <= 1.0 and 0.0 <= frac[8.0] <= 1.0
    assert frac[8.0] > frac[0.0]          # discriminabilité (échelle jouet)
    assert frac[8.0] >= 0.75              # signal fort : quasi toujours vu
    assert res["false_positive_rate"] == frac[0.0]
    assert res["n_scans"] == 8
    # NOT_A_TEST : propriété d'instrument, jamais dans la batterie
    assert res["claim_ladder"]["is_test"] is False
    # la config retournée est complète (prête à geler via aion.prereg)
    assert res["config"]["n_sims"] == 9
    assert res["config"]["scales"] == [[0.02, 0.02], [0.04, 0.03]]


def test_garde_fous_api():
    # critère de détection sous le plancher 1/(n_sims+1) : refusé d'emblée
    with pytest.raises(ValueError, match="plancher"):
        ccc_injection_efficiency(amplitudes=(0.0, 4.0), n_trials=1,
                                 n_sims=9, detection_pte=0.01)
    with pytest.raises(ValueError, match="amplitudes"):
        ccc_injection_efficiency(amplitudes=(4.0,), n_trials=1)
    with pytest.raises(ValueError, match="n_trials"):
        ccc_injection_efficiency(amplitudes=(0.0, 4.0), n_trials=0)
