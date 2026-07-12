"""Tests de aion.stats — politique de verdict, look-elsewhere, FDR, puissance.

Chaque test vérifie un comportement CALIBRABLE : valeur théorique exacte
(PTE conservatrice, exemple BH 1995), contrôle positif détecté (signal
injecté qui survit au look-elsewhere), contrôle négatif non détecté
(bruit pur → PTE ~ uniforme).
"""
import json

import numpy as np
import pytest

from aion.stats import (ClaimLadder, SignatureRegistry, SignatureResult,
                        benjamini_hochberg, detection_efficiency,
                        lookelsewhere_pte, pte)


# ---------------------------------------------------------------------------
# pte — estimateur conservateur
# ---------------------------------------------------------------------------

def test_pte_exact_on_trivial_case():
    null = np.arange(1.0, 100.0)            # 99 valeurs : 1..99
    # data au-dessus de tout le nul : (1 + 0) / (1 + 99) = 0.01 exactement
    assert pte(100.0, null, tail="greater") == pytest.approx(1.0 / 100.0)
    # data en dessous de tout : PTE = 1 (toutes les réalisations dépassent)
    assert pte(0.0, null, tail="greater") == pytest.approx(1.0)
    # miroir queue gauche
    assert pte(0.0, null, tail="less") == pytest.approx(1.0 / 100.0)
    assert pte(100.0, null, tail="less") == pytest.approx(1.0)
    # cas médian : data = 50 → #{nul >= 50} = 50 → 51/100
    assert pte(50.0, null, tail="greater") == pytest.approx(51.0 / 100.0)


def test_pte_never_zero_and_two_sided():
    rng = np.random.default_rng(0)
    null = rng.normal(size=999)
    assert pte(1e9, null, tail="greater") == pytest.approx(1.0 / 1000.0)
    # bilatérale : extrême → ~2/1000, centre → ~1
    assert pte(1e9, null, tail="two-sided") == pytest.approx(2.0 / 1000.0)
    assert pte(float(np.median(null)), null, tail="two-sided") > 0.9
    # jamais zéro, bornée par 1
    assert 0.0 < pte(-1e9, null, tail="less") <= 1.0


def test_pte_drops_nan_and_validates_inputs():
    null = np.array([1.0, 2.0, np.nan, 3.0])
    # NaN écarté : n = 3 → (1 + 0)/(1 + 3)
    assert pte(10.0, null) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        pte(1.0, null, tail="upper")
    with pytest.raises(ValueError):
        pte(np.nan, null)
    with pytest.raises(ValueError):
        pte(1.0, np.array([np.nan, np.nan]))


# ---------------------------------------------------------------------------
# lookelsewhere_pte — max-statistique par réalisation
# ---------------------------------------------------------------------------

def test_lookelsewhere_injected_signal_survives():
    """Contrôle positif : un signal à UNE échelle parmi 50 reste significatif."""
    rng = np.random.default_rng(42)
    n_sims, n_scales = 300, 50
    null = rng.normal(size=(n_sims, n_scales))
    data = rng.normal(size=n_scales)
    data[17] += 6.0                          # injection forte à l'échelle 17
    res = lookelsewhere_pte(data, null, tail="greater")
    assert res["best_scale_index"] == 17
    assert res["pte_global"] <= 0.02         # survit à la correction
    assert res["pte_per_scale"][17] == res["pte_per_scale"].min()
    assert res["max_null"].shape == (n_sims,)
    assert res["max_data"] > res["max_null"].max()


def test_lookelsewhere_pure_noise_pte_uniform():
    """Contrôle négatif : sur bruit pur, la PTE globale est ~ uniforme."""
    rng = np.random.default_rng(7)
    n_rep, n_sims, n_scales = 200, 200, 50
    ptes = np.empty(n_rep)
    for i in range(n_rep):
        null = rng.normal(size=(n_sims, n_scales))
        data = rng.normal(size=n_scales)
        ptes[i] = lookelsewhere_pte(data, null)["pte_global"]
    # uniformité approximative : moyenne ~ 0.5, queues calibrées
    assert 0.42 < ptes.mean() < 0.58
    frac_low = np.mean(ptes <= 0.1)
    assert 0.03 < frac_low < 0.18            # ~10 % attendu
    assert ptes.min() > 0.0                  # jamais zéro


def test_lookelsewhere_correction_inflates_naive_pte():
    """La PTE globale est toujours ≥ la PTE locale (non corrigée) du best-fit."""
    rng = np.random.default_rng(3)
    null = rng.normal(size=(400, 50))
    data = rng.normal(size=50)               # bruit pur : sélection du max
    res = lookelsewhere_pte(data, null)
    assert res["pte_global"] >= res["pte_per_scale"][res["best_scale_index"]]


def test_lookelsewhere_tails_and_shape_checks():
    rng = np.random.default_rng(11)
    null = rng.normal(size=(200, 20))
    data = rng.normal(size=20)
    data[5] -= 6.0                           # déficit (queue gauche)
    assert lookelsewhere_pte(data, null, tail="less")["pte_global"] < 0.05
    assert lookelsewhere_pte(data, null, tail="two-sided")["pte_global"] < 0.05
    assert lookelsewhere_pte(data, null, tail="greater")["pte_global"] > 0.2
    with pytest.raises(ValueError):
        lookelsewhere_pte(data[:10], null)   # échelles incohérentes
    with pytest.raises(ValueError):
        lookelsewhere_pte(data, null, tail="both")


# ---------------------------------------------------------------------------
# benjamini_hochberg
# ---------------------------------------------------------------------------

def test_bh_textbook_example_1995():
    """Exemple original de Benjamini & Hochberg 1995 : 4 rejets sur 15."""
    p = np.array([0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298,
                  0.0344, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590,
                  1.0000])
    rejected = benjamini_hochberg(p, alpha=0.05)
    assert rejected.dtype == bool
    assert rejected[:4].all() and not rejected[4:].any()
    # l'ordre d'entrée est respecté : on mélange et on vérifie par valeur
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(p))
    rej_shuffled = benjamini_hochberg(p[perm], alpha=0.05)
    assert np.array_equal(rej_shuffled, rejected[perm])


def test_bh_all_null_and_all_signal():
    none = benjamini_hochberg(np.linspace(0.2, 0.95, 10), alpha=0.05)
    assert not none.any()
    every = benjamini_hochberg(np.full(10, 1e-6), alpha=0.05)
    assert every.all()


def test_bh_edge_cases():
    assert benjamini_hochberg(np.array([])).size == 0
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([0.1, 1.5]))
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([0.1, np.nan]))


# ---------------------------------------------------------------------------
# ClaimLadder
# ---------------------------------------------------------------------------

def test_claimladder_to_dict_and_summary():
    cl = ClaimLadder(
        question_origine="L'univers se regarde-t-il ?",
        proxy_mesure="couplage bidirectionnel effectif (TE)",
        positif_implique="boucle de rétroaction intégrée",
        positif_n_implique_pas="ne mesure PAS la conscience",
        negatif_implique="pas de couplage détectable à cette puissance",
        puissance_du_test="non calibrée",
    )
    d = cl.to_dict()
    assert d["is_test"] is True              # défaut
    assert d["positif_n_implique_pas"] == "ne mesure PAS la conscience"
    assert set(d) == {"question_origine", "proxy_mesure", "positif_implique",
                      "positif_n_implique_pas", "negatif_implique",
                      "puissance_du_test", "is_test"}
    assert "NOT_A_TEST" not in cl.summary()
    note = ClaimLadder("q", "p", "+", "-", "n", "non calibrée", is_test=False)
    assert "NOT_A_TEST" in note.summary()
    assert note.to_dict()["is_test"] is False


# ---------------------------------------------------------------------------
# SignatureResult / SignatureRegistry
# ---------------------------------------------------------------------------

def _make_registry() -> SignatureRegistry:
    reg = SignatureRegistry()
    reg.add(SignatureResult("ccc", "hawking_point_scan", 0.001,
                            mode="confirmatoire",
                            details={"n_sims": 100,
                                     "scales": np.array([0.02, 0.04])}))
    reg.add(SignatureResult("holography", "mi_area_law", 0.02,
                            mode="confirmatoire"))
    reg.add(SignatureResult("blackholes", "area_theorem", 0.8,
                            mode="confirmatoire"))
    reg.add(SignatureResult("holography", "entropy_budget", float("nan"),
                            mode="confirmatoire", is_test=False))
    reg.add(SignatureResult("predictive", "assembly_proxy", 0.3,
                            mode="exploratoire"))
    reg.add(SignatureResult("reflexivity", "r_index", 0.04,
                            mode="exploratoire"))
    return reg


def test_signature_result_validation():
    with pytest.raises(ValueError):
        SignatureResult("m", "s", 0.5, mode="discovery")
    with pytest.raises(ValueError):
        SignatureResult("m", "s", 1.5)
    with pytest.raises(ValueError):
        SignatureResult("m", "s", float("nan"))         # is_test=True
    note = SignatureResult("m", "s", float("nan"), is_test=False)
    assert "NOT_A_TEST" in note.summary()
    assert note.name == "m.s"


def test_registry_battery_fdr_filters_and_detects():
    reg = _make_registry()
    fdr = reg.battery_fdr(alpha=0.05, mode="confirmatoire")
    # 3 vrais tests confirmatoires (NOT_A_TEST exclu, exploratoire exclu)
    assert fdr["n_tests"] == 3
    assert fdr["n_excluded_not_a_test"] == 1
    assert fdr["n_excluded_other_mode"] == 2
    # BH : 0.001 ≤ 1/3·0.05 et 0.02 ≤ 2/3·0.05 → 2 détections, pas 0.8
    assert fdr["n_detections"] == 2
    by_name = dict(zip(fdr["signatures"], fdr["rejected"]))
    assert by_name["ccc.hawking_point_scan"] is True
    assert by_name["holography.mi_area_law"] is True
    assert by_name["blackholes.area_theorem"] is False
    # mode exploratoire : batterie séparée
    explo = reg.battery_fdr(mode="exploratoire")
    assert explo["n_tests"] == 2
    with pytest.raises(ValueError):
        reg.battery_fdr(mode="confirmé")


def test_registry_replaces_duplicates():
    reg = SignatureRegistry()
    reg.add(SignatureResult("ccc", "scan", 0.5, mode="confirmatoire"))
    reg.add(SignatureResult("ccc", "scan", 0.01, mode="confirmatoire"))
    assert len(reg) == 1
    assert reg.results[0].pte == pytest.approx(0.01)
    # même signature, mode différent : entrée distincte
    reg.add(SignatureResult("ccc", "scan", 0.2, mode="exploratoire"))
    assert len(reg) == 2
    with pytest.raises(TypeError):
        reg.add({"module": "ccc"})


def test_registry_summary_and_to_json(tmp_path):
    reg = _make_registry()
    text = reg.summary()
    assert "ccc.hawking_point_scan" in text
    assert "NOT_A_TEST" in text
    assert "réplication" in text
    path = tmp_path / "battery.json"
    reg.to_json(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["n_results"] == 6
    # arrays numpy sérialisées en listes, NaN → null
    ccc = next(r for r in payload["results"]
               if r["signature"] == "hawking_point_scan")
    assert ccc["details"]["scales"] == [0.02, 0.04]
    note = next(r for r in payload["results"]
                if r["signature"] == "entropy_budget")
    assert note["pte"] is None and note["is_test"] is False
    assert payload["battery_fdr"]["confirmatoire"]["n_detections"] == 2


# ---------------------------------------------------------------------------
# detection_efficiency
# ---------------------------------------------------------------------------

def test_detection_efficiency_recovers_logistic_threshold():
    """La force à 50 % retrouve le seuil d'un détecteur logistique connu."""
    rng = np.random.default_rng(123)
    n = 6000
    strengths = rng.uniform(0.0, 10.0, n)
    p_detect = 1.0 / (1.0 + np.exp(-(strengths - 5.0) / 0.7))
    detected = rng.random(n) < p_detect
    res = detection_efficiency(strengths, detected, n_bins=10)
    assert res["efficiency"][0] < 0.2 and res["efficiency"][-1] > 0.9
    assert res["strength_50"] == pytest.approx(5.0, abs=0.5)
    assert res["strength_90"] > res["strength_50"]
    # à 90 % : s = 5 + 0.7·ln(9) ≈ 6.54
    assert res["strength_90"] == pytest.approx(5.0 + 0.7 * np.log(9.0), abs=0.8)
    assert int(res["n_per_bin"].sum()) == n


def test_detection_efficiency_degenerate_cases():
    s = np.linspace(0, 1, 200)
    all_det = detection_efficiency(s, np.ones(200, dtype=bool), n_bins=4)
    assert all_det["strength_50"] == pytest.approx(all_det["bin_centers"][0])
    none_det = detection_efficiency(s, np.zeros(200, dtype=bool), n_bins=4)
    assert np.isnan(none_det["strength_50"])
    assert np.isnan(none_det["strength_90"])
    with pytest.raises(ValueError):
        detection_efficiency(np.ones(10), np.ones(10, dtype=bool))  # plage nulle
    with pytest.raises(ValueError):
        detection_efficiency(s, np.ones(10, dtype=bool))            # tailles
    with pytest.raises(ValueError):
        detection_efficiency(s, np.ones(200, dtype=bool), n_bins=1)
