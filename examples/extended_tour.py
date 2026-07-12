"""Tour guidé AION — les six questions étendues, hors-ligne (< 2 min).

Complément de quickstart.py : un appel représentatif par thème, sur données
SYNTHÉTIQUES uniquement (aucun réseau requis), suivi du claim ladder qui
borne l'interprétation, et pour finir le registre de batterie qui applique
la correction de multiplicité inter-modules.

Le CMB (Q2, points de Hawking) nécessite healpy — la section est sautée
proprement s'il est absent (installer : pip install "aion-cosmos[cmb]").
"""
import numpy as np

from aion.stats import SignatureRegistry, SignatureResult


def section(titre: str) -> None:
    print(f"\n{'=' * 72}\n{titre}\n{'=' * 72}")


registry = SignatureRegistry()
rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Q1 — Conscience et dimensions : le canal de Huygens (théorème exact)
# ---------------------------------------------------------------------------
section("Q1. Dimensionnalité — fidélité du canal d'ondes (principe de Huygens)")
from aion.experiments.dimensionality import huygens_channel_fidelity

huy = huygens_channel_fidelity(d_values=(2, 3, 4), duration=15.0)
for d in (2, 3, 4):
    print(f"  d={d} : fidélité={huy['fidelity'][d]:.4f}   "
          f"énergie de queue={huy['tail_energy'][d]:.3e}")
print("  → queue présente en d pair, absente en d impair ≥ 3 :")
print("    seule signature du module fondée sur un théorème exact.")

# ---------------------------------------------------------------------------
# Q2a — CCC de Penrose : scan de points de Hawking (healpy requis)
# ---------------------------------------------------------------------------
section("Q2a. CCC — scan de points de Hawking sur ciel synthétique injecté")
try:
    import healpy  # noqa: F401
    HAS_HEALPY = True
except ImportError:
    HAS_HEALPY = False
    print("  healpy absent — section sautée (pip install 'aion-cosmos[cmb]').")

if HAS_HEALPY:
    from aion.nullmodels.skies import example_cl, gaussian_sky, \
        inject_hawking_points
    from aion.cosmology.ccc import hawking_point_scan

    nside, lmax = 32, 95
    cl = example_cl(lmax=lmax)
    sky = gaussian_sky(cl, nside=nside, rng=rng)
    sky_inj, centres = inject_hawking_points(sky, n_points=12, amplitude=8.0,
                                             rng=rng)
    mask = np.ones(sky.size)
    report = hawking_point_scan(sky_inj, mask, cl, nside_centers=8,
                                scales=[(0.02, 0.02), (0.03, 0.03),
                                        (0.05, 0.03)],
                                n_sims=19, rng=rng)
    print(report.summary())
    registry.add(SignatureResult(
        module="cosmology.ccc", signature="hawking_point_scan",
        pte=report.pte_global, mode="exploratoire",
        details={"injection": "12 points, amplitude 8 sigma"},
        claim_ladder=report.claim_ladder))

# ---------------------------------------------------------------------------
# Q2b — Trous noirs vérifiables : théorème des aires + M_max de Smolin
# ---------------------------------------------------------------------------
section("Q2b. Trous noirs — théorème des aires (Isi 2021) et Smolin M_max")
from aion.cosmology.blackholes import area_theorem_test, reference_arrays, \
    smolin_mmax_posterior

n = 4000  # postérieurs synthétiques d'une fusion type GW150914
m1 = rng.normal(36.0, 3.0, n)
m2 = rng.normal(29.0, 3.0, n)
mf = rng.normal(62.0, 3.0, n)
area = area_theorem_test(m1, m2, rng.uniform(0, .5, n), rng.uniform(0, .5, n),
                         mf, rng.uniform(.6, .8, n))
print(f"  P(A_finale > A_1 + A_2) = {area['prob_area_increase']:.3f} "
      f"(postérieurs synthétiques type GW150914)")

masses, sigma, contested = reference_arrays()
smolin = smolin_mmax_posterior(masses, sigma, contested)
for key, label in (("with_contested", "avec J0952-0607 (contestée)"),
                   ("without_contested", "sans les contestées")):
    v = smolin[key]
    print(f"  M_max {label:<28}: médiane={v['median']:.2f} M☉, "
          f"IC68=[{v['ci68'][0]:.2f}, {v['ci68'][1]:.2f}], "
          f"P(M_max > 2.0) = {v['p_above_prediction']:.3f}")
print("  → verdict = distribution postérieure, jamais un booléen « réfuté ».")

# ---------------------------------------------------------------------------
# Q3 — Univers prédictif : mémoire non-markovienne (contrôle négatif)
# ---------------------------------------------------------------------------
section("Q3. Univers prédictif — test de mémoire non-markovienne")
from aion.cosmology.predictive import nonmarkov_memory_test

ar1 = np.empty(3000)
ar1[0] = 0.0
eps = rng.normal(size=3000)
for t in range(1, 3000):                    # AR(1) pur : PAS de mémoire longue
    ar1[t] = 0.7 * ar1[t - 1] + eps[t]
nm = nonmarkov_memory_test(ar1, max_lag=5)
print(f"  ΔBIC (markov − mémoire) = {nm['delta_bic']:.2f} "
      f"→ mémoire favorisée : {nm['memory_favored']}")
print("  → sur un AR(1) pur, le modèle markovien doit gagner (contrôle négatif).")

# ---------------------------------------------------------------------------
# Q4 — Holographie : extensivité de l'entropie de configuration
# ---------------------------------------------------------------------------
section("Q4. Holographie — scaling aire vs volume de l'entropie de configuration")
from aion.cosmology.holography import configuration_entropy_scaling, \
    entropy_budget_census
from aion.nullmodels.gravity import poisson_field

conf = configuration_entropy_scaling(poisson_field(60_000, rng=rng))
print(f"  Champ de Poisson 3D : alpha = {conf['alpha']:.2f} "
      f"(scaling favorisé : {conf['scaling_favored']})")
census = entropy_budget_census()
print("  Recensement des budgets d'entropie : NOT_A_TEST "
      f"(is_test={census['is_test']}) — pédagogique, hors batterie.")
registry.add(SignatureResult(
    module="cosmology.holography", signature="entropy_budget_census",
    pte=float("nan"), is_test=False, claim_ladder=census["claim_ladder"]))

# ---------------------------------------------------------------------------
# Q5 — Réflexivité : couplage bidirectionnel effectif (R-index)
# ---------------------------------------------------------------------------
section("Q5. Réflexivité — R-index sur systèmes jouets (mutuel vs esclave)")
from aion.metrics.reflexivity import r_index, toy_driven_system, \
    toy_mutual_system

x_mut, y_mut = toy_mutual_system(T=2500, rng=rng)
x_drv, y_drv = toy_driven_system(T=2500, rng=rng)
res_mut = r_index(x_mut, y_mut, n_surrogates=60, rng=rng)
res_drv = r_index(x_drv, y_drv, n_surrogates=60, rng=rng)
print("  couplage mutuel   →", res_mut.summary())
print("  maître → esclave  →", res_drv.summary())
print("  → les DEUX directions doivent être significatives (min des z).")

# ---------------------------------------------------------------------------
# Q6 — Cognition incarnée : capacité mémoire d'un « corps » réservoir
# ---------------------------------------------------------------------------
section("Q6. Cognition incarnée — capacité mémoire d'un réservoir jouet")
from aion.metrics.embodiment import memory_capacity

T, k = 1500, 20
u = rng.uniform(-1, 1, T)                       # driver externe identifié
w_in = rng.normal(0, 1, k)
w_res = rng.normal(0, 1, (k, k))
w_res *= 0.9 / max(abs(np.linalg.eigvals(w_res)))   # rayon spectral 0,9
states = np.zeros((T, k))
for t in range(1, T):                           # echo-state network minimal
    states[t] = np.tanh(w_res @ states[t - 1] + w_in * u[t])
mc = memory_capacity(states, u, max_delay=10, n_surrogates=40, rng=rng)
print(f"  capacité mémoire totale = {mc['total']:.2f} "
      f"(borne = rang des états : {mc['bound']})")
print("  → une IPC non nulle n'est PAS une cognition : seul l'excès vs un")
print("    nul « mort » apparié a un contenu falsifiable.")

# ---------------------------------------------------------------------------
# Conclusion — le registre de batterie : la multiplicité inter-modules
# ---------------------------------------------------------------------------
section("Conclusion — registre de batterie et correction de multiplicité")
fdr = registry.battery_fdr(alpha=0.05, mode="exploratoire")
print(registry.summary())
print(f"\n  FDR exploratoire : {fdr['n_tests']} test(s), "
      f"{fdr['n_detections']} détection(s) après Benjamini-Hochberg.")
print("  Rappel : seul le mode confirmatoire (config gelée via aion.prereg,")
print("  tag git aion-prereg-<hash>) peut produire des détections opposables.")
