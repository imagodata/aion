"""Quickstart AION — pipeline complet en mode demo (hors-ligne).

Valide les estimateurs sur des donnees synthetiques avant de basculer
sur SDSS (remplacer load_synthetic par load_sdss).
"""
import numpy as np
from aion.pipeline import EpochSurvey
from aion.nullmodels.gravity import multiplicative_cascade
from aion.metrics.fractal import correlation_dimension
from aion.metrics.integration import stochastic_interaction_phi, statistical_complexity
from aion.metrics.anticipation import anticipation_index

# 1. Validation des estimateurs sur un fractal de dimension connue
mock = multiplicative_cascade(levels=7, p=0.6, n_points=15_000)
print("Validation estimateur D2 sur cascade multiplicative :")
print("  ", correlation_dimension(mock).summary())

# 2. Survey multi-epoques (synthetique ; remplacer par .load_sdss())
survey = EpochSurvey(z_bins=[(0.02, 0.06), (0.06, 0.10), (0.10, 0.15),
                             (0.15, 0.22), (0.22, 0.30), (0.30, 0.40)])
survey.load_synthetic(n_points=12_000)
survey.run().summary()

# 3. Integration et anticipation sur une "etoile" jouet
rng = np.random.default_rng(0)
t = np.arange(4000)
env = np.sin(2 * np.pi * t / 211) + 0.3 * rng.normal(size=t.size)
# systeme reactif (suit l'environnement avec retard) :
reactive = np.roll(env, 5) + 0.2 * rng.normal(size=t.size)
# systeme "anticipatif" jouet (precede l'environnement) :
anticipative = np.roll(env, -5) + 0.2 * rng.normal(size=t.size)

multi = np.column_stack([env, reactive])
print("\nPhi (interaction stochastique) du couple env/systeme :",
      round(stochastic_interaction_phi(multi), 4))
print("Complexite statistique du signal :",
      statistical_complexity(reactive))

print("\nSysteme reactif    →", anticipation_index(reactive, env, lag=5).summary())
print("Systeme anticipatif →", anticipation_index(anticipative, env, lag=5).summary())
