# SPEC.md — Spécification d'implémentation de l'extension AION

> Document maître pour les agents d'implémentation. Chaque agent implémente UN
> module + son fichier de tests, en suivant cette spec à la lettre. Les détails
> méthodologiques (algorithmes pas-à-pas) sont dans les JSON de recherche du
> même dossier (`.claude/research/*.json`) — les lire AVANT d'implémenter.

## 0. Contexte

AION opérationnalise des questions cosmologiques/métaphysiques en signatures
mesurables et falsifiables, testées contre des modèles nuls. Le repo existant :

- `src/aion/metrics/fractal.py` — dimensions fractales de catalogues 3D
- `src/aion/metrics/integration.py` — proxies Φ (IIT), IM gaussienne, complexité
- `src/aion/metrics/anticipation.py` — entropie de transfert, surrogates, test rétro-prédictif
- `src/aion/nullmodels/gravity.py` — Poisson, log-normal, cascades, shuffles
- `src/aion/pipeline.py` — orchestration par époque (EpochSurvey)

L'extension couvre 6 nouveaux thèmes (recherches vérifiées adversarialement) :
CCC de Penrose, holographie, dimensionnalité & conscience, univers prédictif,
réflexivité observateur/univers, cognition incarnée — plus l'infrastructure
transverse exigée par la critique de complétude (`critique.json`).

## 1. Style et conventions OBLIGATOIRES

Lire `src/aion/metrics/fractal.py` et `src/aion/metrics/anticipation.py` comme
références de style avant d'écrire la moindre ligne.

1. **Langue** : docstrings et commentaires en FRANÇAIS. Identifiants en anglais.
2. **En-tête de module** : docstring `"""aion.<chemin> — <titre>.` expliquant
   la question scientifique, les références clés (auteur année), et ce que le
   module NE mesure PAS (garde-fou interprétatif).
3. **Dépendances** : cœur = numpy + scipy UNIQUEMENT, importés en tête.
   Dépendances optionnelles (healpy, astropy, requests) importées À L'INTÉRIEUR
   des fonctions qui en ont besoin, avec message d'erreur clair si absentes.
4. **Style API** : fonctions pures + `@dataclass` pour les résultats riches
   (avec méthode `summary() -> str`). Pas de classes d'état lourd. `from __future__ import annotations`.
5. **Reproductibilité** : tout ce qui est stochastique prend
   `rng: np.random.Generator | None = None` et fait `rng = rng or np.random.default_rng(<seed fixe>)`.
6. **Verdicts** : un module ne conclut JAMAIS « compatible avec l'hypothèse ».
   Il rapporte des PTE / évidences relatives à un nul explicite, via les
   helpers de `aion.stats`. Les sorties riches incluent un champ
   `claim_ladder` (dict, voir §2.1).
7. **NOT_A_TEST** : les quantités non falsifiables (bornes pédagogiques,
   notes documentaires) sont étiquetées `is_test=False` dans leur ClaimLadder
   et ne participent pas à la batterie statistique.
8. **Tests** : fichier `tests/test_<module>.py`, exécution
   `PYTHONPATH=src python3 -m pytest tests/test_<module>.py -q` (déjà validé :
   numpy 2.3, scipy 1.16, pytest dispo). Tests rapides (< ~60 s au total),
   seeds fixes, `pytest.importorskip("healpy")`/`("astropy")` pour l'optionnel.
   Chaque test vérifie un comportement CALIBRABLE (contrôle positif détecté,
   contrôle négatif non détecté, valeur théorique retrouvée).
9. **Injection & puissance** : chaque module observationnel expose un moyen
   d'injecter un signal synthétique et de mesurer son efficacité de détection
   (directement ou via `aion.stats.detection_efficiency`).

## 2. Infrastructure transverse (à implémenter en premier)

### 2.1 `src/aion/stats.py` — statistiques de batterie et claim ladder

```python
@dataclass
class ClaimLadder:
    question_origine: str          # la question métaphysique d'origine
    proxy_mesure: str              # ce que le module mesure réellement
    positif_implique: str
    positif_n_implique_pas: str    # ex. « ne mesure PAS la conscience »
    negatif_implique: str
    puissance_du_test: str         # description ou « non calibrée »
    is_test: bool = True           # False => NOT_A_TEST
    def to_dict(self) -> dict: ...

def pte(stat_data: float, stat_null: np.ndarray, tail: str = "greater") -> float
    # estimateur conservateur (1 + #{nul >= data}) / (1 + n_sims) ; tail in {greater, less, two-sided}

def lookelsewhere_pte(data_by_scale: np.ndarray,      # (n_scales,)
                      null_by_scale: np.ndarray,      # (n_sims, n_scales)
                      tail: str = "greater") -> dict
    # max-statistique PAR RÉALISATION (correction look-elsewhere par construction)
    # retourne {"pte_global", "pte_per_scale", "best_scale_index", "max_data", "max_null"}

def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray  # bool

@dataclass
class SignatureResult:
    module: str; signature: str; pte: float
    mode: str = "exploratoire"     # ou "confirmatoire"
    is_test: bool = True
    details: dict = field(default_factory=dict)
    claim_ladder: dict | None = None

class SignatureRegistry:
    # registre global de la batterie AION — la correction de multiplicité
    # inter-modules (lacune n°5 de la critique)
    def add(self, result: SignatureResult) -> None
    def battery_fdr(self, alpha: float = 0.05, mode: str = "confirmatoire") -> dict
        # BH sur les résultats is_test=True du mode demandé
    def summary(self) -> str
    def to_json(self, path) -> None

def detection_efficiency(injection_strengths: np.ndarray,
                         detected: np.ndarray,          # bool
                         n_bins: int = 8) -> dict
    # courbe d'efficacité + force minimale détectable à 50 % et 90 %
```

Tests : PTE conservatrice exacte sur cas trivial ; lookelsewhere — un signal
injecté à une seule échelle survit, le même max cherché sur 50 échelles de
bruit pur donne PTE ~ uniforme ; BH retrouve le comportement attendu sur
p-values synthétiques.

### 2.2 `src/aion/prereg.py` — pré-enregistrement gelé

```python
def freeze(config: dict, path: str | Path) -> str
    # écrit le JSON trié (indent=2, ensure_ascii=False) + retourne le sha256 du contenu
def verify(path: str | Path, expected_sha256: str) -> bool
def load_frozen(path: str | Path, expected_sha256: str | None = None) -> dict
    # lève si hash fourni et différent
```

Docstring : la convention projet = geler la config AVANT le premier passage
sur données réelles, puis `git tag aion-prereg-<sha256[:8]>`. Le repo est le
registre. Tests : aller-retour freeze/load, détection de modification.

### 2.3 `src/aion/nullmodels/surrogates.py` — surrogates partagés

Factorise et étend le surrogate à phase aléatoire qui vit aujourd'hui dans
`anticipation.py` (NE PAS modifier anticipation.py — l'intégration sera faite
ensuite par l'orchestrateur).

```python
def phase_randomized(x: np.ndarray, rng=None) -> np.ndarray   # conserve le spectre
def iaaft(x: np.ndarray, n_iter: int = 100, rng=None) -> np.ndarray
    # Schreiber-Schmitz : conserve spectre ET distribution marginale
def circular_shift(x: np.ndarray, min_shift: int | None = None, rng=None) -> np.ndarray
def time_slides(x, y, n_slides: int, min_shift: int) -> "Iterator[tuple[np.ndarray, np.ndarray]]"
    # paires (x, y décalé) — nul standard pour les corrélations inter-détecteurs
def block_sign_flips(x: np.ndarray, block_size: int, rng=None) -> np.ndarray
def surrogate_distribution(stat_fn, x: np.ndarray, n: int = 200,
                           method: str = "iaaft", rng=None) -> np.ndarray
```

Tests : IAAFT conserve marginale (tri égal) et spectre (corrélation > 0,99) ;
phase_randomized conserve le spectre de puissance ; un couplage dirigé réel
disparaît dans les surrogates (TE chute).

### 2.4 `src/aion/nullmodels/skies.py` — ciels gaussiens et injection (healpy optionnel)

```python
def gaussian_sky(cl: np.ndarray, nside: int, beam_fwhm_arcmin: float | None = None,
                 pixwin: bool = True, rng=None) -> np.ndarray
def example_cl(lmax: int = 512) -> np.ndarray
    # spectre TT jouet d'allure ΛCDM (forme analytique avec pics amortis) pour
    # les tests hors-ligne ; docstring : en production, charger le spectre
    # Planck 2018 (URL exacte du fichier COM_PowerSpect, voir ccc-penrose.json)
def inject_hawking_points(sky: np.ndarray, n_points: int,
                          radius_rad: float = 0.035, amplitude: float = 3.0,
                          profile: str = "radial_gradient", rng=None) -> tuple[np.ndarray, np.ndarray]
    # retourne (ciel modifié, centres (n,2) en radians theta/phi) ; amplitude en
    # unités de sigma de la carte ; profil = gradient radial négatif (An et al.)
def disc_mask(nside: int, fsky: float = 0.8, rng=None) -> np.ndarray
    # masque jouet pour les tests
```

healpy importé dans les fonctions. Tests avec `pytest.importorskip("healpy")`,
nside=64, lmax≤128 pour la vitesse. Vérifier : le spectre reconstruit d'un
ciel synfast ≈ cl d'entrée ; l'injection élève la variance locale aux centres.

## 3. Modules thématiques

### 3.1 `src/aion/cosmology/ccc.py` — CCC de Penrose (lire `ccc-penrose.json`)

Le point de friction historique du débat est le modèle nul et la correction
look-elsewhere — ce module les rend natifs. API :

```python
DEFAULT_SCALES: list[tuple[float, float]]   # les ~52 (r1, eps) de Meissner/Jow-Scott, r1+eps ≤ 0.08 rad

@dataclass
class CCCScanReport:  # champs : pte_global, pte_per_scale, n_candidates,
    # candidates (theta, phi, échelle, z-score), n_sims, config, claim_ladder ; summary()

def ring_slopes(sky, mask, centers_vec, r1: float, eps: float) -> np.ndarray
    # pente de régression T vs distance angulaire dans l'anneau [r1, r1+eps]
    # formule fermée vectorisée (voir methode signature 1 du JSON)
def hawking_point_scan(sky, mask, cl, nside_centers: int = 16, scales=None,
                       n_sims: int = 100, rng=None) -> CCCScanReport
    # pipeline complet données + sims IDENTIQUES, normalisation par échelle,
    # statistique de queue, PTE look-elsewhere via aion.stats.lookelsewhere_pte
def ring_variance_scan(sky, mask, cl, radii_deg=None, width_deg: float = 0.5,
                       nside_centers: int = 8, n_sims: int = 100, rng=None) -> dict
    # cercles G&P avec nul POSITION-DÉPENDANT (normalisation par centre et rayon
    # sur les sims) + contre-vérification clipping |T|>5σ (Bodnia)
def coincidence_test(candidates_a, candidates_b, match_radius_rad: float,
                     n_sims: int = 1000, rng=None) -> dict
    # candidats appariés entre deux cartes (Planck/WMAP) vs appariement de
    # positions aléatoires hors masque ; PARAMÈTRES À GELER via aion.prereg
def stack_profiles(sky, candidates, r_max_deg: float = 3.0, n_bins: int = 30) -> dict
    # profil radial empilé (T, et E si fournie) autour des candidats
```

Tout healpy-dépendant ; tests `importorskip`, nside=32-64, n_sims=20-30,
spectre `skies.example_cl`. Tests clés : (1) ciel gaussien pur → PTE non
significative ; (2) injection de 8 points de Hawking forts →
`hawking_point_scan` les détecte (PTE basse) ET `coincidence_test` apparie
deux scans bruités du même ciel injecté ; (3) le clipping Bodnia fait
disparaître des « cercles » créés par des pixels brillants isolés.
ClaimLadder : positif n'implique pas la CCC (avant-plans, systématiques) ;
négatif contraint les paramètres An-Meissner-Nurowski-Penrose tels que gelés.

### 3.2 `src/aion/cosmology/holography.py` — principe holographique (lire `holographie.json`)

```python
def configuration_entropy_scaling(points: np.ndarray, L_values=None,
                                  n_grid: int = 64) -> dict
    # entropie de configuration de sous-cubes de taille L croissante ;
    # fit S(L) ~ L^alpha ; évidence relative (AIC) alpha=2 vs alpha=3 ;
    # retourne aussi la plage dynamique de L réellement disponible (lacune n°10)
def gaussian_mi_area_law(field: np.ndarray, L_values=None) -> dict
    # champ 3D (n,n,n) : IM gaussienne entre un sous-cube L et son complément
    # (via covariances empiriques de patchs) ; exposant du scaling IM(L)
def entropy_budget_census() -> dict
    # NOT_A_TEST : recensement pédagogique (entropie des TN supermassifs ~10^104 k_B,
    # CMB ~10^89, borne A/4 horizon ~10^122) — constantes de la littérature codées
    # en dur avec références ; is_test=False dans le claim_ladder
```

Docstring du module — EN TOUTES LETTRES : un scaling en volume de l'entropie
de configuration des galaxies ne réfute PAS le principe holographique (la
borne de Bousso porte sur l'entropie totale d'une feuille lumière, pas sur
les statistiques de galaxies) ; le module mesure l'EXTENSIVITÉ de
l'organisation, pas la validité de l'holographie. Séquence obligatoire
documentée : mocks log-normaux → Quijote → données.
Tests (sans dépendance optionnelle) : champ de Poisson → S(L) extensif
(alpha≈3) ; champ gaussien à corrélations longues → IM suit une loi quasi-aire
(alpha proche de 2, tolérance large) ; plage dynamique correctement rapportée.

### 3.3 `src/aion/cosmology/blackholes.py` — trous noirs vérifiables + Smolin
(lire `univers-predictif.json` signature Smolin, et `critique.json` lacune n°1)

Le contrepoint « science qui marche » : deux tests réellement tranchables.

```python
def kerr_horizon_area(mass: np.ndarray, chi: np.ndarray) -> np.ndarray
    # A = 8π (GM/c²)² (1 + sqrt(1-chi²)) — unités géométrisées doc claire
def area_theorem_test(m1, m2, chi1, chi2, mf, chif) -> dict
    # échantillons postérieurs (arrays) → P(A_finale > A_1 + A_2)
    # docstring : Isi et al. 2021 (GW150914 : >95 %) ; données GWOSC publiques
def smolin_mmax_posterior(masses: np.ndarray, sigma: np.ndarray,
                          contested: np.ndarray,        # bool — veuves noires etc.
                          m_grid=None) -> dict
    # postérieure P(M_max) par vraisemblance produit Φ((M_max - m_i)/σ_i)
    # (chaque mesure = borne inférieure bruitée) ; prior plat sur m_grid ;
    # SORTIE = distribution avec/sans mesures contestées + masses de référence
    # citées (PSR J0740+6620 2.08±0.07, J0952-0607 2.35±0.17 CONTESTÉE) ;
    # JAMAIS un booléen « réfuté » (lacune n°11)
```

Tests : aire de Kerr retrouve Schwarzschild (chi=0) ; area_theorem_test sur
des postérieurs synthétiques où l'aire croît → P≈1, où elle décroît → P≈0 ;
smolin : la postérieure se déplace au-delà de 2 M☉ quand on inclut J0952-0607
et l'incertitude s'élargit quand on l'exclut.

### 3.4 `src/aion/experiments/dimensionality.py` — conscience et dimension d
(lire `dimensionnalite.json`)

L'expérience computationnelle : la capacité d'intégration/transmission d'un
réseau causal local dépend-elle de la dimension d'immersion ?

```python
def causal_lattice(d: int, n_nodes: int, locality_radius: float, rng=None) -> dict
    # points uniformes dans [0,1]^d, arêtes si distance < locality_radius,
    # poids aléatoires normalisés spectralement ; retourne {"adjacency", "positions"}
def run_dynamics(adjacency, T: int, noise: float = 0.1, rng=None) -> np.ndarray
    # x_{t+1} = tanh(W x_t) + bruit → série (T, k)
def phi_vs_dimension(dims=(1, 2, 3, 4, 5), n_nodes: int = 48, n_real: int = 8,
                     mean_degree: float = 6.0, rng=None) -> dict
    # à DEGRÉ MOYEN FIXÉ entre dimensions (sinon on mesure la densité, pas la
    # dimension !) : locality_radius résolu numériquement par dimension ;
    # Φ via aion.metrics.integration.stochastic_interaction_phi sur des
    # sous-ensembles de ≤ 8 canaux (bipartitions exhaustives sinon explosion) ;
    # IMPORT obligatoire depuis metrics.integration — ne PAS dupliquer (lacune n°13)
def spectral_dimension(adjacency, t_max: int = 200, rng=None) -> float
    # P_retour(t) ~ t^{-d_s/2} par marches aléatoires — pont vers les dimensions
    # NON ENTIÈRES et le module fractal existant (recommandation n°8)
def huygens_channel_fidelity(d_values=(1, 2, 3, 4, 5), duration: float = 20.0) -> dict
    # noyaux de Green ANALYTIQUES de l'équation des ondes : nets en d impair ≥ 3,
    # queues en d pair → fidélité de transmission d'un pulse (corrélation max
    # normalisée pulse reçu/émis + énergie de queue) ; auto-validation contre
    # les formes analytiques connues — seul test fondé sur un théorème exact
def memory_capacity_vs_dimension(dims=(1, 2, 3, 4, 5), n_nodes: int = 64,
                                 max_delay: int = 20, rng=None) -> dict
    # capacité mémoire reservoir (Jaeger) : somme des r² de reconstruction
    # d'entrées passées u(t-k) par lecture linéaire des états
def percolation_window(d: int, n_nodes: int = 256, n_real: int = 8, rng=None) -> dict
    # fenêtre de rayon entre percolation et sur-connexion (« câblabilité »)
```

Docstring : arguments ANALYTIQUES cités sans simulation — d_t ≠ 1 exclu
(équations ultrahyperboliques mal posées, Tegmark 1997), stabilité
orbitale/atomique (Ehrenfest) ; le module ne SIMULE que ce qui se mesure.
Tests : Huygens — fidélité(d=3) > fidélité(d=2), queue(d pair) > queue(d impair) ;
spectral_dimension d'une grille 2D ≈ 2 (±0,5) ; phi_vs_dimension tourne en
< 30 s sur paramètres réduits et retourne des Φ finis ; mémoire : capacité > 0
et bornée par n_nodes.

### 3.5 `src/aion/metrics/reflexivity.py` — « deux consciences qui se regardent »
(lire `reflexivite.json`)

```python
@dataclass
class ReflexivityResult:
    te_xy: float; te_yx: float
    z_xy: float; z_yx: float          # z-scores vs surrogates DIRECTIONNELS
    r_index: float                    # min(z_xy, z_yx) — les DEUX directions doivent être réelles
    is_mutual: bool                   # les deux z > 3 (seuil pré-enregistré)
    claim_ladder: dict
    def summary(self) -> str

def r_index(x, y, lag: int = 1, n_surrogates: int = 200,
            method: str = "iaaft", rng=None) -> ReflexivityResult
    # TE bidirectionnelle (réutilise metrics.anticipation.transfer_entropy)
    # + surrogates de nullmodels.surrogates — PAS de duplication
def s_index(x, y, lag: int = 1, n_bins: int = 8) -> dict
    # synergie de co-modélisation : PID avec cible = (x_{t+1}, y_{t+1})
    # DEUX variantes rapportées (lacune : n'affirmer que l'intersection robuste) :
    #   - redondance MMI gaussienne (forme fermée)
    #   - I_min de Williams-Beer sur données discrétisées
def toy_mutual_system(T: int = 4000, coupling: float = 0.5, rng=None) -> tuple
    # contrôle POSITIF : deux AR couplés bidirectionnellement
def toy_driven_system(T: int = 4000, coupling: float = 0.5, rng=None) -> tuple
    # contrôle NÉGATIF : maître → esclave pur (réflexivité attendue : non)
    # docstring : analogue physique = vent solaire → magnétosphère (TE retour négligeable)
```

VOCABULAIRE STRICTEMENT PHYSIQUE (recommandation n°9) : le module mesure un
« couplage bidirectionnel effectif », pas une conscience. La docstring du
module raconte le contexte (Wheeler, it-from-bit, théorème de Wolpert sur les
limites de l'auto-modélisation — un univers ne peut contenir deux dispositifs
d'inférence forte mutuelle, ce qui rend le R-index d'autant plus intéressant)
puis désamorce : un R-index élevé entre AGN et halo signifie une boucle de
rétroaction intégrée, rien de plus.
Tests : contrôle positif → is_mutual True ; contrôle négatif → False (z_yx
faible) ; s_index : synergie plus élevée pour le système mutuel ; les deux
variantes PID ont le même signe de conclusion.

### 3.6 `src/aion/cosmology/predictive.py` — l'univers prédit-il ?
(lire `univers-predictif.json`)

```python
def bayesian_retro_predictive(epochs_z, signatures, z_split: float = 1.0,
                              max_degree: int = 3) -> dict
    # renforce metrics.anticipation.retro_predictive_test : évidence par BIC
    # (approx. Laplace) physique vs augmenté + validation croisée leave-one-epoch-out ;
    # retourne {"bic_physical", "bic_augmented", "delta_bic", "loo_mse_physical",
    # "loo_mse_augmented", "interpretation"} — delta_bic > 10 requis pour « fort »
def nonmarkov_memory_test(series: np.ndarray, max_lag: int = 5) -> dict
    # AR(1) markovien vs AR(max_lag) à noyau mémoire ; comparaison BIC ;
    # docstring : un noyau mémoire dans la croissance des structures = physique
    # manquante AVANT d'être « apprentissage » (niveau 1 du protocole)
def markov_boundary_test(internal, boundary, external, lag: int = 1) -> dict
    # CMI gaussienne I(internal_t ; external_t | boundary_t) — réutilise
    # metrics.anticipation._conditional_mi ; + version décalée lag ;
    # ≈ 0 ⇒ la frontière écrante (structure de couverture de Markov, FEP)
def prediction_thermodynamics(system, environment, lag: int = 1) -> dict
    # Still et al. 2012 : I_mem = I(s_t ; e_t), I_pred = I(s_t ; e_{t+lag}),
    # inefficacité prédictive = I_mem - I_pred (∝ dissipation évitable) ;
    # retourne aussi l'efficacité I_pred/I_mem ∈ [0,1]
def assembly_proxy(signal: np.ndarray, n_bins: int = 16) -> dict
    # proxy d'indice d'assemblage par compression (zlib sur symbolisation) ;
    # docstring OBLIGATOIRE : verdict adversarial « contesté » — en pratique
    # corrélé à l'entropie de Shannon (Ozelim et al.) ; mode exploratoire only
```

Tests : système avec vraie mémoire longue → nonmarkov détecté (ΔBIC) ; AR(1)
pur → markovien gagne ; chaîne X→B→Y → CMI(X;Y|B) ≈ 0 mais I(X;Y) > 0 ;
prediction_thermodynamics : un filtre prédictif optimal a une efficacité
supérieure à un système aléatoire ; assembly_proxy corrèle avec la complexité
sur signaux ordonnés/aléatoires/structurés.

### 3.7 `src/aion/observer/selfobservation.py` — chronologie de l'auto-observation
(lire `reflexivite.json` signature mu(z))

```python
def mu_of_z(z_values: np.ndarray | None = None) -> dict
    # NOT_A_TEST — courbe pédagogique : budget informationnel à l'intérieur de
    # l'horizon (borne de Lloyd ~10^120 ops, Bekenstein) vs information minimale
    # pour un modèle coarse-grained de l'univers observable ; astropy OPTIONNEL
    # (fallback : table d'âges codée en dur pour z standard) ; claim_ladder
    # is_test=False
def first_possible_observers() -> dict
    # NOT_A_TEST — bornes documentées : première génération d'étoiles (z~20-30),
    # premières planètes riches en métaux, fenêtre d'émergence de systèmes
    # auto-modélisants ; chaque valeur citée avec sa référence
def delayed_choice_context() -> "ClaimLadder"
    # note documentaire : l'expérience à choix retardé de Wheeler — réalisée
    # (Jacques et al. 2007), compatible MQ standard SANS rétrocausalité —
    # est l'unique ancrage expérimental de l'« univers participatif » ;
    # is_test=False
```

Tests : mu_of_z retourne des courbes finies et monotones là où attendu ;
les trois fonctions portent is_test=False dans leur claim_ladder.

### 3.8 `src/aion/metrics/embodiment.py` — cognition incarnée
(lire `cognition-incarnee.json` — méthodes détaillées, suivre les champs
« methode » des signatures 1 et 2 pas à pas)

```python
def information_processing_capacity(states: np.ndarray,       # (T, N) états observés du « corps »
                                    input_series: np.ndarray, # (T,) driver externe identifié
                                    max_delay: int = 20, max_degree: int = 3,
                                    max_active_delays: int = 2,
                                    n_surrogates: int = 100, ridge: float = 1e-6,
                                    rng=None) -> dict
    # IPC de Dambre et al. 2012, version robuste de Kubota et al. 2021 :
    # 1) entrée uniformisée par rangs u = 2*F̂(x)-1 ;
    # 2) cibles = produits de polynômes de Legendre normalisés
    #    (sqrt(2d+1)*P_d, scipy.special.eval_legendre) sur délais ≤ max_delay,
    #    degré total ≤ max_degree, ≤ max_active_delays délais actifs ;
    # 3) régression ridge des états sur chaque cible, C[y] = R² ;
    # 4) SEUIL SURROGATE (Kubota) : C recalculée sur cibles permutées dans le
    #    temps, seuil = max de la distribution nulle, C < seuil → 0 ;
    # 5) agrégation : {"memory_capacity" (d=1), "nonlinear_capacity" (d≥2),
    #    "total", "per_degree", "per_delay", "bound" (= rang de states),
    #    "nonlinear_ratio", "caveat"} ; vérifier total ≤ bound.
    # Docstring : sur données OBSERVÉES (entrée non i.i.d.), la borne et
    # l'orthonormalité ne tiennent plus strictement — on mesure une « capacité
    # de réservoir effective » conditionnelle au driver choisi (verdict
    # adversarial : la borne stricte n'est garantie que pour entrée i.i.d.).
def memory_capacity(states, input_series, max_delay: int = 20, **kw) -> dict
    # cas degré 1 — profil C_1(τ) et capacité mémoire totale
def morphological_computation(body: np.ndarray,     # (T, kw) état du corps W
                              driver: np.ndarray,   # (T, ka) action/driver A
                              lag: int = 1, n_surrogates: int = 200, rng=None) -> dict
    # Zahedi & Ay 2013 : MC_W = I(W ; W' | A) (contribution du corps),
    # MC_A = I(A ; W' | W) (contribution du driver), W' = W décalé de lag ;
    # estimateur gaussien _conditional_mi RÉUTILISÉ depuis metrics.anticipation ;
    # significativité par surrogates IAAFT du driver (nullmodels.surrogates) ;
    # CONTRÔLE INERTIE obligatoire (réponse à Müller-Hoffmann et au verdict
    # « contesté ») : MC_W recalculée contre un nul AR linéaire multivarié
    # calibré sur W (corps « mort » de même autocorrélation) — seul l'EXCÈS
    # par rapport à ce nul est rapporté comme candidat computation.
def morphology_environment_information(morphology: np.ndarray,
                                       environment: np.ndarray,
                                       n_surrogates: int = 200, rng=None) -> dict
    # IM gaussienne morphologie ↔ environnement (réutilise metrics.integration.
    # mutual_information) + z-score par permutation ; application documentée :
    # Galaxy Zoo × densité d'environnement (relation morphologie-densité de
    # Dressler 1980 = contrôle positif connu)
```

Docstring du module : caveats EXPLICITES — (1) tout système dynamique a une
IPC non nulle (piège pancomputationnaliste) : seule la COMPARAISON à un nul
mort apparié a un contenu falsifiable ; (2) MC_W peut capter de l'inertie
physique (verdict contesté) — d'où le contrôle AR obligatoire ; (3) la
lecture « couverture de Markov » des frontières astrophysiques est contestée
(advection viole l'écran d'indépendance) — ne pas la présenter comme acquise.
Calibration documentée : Soleil/vent solaire (driver) ↔ indices géomagnétiques
Dst/Kp/AE (états) — données horaires publiques OMNIWeb (omniweb.gsfc.nasa.gov).
Tests : un echo-state network jouet piloté par du bruit uniforme a
memory_capacity > 0, décroissante avec le bruit, et total ≤ bound ; un corps
non-linéaire (tanh fort) a nonlinear_ratio supérieur à un corps linéaire ;
MC_W d'un corps qui transforme le driver > MC_W d'un relais passif, et
l'excès vs nul AR est positif seulement pour le premier ; états purement
aléatoires → IPC ≈ 0 après seuillage surrogate.

## 4. Documentation et intégration (agents dédiés)

### 4.1 `docs/THEORY.md` — le contrat interprétatif

Pour CHACUNE des 6 questions d'origine : question métaphysique → décomposition
opérationnelle → proxy(s) mesuré(s) (module.fonction) → ce qu'un positif
implique / n'implique pas → ce qu'un négatif implique → pièges spécifiques.
Plus : le registre NOT_A_TEST (crossover conforme, Vanchurin, borne de Lloyd,
ontologie de Wheeler, AdS/CFT — pourquoi non testables) ; la note choix
retardé ; les arguments analytiques dimensionnels (ultrahyperbolique, Ehrenfest) ;
la politique de verdict du projet (PTE vs nul explicite, réplication avant
« signal », alpha-spending de batterie via SignatureRegistry) ; l'historique
épistémique de la CCC (la prédiction a glissé trois fois — leçon : la
traçabilité pré-enregistrée EST le résultat). S'appuyer sur les 6 JSON
(etat_de_l_art, falsifiabilite, verdicts) et `critique.json`.

### 4.2 Mises à jour (`README.md`, `docs/DATA_SOURCES.md`, `pyproject.toml`, `examples/`)

- README : nouvelle arborescence, les 6 questions, renvoi vers THEORY.md,
  tableau des niveaux d'interprétation inchangé.
- DATA_SOURCES : ajouter Planck PR3 (URLs exactes des FITS, versions épinglées),
  WMAP DR5, GWOSC/GWTC-3, ATNF (version datée), Fermi-LAT LCR, indices
  géomagnétiques Kp/Dst (GFZ), Galaxy Zoo ; noter OVRO = accès restreint
  (mode dégradé documenté).
- pyproject : extras `cmb = ["healpy>=1.16"]`, garder le cœur numpy/scipy.
- `examples/extended_tour.py` : tour guidé hors-ligne des nouveaux modules
  (mode synthétique uniquement, comme quickstart.py — exécutable sans réseau,
  < 2 min), montrant pour chaque thème UN appel + claim ladder + le registre
  de batterie en conclusion.

## 5. Ce que les agents NE font PAS

- Ne pas modifier les modules existants (`fractal.py`, `integration.py`,
  `anticipation.py`, `gravity.py`, `catalogs.py`, `pipeline.py`) — la
  factorisation finale est faite par l'orchestrateur.
- Ne pas ajouter de dépendance au cœur (numpy/scipy only).
- Ne pas télécharger de données réelles dans les tests (tout synthétique).
- Ne pas conclure « l'hypothèse est vraie/fausse » dans les docstrings — les
  modules livrent des PTE et des claim ladders.
