"""aion.prereg — Pré-enregistrement gelé des configurations d'analyse.

Pourquoi ce module existe : l'historique de la cosmologie cyclique conforme
(CCC) est la démonstration grandeur nature du problème des « forking paths »
(Gelman & Loken 2014). La prédiction observationnelle de la CCC a glissé
trois fois après réfutation — cercles concentriques (Gurzadyan & Penrose
2010), puis points de Hawking (An, Meissner, Nurowski, Penrose 2018), avec à
chaque itération des échelles, seuils et statistiques redéfinis APRÈS avoir
vu les données. La leçon centrale (cf. `.claude/research/critique.json`,
recommandation n°1) : la traçabilité pré-enregistrée EST le résultat
scientifique. Sans elle, ni un positif ni un négatif ne sont interprétables.

Ce module opérationnalise le pré-enregistrement à la manière des registres
d'essais (Nosek et al. 2018) mais en version minimale et auto-hébergée :

  1. Construire le dict de configuration COMPLET de l'analyse — échelles
     angulaires, lags, seuils, rayons d'appariement, versions de données
     épinglées, seeds, nombre de simulations — AVANT le premier passage sur
     données réelles.
  2. ``sha = freeze(config, "prereg/ccc_scan_v1.json")`` : le fichier JSON
     canonique (clés triées, indent=2, UTF-8) est écrit et son SHA-256
     retourné. Un fichier gelé ne peut plus être écrasé par un contenu
     différent (lève ``FileExistsError``) — re-geler la même config est
     idempotent.
  3. Committer le fichier puis créer le tag ``aion-prereg-<sha[:8]>``
     (:func:`create_git_tag` le pose réellement ; :func:`git_tag` ne fait
     que calculer le nom). LE REPO EST LE REGISTRE : l'horodatage git du
     tag annoté prouve l'antériorité de la config sur l'analyse.
  4. Au moment de l'analyse confirmatoire :
     ``cfg = load_frozen(path, expected_sha256=sha)`` — toute modification
     du fichier, même d'un caractère, lève une erreur.
  5. Ouvrir le run par sa run-card (:func:`run_card`) : hash de config +
     hash du manifeste de données (:mod:`aion.data.manifest`) + commit git
     du CODE (arbre propre exigé) + graine — les quatre coordonnées qui
     rendent le run re-exécutable à l'identique.

Toute analyse exécutée SANS hash pré-enregistré correspondant doit être
étiquetée ``mode="exploratoire"`` dans son :class:`aion.stats.SignatureResult`
et ne participe pas à la batterie confirmatoire.

Ce que ce module NE garantit PAS (garde-fou interprétatif) : le gel d'une
configuration ne valide ni la pertinence du modèle nul, ni la puissance du
test, ni l'absence de systématiques — il garantit uniquement que les degrés
de liberté de l'analyste ont été fixés avant l'observation des données.
Un pré-enregistrement n'est pas un test : c'est la condition pour que les
tests aient un sens.

Dépendances : bibliothèque standard uniquement (json, hashlib, pathlib).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#: Préfixe de la convention de tag git du projet : ``aion-prereg-<sha256[:8]>``.
TAG_PREFIX = "aion-prereg-"


def _json_default(obj: object) -> object:
    """Sérialiseur de secours pour les types non JSON-natifs.

    Accepte par duck-typing les scalaires/tableaux numpy (méthode
    ``tolist()``) sans importer numpy — le module reste stdlib pur.
    Tout autre type lève ``TypeError`` : une config gelée doit être
    explicite, pas une sérialisation opaque d'objets arbitraires.
    """
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(
        f"Type non sérialisable dans une config pré-enregistrée : "
        f"{type(obj).__name__!r}. Convertir explicitement en types JSON "
        f"(dict, list, str, int, float, bool, None)."
    )


def _canonical_bytes(config: dict) -> bytes:
    """Forme canonique octet-à-octet d'une config (clés triées, UTF-8).

    Déterministe : deux dicts égaux donnent les mêmes octets quel que soit
    l'ordre d'insertion des clés (``sort_keys=True``, récursif). Les clés
    doivent être des chaînes (exigence JSON).
    """
    text = json.dumps(config, sort_keys=True, indent=2,
                      ensure_ascii=False, default=_json_default)
    return (text + "\n").encode("utf-8")


def file_sha256(path: str | Path) -> str:
    """SHA-256 hexadécimal (minuscules) du contenu brut d'un fichier."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_tag(sha256_hex: str) -> str:
    """Nom de tag git conventionnel du projet : ``aion-prereg-<sha256[:8]>``.

    À créer immédiatement après :func:`freeze` et le commit du fichier gelé :
    ``git tag aion-prereg-<hash8> && git push --tags``.
    """
    sha = sha256_hex.strip().lower()
    if len(sha) < 8 or any(c not in "0123456789abcdef" for c in sha[:8]):
        raise ValueError(f"SHA-256 hexadécimal invalide : {sha256_hex!r}")
    return TAG_PREFIX + sha[:8]


def create_git_tag(sha256_hex: str, repo: str | Path = ".",
                   message: str | None = None) -> str:
    """Crée RÉELLEMENT le tag git ``aion-prereg-<sha256[:8]>`` sur HEAD.

    Automatise l'étape 3 du protocole : après :func:`freeze` et le commit du
    fichier gelé, pose un tag ANNOTÉ (horodaté et signé d'un tagger par git)
    dont le nom encode le hash de la config — c'est cet horodatage qui rend
    l'antériorité vérifiable par un tiers.

    Immutabilité : si le tag existe déjà, ``RuntimeError`` — un tag de
    pré-enregistrement ne se déplace jamais. Un amendement se gèle sous un
    nouveau chemin (nouveau hash, donc nouveau tag) qui RÉFÉRENCE l'ancien
    dans ``message``, sans jamais écraser le précédent.

    Retourne le nom du tag créé. Lève ``RuntimeError`` si git échoue
    (répertoire hors dépôt, aucun commit, identité git non configurée…).
    Penser à pousser le tag : ``git push --tags``.
    """
    import subprocess

    tag = git_tag(sha256_hex)
    msg = message or f"Pré-enregistrement AION : config sha256={sha256_hex}"
    proc = subprocess.run(["git", "tag", "-a", tag, "-m", msg],
                          cwd=str(repo), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"git tag {tag!r} a échoué : "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return tag


def run_card(config_sha256: str, seed: int,
             data_manifest_sha256: str | None = None,
             repo: str | Path = ".",
             allow_dirty: bool = False) -> dict:
    """Run-card d'une analyse : les coordonnées qui la rendent re-exécutable.

    Geler la CONFIG ne suffit pas : le même JSON passé dans un code différent
    produit un résultat différent. La run-card capture les quatre coordonnées
    d'un run confirmatoire :

      - ``config_sha256``       — hash de la config gelée (:func:`freeze`) ;
      - ``data_manifest_sha256``— hash du manifeste de données
        (:func:`aion.data.manifest.save_manifest`) ; None en mode
        expérience in-silico (pas de données externes) ;
      - ``code_commit_sha``     — commit git exact du code exécuté ;
      - ``seed``                — graine racine du run.

    Un arbre de travail SALE (modifications non commitées) rend le commit
    SHA mensonger : par défaut, ``RuntimeError``. ``allow_dirty=True`` ne se
    justifie qu'en exploration — la run-card porte alors ``code_dirty=True``
    et la politique du projet disqualifie le run du mode confirmatoire.

    Retour : dict sérialisable, à geler à son tour ou à joindre au rapport
    d'analyse. Lève ``RuntimeError`` hors d'un dépôt git.
    """
    import subprocess

    def _git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(repo),
                              capture_output=True, text=True)

    head = _git("rev-parse", "HEAD")
    if head.returncode != 0:
        raise RuntimeError(
            f"run_card exige un dépôt git avec au moins un commit : "
            f"{head.stderr.strip()}")
    status = _git("status", "--porcelain")
    dirty = bool(status.stdout.strip())
    if dirty and not allow_dirty:
        raise RuntimeError(
            "Arbre de travail sale : le commit SHA ne décrirait pas le code "
            "réellement exécuté. Committer d'abord, ou allow_dirty=True "
            "(run alors NON confirmatoire).")
    return {
        "config_sha256": config_sha256.strip().lower(),
        "data_manifest_sha256": (None if data_manifest_sha256 is None
                                 else data_manifest_sha256.strip().lower()),
        "code_commit_sha": head.stdout.strip(),
        "code_dirty": dirty,
        "seed": int(seed),
    }


def freeze(config: dict, path: str | Path) -> str:
    """Gèle une configuration d'analyse en JSON canonique et retourne son SHA-256.

    Écrit le JSON trié (``sort_keys=True``, ``indent=2``,
    ``ensure_ascii=False``, fin de fichier ``\\n``, UTF-8) à ``path`` et
    retourne le SHA-256 hexadécimal des octets écrits.

    Immutabilité : si ``path`` existe déjà avec un contenu IDENTIQUE, l'appel
    est idempotent (le hash est simplement retourné) ; s'il existe avec un
    contenu DIFFÉRENT, ``FileExistsError`` est levée — une config
    pré-enregistrée ne se remplace pas, on en gèle une nouvelle sous un
    nouveau chemin versionné (ex. ``_v2``).

    À faire AVANT le premier passage sur données réelles, puis
    ``git tag aion-prereg-<hash[:8]>`` (cf. :func:`git_tag`).
    """
    if not isinstance(config, dict):
        raise TypeError(
            f"La config pré-enregistrée doit être un dict, reçu "
            f"{type(config).__name__!r}."
        )
    data = _canonical_bytes(config)
    digest = hashlib.sha256(data).hexdigest()

    path = Path(path)
    if path.exists():
        if path.read_bytes() == data:
            return digest  # re-gel idempotent de la même config
        raise FileExistsError(
            f"{path} existe déjà avec un contenu différent : une config "
            f"gelée est immuable. Geler la nouvelle version sous un autre "
            f"chemin (ex. suffixe _v2) et re-tagger."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest


def verify(path: str | Path, expected_sha256: str) -> bool:
    """Vérifie l'intégrité d'une config gelée contre son hash pré-enregistré.

    Retourne ``True`` si le SHA-256 du fichier correspond exactement à
    ``expected_sha256`` (comparaison insensible à la casse), ``False``
    sinon. Lève ``FileNotFoundError`` si le fichier n'existe pas — un
    registre absent n'est pas un registre intact.
    """
    return file_sha256(path) == expected_sha256.strip().lower()


def load_frozen(path: str | Path, expected_sha256: str | None = None) -> dict:
    """Charge une config gelée, en vérifiant son hash si fourni.

    Si ``expected_sha256`` est fourni et ne correspond pas au contenu du
    fichier, lève ``ValueError`` (la config a été modifiée après le gel :
    l'analyse n'est plus confirmatoire). Si le JSON chargé n'est pas un
    objet (dict), lève ``TypeError``.

    Usage confirmatoire recommandé : toujours passer le hash pré-enregistré
    (celui du tag git ``aion-prereg-<hash8>``).
    """
    data = Path(path).read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        expected = expected_sha256.strip().lower()
        if actual != expected:
            raise ValueError(
                f"Hash de {path} : {actual} ≠ hash pré-enregistré {expected}. "
                f"La config a été modifiée après le gel — analyse à "
                f"requalifier en mode exploratoire."
            )
    obj = json.loads(data.decode("utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(
            f"Une config gelée doit être un objet JSON (dict), "
            f"trouvé {type(obj).__name__!r} dans {path}."
        )
    return obj
