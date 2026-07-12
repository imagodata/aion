"""aion.data.manifest — Manifeste de données versionné par checksums (W2).

Aucune analyse confirmatoire ne peut porter sur des données « flottantes » :
le manifeste fige l'identité exacte des fichiers d'entrée (chemin relatif,
SHA-256, taille) plus les métadonnées de provenance (URL source, version du
produit — ex. « COM_CMB_IQU-smica_2048_R3.00_full.fits », version du
catalogue ATNF). Le manifeste est lui-même gelé via :func:`aion.prereg.freeze`
(immutabilité, hash) ; son SHA-256 entre dans la run-card
(:func:`aion.prereg.run_card`) aux côtés du hash de config et du commit du
code — les trois coordonnées qui rendent un run re-exécutable à l'identique.

Flux type :

  1. télécharger les fichiers (hors ligne de ce module — voir
     docs/DATA_SOURCES.md pour les URL épinglées) ;
  2. ``manifest = build_manifest({"smica": "data/COM_CMB_...fits", ...},
     provenance={"smica": {"url": ..., "version": "R3.00"}})`` ;
  3. ``sha = save_manifest(manifest, "prereg/data_manifest_v1.json")`` ;
  4. avant CHAQUE run : ``report = verify_manifest("prereg/...json",
     expected_sha256=sha)`` — un fichier manquant ou modifié disqualifie le
     run du mode confirmatoire.

Ce que ce module NE garantit PAS : l'exactitude scientifique des données
(un fichier corrompu à la source mais stable est « vérifié » avec succès) ;
il garantit seulement que l'analyse lit exactement les octets déclarés.

Dépendances : bibliothèque standard uniquement (hashlib, pathlib, os).
"""
from __future__ import annotations

import os
from pathlib import Path

from ..prereg import file_sha256, freeze, load_frozen


def build_manifest(files: dict[str, str | Path],
                   base_dir: str | Path | None = None,
                   provenance: dict[str, dict] | None = None) -> dict:
    """Construit le manifeste : checksums + tailles des fichiers déclarés.

    Paramètres
    ----------
    files : {nom logique: chemin}. Les chemins sont enregistrés RELATIFS à
        ``base_dir`` (défaut : répertoire courant) pour que le manifeste soit
        portable entre machines — seul le contenu compte, pas l'ancrage.
    base_dir : racine des données ; les fichiers hors de cette racine sont
        refusés (un manifeste ne doit pas pointer hors du dépôt de données).
    provenance : métadonnées optionnelles par nom logique (url, version,
        date de téléchargement…), recopiées telles quelles.

    Retour : dict {"files": {nom: {path, sha256, size_bytes, provenance?}}},
    prêt pour :func:`save_manifest`. Lève ``FileNotFoundError`` si un fichier
    manque — on ne manifeste pas des intentions, seulement des octets.
    """
    if not files:
        raise ValueError("Manifeste vide : déclarer au moins un fichier.")
    base = Path(base_dir or ".").resolve()
    provenance = provenance or {}
    entries: dict[str, dict] = {}
    for name, p in sorted(files.items()):
        path = Path(p).resolve()
        try:
            rel = path.relative_to(base)
        except ValueError:
            raise ValueError(
                f"{name} : {path} est hors de base_dir ({base}) — un "
                f"manifeste référence ses données sous une racine unique."
            ) from None
        if not path.is_file():
            raise FileNotFoundError(f"{name} : fichier absent — {path}")
        entry = {
            "path": rel.as_posix(),
            "sha256": file_sha256(path),
            "size_bytes": int(os.path.getsize(path)),
        }
        if name in provenance:
            entry["provenance"] = dict(provenance[name])
        entries[name] = entry
    return {"files": entries}


def save_manifest(manifest: dict, path: str | Path) -> str:
    """Gèle le manifeste en JSON canonique immuable ; retourne son SHA-256.

    Délègue à :func:`aion.prereg.freeze` : mêmes garanties (clés triées,
    ré-écriture d'un contenu différent refusée, re-gel idempotent). Le hash
    retourné est le ``data_manifest_sha256`` de la run-card.
    """
    if "files" not in manifest or not manifest["files"]:
        raise ValueError("Manifeste invalide : clé 'files' absente ou vide.")
    return freeze(manifest, path)


def verify_manifest(path: str | Path, base_dir: str | Path | None = None,
                    expected_sha256: str | None = None) -> dict:
    """Re-vérifie les octets sur disque contre un manifeste gelé.

    Charge le manifeste (en vérifiant son propre hash si ``expected_sha256``
    est fourni — un manifeste altéré disqualifie tout), puis re-hache chaque
    fichier sous ``base_dir``.

    Retour (dict) : « ok » (bool global), « verified » (noms conformes),
    « missing » (fichiers absents), « modified » (hash ou taille différents).
    La politique du projet : ``ok=False`` ⇒ le run est requalifié
    exploratoire, quoi qu'il arrive ensuite.
    """
    manifest = load_frozen(path, expected_sha256=expected_sha256)
    base = Path(base_dir or ".").resolve()
    verified: list[str] = []
    missing: list[str] = []
    modified: list[str] = []
    for name, entry in sorted(manifest["files"].items()):
        f = base / entry["path"]
        if not f.is_file():
            missing.append(name)
            continue
        if (os.path.getsize(f) != entry["size_bytes"]
                or file_sha256(f) != entry["sha256"]):
            modified.append(name)
        else:
            verified.append(name)
    return {
        "ok": not missing and not modified,
        "verified": verified,
        "missing": missing,
        "modified": modified,
        "n_files": len(manifest["files"]),
    }
