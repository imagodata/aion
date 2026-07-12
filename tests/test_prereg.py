"""Tests de aion.prereg — pré-enregistrement gelé.

Comportements calibrables vérifiés :
  - aller-retour freeze/load_frozen (contrôle positif) ;
  - détection de toute modification post-gel (contrôle négatif :
    un fichier altéré ne passe ni verify ni load_frozen) ;
  - valeur théorique retrouvée : le hash retourné par freeze est exactement
    le SHA-256 des octets écrits, et il est déterministe (indépendant de
    l'ordre d'insertion des clés).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from aion import prereg


CONFIG = {
    "module": "ccc",
    "scales_rad": [[0.01, 0.02], [0.02, 0.02]],
    "match_radius_rad": 0.0175,
    "n_sims": 100,
    "seed": 42,
    "data_version": "Planck PR3 SMICA",
    "seuils": {"z_candidat": 3.0, "clipping_sigma": 5.0},
}


# ---------------------------------------------------------------- aller-retour

def test_freeze_load_roundtrip(tmp_path):
    """Contrôle positif : la config rechargée est identique à la config gelée."""
    path = tmp_path / "prereg" / "ccc_v1.json"
    sha = prereg.freeze(CONFIG, path)
    assert path.exists()
    loaded = prereg.load_frozen(path, expected_sha256=sha)
    assert loaded == CONFIG


def test_freeze_returns_sha256_of_written_bytes(tmp_path):
    """Valeur théorique : le hash retourné = SHA-256 exact du fichier écrit."""
    path = tmp_path / "cfg.json"
    sha = prereg.freeze(CONFIG, path)
    assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == prereg.file_sha256(path)


def test_hash_deterministic_independent_of_key_order(tmp_path):
    """Deux dicts égaux mais insérés dans des ordres différents → même hash."""
    a = {"x": 1, "y": [2, 3], "z": {"a": 1, "b": 2}}
    b = {"z": {"b": 2, "a": 1}, "y": [2, 3], "x": 1}
    sha_a = prereg.freeze(a, tmp_path / "a.json")
    sha_b = prereg.freeze(b, tmp_path / "b.json")
    assert sha_a == sha_b
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_unicode_preserved(tmp_path):
    """ensure_ascii=False : les accents survivent à l'aller-retour."""
    cfg = {"description": "échelles angulaires ≤ 0,08 rad — gelées"}
    path = tmp_path / "uni.json"
    sha = prereg.freeze(cfg, path)
    assert "échelles" in path.read_text(encoding="utf-8")
    assert prereg.load_frozen(path, sha) == cfg


def test_numpy_values_serialized_via_tolist(tmp_path):
    """Les scalaires/tableaux numpy passent par tolist() (duck-typing)."""
    cfg = {"seed": np.int64(7), "radii": np.array([0.01, 0.02]),
           "amp": np.float64(3.0)}
    path = tmp_path / "np.json"
    sha = prereg.freeze(cfg, path)
    loaded = prereg.load_frozen(path, sha)
    assert loaded == {"seed": 7, "radii": [0.01, 0.02], "amp": 3.0}


# --------------------------------------------------------- détection de fraude

def test_verify_intact_then_tampered(tmp_path):
    """verify : True sur fichier intact, False après modification d'un octet."""
    path = tmp_path / "cfg.json"
    sha = prereg.freeze(CONFIG, path)
    assert prereg.verify(path, sha) is True
    assert prereg.verify(path, sha.upper()) is True  # insensible à la casse

    # altération post-gel : changer un seuil dans le fichier
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"z_candidat": 3.0', '"z_candidat": 2.0'),
                    encoding="utf-8")
    assert prereg.verify(path, sha) is False


def test_load_frozen_raises_on_modified_file(tmp_path):
    """load_frozen avec hash pré-enregistré lève si le fichier a changé."""
    path = tmp_path / "cfg.json"
    sha = prereg.freeze(CONFIG, path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("100", "101"), encoding="utf-8")
    with pytest.raises(ValueError, match="pré-enregistré"):
        prereg.load_frozen(path, expected_sha256=sha)
    # sans hash fourni, le chargement reste possible (mode exploratoire)
    assert prereg.load_frozen(path)["n_sims"] == 101


def test_load_frozen_without_hash_skips_check(tmp_path):
    path = tmp_path / "cfg.json"
    prereg.freeze(CONFIG, path)
    assert prereg.load_frozen(path) == CONFIG


def test_verify_missing_file_raises(tmp_path):
    """Un registre absent n'est pas un registre intact : FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        prereg.verify(tmp_path / "absent.json", "0" * 64)


# ------------------------------------------------------------- immutabilité

def test_freeze_is_idempotent_for_identical_config(tmp_path):
    path = tmp_path / "cfg.json"
    sha1 = prereg.freeze(CONFIG, path)
    sha2 = prereg.freeze(dict(CONFIG), path)  # même contenu, re-gel OK
    assert sha1 == sha2


def test_freeze_refuses_to_overwrite_different_config(tmp_path):
    """Une config gelée est immuable : pas d'écrasement silencieux."""
    path = tmp_path / "cfg.json"
    prereg.freeze(CONFIG, path)
    other = dict(CONFIG, n_sims=999)
    with pytest.raises(FileExistsError, match="immuable"):
        prereg.freeze(other, path)
    # le fichier d'origine n'a pas été touché
    assert prereg.load_frozen(path)["n_sims"] == 100


# ------------------------------------------------------------ garde-fous API

def test_freeze_rejects_non_dict(tmp_path):
    with pytest.raises(TypeError, match="dict"):
        prereg.freeze([1, 2, 3], tmp_path / "bad.json")


def test_freeze_rejects_non_serializable_values(tmp_path):
    with pytest.raises(TypeError, match="non sérialisable"):
        prereg.freeze({"fn": lambda x: x}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_load_frozen_rejects_non_dict_json(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="dict"):
        prereg.load_frozen(path)


# ------------------------------------------------------------ convention git

def test_git_tag_convention(tmp_path):
    """Tag = aion-prereg-<sha256[:8]> (convention documentée du projet)."""
    sha = prereg.freeze(CONFIG, tmp_path / "cfg.json")
    tag = prereg.git_tag(sha)
    assert tag == f"aion-prereg-{sha[:8]}"
    assert tag.startswith(prereg.TAG_PREFIX)
    assert len(tag) == len(prereg.TAG_PREFIX) + 8


def test_git_tag_rejects_invalid_hash():
    with pytest.raises(ValueError):
        prereg.git_tag("xyz")


def _init_git_repo(root):
    """Dépôt git jetable avec identité locale et un premier commit."""
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True,
                       capture_output=True)

    git("init", "-q")
    git("config", "user.name", "AION Test")
    git("config", "user.email", "aion@test.invalid")
    (root / "prereg.json").write_text("{}\n", encoding="utf-8")
    git("add", "prereg.json")
    git("commit", "-q", "-m", "gel de la config")
    return git


def test_create_git_tag_creates_annotated_tag(tmp_path):
    """Contrôle positif : le tag existe réellement et pointe sur HEAD."""
    import subprocess

    _init_git_repo(tmp_path)
    sha = prereg.freeze(CONFIG, tmp_path / "cfg.json")
    tag = prereg.create_git_tag(sha, repo=tmp_path)
    assert tag == prereg.git_tag(sha)
    listed = subprocess.run(["git", "tag", "-l", tag], cwd=tmp_path,
                            capture_output=True, text=True).stdout.strip()
    assert listed == tag
    # tag annoté : l'objet est de type 'tag', pas 'commit'
    obj_type = subprocess.run(["git", "cat-file", "-t", tag], cwd=tmp_path,
                              capture_output=True, text=True).stdout.strip()
    assert obj_type == "tag"


def test_create_git_tag_refuses_existing_tag(tmp_path):
    """Immutabilité : un tag de pré-enregistrement ne se déplace jamais."""
    _init_git_repo(tmp_path)
    sha = prereg.freeze(CONFIG, tmp_path / "cfg.json")
    prereg.create_git_tag(sha, repo=tmp_path)
    with pytest.raises(RuntimeError, match="échoué"):
        prereg.create_git_tag(sha, repo=tmp_path)


def test_create_git_tag_outside_repo_raises(tmp_path):
    with pytest.raises(RuntimeError):
        prereg.create_git_tag("a" * 64, repo=tmp_path)


# ---------------------------------------------------------------- run-card

def test_run_card_on_clean_repo(tmp_path):
    """Arbre propre : la run-card capture commit, hashes et seed."""
    import subprocess

    git = _init_git_repo(tmp_path)
    sha_cfg = prereg.freeze(CONFIG, tmp_path / "cfg.json")
    # protocole réel : la config gelée est COMMITÉE avant le run — un
    # fichier non suivi rend l'arbre sale et la run-card le refuse
    git("add", "cfg.json")
    git("commit", "-q", "-m", "gel de la config d'analyse")
    card = prereg.run_card(sha_cfg, seed=42, repo=tmp_path,
                           data_manifest_sha256="B" * 64)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path,
                          capture_output=True, text=True).stdout.strip()
    assert card["code_commit_sha"] == head
    assert card["code_dirty"] is False
    assert card["config_sha256"] == sha_cfg
    assert card["data_manifest_sha256"] == "b" * 64
    assert card["seed"] == 42
    # la run-card est elle-même gelable (sérialisable JSON)
    prereg.freeze(card, tmp_path / "runcard.json")


def test_run_card_refuses_dirty_tree(tmp_path):
    """Arbre sale : refus par défaut ; allow_dirty marque code_dirty=True."""
    _init_git_repo(tmp_path)
    (tmp_path / "prereg.json").write_text("{'modif': 1}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sale"):
        prereg.run_card("a" * 64, seed=1, repo=tmp_path)
    card = prereg.run_card("a" * 64, seed=1, repo=tmp_path, allow_dirty=True)
    assert card["code_dirty"] is True


def test_run_card_outside_repo_raises(tmp_path):
    with pytest.raises(RuntimeError, match="git"):
        prereg.run_card("a" * 64, seed=1, repo=tmp_path)
