"""Tests de aion.data.manifest — manifeste de données par checksums (W2).

Comportements calibrables :
  - aller-retour build/save/verify sur fichiers intacts (contrôle positif) ;
  - détection d'un fichier modifié ou manquant (contrôle négatif) ;
  - portabilité : chemins relatifs à base_dir, refus des chemins hors racine.
"""
from __future__ import annotations

import pytest

from aion.data.manifest import build_manifest, save_manifest, verify_manifest


def _make_data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "map.fits").write_bytes(b"FITS-BYTES-v1" * 100)
    (d / "mask.fits").write_bytes(b"MASK-BYTES" * 50)
    return d


def test_roundtrip_intact(tmp_path):
    d = _make_data(tmp_path)
    manifest = build_manifest({"map": d / "map.fits", "mask": d / "mask.fits"},
                              base_dir=tmp_path,
                              provenance={"map": {"url": "https://pla.esac."
                                                  "esa.int/...", "version":
                                                  "R3.00"}})
    assert manifest["files"]["map"]["path"] == "data/map.fits"
    assert manifest["files"]["map"]["provenance"]["version"] == "R3.00"
    sha = save_manifest(manifest, tmp_path / "prereg" / "manifest_v1.json")
    report = verify_manifest(tmp_path / "prereg" / "manifest_v1.json",
                             base_dir=tmp_path, expected_sha256=sha)
    assert report["ok"] is True
    assert sorted(report["verified"]) == ["map", "mask"]
    assert report["missing"] == [] and report["modified"] == []


def test_detecte_modification_et_absence(tmp_path):
    d = _make_data(tmp_path)
    manifest = build_manifest({"map": d / "map.fits", "mask": d / "mask.fits"},
                              base_dir=tmp_path)
    sha = save_manifest(manifest, tmp_path / "manifest.json")

    (d / "map.fits").write_bytes(b"FITS-BYTES-v2" * 100)   # altéré, même taille
    (d / "mask.fits").unlink()                              # disparu
    report = verify_manifest(tmp_path / "manifest.json", base_dir=tmp_path,
                             expected_sha256=sha)
    assert report["ok"] is False
    assert report["modified"] == ["map"]
    assert report["missing"] == ["mask"]


def test_garde_fous(tmp_path):
    d = _make_data(tmp_path)
    with pytest.raises(ValueError, match="vide"):
        build_manifest({}, base_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="absent"):
        build_manifest({"x": d / "inexistant.fits"}, base_dir=tmp_path)
    outside = tmp_path.parent / "ailleurs.fits"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="hors de base_dir"):
        build_manifest({"x": outside}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="files"):
        save_manifest({"pas_files": {}}, tmp_path / "bad.json")
