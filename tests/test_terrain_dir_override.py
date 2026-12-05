"""Terrain loader: $FTR_TERRAIN_DIR overrides the package asset tree (shared generated courses)."""
import os
from pathlib import Path

import ftr_envs.assets.terrain.terrain as T

PKG = Path(T.__file__).parent


def test_unset_uses_package_tree(monkeypatch):
    monkeypatch.delenv("FTR_TERRAIN_DIR", raising=False)
    assert T._terrain_dir() == PKG


def test_env_dir_wins_when_it_exists(tmp_path, monkeypatch):
    import shutil
    (tmp_path / "config").mkdir()
    shutil.copy(PKG / "config" / sorted(os.listdir(PKG / "config"))[0], tmp_path / "config")
    monkeypatch.setenv("FTR_TERRAIN_DIR", str(tmp_path))
    assert T._terrain_dir() == tmp_path
    # list_all reflects the overridden tree
    assert T.Terrain.list_all()


def test_missing_env_dir_falls_back(monkeypatch):
    monkeypatch.setenv("FTR_TERRAIN_DIR", "/nonexistent/no/such/dir")
    assert T._terrain_dir() == PKG


def test_terrain_loads_config_from_override(tmp_path, monkeypatch):
    import shutil
    name = sorted(os.listdir(PKG / "config"))[0].removesuffix(".yaml")
    shutil.copytree(PKG / "config", tmp_path / "config", dirs_exist_ok=True)
    for sub in ("usd", "birth", "map"):
        (tmp_path / sub).mkdir()
        for f in (PKG / sub).glob(f"{name}*"):
            os.symlink(f, tmp_path / sub / f.name)
    monkeypatch.setenv("FTR_TERRAIN_DIR", str(tmp_path))
    t = T.Terrain(name)
    assert t.config is not None
