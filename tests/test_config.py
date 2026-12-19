"""Тесты загрузки и валидации конфигурации."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import load_config


def test_load_default_config() -> None:
    config = load_config()
    assert config.data.n_folds == 3
    assert config.data.val_size == 20000
    assert len(config.inference.class_names) == 4
    assert config.inference.model_version


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", "custom/model.cbm")
    monkeypatch.setenv("SPATIAL_REF_PATH", "custom/spatial.npz")
    monkeypatch.setenv("MODEL_VERSION", "v9.9.9")

    config = load_config()
    assert config.inference.model_path == "custom/model.cbm"
    assert config.inference.spatial_ref_path == "custom/spatial.npz"
    assert config.inference.model_version == "v9.9.9"


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


def test_empty_model_version_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    bad_cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    bad_cfg["inference"]["model_version"] = "   "

    bad_path = tmp_path / "bad_config.yaml"
    bad_path.write_text(yaml.safe_dump(bad_cfg, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(bad_path)
