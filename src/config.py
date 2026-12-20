"""Загрузка конфигурации из YAML и переменных окружения (.env)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ClearMLConfig(BaseModel):
    project_name: str
    dataset_project: str
    dataset_name: str
    raw_version: str
    merged_version: str
    features_version: str


class DataConfig(BaseModel):
    raw_dir: str
    processed_dir: str
    folds_dir: str
    raw_files: list[str]
    split_date: str
    n_folds: int = Field(gt=0)
    val_size: int = Field(gt=0)


class TrainConfig(BaseModel):
    task_type: str = "CPU"
    random_seed: int = 42
    thread_count: int = -1
    verbose_folds: bool | int = False
    verbose_final: bool | int = 100
    early_stopping_rounds: int = Field(default=100, gt=0)
    folds_max_iterations: int = Field(default=3000, gt=0)
    final_iter_multiplier: float = Field(default=1.2, gt=0)
    artifacts_dir: str
    base_params: dict[str, Any]
    tuned_params: dict[str, Any]
    drop_cols: list[str] = Field(default_factory=list)


class InferenceConfig(BaseModel):
    model_path: str
    spatial_ref_path: str
    model_version: str
    class_names: list[str] = Field(min_length=4, max_length=4)

    @field_validator("model_path", "spatial_ref_path", "model_version")
    @classmethod
    def not_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Обязательный параметр inference не может быть пустым.")
        return value


class AppConfig(BaseModel):
    clearml: ClearMLConfig
    data: DataConfig
    train: TrainConfig
    inference: InferenceConfig


def _load_dotenv(env_path: Path | None = None) -> None:
    """Читает .env в os.environ, если файл существует (не перезаписывает уже заданные env)."""
    resolved_env = env_path or (PROJECT_ROOT / ".env")
    if not resolved_env.exists():
        return
    for line in resolved_env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key, value)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Загружает конфиг из YAML, проверяет поля и применяет overrides из окружения."""
    _load_dotenv()

    path = Path(config_path or os.getenv("CONFIG_PATH", "configs/config.yaml"))
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = AppConfig(**data)

    if model_path := os.getenv("MODEL_PATH"):
        config.inference.model_path = model_path
    if spatial_ref_path := os.getenv("SPATIAL_REF_PATH"):
        config.inference.spatial_ref_path = spatial_ref_path
    if model_version := os.getenv("MODEL_VERSION"):
        config.inference.model_version = model_version

    return config
