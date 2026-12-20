"""Скачивает runtime-артефакты финальной модели из ClearML по данным из configs/config.yaml."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from clearml import Model, Task

from src.config import PROJECT_ROOT, load_config


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _find_model(project_name: str, model_name: str) -> Model:
    """Находит последнюю модель по проекту и имени из конфига (или по CLEARML_MODEL_ID)."""
    if model_id := os.getenv("CLEARML_MODEL_ID"):
        return Model(model_id=model_id)

    models = Model.query_models(
        project_name=project_name,
        model_name=model_name,
        only_published=False,
        max_results=10,
    )
    if not models:
        raise LookupError(
            f"Модель '{model_name}' не найдена в проекте ClearML '{project_name}'."
        )
    # query_models возвращает список по убыванию даты создания — берём самую свежую запись
    return models[0]


def main() -> None:
    config = load_config()
    model_name = f"dtp-catboost-{config.inference.model_version}"

    model_dst = _resolve_path(config.inference.model_path)
    spatial_dst = _resolve_path(config.inference.spatial_ref_path)
    metadata_dst = _resolve_path(config.train.artifacts_dir) / "model_metadata.json"

    for path in (model_dst, spatial_dst, metadata_dst):
        path.parent.mkdir(parents=True, exist_ok=True)

    clearml_model = _find_model(config.clearml.project_name, model_name)
    print(f"Скачивание модели '{model_name}' (model_id={clearml_model.id})...")
    model_local = Path(clearml_model.get_local_copy(raise_on_error=True))
    shutil.copy2(model_local, model_dst)
    print(f"Модель сохранена: {model_dst}")

    task_id = os.getenv("CLEARML_FINAL_TASK_ID") or clearml_model.task
    if not task_id:
        raise RuntimeError(f"У модели {clearml_model.id} не найдена связанная задача ClearML.")

    print(f"Скачивание артефактов из связанной задачи (task_id={task_id})...")
    task = Task.get_task(task_id=task_id)

    metadata_local = Path(task.artifacts["model_metadata"].get_local_copy(raise_on_error=True))
    shutil.copy2(metadata_local, metadata_dst)
    print(f"Метаданные сохранены: {metadata_dst}")

    spatial_local = Path(task.artifacts["spatial_density_ref"].get_local_copy(raise_on_error=True))
    shutil.copy2(spatial_local, spatial_dst)
    print(f"Spatial-артефакт сохранён: {spatial_dst}")


if __name__ == "__main__":
    main()
