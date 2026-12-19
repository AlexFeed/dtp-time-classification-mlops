"""Регистрация исходного 3-табличного датасета (v1.0.0) в ClearML."""

from __future__ import annotations

import sys
from pathlib import Path

from clearml import Dataset

from src.config import PROJECT_ROOT, load_config


def main() -> None:
    config = load_config()

    # Берём папку из аргумента CLI, иначе используем data.raw_dir из конфига
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(config.data.raw_dir)
    if not raw_dir.is_absolute() and not raw_dir.exists():
        raw_dir = PROJECT_ROOT / raw_dir
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Папка с исходными данными не найдена: {raw_dir}. "
            f"Положите файлы в {config.data.raw_dir} или передайте путь аргументом."
        )

    files = [raw_dir / name for name in config.data.raw_files]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Не найдены исходные файлы: {missing}")

    dataset = Dataset.create(
        dataset_name=config.clearml.dataset_name,
        dataset_project=config.clearml.dataset_project,
        dataset_version=config.clearml.raw_version,
        description="Post-EDA 3-table traffic accident dataset (Moscow, 2020) from 2020.xlsx",
    )
    for file_path in files:
        dataset.add_files(path=str(file_path))

    dataset.upload()
    dataset.finalize()

    print(f"Готово! Датасет v{config.clearml.raw_version} загружен. Dataset ID: {dataset.id}")


if __name__ == "__main__":
    main()
