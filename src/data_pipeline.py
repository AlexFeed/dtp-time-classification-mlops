"""Сквозной пайплайн данных: ClearML v1.0.0 -> merge_clean (v1.1.0) -> FE + split (v2.0.0)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from clearml import Dataset
from sklearn.model_selection import TimeSeriesSplit

from src.config import PROJECT_ROOT, AppConfig, load_config
from src.feature_engineering import (
    SpatialDensityEstimator,
    add_post_merge_features,
    select_model_features,
)
from src.merge_clean import merge_and_clean


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_raw_tables(config: AppConfig) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Скачивает v1.0.0 из ClearML и загружает 3 исходные таблицы."""
    raw_ds = Dataset.get(
        dataset_project=config.clearml.dataset_project,
        dataset_name=config.clearml.dataset_name,
        dataset_version=config.clearml.raw_version,
    )
    local_dir = Path(raw_ds.get_local_copy())
    df_dtp = pd.read_parquet(local_dir / "df_dtp.parquet")
    df_participants = pd.read_parquet(local_dir / "df_participants.parquet")
    df_ts = pd.read_parquet(local_dir / "df_ts.parquet")
    print(
        f"Загружен v{config.clearml.raw_version} (ID: {raw_ds.id}): "
        f"dtp={len(df_dtp):,}, participants={len(df_participants):,}, ts={len(df_ts):,}"
    )
    return raw_ds.id, df_dtp, df_participants, df_ts


def _register_dataset(
    config: AppConfig,
    version: str,
    parent_id: str,
    files: list[Path],
    description: str,
) -> str:
    """Создаёт и загружает новую версию датасета в ClearML с привязкой к родителю."""
    ds = Dataset.create(
        dataset_name=config.clearml.dataset_name,
        dataset_project=config.clearml.dataset_project,
        dataset_version=version,
        parent_datasets=[parent_id],
        description=description,
    )
    for file_path in files:
        ds.add_files(path=str(file_path))
    ds.upload()
    ds.finalize()
    print(f"Зарегистрирован ClearML Dataset v{version}. Dataset ID: {ds.id}")
    return ds.id


def main() -> None:
    config = load_config()
    processed_dir = _resolve_path(config.data.processed_dir)
    folds_dir = _resolve_path(config.data.folds_dir)
    spatial_ref_path = _resolve_path(config.inference.spatial_ref_path)
    processed_dir.mkdir(parents=True, exist_ok=True)
    folds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загружаем сырые 3 таблицы из ClearML (источник истины)
    raw_ds_id, df_dtp, df_participants, df_ts = _load_raw_tables(config)

    # 2. Этапы 2–3: merge + очистка заглушек -> ClearML v1.1.0
    df_merged_clean = merge_and_clean(df_dtp, df_participants, df_ts)
    merged_path = processed_dir / "df_merged_clean.parquet"
    df_merged_clean.to_parquet(merged_path, index=False)
    print(f"df_merged_clean сохранён: {df_merged_clean.shape} -> {merged_path}")

    merged_ds_id = _register_dataset(
        config=config,
        version=config.clearml.merged_version,
        parent_id=raw_ds_id,
        files=[merged_path],
        description="Merged and cleaned dataset (stages 2-3, before post-merge FE).",
    )

    # 3. Этап 4: календарные, гео-, кросс-фичи и target
    df_fe = add_post_merge_features(df_merged_clean, include_target=True)
    df_fe = df_fe.sort_values(["moment_date", "moment_time"]).reset_index(drop=True)

    # 4. Хронологический split на dev / hold-out test
    dev_mask = df_fe["moment_date"] < config.data.split_date
    df_dev = df_fe.loc[dev_mask].reset_index(drop=True)
    df_test = df_fe.loc[~dev_mask].reset_index(drop=True)

    y_dev = df_dev["target"].reset_index(drop=True)
    y_test = df_test["target"].reset_index(drop=True)

    # Сразу после сплита удаляем moment_date, moment_time, target и REDUNDANT_PDD_COL.
    # Дрейфовые признаки (drop_cols) оставляем в v2.0.0 для ablation-эксперимента в train.py.
    X_dev = select_model_features(df_dev, drop_cols=[])
    X_test = select_model_features(df_test, drop_cols=[])
    print(f"Split по {config.data.split_date}: dev={X_dev.shape}, test={X_test.shape}")

    # 5. TimeSeriesSplit внутри dev + BallTree Spatial Density без утечки
    tscv = TimeSeriesSplit(n_splits=config.data.n_folds, test_size=config.data.val_size)
    v2_files: list[Path] = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_dev), start=1):
        X_tr, y_tr = X_dev.iloc[train_idx], y_dev.iloc[train_idx]
        X_va, y_va = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

        density = SpatialDensityEstimator().fit(X_tr)
        X_tr_geo = density.transform(X_tr, is_train=True)
        X_va_geo = density.transform(X_va, is_train=False)

        tr_path = folds_dir / f"fold_{fold}_train.parquet"
        va_path = folds_dir / f"fold_{fold}_val.parquet"
        X_tr_geo.assign(target=y_tr.to_numpy()).to_parquet(tr_path, index=False)
        X_va_geo.assign(target=y_va.to_numpy()).to_parquet(va_path, index=False)
        v2_files.extend([tr_path, va_path])
        print(f"Fold {fold} сохранён: train={X_tr_geo.shape}, val={X_va_geo.shape}")

    # 6. Финальный SpatialDensityEstimator на всём dev -> сохраняем ref-координаты для /predict
    final_density = SpatialDensityEstimator().fit(X_dev)
    X_dev_geo = final_density.transform(X_dev, is_train=True)
    X_test_geo = final_density.transform(X_test, is_train=False)
    final_density.save(spatial_ref_path)

    final_dev_path = folds_dir / "final_dev.parquet"
    final_test_path = folds_dir / "final_test.parquet"
    X_dev_geo.assign(target=y_dev.to_numpy()).to_parquet(final_dev_path, index=False)
    X_test_geo.assign(target=y_test.to_numpy()).to_parquet(final_test_path, index=False)
    v2_files.extend([final_dev_path, final_test_path, spatial_ref_path])

    _register_dataset(
        config=config,
        version=config.clearml.features_version,
        parent_id=merged_ds_id,
        files=v2_files,
        description=(
            f"Feature-engineered dataset (split_date={config.data.split_date}, "
            f"n_folds={config.data.n_folds}, val_size={config.data.val_size}) "
            "with leak-free BallTree Spatial Density features and spatial_density_ref.npz."
        ),
    )


if __name__ == "__main__":
    main()
