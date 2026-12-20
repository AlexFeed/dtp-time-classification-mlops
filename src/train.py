"""Обучение 4 сравнимых экспериментов на 3 фолдах и финальной модели в ClearML."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
from clearml import Dataset, OutputModel, Task
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import TimeSeriesSplit

from src.config import PROJECT_ROOT, AppConfig, load_config
from src.feature_engineering import build_target, select_model_features


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_xy(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(path)
    return df.drop(columns=["target"]), df["target"].astype(int)


def _cat_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "string", "category"]).columns.tolist()


def _load_v1_data(config: AppConfig) -> dict[str, Any]:
    """Скачивает v1.1.0 (df_merged_clean) из ClearML и строит те же фолды без FE."""
    ds = Dataset.get(
        dataset_project=config.clearml.dataset_project,
        dataset_name=config.clearml.dataset_name,
        dataset_version=config.clearml.merged_version,
    )
    df = pd.read_parquet(Path(ds.get_local_copy()) / "df_merged_clean.parquet")
    df["moment_date"] = pd.to_datetime(df["moment_date"])
    df["target"] = build_target(df["moment_time"])
    df = df.sort_values(["moment_date", "moment_time"]).reset_index(drop=True)

    dev_mask = df["moment_date"] < config.data.split_date
    df_dev = df.loc[dev_mask].reset_index(drop=True)
    df_test = df.loc[~dev_mask].reset_index(drop=True)

    y_dev = df_dev["target"].astype(int)
    y_test = df_test["target"].astype(int)
    X_dev = select_model_features(df_dev, drop_cols=[])
    X_test = select_model_features(df_test, drop_cols=[])

    tscv = TimeSeriesSplit(n_splits=config.data.n_folds, test_size=config.data.val_size)
    folds = [
        {
            "X_train": X_dev.iloc[tr],
            "y_train": y_dev.iloc[tr],
            "X_val": X_dev.iloc[va],
            "y_val": y_dev.iloc[va],
        }
        for tr, va in tscv.split(X_dev)
    ]
    return {
        "dataset_id": ds.id,
        "folds": folds,
        "X_dev": X_dev,
        "y_dev": y_dev,
        "X_test": X_test,
        "y_test": y_test,
    }


def _load_v2_data(config: AppConfig) -> dict[str, Any]:
    """Скачивает v2.0.0 из ClearML (готовые фолды, dev/test и spatial_density_ref.npz)."""
    ds = Dataset.get(
        dataset_project=config.clearml.dataset_project,
        dataset_name=config.clearml.dataset_name,
        dataset_version=config.clearml.features_version,
    )
    local_dir = Path(ds.get_local_copy())

    folds = []
    for i in range(1, config.data.n_folds + 1):
        X_tr, y_tr = _load_xy(local_dir / f"fold_{i}_train.parquet")
        X_va, y_va = _load_xy(local_dir / f"fold_{i}_val.parquet")
        folds.append({"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va})

    X_dev, y_dev = _load_xy(local_dir / "final_dev.parquet")
    X_test, y_test = _load_xy(local_dir / "final_test.parquet")
    return {
        "dataset_id": ds.id,
        "spatial_ref": local_dir / "spatial_density_ref.npz",
        "folds": folds,
        "X_dev": X_dev,
        "y_dev": y_dev,
        "X_test": X_test,
        "y_test": y_test,
    }


def _evaluate_on_folds(
    folds: list[dict[str, Any]],
    params: dict[str, Any],
    drop_cols: list[str],
    config: AppConfig,
) -> dict[str, float | int]:
    """Оценивает одну конфигурацию CatBoost на 3 хронологических фолдах."""
    cb_params = {
        **params,
        "iterations": max(int(params.get("iterations", 1500)), config.train.folds_max_iterations),
        "random_seed": config.train.random_seed,
        "thread_count": config.train.thread_count,
        "verbose": config.train.verbose_folds,
        "allow_writing_files": False,  # Не создаём временную папку catboost_info
        "task_type": config.train.task_type,
    }

    t0 = time.perf_counter()
    macro_f1s, night_f1s, top2_accs, best_iters = [], [], [], []
    for fold in folds:
        X_tr = fold["X_train"].drop(columns=drop_cols, errors="ignore")
        X_va = fold["X_val"].drop(columns=drop_cols, errors="ignore")
        y_tr, y_va = fold["y_train"], fold["y_val"]
        cats = _cat_cols(X_tr)

        train_pool = catboost.Pool(X_tr, y_tr, cat_features=cats)
        val_pool = catboost.Pool(X_va, y_va, cat_features=cats)

        model = catboost.CatBoostClassifier(**cb_params)
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=config.train.early_stopping_rounds,
            use_best_model=True,
        )

        probs = model.predict_proba(val_pool)
        preds = probs.argmax(axis=1)

        macro_f1s.append(float(f1_score(y_va, preds, average="macro")))
        night_f1s.append(float(f1_score(y_va, preds, average=None, labels=[0, 1, 2, 3])[0]))
        top2_accs.append(float(top_k_accuracy_score(y_va, probs, k=2, labels=[0, 1, 2, 3])))
        best_iters.append(int(model.get_best_iteration()))

    metrics: dict[str, float | int] = {
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "mean_night_f1": float(np.mean(night_f1s)),
        "mean_top2_acc": float(np.mean(top2_accs)),
        "avg_best_iter": int(np.mean(best_iters)),
        "train_time_sec": round(time.perf_counter() - t0, 2),
    }
    for idx, f1_val in enumerate(macro_f1s, start=1):
        metrics[f"fold_{idx}_f1"] = f1_val
    return metrics


def _log_experiment(config: AppConfig, exp: dict[str, Any], metrics: dict[str, float | int]) -> str:
    """Создаёт отдельный ClearML Task для эксперимента и логирует параметры с метриками."""
    task = Task.init(
        project_name=config.clearml.project_name,
        task_name=exp["name"],
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
    )
    task.connect(
        {
            "experiment": exp["name"],
            "dataset_version": exp["dataset_version"],
            "dataset_id": exp["data"]["dataset_id"],
            "drop_cols": exp["drop_cols"],
            "task_type": config.train.task_type,
            "params": exp["params"],
        }
    )

    logger = task.get_logger()
    summary_metrics: dict[str, float | int] = {}
    for name, value in metrics.items():
        if name.startswith("fold_"):
            fold_idx = int(name.split("_")[1])
            logger.report_scalar("cv_folds", "macro_f1", float(value), iteration=fold_idx)
        else:
            summary_metrics[name] = value
            logger.report_single_value(name, float(value))

    if summary_metrics:
        logger.report_table(
            title="cv_summary",
            series=exp["name"],
            iteration=0,
            table_plot=pd.DataFrame([summary_metrics]),
        )

    task_id = task.id
    task.close()
    return task_id


def _train_final_model(
    config: AppConfig,
    best_exp: dict[str, Any],
    best_metrics: dict[str, float | int],
    spatial_ref_src: Path,
    comparison_path: Path,
) -> None:
    """Обучает лучшую конфигурацию на полном dev, оценивает на test и грузит в Registry."""
    data = best_exp["data"]
    drop_cols: list[str] = best_exp["drop_cols"]

    X_dev = data["X_dev"].drop(columns=drop_cols, errors="ignore")
    X_test = data["X_test"].drop(columns=drop_cols, errors="ignore")
    y_dev, y_test = data["y_dev"], data["y_test"]
    cats = _cat_cols(X_dev)

    # На полном dev строк больше, чем в фолдах, поэтому берём запас к avg_best_iter
    multiplier = config.train.final_iter_multiplier
    final_iters = max(1, int(round(int(best_metrics["avg_best_iter"]) * multiplier)))
    final_params = {
        **best_exp["params"],
        "iterations": final_iters,
        "random_seed": config.train.random_seed,
        "thread_count": config.train.thread_count,
        "verbose": config.train.verbose_final,
        "allow_writing_files": False,
        "task_type": config.train.task_type,
    }

    task = Task.init(
        project_name=config.clearml.project_name,
        task_name=f"final_model_{best_exp['name']}",
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        output_uri=True,
    )
    task.connect(
        {
            "selected_experiment": best_exp["name"],
            "selection_criterion": "max mean_macro_f1 on 3 TimeSeriesSplit folds",
            "dataset_version": best_exp["dataset_version"],
            "dataset_id": data["dataset_id"],
            "drop_cols": drop_cols,
            "final_iter_multiplier": multiplier,
            "final_iterations": final_iters,
            "n_features": X_dev.shape[1],
            "params": final_params,
        }
    )

    print(
        f"\nОбучение финальной модели ({best_exp['name']}) на {len(X_dev):,} строках "
        f"({final_iters} итераций, {X_dev.shape[1]} признаков)..."
    )
    t0 = time.perf_counter()
    model = catboost.CatBoostClassifier(**final_params)
    model.fit(catboost.Pool(X_dev, y_dev, cat_features=cats))
    train_time_sec = round(time.perf_counter() - t0, 2)

    # Единственная оценка на неприкосновенном hold-out test (ноябрь–декабрь 2020)
    test_probs = model.predict_proba(catboost.Pool(X_test, y_test, cat_features=cats))
    test_preds = test_probs.argmax(axis=1)

    dummy_t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev)
    dummy_train_time_sec = round(time.perf_counter() - dummy_t0, 4)
    dummy_probs = dummy.predict_proba(X_test)
    dummy_preds = dummy.predict(X_test)

    test_metrics = {
        "macro_f1": float(f1_score(y_test, test_preds, average="macro")),
        "night_f1": float(f1_score(y_test, test_preds, average=None, labels=[0, 1, 2, 3])[0]),
        "top2_acc": float(top_k_accuracy_score(y_test, test_probs, k=2, labels=[0, 1, 2, 3])),
        "train_time_sec": train_time_sec,
    }
    dummy_metrics = {
        "macro_f1": float(f1_score(y_test, dummy_preds, average="macro")),
        "night_f1": float(f1_score(y_test, dummy_preds, average=None, labels=[0, 1, 2, 3])[0]),
        "top2_acc": float(top_k_accuracy_score(y_test, dummy_probs, k=2, labels=[0, 1, 2, 3])),
        "train_time_sec": dummy_train_time_sec,
    }

    logger = task.get_logger()
    for name, val in test_metrics.items():
        logger.report_single_value(name, float(val))

    holdout_table = pd.DataFrame(
        [
            {"model": f"CatBoost ({best_exp['name']})", **test_metrics},
            {"model": "DummyClassifier (most_frequent)", **dummy_metrics},
        ]
    )
    logger.report_table(
        title="holdout_comparison",
        series="test_metrics",
        iteration=0,
        table_plot=holdout_table,
    )

    if comparison_path.exists():
        comparison_rows = json.loads(comparison_path.read_text(encoding="utf-8"))
        summary_cols = [
            "experiment",
            "dataset_version",
            "mean_macro_f1",
            "std_macro_f1",
            "mean_night_f1",
            "mean_top2_acc",
            "avg_best_iter",
            "train_time_sec",
        ]
        logger.report_table(
            title="experiments_comparison",
            series="cv_3_folds",
            iteration=0,
            table_plot=pd.DataFrame(comparison_rows)[summary_cols],
        )

    cm_labels = [label.split(" (", 1)[0] for label in config.inference.class_names]
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1, 2, 3])
    logger.report_confusion_matrix(
        title="confusion_matrix_holdout_test",
        series="CatBoost",
        matrix=cm,
        iteration=0,
        xaxis="Predicted",
        yaxis="Actual",
        xlabels=cm_labels,
        ylabels=cm_labels,
    )

    print("\n=== Hold-out Test ===")
    print(
        f"Dummy Macro F1:    {dummy_metrics['macro_f1']:.4f} | "
        f"Night F1: {dummy_metrics['night_f1']:.4f} | Top-2: {dummy_metrics['top2_acc']:.4f}"
    )
    print(
        f"CatBoost Macro F1: {test_metrics['macro_f1']:.4f} | "
        f"Top-2: {test_metrics['top2_acc']:.4f} | train_time={train_time_sec:.2f}s"
    )
    print(classification_report(y_test, test_preds, target_names=config.inference.class_names, digits=4))

    model_path = _resolve_path(config.inference.model_path)
    spatial_dst = _resolve_path(config.inference.spatial_ref_path)
    metadata_path = _resolve_path(config.train.artifacts_dir) / "model_metadata.json"
    cm_path = _resolve_path(config.train.artifacts_dir) / "confusion_matrix.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    cm_payload = {
        "labels": cm_labels,
        "matrix": cm.tolist(),
    }
    cm_path.write_text(json.dumps(cm_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    model.save_model(str(model_path))
    if spatial_ref_src.exists() and spatial_ref_src.resolve() != spatial_dst.resolve():
        spatial_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(spatial_ref_src, spatial_dst)

    metadata = {
        "model_version": config.inference.model_version,
        "selected_experiment": best_exp["name"],
        "selection_criterion": "max mean_macro_f1 on 3 TimeSeriesSplit folds",
        "dataset_version": best_exp["dataset_version"],
        "dataset_id": data["dataset_id"],
        "clearml_task_id": task.id,
        "feature_columns": list(X_dev.columns),
        "cat_features": cats,
        "drop_cols": drop_cols,
        "final_iter_multiplier": multiplier,
        "final_iterations": final_iters,
        "params": final_params,
        "cv_metrics": best_metrics,
        "test_metrics": test_metrics,
        "dummy_test_metrics": dummy_metrics,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    output_model = OutputModel(
        task=task,
        framework="CatBoost",
        name=f"dtp-catboost-{config.inference.model_version}",
    )
    output_model.update_weights(
        weights_filename=str(model_path),
        auto_delete_file=False,
        async_enable=False,
    )
    task.upload_artifact("model_metadata", str(metadata_path))
    task.upload_artifact("confusion_matrix", str(cm_path))
    if comparison_path.exists():
        task.upload_artifact("experiments_comparison", str(comparison_path))
    if spatial_dst.exists():
        task.upload_artifact("spatial_density_ref", str(spatial_dst))

    print(f"\nМодель сохранена: {model_path}")
    print(f"ClearML Final Task ID: {task.id}")
    print(f"ClearML Output Model ID: {output_model.id}")
    task.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение 4 экспериментов и финальной модели CatBoost.")
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Не перезапускать CV-фолды: взять победителя из artifacts/experiments_comparison.json и переобучить только финальную модель.",
    )
    args = parser.parse_args()

    config = load_config()
    artifacts_dir = _resolve_path(config.train.artifacts_dir)
    comparison_path = artifacts_dir / "experiments_comparison.json"

    if args.final_only:
        if not comparison_path.exists():
            raise FileNotFoundError(f"Файл сравнения экспериментов не найден: {comparison_path}")
        comparison_rows = json.loads(comparison_path.read_text(encoding="utf-8"))
        best_row = max(comparison_rows, key=lambda item: float(item["mean_macro_f1"]))

        print(f"Режим --final-only: выбран {best_row['experiment']} (из {comparison_path})")
        v2_data = _load_v2_data(config)
        best_data = _load_v1_data(config) if best_row["dataset_version"] == config.clearml.merged_version else v2_data
        best_exp = {
            "name": best_row["experiment"],
            "dataset_version": best_row["dataset_version"],
            "data": best_data,
            "drop_cols": best_row["drop_cols"],
            "params": best_row["params"],
        }
        best_metrics = {
            key: value
            for key, value in best_row.items()
            if key not in {"experiment", "dataset_version", "dataset_id", "task_id", "drop_cols", "params"}
        }
        _train_final_model(config, best_exp, best_metrics, v2_data["spatial_ref"], comparison_path)
        return

    print("Загрузка датасетов v1.1.0 и v2.0.0 из ClearML...")
    v1_data = _load_v1_data(config)
    v2_data = _load_v2_data(config)

    experiments = [
        {
            "name": "exp1_baseline_v1_1",
            "dataset_version": config.clearml.merged_version,
            "data": v1_data,
            "drop_cols": [],
            "params": config.train.base_params,
        },
        {
            "name": "exp2_fe_with_drift_v2_0",
            "dataset_version": config.clearml.features_version,
            "data": v2_data,
            "drop_cols": [],
            "params": config.train.base_params,
        },
        {
            "name": "exp3_fe_clean_base_v2_0",
            "dataset_version": config.clearml.features_version,
            "data": v2_data,
            "drop_cols": config.train.drop_cols,
            "params": config.train.base_params,
        },
        {
            "name": "exp4_fe_clean_tuned_v2_0",
            "dataset_version": config.clearml.features_version,
            "data": v2_data,
            "drop_cols": config.train.drop_cols,
            "params": config.train.tuned_params,
        },
    ]

    # Фаза 1: запускаем все 4 эксперимента на 3 фолдах и логируем в ClearML
    results = []
    for exp in experiments:
        print(f"\n--- Запуск: {exp['name']} (dataset v{exp['dataset_version']}) ---")
        metrics = _evaluate_on_folds(
            folds=exp["data"]["folds"],
            params=exp["params"],
            drop_cols=exp["drop_cols"],
            config=config,
        )
        task_id = _log_experiment(config, exp, metrics)
        print(
            f"MacroF1={metrics['mean_macro_f1']:.4f} (±{metrics['std_macro_f1']:.4f}) | "
            f"NightF1={metrics['mean_night_f1']:.4f} | Top2={metrics['mean_top2_acc']:.4f} | "
            f"avg_iter={metrics['avg_best_iter']} | train_time={metrics['train_time_sec']:.2f}s | "
            f"ClearML Task={task_id}"
        )
        results.append({"exp": exp, "metrics": metrics, "task_id": task_id})

    comparison_rows = [
        {
            "experiment": r["exp"]["name"],
            "dataset_version": r["exp"]["dataset_version"],
            "dataset_id": r["exp"]["data"]["dataset_id"],
            "task_id": r["task_id"],
            "drop_cols": r["exp"]["drop_cols"],
            "params": r["exp"]["params"],
            **r["metrics"],
        }
        for r in sorted(results, key=lambda item: float(item["metrics"]["mean_macro_f1"]), reverse=True)
    ]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(json.dumps(comparison_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        [
            {"experiment": r["exp"]["name"], "dataset": r["exp"]["dataset_version"], "task_id": r["task_id"], **r["metrics"]}
            for r in results
        ]
    ).sort_values("mean_macro_f1", ascending=False)
    print("\n=== Сравнение экспериментов (3 фолда TimeSeriesSplit) ===")
    print(summary.to_string(index=False))
    print(f"Сводка экспериментов сохранена: {comparison_path}")

    # Фаза 2: выбираем победителя по mean_macro_f1, переобучаем на dev и проверяем на test
    best = max(results, key=lambda r: float(r["metrics"]["mean_macro_f1"]))
    print(f"\nЛучший эксперимент по mean_macro_f1: {best['exp']['name']}")
    _train_final_model(config, best["exp"], best["metrics"], v2_data["spatial_ref"], comparison_path)


if __name__ == "__main__":
    main()
