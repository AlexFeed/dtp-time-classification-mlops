"""FastAPI-сервис инференса для классификации времени суток ДТП."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import catboost
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import (
    DMG_RAW_COLS,
    THERE_OBJECT_COLS,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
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


def request_to_dataframes(
    payload: PredictRequest,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Преобразует входной JSON запроса в 3 таблицы формата v1.0.0 (df_dtp, df_participants, df_ts)."""
    dtp_id = 1
    acc = payload.accident

    dtp_row: dict[str, Any] = {
        "id": dtp_id,
        "moment_date": pd.Timestamp(acc.moment_date),
        "Вид ДТП": acc.accident_type,
        "place_latitude": acc.place_latitude,
        "place_longitude": acc.place_longitude,
        "place_path": acc.place_path,
        "road_name": acc.road_name,
        "street_name": acc.street_name,
        "tr_area_state_code": acc.tr_area_state_code,
        "road_constructions_here": acc.road_constructions_here,
        "meteo_clouds": acc.meteo_clouds,
        "area_id": acc.area_id,
        "district_id": acc.district_id,
        "road_constructions_there_cnt": acc.road_constructions_there_cnt,
    }
    for col in THERE_OBJECT_COLS:
        dtp_row[col] = int(acc.there_objects.get(col, 0))
    df_dtp = pd.DataFrame([dtp_row])

    part_rows = [
        {
            "dtp_id": dtp_id,
            "driver_service_length": p.driver_service_length,
            "age": p.age,
            "service_length_is_na": p.service_length_is_na,
            "age_is_na": p.age_is_na,
            "is_invalid_age": p.is_invalid_age,
            "is_invalid_service_length": p.is_invalid_service_length,
            "main_pdd_derangements": p.main_pdd_derangements,
            "attendant_pdd_derangements": p.attendant_pdd_derangements,
        }
        for p in payload.participants
    ]
    df_participants = pd.DataFrame(part_rows)

    ts_rows = []
    for v in payload.vehicles:
        row: dict[str, Any] = {
            "dtp_id": dtp_id,
            "sort": v.sort,
            "prod_type_code": v.prod_type_code,
            "mark_name": v.mark_name,
            "owner_okopf_code": v.owner_okopf_code,
            "transport_type_name": v.transport_type_name,
            "tyre_type_code": v.tyre_type_code,
            "owner_organization": v.owner_organization,
            "dmg_cnt": v.dmg_cnt,
            "dmg_rare_cnt": v.dmg_rare_cnt,
        }
        for col in DMG_RAW_COLS:
            row[col] = int(v.damaged_parts.get(col, 0))
        ts_rows.append(row)
    df_ts = pd.DataFrame(ts_rows)

    return df_dtp, df_participants, df_ts


def build_features(
    payload: PredictRequest,
    density_estimator: SpatialDensityEstimator,
    feature_columns: list[str],
    cat_features: list[str],
    drop_cols: list[str],
) -> pd.DataFrame:
    """Прогоняет запрос через тот же пайплайн признаков, что использовался при обучении."""
    df_dtp, df_participants, df_ts = request_to_dataframes(payload)

    df = merge_and_clean(df_dtp, df_participants, df_ts)
    df = add_post_merge_features(df, include_target=False)
    df = density_estimator.transform(df, is_train=False)
    df = select_model_features(df, drop_cols=drop_cols)

    # Гарантируем точный порядок и состав признаков, на которых обучалась модель
    df = df.reindex(columns=feature_columns)
    for col in cat_features:
        if col in df.columns:
            df[col] = df[col].fillna("missing").astype(str)
    return df


def _load_runtime_artifacts(config: AppConfig) -> dict[str, Any]:
    """Загружает модель CatBoost, BallTree-координаты и метаданные модели."""
    model_path = _resolve_path(config.inference.model_path)
    spatial_path = _resolve_path(config.inference.spatial_ref_path)
    metadata_path = _resolve_path(config.train.artifacts_dir) / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    if not spatial_path.exists():
        raise FileNotFoundError(f"Файл spatial-артефакта не найден: {spatial_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Файл метаданных модели не найден: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = catboost.CatBoostClassifier()
    model.load_model(str(model_path))
    density_estimator = SpatialDensityEstimator.load(spatial_path)

    return {
        "model": model,
        "density_estimator": density_estimator,
        "feature_columns": list(metadata["feature_columns"]),
        "cat_features": list(metadata["cat_features"]),
        "drop_cols": list(metadata.get("drop_cols", [])),
        "model_version": config.inference.model_version,
        "class_names": config.inference.class_names,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает модель один раз при старте сервиса и очищает ссылки при остановке."""
    config = load_config()
    runtime = _load_runtime_artifacts(config)
    app.state.config = config
    app.state.runtime = runtime
    yield
    app.state.runtime = None


app = FastAPI(
    title="DTP Time-of-Day Classification API",
    description="HTTP-сервис инференса CatBoost-модели для предсказания времени суток ДТП (4 класса).",
    version="1.0.0",
    lifespan=lifespan,
)


def _format_validation_message(err: dict[str, Any]) -> str:
    err_type = err.get("type", "")
    ctx = err.get("ctx") or {}
    if err_type == "missing":
        return "Обязательное поле не заполнено."
    if err_type == "literal_error":
        return f"Недопустимое значение. Допустимые: {ctx.get('expected', '')}."
    if err_type == "greater_than_equal":
        return f"Значение должно быть >= {ctx.get('ge')}."
    if err_type == "less_than_equal":
        return f"Значение должно быть <= {ctx.get('le')}."
    if err_type in {"date_from_datetime_parsing", "date_parsing"}:
        return "Неверный формат даты (ожидается YYYY-MM-DD)."
    if err_type == "int_parsing":
        return "Ожидается целое число."
    if err_type == "float_parsing":
        return "Ожидается число."
    return str(err.get("msg", "Некорректное значение."))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Возвращает понятный JSON 422 без служебного loc=['body', ...] и копии всего input."""
    details = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        details.append(
            {
                "field": ".".join(loc) or "request",
                "message": _format_validation_message(err),
            }
        )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Ошибка валидации входных данных.",
            "details": details,
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Проверка готовности сервиса и загрузки модели."""
    runtime = getattr(app.state, "runtime", None)
    model_loaded = runtime is not None and runtime.get("model") is not None
    version = runtime["model_version"] if runtime else "unknown"
    return HealthResponse(
        status="ok" if model_loaded else "unavailable",
        model_loaded=model_loaded,
        model_version=version,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(payload: PredictRequest) -> PredictResponse:
    """Возвращает предсказанное время суток ДТП, вероятности 4 классов и версию модели."""
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Модель не загружена.")

    try:
        features = build_features(
            payload=payload,
            density_estimator=runtime["density_estimator"],
            feature_columns=runtime["feature_columns"],
            cat_features=runtime["cat_features"],
            drop_cols=runtime["drop_cols"],
        )
        pool = catboost.Pool(features, cat_features=runtime["cat_features"])
        probs = runtime["model"].predict_proba(pool)[0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка подготовки признаков или инференса: {exc}") from exc

    predicted_class = int(probs.argmax())
    class_names: list[str] = runtime["class_names"]
    probabilities = {
        class_names[i]: round(float(probs[i]), 6)
        for i in range(len(class_names))
    }

    return PredictResponse(
        predicted_class=predicted_class,
        predicted_class_name=class_names[predicted_class],
        probabilities=probabilities,
        model_version=runtime["model_version"],
    )
