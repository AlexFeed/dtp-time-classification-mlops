"""Автотесты FastAPI-сервиса инференса (/health, /predict, валидация, сборка признаков)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app, build_features
from app.schemas import PredictRequest


def test_health_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "v1.0.0"


def test_predict_valid_request() -> None:
    payload = {
        "accident": {
            "moment_date": "2020-11-15",
            "accident_type": "Столкновение",
            "place_latitude": 55.7558,
            "place_longitude": 37.6173,
            "tr_area_state_code": "Сухое",
            "meteo_clouds": "Пасмурно",
        },
        "participants": [
            {
                "driver_service_length": 8.0,
                "age": 32.0,
                "main_pdd_derangements": "Неправильный выбор дистанции",
                "attendant_pdd_derangements": "Не нарушал ПДД",
            }
        ],
        "vehicles": [
            {
                "sort": 1,
                "transport_type_name": "Легковой",
                "dmg_cnt": 1,
            }
        ],
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["predicted_class"] <= 3
    assert body["predicted_class_name"] in body["probabilities"]
    assert len(body["probabilities"]) == 4
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert body["model_version"] == "v1.0.0"


def test_predict_empty_participants_and_vehicles() -> None:
    payload = {
        "accident": {
            "moment_date": "2020-12-01",
            "accident_type": "Столкновение",
            "place_latitude": 55.75,
            "place_longitude": 37.62,
        },
        "participants": [],
        "vehicles": [],
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["predicted_class"] <= 3
    assert len(body["probabilities"]) == 4


def test_predict_missing_required_fields_returns_422() -> None:
    incomplete_accident = {
        "accident": {
            "place_latitude": 55.7558,
            "place_longitude": 37.6173,
        }
    }
    incomplete_vehicle = {
        "accident": {
            "moment_date": "2020-11-15",
            "accident_type": "Столкновение",
            "place_latitude": 55.7558,
            "place_longitude": 37.6173,
        },
        "vehicles": [{"transport_type_name": "Легковой"}],
    }

    with TestClient(app) as client:
        resp_acc = client.post("/predict", json=incomplete_accident)
        resp_veh = client.post("/predict", json=incomplete_vehicle)

    assert resp_acc.status_code == 422
    acc_body = resp_acc.json()
    assert acc_body["error"] == "validation_error"
    assert any(item["field"] == "accident.accident_type" for item in acc_body["details"])

    assert resp_veh.status_code == 422
    veh_body = resp_veh.json()
    assert veh_body["error"] == "validation_error"
    assert any(item["field"] == "vehicles.0.sort" for item in veh_body["details"])


def test_predict_invalid_coordinates_returns_422() -> None:
    payload = {
        "accident": {
            "moment_date": "2020-11-15",
            "place_latitude": 999.0,
            "place_longitude": 37.6173,
        }
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_build_features_matches_model_columns() -> None:
    sample = PredictRequest(
        accident={
            "moment_date": "2020-11-15",
            "accident_type": "Столкновение",
            "place_latitude": 55.7558,
            "place_longitude": 37.6173,
        }
    )
    with TestClient(app):
        runtime = app.state.runtime
        features = build_features(
            payload=sample,
            density_estimator=runtime["density_estimator"],
            feature_columns=runtime["feature_columns"],
            cat_features=runtime["cat_features"],
            drop_cols=runtime["drop_cols"],
        )

    assert features.shape == (1, len(runtime["feature_columns"]))
    assert list(features.columns) == runtime["feature_columns"]
