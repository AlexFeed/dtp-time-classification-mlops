"""Unit-тесты препроцессинга и feature engineering без внешней инфраструктуры."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.feature_engineering import (
    DENSITY_COLS,
    REDUNDANT_PDD_COL,
    SpatialDensityEstimator,
    add_post_merge_features,
    select_model_features,
)
from src.merge_clean import DMG_RAW_COLS, merge_and_clean

THERE_COLS = [
    "there_Отсутствие в непосредственной близости объектов УДС и объектов притяжения",
    "there_Многоквартирные жилые дома",
    "there_Остановка общественного транспорта",
    "there_Административные здания",
    "there_Регулируемый пешеходный переход",
    "there_Регулируемый перекрёсток",
    "there_АЗС",
    "there_Крупный торговый объект (являющийся объектом массового тяготения пешеходов и (или) транспорта)",
    "there_Эстакада, путепровод",
    "there_Иное образовательное учреждение",
    "there_Нерегулируемый пешеходный переход",
    "there_Зоны отдыха",
    "there_rare_object",
]


def _make_sample_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dtp_rows = [
        {
            "id": 1,
            "moment_date": "2020-01-01",
            "moment_time": "02:15:00",
            "Вид ДТП": "Столкновение",
            "transp_amount": 2,
            "place_latitude": 55.7558,
            "place_longitude": 37.6173,
            "place_path": "Российская Федерация; ЦФО; Москва",
            "road_name": "missing",
            "street_name": "Тверская ул",
            "tr_area_state_code": "missing",
            "road_constructions_here": "Регулируемый перекресток",
            "meteo_clouds": "missing",
            "area_id": "8",
            "district_id": "10",
            "road_constructions_there_cnt": 1,
            **{c: 0 for c in THERE_COLS},
        },
        {
            "id": 2,
            "moment_date": "2020-11-15",
            "moment_time": "15:40:00",
            "Вид ДТП": "Наезд на стоящее т/с",
            "transp_amount": 1,
            "place_latitude": 55.0,
            "place_longitude": 37.0,
            "place_path": "Российская Федерация; ЦФО; Москва",
            "road_name": "МКАД",
            "street_name": "Варшавское ш",
            "tr_area_state_code": "missing",
            "road_constructions_here": "missing",
            "meteo_clouds": "missing",
            "area_id": "2",
            "district_id": "5",
            "road_constructions_there_cnt": 0,
            **{c: 0 for c in THERE_COLS},
        },
    ]

    participants_rows = [
        {
            "dtp_id": 1,
            "driver_service_length": 10.0,
            "main_pdd_derangements": "Неправильный выбор дистанции",
            "attendant_pdd_derangements": "Не нарушал ПДД",
            "service_length_is_na": 0,
            "age": 32.0,
            "age_is_na": 0,
            "is_invalid_age": 0,
            "is_invalid_service_length": 0,
        },
        {
            "dtp_id": 1,
            "driver_service_length": np.nan,
            "main_pdd_derangements": "Не нарушал ПДД",
            "attendant_pdd_derangements": "Не нарушал ПДД",
            "service_length_is_na": 1,
            "age": 40.0,
            "age_is_na": 0,
            "is_invalid_age": 0,
            "is_invalid_service_length": 0,
        },
    ]

    ts_rows = [
        {
            "dtp_id": 1,
            "sort": 1,
            "prod_type_code": "Прочие легковые автомобили",
            "mark_name": "KIA",
            "tyre_type_code": "Зимние",
            "owner_okopf_code": "Физические лица",
            "owner_organization": "ооо",
            "transport_type_name": "Такси",
            **{c: 0 for c in DMG_RAW_COLS},
            "dmg_Передний капот (багажник)": 1,
            "dmg_rare_cnt": 0,
            "dmg_cnt": 1,
        }
    ]

    return pd.DataFrame(dtp_rows), pd.DataFrame(participants_rows), pd.DataFrame(ts_rows)


def test_merge_and_clean_batch_and_stubs() -> None:
    df_dtp, df_part, df_ts = _make_sample_tables()
    merged = merge_and_clean(df_dtp, df_part, df_ts)

    assert len(merged) == 2
    assert len(merged.columns) == 134
    assert "id" not in merged.columns
    assert "transp_amount" not in merged.columns
    assert "ts_type_others_sum" not in merged.columns

    # Гео-заглушка (55.0, 37.0) помечена и сброшена в NaN
    assert merged.loc[1, "is_geo_stub"] == 1
    assert pd.isna(merged.loc[1, "place_latitude"])
    assert pd.isna(merged.loc[1, "place_longitude"])

    # Нули в счётчиках заменены на NaN
    assert merged.loc[1, "has_participants_info"] == 0
    assert pd.isna(merged.loc[1, "participants_cnt"])
    assert merged.loc[1, "has_ts_info"] == 0
    assert pd.isna(merged.loc[1, "ts_cnt"])


def test_merge_and_clean_single_row_empty_participants() -> None:
    df_dtp, df_part, df_ts = _make_sample_tables()
    single_dtp = df_dtp.iloc[[0]].copy()
    empty_part = df_part.iloc[0:0].copy()

    merged = merge_and_clean(single_dtp, empty_part, df_ts)
    assert len(merged) == 1
    assert len(merged.columns) == 134
    assert merged.loc[0, "has_participants_info"] == 0
    assert pd.isna(merged.loc[0, "participants_cnt"])
    assert merged.loc[0, "owner_organization"] == "missing"


def test_feature_engineering_spatial_and_schema(tmp_path: Path) -> None:
    config = load_config()
    df_dtp, df_part, df_ts = _make_sample_tables()
    merged = merge_and_clean(df_dtp, df_part, df_ts)

    df_fe = add_post_merge_features(merged, include_target=True)
    assert df_fe["target"].tolist() == [0, 2]
    assert df_fe.loc[0, "is_official_holiday"] == 1
    assert df_fe.loc[1, "is_mkad"] == 1
    assert df_fe.loc[0, "has_commercial_ts"] == 1
    assert df_fe.loc[0, "dmg_front_sum"] == 1

    estimator = SpatialDensityEstimator().fit(df_fe)
    ref_path = tmp_path / "spatial_ref.npz"
    estimator.save(ref_path)
    loaded = SpatialDensityEstimator.load(ref_path)

    with_density = loaded.transform(df_fe, is_train=False)
    for col in DENSITY_COLS:
        assert col in with_density.columns
    assert pd.notna(with_density.loc[0, "density_300m"])
    assert pd.isna(with_density.loc[1, "density_300m"])

    X = select_model_features(with_density, drop_cols=config.train.drop_cols)
    assert X.shape[1] == 160
    for forbidden in ("moment_date", "moment_time", "target", REDUNDANT_PDD_COL, *config.train.drop_cols):
        assert forbidden not in X.columns
