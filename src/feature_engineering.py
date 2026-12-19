"""Этап 4 + гео-плотности: календарные, гео-, кросс-признаки, target и BallTree Spatial Density."""

from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

COMMERCIAL_COLS = [
    "ts_type_Такси_sum",
    "ts_type_Каршеринг_sum",
    "ts_type_Грузовой_sum",
    "ts_type_Автобус_sum",
    "ts_type_Спец. техника_sum",
]

AIRPORTS = [
    (55.9726, 37.4146),  # Шереметьево
    (55.4088, 37.9063),  # Домодедово
    (55.5915, 37.2615),  # Внуково
]

# Дублирует pdd_speed_sum — удаляется перед обучением (этап 5)
REDUNDANT_PDD_COL = "main_pdd_Несоответствие скорости конкретным условиям движения_sum"


DENSITY_COLS = ["density_300m", "density_1km", "density_2km", "density_ratio_300_2km"]


def _get_season(month: int, day: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month == 9 or (month == 10 and day <= 15):
        return "autumn"
    # С середины октября до конца ноября выделяем сезон смены шин на зимние
    if (month == 10 and day > 15) or month == 11:
        return "change_tires"
    return "missing"


def _haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: float, lon2: float) -> np.ndarray:
    """Расстояние по сфере (км) между точками датафрейма и фиксированной точкой."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки даты, выходных, праздников РФ и длины светового дня."""
    out = df.copy()
    dt = pd.to_datetime(out["moment_date"])
    out["moment_date"] = dt

    out["season"] = dt.apply(lambda d: _get_season(d.month, d.day))
    out["day_of_week"] = dt.dt.day_of_week.astype(str)
    # Циклическое кодирование дня недели и дня года (чтобы воскресенье/декабрь были близки к понедельнику/январю)
    out["day_of_week_sin"] = np.sin(2 * np.pi * dt.dt.day_of_week / 7)
    out["day_of_week_cos"] = np.cos(2 * np.pi * dt.dt.day_of_week / 7)

    day_of_year = dt.dt.day_of_year
    out["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 366)
    out["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 366)

    # Берём и следующий год, чтобы корректно определять предпраздничный день для 31 декабря
    years = sorted({int(y) for y in dt.dt.year.unique()} | {int(y) + 1 for y in dt.dt.year.unique()})
    ru_holidays = holidays.RU(years=years)

    out["is_weekend"] = dt.dt.day_of_week.isin([5, 6]).astype(int)
    out["is_official_holiday"] = dt.dt.date.isin(ru_holidays).astype(int)

    tomorrow = dt + pd.Timedelta(days=1)
    yesterday = dt - pd.Timedelta(days=1)

    out["is_pre_holiday"] = (
        (out["is_official_holiday"] == 0) & tomorrow.dt.date.isin(ru_holidays)
    ).astype(int)
    out["is_post_holiday"] = (
        (out["is_official_holiday"] == 0) & yesterday.dt.date.isin(ru_holidays)
    ).astype(int)
    out["is_day_off"] = ((out["is_weekend"] == 1) | (out["is_official_holiday"] == 1)).astype(int)

    tomorrow_is_day_off = tomorrow.dt.day_of_week.isin([5, 6]) | tomorrow.dt.date.isin(ru_holidays)
    out["is_pre_day_off"] = ((out["is_day_off"] == 0) & tomorrow_is_day_off).astype(int)
    out["is_now_day_off_and_next_day_off"] = (
        (out["is_day_off"] == 1) & tomorrow_is_day_off
    ).astype(int)
    out["is_last_day_off"] = ((out["is_day_off"] == 1) & (~tomorrow_is_day_off)).astype(int)

    # Оценка длины светового дня в Москве (геометрия даты, без утечки целевого времени)
    moscow_lat_rad = np.radians(55.7558)
    declination = np.radians(23.44) * np.sin(2 * np.pi * (day_of_year - 81) / 365.0)
    cos_hour_angle = np.clip(-np.tan(moscow_lat_rad) * np.tan(declination), -1, 1)
    out["daylight_hours"] = (24.0 / np.pi) * np.arccos(cos_hour_angle)
    return out


def add_geo_geometry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет полярные и диагональные координаты, расстояния до аэропортов и тип улицы."""
    out = df.copy()
    center_lat, center_lon = 55.7505, 37.6178  # Центр Москвы (Кремль)

    out["dist_to_center_km"] = _haversine_km(
        out["place_latitude"], out["place_longitude"], center_lat, center_lon
    )
    dlat = np.radians(out["place_latitude"] - center_lat)
    dlon = np.radians(out["place_longitude"] - center_lon) * np.cos(np.radians(center_lat))
    azimuth_rad = np.arctan2(dlon, dlat)
    out["azimuth_sin"] = np.sin(azimuth_rad)
    out["azimuth_cos"] = np.cos(azimuth_rad)

    # Поворот координат на 45° помогает деревьям делать диагональные сплиты
    out["coord_diag_sum"] = out["place_latitude"] + out["place_longitude"]
    out["coord_diag_diff"] = out["place_latitude"] - out["place_longitude"]

    out["dist_to_nearest_airport_km"] = np.minimum.reduce(
        [_haversine_km(out["place_latitude"], out["place_longitude"], alat, alon) for alat, alon in AIRPORTS]
    )

    out["is_mkad"] = out["road_name"].str.contains("МКАД", na=False).astype(int)
    s = out["street_name"].fillna("missing")
    out["street_type"] = np.select(
        [
            s.isin(["missing", "others"]),
            s.str.contains(r"\bш\b", regex=True),
            s.str.contains(r"пр-кт|просп", regex=True),
            s.str.contains(r"\bпер\b", regex=True),
            s.str.contains(r"\bнаб\b", regex=True),
        ],
        ["missing_or_others", "highway", "prospect", "lane", "embankment"],
        default="street_other",
    )
    return out


def add_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет кросс-признаки участников, коммерческого транспорта и зон повреждений."""
    out = df.copy()
    out["ts_part_diff"] = out["ts_cnt"] - out["participants_cnt"]
    out["service_length_missing_share"] = out["service_length_is_na_sum"] / out["participants_cnt"]
    out["age_range"] = out["age_max"] - out["age_min"]

    out["commercial_ts_cnt"] = out[COMMERCIAL_COLS].sum(axis=1)
    out["has_commercial_ts"] = (out["commercial_ts_cnt"] > 0).astype(int)

    # Укрупнённые взаимоисключающие зоны повреждений по всем 25 dmg_*_sum
    dmg_cols = [
        c
        for c in out.columns
        if c.startswith("dmg_")
        and c not in ("dmg_cnt_sum", "dmg_cnt_mean", "dmg_cnt_max", "dmg_rare_cnt_sum")
    ]
    side_cols = [c for c in dmg_cols if any(k in c.lower() for k in ("боков", "двер", "крыло"))]
    rear_cols = [c for c in dmg_cols if c not in side_cols and "задн" in c.lower()]
    front_cols = [c for c in dmg_cols if c not in side_cols and c not in rear_cols]

    out["dmg_front_sum"] = out[front_cols].sum(axis=1)
    out["dmg_rear_sum"] = out[rear_cols].sum(axis=1)
    out["dmg_side_sum"] = out[side_cols].sum(axis=1)
    out["dmg_front_share"] = np.where(
        out["dmg_cnt_sum"] > 0,
        out["dmg_front_sum"] / out["dmg_cnt_sum"],
        np.nan,
    )
    return out


def build_target(moment_time: pd.Series) -> pd.Series:
    """Переводит час из moment_time в 4 класса: 0 (00–06), 1 (06–12), 2 (12–18), 3 (18–24)."""
    hours = pd.to_numeric(moment_time.astype(str).str.split(":").str[0], errors="coerce")

    def _to_class(hour: float) -> float:
        if pd.isna(hour):
            return np.nan
        if 0 <= hour < 6:
            return 0
        if 6 <= hour < 12:
            return 1
        if 12 <= hour < 18:
            return 2
        return 3

    return hours.apply(_to_class)


def add_post_merge_features(df: pd.DataFrame, include_target: bool = False) -> pd.DataFrame:
    """Запускает все post-merge генераторы признаков этапа 4."""
    out = add_calendar_features(df)
    out = add_geo_geometry_features(out)
    out = add_cross_features(out)
    if include_target:
        out["target"] = build_target(out["moment_time"])
    return out


def _to_local_km(df_part: pd.DataFrame) -> np.ndarray:
    """Перевод (lat, lon) в локальные километры относительно центра Москвы."""
    lat = df_part["place_latitude"].to_numpy(dtype=np.float64)
    lon = df_part["place_longitude"].to_numpy(dtype=np.float64)
    y_km = (lat - 55.7558) * 111.32
    x_km = (lon - 37.6176) * 111.32 * np.cos(np.radians(55.7558))
    return np.column_stack([y_km, x_km])


class SpatialDensityEstimator:
    """Расчёт плотности ДТП (300м, 1км, 2км, ratio) через BallTree строго по train/dev."""

    def __init__(self, ref_km: np.ndarray | None = None) -> None:
        self.ref_km = ref_km
        self.tree: BallTree | None = BallTree(ref_km, metric="euclidean") if ref_km is not None else None

    def fit(self, df_train: pd.DataFrame) -> SpatialDensityEstimator:
        ok = df_train["place_latitude"].notna() & df_train["place_longitude"].notna()
        self.ref_km = _to_local_km(df_train.loc[ok])
        self.tree = BallTree(self.ref_km, metric="euclidean")
        return self

    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        if self.tree is None or self.ref_km is None:
            raise RuntimeError("SpatialDensityEstimator не обучен и не загружен.")

        out = df.copy()
        for col in DENSITY_COLS:
            out[col] = np.nan

        ok = out["place_latitude"].notna() & out["place_longitude"].notna()
        if not ok.any():
            return out

        km = _to_local_km(out.loc[ok])
        n_tr = len(self.ref_km)
        # На train вычитаем саму точку, чтобы не было самопересечения и утечки
        shift = 1 if is_train else 0

        c300 = self.tree.query_radius(km, r=0.3, count_only=True) - shift
        c1000 = self.tree.query_radius(km, r=1.0, count_only=True) - shift
        c2000 = self.tree.query_radius(km, r=2.0, count_only=True) - shift

        out.loc[ok, "density_300m"] = c300 / n_tr
        out.loc[ok, "density_1km"] = c1000 / n_tr
        out.loc[ok, "density_2km"] = c2000 / n_tr
        out.loc[ok, "density_ratio_300_2km"] = (c300 + 1e-6) / (c2000 + 1.0)
        return out

    def save(self, path: str | Path) -> None:
        if self.ref_km is None:
            raise RuntimeError("Нечего сохранять: ref_km пуст.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, ref_km=self.ref_km.astype(np.float32))

    @classmethod
    def load(cls, path: str | Path) -> SpatialDensityEstimator:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Файл spatial-артефакта не найден: {resolved}")
        with np.load(resolved) as archive:
            ref_km = archive["ref_km"].astype(np.float64)
        return cls(ref_km=ref_km)


def select_model_features(df: pd.DataFrame, drop_cols: list[str]) -> pd.DataFrame:
    """Убирает служебные, дублирующие и отфильтрованные колонки перед обучением/инференсом."""
    to_drop = [REDUNDANT_PDD_COL, "moment_date", "moment_time", "target", *drop_cols]
    return df.drop(columns=to_drop, errors="ignore")
