"""фичи участников и ТС, агрегация и merge 3 таблиц, очистка заглушек."""

from __future__ import annotations

import numpy as np
import pandas as pd

TOP_MAIN_PDD = [
    "Другие нарушения ПДД водителями",
    "Неправильный выбор дистанции",
    "Несоответствие скорости конкретным условиям движения",
    "Несоблюдение очередности проезда",
    "Нарушение правил перестроения",
    "Несоблюдение бокового интервала",
    "Несоблюдение условий, разрешающих движение транспорта задним ходом",
    "Нарушение правил расположения ТС на проезжей части",
    "Нарушение требований сигналов светофора",
    "Превышение установленной скорости движения",
]

TYRE_CATEGORIES = ["Летние", "Зимние", "Всесезонные", "Зимние шипованные"]

TS_TYPE_CATEGORIES = [
    "Легковой",
    "Каршеринг",
    "Такси",
    "Автобус",
    "Спец. техника",
    "Иные ТС",
    "Грузовой",
    "Инкассаторы",
    "Электробус",
    "Прицеп",
    "СМП",
    "Троллейбус",
    "Трамвай",
    "Уборочная",
    "Велосипед",
    "Мотоцикл",
    "СИМ",
    "Мопед",
]

DMG_RAW_COLS = [
    "dmg_Левая передняя часть (фара, бампер и т.д.)",
    "dmg_Правая передняя часть (фара, бампер и т.д.)",
    "dmg_Левая задняя часть (фара, бампер и т.д.)",
    "dmg_Правая задняя часть (фара, бампер и т.д.)",
    "dmg_Левое переднее крыло (колесо и т.д.)",
    "dmg_Правое переднее крыло (колесо и т.д.)",
    "dmg_Передний капот (багажник)",
    "dmg_Левое заднее крыло (колесо и т.д.",
    "dmg_Правое заднее крыло (колесо и т.д.)",
    "dmg_Задний капот (багажник)",
    "dmg_Левая передняя дверь (порог, стекло, зеркало и т.д.)",
    "dmg_Правая задняя дверь (порог, стекло и т.д.)",
    "dmg_Правая передняя дверь (порог, стекло, зеркало и т.д.)",
    "dmg_Левая задняя дверь (порог, стекло и т.д.)",
    "dmg_Правая передняя сторона (фары, стекло, бампер и т.д.)",
    "dmg_Левая передняя сторона (фары, стекло, бампер и т.д.)",
    "dmg_Правая боковая (передняя) сторона (дверь, стекло, элементы кузова, колесо и т.д.)",
    "dmg_Левая задняя сторона (фары, бампер и т.д.)",
    "dmg_Правая задняя сторона (фары, бампер и т.д.)",
    "dmg_Левая боковая (передняя) сторона (дверь, стекло, элементы кузова, колесо и т.д.)",
    "dmg_Левая задняя сторона борта грузовика",
    "dmg_Правая задняя сторона борта грузовика",
    "dmg_Правая боковая сторона борта грузовика",
    "dmg_Левая боковая сторона борта грузовика",
    "dmg_Передний правый угол",
]

ORG_STUBS = ["1", "ооо", "ип", "ООО", "ИП", "----"]
PART_NUM_COLS = ["driver_service_length", "age", "drive_start_age"]
PART_SUM_BASE_COLS = [
    "service_length_is_na",
    "age_is_na",
    "is_invalid_age",
    "is_invalid_service_length",
    "has_no_pdd",
    "is_minor",
    "has_main_violation",
    "has_attendant_violation",
    "pdd_alcohol_or_refusal",
    "pdd_no_license",
    "pdd_osago",
    "pdd_moto_helmet",
    "pdd_speed",
    "is_left_scene",
]
PART_SUM_COLS = PART_SUM_BASE_COLS + [f"main_pdd_{cat}" for cat in TOP_MAIN_PDD] + ["main_pdd_other_rare"]

TS_CAT_COLS = ["prod_type_code", "mark_name", "owner_okopf_code"]
TS_SUM_COLS = (
    [
        "has_tyre_info",
        "has_real_owner_org",
        "org_is_carsharing",
        "org_is_leasing",
        "org_is_bus_or_road",
        "dmg_rare_cnt",
    ]
    + [f"tyre_{cat}" for cat in TYRE_CATEGORIES]
    + ["tyre_other"]
    + [f"ts_type_{cat}" for cat in TS_TYPE_CATEGORIES]
    + DMG_RAW_COLS
)


PDD_FLAG_PATTERNS = {
    "pdd_alcohol_or_refusal": "опьянения|освидетельствования",
    "pdd_no_license": "не имеющим права|лишенным права",
    "pdd_osago": "ОСАГО",
    "pdd_moto_helmet": "мотошлем",
    "pdd_speed": "скорост",
}

ORG_GROUP_PATTERNS = {
    "org_is_carsharing": "каршеринг|мэйджор|делимобил|драйв|белка",
    "org_is_leasing": "арвал|алд авто|лизплан|европлан|лизинг",
    "org_is_bus_or_road": (
        "мосгортранс|трансавтолиз|таксомоторный парк|автолайн|ранд-транс|"
        "автомобильные дороги|жилищник|гбу"
    ),
}


def prepare_participants(df_participants: pd.DataFrame) -> pd.DataFrame:
    """Генерирует признаки на уровне каждого участника до агрегации."""
    df = df_participants.copy()

    # Возраст начала вождения и базовые бинарные флаги по ПДД
    df["drive_start_age"] = df["age"] - df["driver_service_length"]
    df["has_no_pdd"] = (
        (df["main_pdd_derangements"] == "Не нарушал ПДД")
        & (df["attendant_pdd_derangements"] == "Не нарушал ПДД")
    ).astype(int)
    df["is_minor"] = (df["age"] < 16).astype(int)
    df["has_main_violation"] = (df["main_pdd_derangements"] != "Не нарушал ПДД").astype(int)
    df["has_attendant_violation"] = (df["attendant_pdd_derangements"] != "Не нарушал ПДД").astype(int)

    # Объединяем основное и сопутствующее нарушения, чтобы ловить редкие ключевые паттерны
    pdd_all = (
        df["main_pdd_derangements"].fillna("") + " | " + df["attendant_pdd_derangements"].fillna("")
    )
    for col_name, pattern in PDD_FLAG_PATTERNS.items():
        df[col_name] = pdd_all.str.contains(pattern, case=False, na=False).astype(int)

    df["is_left_scene"] = pdd_all.str.contains("Оставление места ДТП", regex=False, na=False).astype(int)

    # Multi-hot для 10 самых частых категорий main_pdd_derangements; всё остальное -> other_rare
    top_cols: list[str] = []
    for cat in TOP_MAIN_PDD:
        col_name = f"main_pdd_{cat}"
        df[col_name] = df["main_pdd_derangements"].str.contains(cat, regex=False, na=False).astype(int)
        top_cols.append(col_name)

    df["main_pdd_other_rare"] = (
        (df["has_main_violation"] == 1) & (df[top_cols].sum(axis=1) == 0)
    ).astype(int)
    return df


def prepare_vehicles(df_ts: pd.DataFrame) -> pd.DataFrame:
    """Генерирует признаки на уровне каждого ТС до агрегации."""
    df = df_ts.copy()

    # Заменяем 'missing' на NaN, чтобы nunique/first/last при агрегации не учитывали пропуск как категорию
    for col in TS_CAT_COLS:
        df[col] = df[col].replace("missing", np.nan)

    # Признаки шин (4 основные категории + объединённый флаг редких значений)
    df["has_tyre_info"] = (df["tyre_type_code"] != "missing").astype(int)
    for cat in TYRE_CATEGORIES:
        df[f"tyre_{cat}"] = (df["tyre_type_code"] == cat).astype(int)
    df["tyre_other"] = (
        (df["has_tyre_info"] == 1) & (~df["tyre_type_code"].isin(TYRE_CATEGORIES))
    ).astype(int)

    # Multi-hot для всех 18 типов ТС
    for cat in TS_TYPE_CATEGORIES:
        df[f"ts_type_{cat}"] = (df["transport_type_name"] == cat).astype(int)

    # Очищаем формальные заглушки в названиях организаций и выделяем контрастные пулы (такси/каршеринг и т.д.)
    df["owner_organization"] = df["owner_organization"].replace(ORG_STUBS, "missing")
    org_lower = df["owner_organization"].fillna("missing").str.lower().str.strip()
    df["has_real_owner_org"] = (~org_lower.isin(["missing", "others"])).astype(int)
    for col_name, pattern in ORG_GROUP_PATTERNS.items():
        df[col_name] = org_lower.str.contains(pattern, regex=True).astype(int)

    return df


def aggregate_participants(df_participants: pd.DataFrame) -> pd.DataFrame:
    """Сворачивает участников до 1 строки на dtp_id (mean/min/max по числам, sum по флагам)."""
    if df_participants.empty:
        cols = (
            ["dtp_id"]
            + [f"{c}_{s}" for c in PART_NUM_COLS for s in ("mean", "min", "max")]
            + [f"{c}_sum" for c in PART_SUM_COLS]
            + ["participants_cnt"]
        )
        return pd.DataFrame(columns=cols)

    df_prep = prepare_participants(df_participants)
    agg_dict: dict[str, str | list[str]] = {col: ["mean", "min", "max"] for col in PART_NUM_COLS}
    for col in PART_SUM_COLS:
        agg_dict[col] = "sum"
    agg_dict["dtp_id"] = "count"

    part_agg = df_prep.groupby("dtp_id").agg(agg_dict)
    part_agg.columns = [
        "participants_cnt" if col == "dtp_id" else f"{col}_{stat}"
        for col, stat in part_agg.columns
    ]
    return part_agg.reset_index()


def aggregate_vehicles(df_ts: pd.DataFrame) -> pd.DataFrame:
    """Сворачивает ТС до 1 строки на dtp_id с учётом порядка sort и склейки организаций."""
    if df_ts.empty:
        cols = (
            ["dtp_id"]
            + [f"{c}_{s}" for c in TS_CAT_COLS for s in ("first", "last", "nunique")]
            + ["transport_type_name_nunique", "dmg_cnt_sum", "dmg_cnt_mean", "dmg_cnt_max"]
            + [f"{c}_sum" for c in TS_SUM_COLS]
            + ["ts_cnt", "owner_organization"]
        )
        return pd.DataFrame(columns=cols)

    # Сортируем по sort, чтобы first/last соответствовали первому и последнему ТС в карточке ДТП
    df_sorted = prepare_vehicles(df_ts).sort_values(["dtp_id", "sort"])

    agg_dict: dict[str, str | list[str]] = {col: ["first", "last", "nunique"] for col in TS_CAT_COLS}
    agg_dict["transport_type_name"] = "nunique"
    agg_dict["dmg_cnt"] = ["sum", "mean", "max"]
    for col in TS_SUM_COLS:
        agg_dict[col] = "sum"
    agg_dict["dtp_id"] = "count"

    ts_agg = df_sorted.groupby("dtp_id").agg(agg_dict)
    ts_agg.columns = [
        "ts_cnt" if col == "dtp_id" else f"{col}_{stat}" for col, stat in ts_agg.columns
    ]

    # Склейка организаций по приоритету: реальные названия (' | ') > 'others' > 'missing'
    org_real = (
        df_sorted.loc[
            ~df_sorted["owner_organization"].isin(["missing", "others"]),
            ["dtp_id", "owner_organization"],
        ]
        .drop_duplicates()
        .sort_values(["dtp_id", "owner_organization"])
        .groupby("dtp_id")["owner_organization"]
        .agg(" | ".join)
    )
    org_has_others = df_sorted.loc[
        df_sorted["owner_organization"] == "others", "dtp_id"
    ].drop_duplicates()

    ts_agg["owner_organization"] = "missing"
    ts_agg.loc[ts_agg.index.isin(org_has_others), "owner_organization"] = "others"
    ts_agg.loc[org_real.index, "owner_organization"] = org_real
    return ts_agg.reset_index()


def merge_and_clean(
    df_dtp: pd.DataFrame,
    df_participants: pd.DataFrame,
    df_ts: pd.DataFrame,
) -> pd.DataFrame:
    """Объединяет 3 таблицы по id ДТП и очищает известные заглушки (этапы 2–3)."""
    part_agg = aggregate_participants(df_participants)
    ts_agg = aggregate_vehicles(df_ts)

    df_merged = (
        df_dtp.merge(part_agg, left_on="id", right_on="dtp_id", how="left")
        .drop(columns=["dtp_id"])
        .merge(ts_agg, left_on="id", right_on="dtp_id", how="left")
        .drop(columns=["dtp_id"])
        .copy()
    )

    # Флаги наличия записей в дочерних таблицах (до заполнения пропусков нулями)
    df_merged["has_participants_info"] = df_merged["participants_cnt"].notna().astype(int)
    df_merged["has_ts_info"] = df_merged["ts_cnt"].notna().astype(int)

    # Счётчики и суммы при отсутствии строк заполняем 0 (mean/min/max оставляем NaN для CatBoost)
    zero_fill_cols = (
        ["participants_cnt", "ts_cnt", "dmg_cnt_sum", "transport_type_name_nunique"]
        + [f"{c}_sum" for c in PART_SUM_COLS + TS_SUM_COLS]
        + [f"{c}_nunique" for c in TS_CAT_COLS]
    )
    df_merged[zero_fill_cols] = df_merged[zero_fill_cols].fillna(0).astype(int)

    cat_fill_cols = [f"{c}_{s}" for c in TS_CAT_COLS for s in ("first", "last")] + [
        "owner_organization"
    ]
    df_merged[cat_fill_cols] = df_merged[cat_fill_cols].fillna("missing")

    # Редкие склеенные комбинации организаций (<10 ДТП) сворачиваем в 'others' только на батче
    if len(df_merged) > 1:
        counts = df_merged["owner_organization"].value_counts()
        rare = counts[counts < 10].index
        df_merged["owner_organization"] = (
            df_merged["owner_organization"]
            .astype(str)
            .fillna("missing")
            .where(~df_merged["owner_organization"].isin(rare), "others")
        )

    # Этап 3: убираем дубликат transp_amount, редкую колонку (6 ед.) и служебный id
    df_merged = df_merged.drop(columns=["id", "transp_amount", "ts_type_others_sum"], errors="ignore")

    # Координаты (55.0, 37.0) — аномальная заглушка; сохраняем флаг и сбрасываем в NaN
    geo_stub_mask = (df_merged["place_latitude"] == 55.0) & (df_merged["place_longitude"] == 37.0)
    df_merged["is_geo_stub"] = geo_stub_mask.astype(int)
    df_merged.loc[geo_stub_mask, ["place_latitude", "place_longitude"]] = np.nan

    # Нули в числе участников/ТС означают отсутствие данных -> переводим в NaN
    for count_col in ("participants_cnt", "ts_cnt"):
        df_merged[count_col] = df_merged[count_col].replace(0, np.nan)

    return df_merged
