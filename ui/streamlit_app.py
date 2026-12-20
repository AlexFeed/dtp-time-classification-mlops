"""Streamlit UI для классификации времени суток ДТП через FastAPI-сервис инференса."""

from __future__ import annotations

import os
from datetime import date
from typing import Any, get_args

import folium
import httpx
import streamlit as st
from streamlit_folium import st_folium

from app.schemas import (
    DMG_RAW_COLS,
    THERE_OBJECT_COLS,
    AccidentType,
    AreaId,
    MainPddViolation,
    MeteoClouds,
    RoadConstruction,
    RoadName,
    RoadState,
    TransportType,
    TyreType,
)

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Классификация времени суток ДТП", layout="wide")


def _check_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except httpx.HTTPError:
        return None
    return None


def _render_sidebar() -> dict[str, Any] | None:
    st.sidebar.header("Статус сервиса")
    health = _check_health()
    if health and health.get("model_loaded"):
        st.sidebar.success("API доступен")
        st.sidebar.write(f"**Версия модели:** `{health.get('model_version', 'unknown')}`")
    else:
        st.sidebar.error("API недоступен или модель не загружена")
    st.sidebar.markdown(f"[Открыть Swagger `/docs`]({PUBLIC_API_URL}/docs)")
    return health


def _render_map_picker() -> tuple[float, float]:
    """Интерактивная карта Москвы: клик обновляет маркер через FeatureGroup без перезагрузки iframe."""
    if "lat" not in st.session_state:
        st.session_state["lat"] = 55.7558
    if "lon" not in st.session_state:
        st.session_state["lon"] = 37.6173

    st.caption("Кликните на карту, чтобы выбрать координаты ДТП (Москва и МО).")
    fmap = folium.Map(
        location=[55.7558, 37.6173],
        zoom_start=11,
        control_scale=True,
        attribution_control=False,
    )
    marker_group = folium.FeatureGroup(name="dtp_marker")
    marker_group.add_child(
        folium.CircleMarker(
            location=[st.session_state["lat"], st.session_state["lon"]],
            radius=8,
            color="#d62728",
            fill=True,
            fill_color="#d62728",
            fill_opacity=0.85,
            tooltip="Точка ДТП",
        )
    )

    map_state = st_folium(
        fmap,
        feature_group_to_add=marker_group,
        height=340,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="dtp_map",
    )
    clicked = map_state.get("last_clicked") if map_state else None
    if clicked:
        new_lat = max(54.0, min(57.0, round(float(clicked["lat"]), 6)))
        new_lon = max(35.0, min(40.0, round(float(clicked["lng"]), 6)))
        st.session_state["lat"] = new_lat
        st.session_state["lon"] = new_lon

    return float(st.session_state["lat"]), float(st.session_state["lon"])


def _build_payload() -> dict[str, Any]:
    st.subheader("1. Данные о ДТП (`accident`)")
    map_lat, map_lon = _render_map_picker()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        moment_date = st.date_input("Дата ДТП", value=date(2020, 11, 15))
    with col2:
        accident_type = st.selectbox("Вид ДТП", options=list(get_args(AccidentType)))
    with col3:
        place_latitude = st.number_input(
            "Широта",
            value=map_lat,
            min_value=54.0,
            max_value=57.0,
            format="%.6f",
        )
        st.session_state["lat"] = float(place_latitude)
    with col4:
        place_longitude = st.number_input(
            "Долгота",
            value=map_lon,
            min_value=35.0,
            max_value=40.0,
            format="%.6f",
        )
        st.session_state["lon"] = float(place_longitude)

    with st.expander("Дополнительные условия (дорога, погода, округ, объекты рядом)"):
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            tr_area_state_code = st.selectbox("Состояние дороги", options=list(get_args(RoadState)))
        with e2:
            meteo_clouds = st.selectbox("Погода", options=list(get_args(MeteoClouds)), index=1)
        with e3:
            area_id = st.selectbox("Округ (area_id)", options=list(get_args(AreaId)))
        with e4:
            road_constructions_here = st.selectbox(
                "Объект на месте ДТП",
                options=list(get_args(RoadConstruction)),
            )

        road_name = st.selectbox("Дорога / трасса (`road_name`)", options=list(get_args(RoadName)))
        there_labels = {col.removeprefix("there_"): col for col in THERE_OBJECT_COLS}
        selected_there = st.multiselect(
            "Объекты рядом с местом ДТП (`there_objects`)",
            options=list(there_labels.keys()),
        )
        there_objects = {there_labels[label]: 1 for label in selected_there}

    st.subheader("2. Участники (`participants`)")
    pdd_options = list(get_args(MainPddViolation))
    n_participants = st.number_input("Количество участников", min_value=0, max_value=5, value=1, step=1)
    participants: list[dict[str, Any]] = []
    for i in range(int(n_participants)):
        p1, p2, p3, p4 = st.columns([3, 1, 1, 3])
        with p1:
            main_pdd = st.selectbox(
                f"Основное нарушение ПДД #{i + 1}",
                options=pdd_options,
                index=2,
                key=f"main_pdd_{i}",
            )
        with p2:
            age = st.number_input(f"Возраст #{i + 1}", min_value=0, max_value=120, value=32, key=f"age_{i}")
        with p3:
            service_len = st.number_input(
                f"Стаж #{i + 1}",
                min_value=0,
                max_value=100,
                value=8,
                key=f"service_len_{i}",
            )
        with p4:
            attendant_pdd = st.selectbox(
                f"Сопутствующее нарушение ПДД #{i + 1}",
                options=pdd_options,
                index=0,
                key=f"attendant_pdd_{i}",
            )
        participants.append(
            {
                "main_pdd_derangements": main_pdd,
                "attendant_pdd_derangements": attendant_pdd,
                "age": float(age),
                "driver_service_length": float(service_len),
            }
        )

    st.subheader("3. Транспортные средства (`vehicles`)")
    dmg_labels = {col.removeprefix("dmg_"): col for col in DMG_RAW_COLS}
    n_vehicles = st.number_input("Количество ТС", min_value=0, max_value=5, value=1, step=1)
    vehicles: list[dict[str, Any]] = []
    for i in range(int(n_vehicles)):
        v1, v2, v3, v4 = st.columns([2, 1, 2, 2])
        with v1:
            ts_type = st.selectbox(
                f"Тип ТС #{i + 1}",
                options=list(get_args(TransportType)),
                key=f"ts_type_{i}",
            )
        with v2:
            dmg_cnt = st.number_input(
                f"Число повреждений #{i + 1}",
                min_value=0,
                max_value=30,
                value=1,
                key=f"dmg_cnt_{i}",
            )
        with v3:
            tyre_type = st.selectbox(
                f"Шины #{i + 1}",
                options=list(get_args(TyreType)),
                key=f"tyre_type_{i}",
            )
        with v4:
            owner_org = st.text_input(
                f"Организация-владелец #{i + 1}",
                value="missing",
                help="Например: каршеринг, такси, мосгортранс, лизинг (или оставьте missing).",
                key=f"owner_org_{i}",
            )
        selected_dmg = st.multiselect(
            f"Повреждённые части ТС #{i + 1} (`damaged_parts`)",
            options=list(dmg_labels.keys()),
            key=f"damaged_parts_{i}",
        )
        damaged_parts = {dmg_labels[label]: 1 for label in selected_dmg}

        vehicles.append(
            {
                "sort": i + 1,
                "transport_type_name": ts_type,
                "dmg_cnt": max(int(dmg_cnt), len(damaged_parts)),
                "tyre_type_code": tyre_type,
                "owner_organization": owner_org.strip() or "missing",
                "damaged_parts": damaged_parts,
            }
        )

    return {
        "accident": {
            "moment_date": moment_date.isoformat(),
            "accident_type": accident_type,
            "place_latitude": float(place_latitude),
            "place_longitude": float(place_longitude),
            "tr_area_state_code": tr_area_state_code,
            "meteo_clouds": meteo_clouds,
            "area_id": area_id,
            "road_constructions_here": road_constructions_here,
            "road_name": road_name,
            "there_objects": there_objects,
        },
        "participants": participants,
        "vehicles": vehicles,
    }


def _render_error(resp: httpx.Response) -> None:
    try:
        body = resp.json()
    except ValueError:
        st.error(f"Ошибка сервиса (HTTP {resp.status_code}): {resp.text}")
        return

    msg = body.get("message") or body.get("detail") or f"HTTP {resp.status_code}"
    st.error(f"**Ошибка (HTTP {resp.status_code}):** {msg}")
    for item in body.get("details", []):
        st.write(f"- `{item.get('field')}`: {item.get('message')}")


def main() -> None:
    st.title("Классификация времени суток ДТП")
    st.caption("Интерфейс обращается напрямую к FastAPI-сервису инференса (POST /predict).")

    _render_sidebar()
    payload = _build_payload()

    if st.button("Предсказать время суток", type="primary"):
        try:
            with st.spinner("Запрос к API..."):
                resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=15.0)
        except httpx.HTTPError as exc:
            st.error(f"Не удалось подключиться к API `{API_URL}`: {exc}")
            return

        if resp.status_code != 200:
            _render_error(resp)
            with st.expander("Отправленный JSON"):
                st.json(payload)
            return

        result = resp.json()
        probs: dict[str, float] = result["probabilities"]
        predicted_name = result["predicted_class_name"]
        confidence = probs.get(predicted_name, 0.0) * 100

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Предсказанный класс", predicted_name)
        m2.metric("Уверенность", f"{confidence:.1f}%")
        m3.metric("Версия модели", result["model_version"])

        st.bar_chart(probs)

        with st.expander("Показать отправленный JSON и ответ API"):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Запрос (`POST /predict`)**")
                st.json(payload)
            with c_right:
                st.markdown("**Ответ API (`200 OK`)**")
                st.json(result)


if __name__ == "__main__":
    main()
