"""Pydantic-схемы запроса и ответа для FastAPI-сервиса инференса."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

AccidentType = Literal[
    "Столкновение",
    "Наезд на пешехода",
    "Наезд на стоящее т/с",
    "Наезд на препятствие",
    "Наезд на велосипедиста",
    "Падение пассажира",
    "Опрокидывание",
    "Съезд с дороги",
    "Наезд на внезапно возникшее препятствие",
    "Наезд на животное",
    "Отбрасывание предмета",
    "Падениегруза",
    "Возгорание ТС из-за технической неисправности ",
    "Иной вид ДТП",
    "others",
]

RoadState = Literal[
    "Сухое",
    "Мокрое",
    "Заснеженное",
    "Гололедица",
    "Загрязненное",
    "Обработанное противогололедными материалами",
    "Не установлено",
    "missing",
    "others",
]

RoadConstruction = Literal[
    "missing",
    "others",
    "АЗС",
    "Автостоянка (не отделённая от проезжей части)",
    "Автостоянка (отделенная от проезжей части)",
    "Внутридворовая территория",
    "Выезд с прилегающей территории",
    "Гаражные постройки (гаражный кооператив, товарищество либо иное место концентрированного размещения гаражей)",
    "Мост, эстакада, путепровод",
    "Нерегулируемое пересечение с круговым движением",
    "Нерегулируемый перекрёсток неравнозначных улиц (дорог)",
    "Нерегулируемый перекрёсток равнозначных улиц (дорог)",
    "Нерегулируемый пешеходный переход",
    "Остановка общественного транспорта",
    "Перегон (нет объектов на месте ДТП)",
    "Перегон (нет объектов на месте ДТП), Регулируемый перекресток",
    "Регулируемый перекресток",
    "Регулируемый перекресток, Регулируемый пешеходный переход",
    "Регулируемый пешеходный переход",
]

MeteoClouds = Literal[
    "Ясно",
    "Пасмурно",
    "Дождь",
    "Снегопад",
    "missing",
    "others",
]

AreaId = Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]

MainPddViolation = Literal[
    "Не нарушал ПДД",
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
    "Другое нарушение ПДД",
]

TransportType = Literal[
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

TyreType = Literal[
    "missing",
    "Летние",
    "Зимние",
    "Всесезонные",
    "Зимние шипованные",
    "other",
]

THERE_OBJECT_COLS = [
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


class AccidentInput(BaseModel):
    """Основные характеристики ДТП (без moment_time — это целевой признак)."""

    moment_date: date = Field(..., description="Дата ДТП в формате YYYY-MM-DD")
    accident_type: AccidentType = Field(..., description="Значение колонки 'Вид ДТП'")
    place_latitude: float = Field(..., ge=54.0, le=57.0, description="Широта (Москва/МО)")
    place_longitude: float = Field(..., ge=35.0, le=40.0, description="Долгота (Москва/МО)")
    place_path: str = Field(default="missing")
    road_name: str = Field(default="missing")
    street_name: str = Field(default="missing")
    tr_area_state_code: RoadState = Field(default="Сухое")
    road_constructions_here: RoadConstruction = Field(default="missing")
    meteo_clouds: MeteoClouds = Field(default="Пасмурно")
    area_id: AreaId = Field(default="1")
    district_id: str = Field(default="missing")
    road_constructions_there_cnt: int = Field(default=0, ge=0)
    there_objects: dict[str, int] = Field(
        default_factory=dict,
        description="Необязательные флаги объектов рядом (ключи из THERE_OBJECT_COLS, значения 0/1).",
    )


class ParticipantInput(BaseModel):
    """Одна строка участника ДТП (из таблицы df_participants)."""

    driver_service_length: float | None = Field(default=None, ge=0.0, le=100.0)
    age: float | None = Field(default=None, ge=0.0, le=120.0)
    service_length_is_na: int = Field(default=0, ge=0, le=1)
    age_is_na: int = Field(default=0, ge=0, le=1)
    is_invalid_age: int = Field(default=0, ge=0, le=1)
    is_invalid_service_length: int = Field(default=0, ge=0, le=1)
    main_pdd_derangements: MainPddViolation = Field(..., description="Основное нарушение ПДД")
    attendant_pdd_derangements: str = Field(
        default="Не нарушал ПДД",
        description="Сопутствующее нарушение ПДД (по умолчанию 'Не нарушал ПДД')",
    )


class VehicleInput(BaseModel):
    """Одна строка транспортного средства (из таблицы df_ts)."""

    sort: int = Field(..., ge=1, description="Порядковый номер ТС в карточке ДТП")
    prod_type_code: str = Field(default="Легковой")
    mark_name: str = Field(default="missing")
    owner_okopf_code: str = Field(default="missing")
    transport_type_name: TransportType = Field(..., description="Тип ТС")
    tyre_type_code: TyreType = Field(default="missing")
    owner_organization: str = Field(default="missing")
    dmg_cnt: int = Field(..., ge=0, description="Количество повреждений")
    dmg_rare_cnt: int = Field(default=0, ge=0)
    damaged_parts: dict[str, int] = Field(
        default_factory=dict,
        description="Необязательные флаги повреждений (ключи вида 'dmg_...', значения 0/1).",
    )


class PredictRequest(BaseModel):
    """Входной JSON для POST /predict (минимальный рабочий пример встроен в схему)."""

    accident: AccidentInput = Field(...)
    participants: list[ParticipantInput] = Field(default_factory=list)
    vehicles: list[VehicleInput] = Field(default_factory=list)

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class PredictResponse(BaseModel):
    """Ответ POST /predict с предсказанным классом, вероятностями и версией модели."""

    predicted_class: int = Field(ge=0, le=3)
    predicted_class_name: str
    probabilities: dict[str, float]
    model_version: str


class HealthResponse(BaseModel):
    """Ответ GET /health."""

    status: str
    model_loaded: bool
    model_version: str
