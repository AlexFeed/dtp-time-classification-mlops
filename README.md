# Классификация времени суток ДТП (MLOps)

Воспроизводимый MLOps-проект для предсказания времени суток дорожно-транспортного происшествия в Москве (4 класса) по данным о самом ДТП, участниках и транспортных средствах:
- **0 — Ночь** (`00:00–05:59`)
- **1 — Утро** (`06:00–11:59`)
- **2 — День** (`12:00–17:59`)
- **3 — Вечер** (`18:00–23:59`)

Реализованы версионирование данных и экспериментов (**ClearML**), модульный пайплайн подготовки и обучения (**CatBoost**), HTTP-сервис инференса (**FastAPI** + Pydantic), веб-интерфейс (**Streamlit** с интерактивной картой), контейнеризация (**Docker** + **Docker Compose**) и **GitHub Actions CI**.

---

## Архитектура и ML-процесс

```mermaid
%%{init: {'themeVariables': {'fontSize': '15px'}}}%%
flowchart TD
    subgraph Data["1. Данные и ClearML Datasets"]
        direction LR
        RAW["v1.0.0<br/>3 таблицы post-EDA"] --> MERGE["src/merge_clean.py"]
        MERGE --> V11["v1.1.0<br/>df_merged_clean"]
        V11 --> FE["src/feature_engineering.py<br/>+ BallTree"]
        FE --> V20["v2.0.0<br/>3 фолда, dev, test,<br/>spatial_density_ref.npz"]
    end

    subgraph Train["2. Обучение и ClearML Registry"]
        direction LR
        TR["src/train.py"] --> EXP["4 эксперимента<br/>TimeSeriesSplit (3 фолда)"]
        EXP --> FINAL["Финальный CatBoost (exp4)<br/>+ Dummy baseline"]
        FINAL --> REG["ClearML OutputModel<br/>dtp-catboost-v1.0.0"]
    end

    subgraph Serve["3. Docker Compose"]
        direction LR
        API["FastAPI<br/>Dockerfile.inference :8000"]
        UI["Streamlit UI<br/>Dockerfile.ui :8501"]
        UI -->|"GET /health<br/>POST /predict"| API
    end

    V11 --> TR
    V20 --> TR
    REG -->|"download_artifacts.py<br/>volume :ro"| API
```

### Схема CI (GitHub Actions)

```mermaid
%%{init: {'themeVariables': {'fontSize': '15px'}}}%%
flowchart TD
    EV["PR / push main / tag v*"] --> Q["Job quality<br/>Python 3.12 + Poetry lock"]

    subgraph QSteps["Проверки кода и модели"]
        direction LR
        L["ruff check ."] --> DL["download_artifacts.py<br/>(GitHub Secrets)"]
        DL --> PT["pytest + junit.xml<br/>coverage >= 55%"]
    end

    subgraph DSteps["Job docker-smoke (needs: quality)"]
        direction LR
        B["docker build<br/>Dockerfile.inference<br/>tag: commit SHA"] --> S["Smoke test<br/>GET /health"]
        S --> C["docker rm -f<br/>(if: always)"]
    end

    Q --> L
    PT --> B
```

---

## Требования к окружению

- Python **3.12** (`>=3.12,<3.13`)
- Poetry **`>=2.0,<3.0`**
- Docker и Docker Compose (для запуска контейнеров)
- Аккаунт ClearML (только для скачивания/загрузки данных и запуска обучения; самому inference-сервису ключи не нужны)

---

## Восстановление зависимостей

```powershell
git clone https://github.com/AlexFeed/dtp-time-classification-mlops.git
cd dtp-time-classification-mlops
git checkout v1.0.0

# Установка всех зависимостей (runtime + dev + test + ui) строго по poetry.lock
poetry install --with dev,test,ui --no-root
```

---

## Настройка переменных окружения

Скопируй шаблон `.env.example` в `.env` и заполни ключи ClearML (файл `.env` добавлен в `.gitignore` и никогда не коммитится):

```powershell
Copy-Item .env.example .env
```

Основные параметры приложения, разделённые на секции `clearml`, `data`, `train` и `inference`, хранятся в `configs/config.yaml`.

---

## Получение модели и артефактов из ClearML

Чтобы скачать обученную модель (`final_catboost_model.cbm`), метаданные (`model_metadata.json`) и координаты для `BallTree` (`spatial_density_ref.npz`) в папку `artifacts/`:

```powershell
poetry run python -m src.download_artifacts
```

Скрипт автоматически находит актуальную версию модели `dtp-catboost-v1.0.0` по параметрам из `configs/config.yaml` (при необходимости можно переопределить через `CLEARML_MODEL_ID` / `CLEARML_FINAL_TASK_ID`).

---

## Воспроизведение пайплайна данных и обучения

```powershell
# 1. Подготовка датасетов v1.1.0 и v2.0.0 из ClearML v1.0.0
poetry run python -m src.data_pipeline

# 2. Запуск всех 4 экспериментов на 3 фолдах + обучение финальной модели на dev и оценка на test
poetry run python -m src.train

# Опционально: переобучить только финальную модель по уже готовому artifacts/experiments_comparison.json
poetry run python -m src.train --final-only
```

---

## Линтер и тесты

```powershell
poetry run ruff check .
poetry run pytest --cov=app --cov=src --cov-report=term-missing --cov-fail-under=55
```

---

## Сборка и запуск через Docker Compose

Обе службы (`api` и `ui`) собираются и запускаются одной командой. Артефакты из локальной папки `./artifacts` монтируются в контейнер `api` в режиме только чтения (`:ro`):

```powershell
docker compose up --build
```

После запуска доступны:
- **Streamlit UI (с интерактивной картой Москвы):** `http://localhost:8501`
- **FastAPI Swagger UI:** `http://localhost:8000/docs`
- **Health check:** `http://localhost:8000/health`

Остановка: `docker compose down`.

---

## Примеры запросов к API

### `GET /health`

```powershell
Invoke-RestMethod http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "v1.0.0"
}
```

### `POST /predict`

```powershell
$body = '{
  "accident": {
    "moment_date": "2020-11-15",
    "accident_type": "Столкновение",
    "place_latitude": 55.7558,
    "place_longitude": 37.6173,
    "tr_area_state_code": "Сухое",
    "meteo_clouds": "Пасмурно"
  },
  "participants": [
    {
      "driver_service_length": 8.0,
      "age": 32.0,
      "main_pdd_derangements": "Неправильный выбор дистанции",
      "attendant_pdd_derangements": "Не нарушал ПДД"
    }
  ],
  "vehicles": [
    {
      "sort": 1,
      "transport_type_name": "Легковой",
      "dmg_cnt": 1
    }
  ]
}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json; charset=utf-8" -Body $body
```

На некорректный или неполный JSON сервис возвращает HTTP `422` с читаемым описанием полей (`error`, `message`, `details: [{field, message}]`).

---

## Структура репозитория

```text
.
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff, pytest + coverage, Docker smoke)
├── app/
│   ├── main.py                # FastAPI-сервис (/health, /predict, обработчик 422)
│   └── schemas.py             # Pydantic-схемы, Literal-справочники и DMG_RAW_COLS
├── configs/
│   └── config.yaml            # Единая конфигурация (clearml, data, train, inference)
├── src/
│   ├── config.py              # Загрузка YAML и .env с валидацией
│   ├── register_raw_dataset.py# Первичная регистрация v1.0.0 в ClearML
│   ├── merge_clean.py         # Агрегация участников/ТС, merge 3 таблиц, очистка заглушек
│   ├── feature_engineering.py # Календарные, гео-, кросс-фичи и BallTree Spatial Density
│   ├── data_pipeline.py       # Сборка v1.1.0 и v2.0.0 (TimeSeriesSplit + leak-free BallTree)
│   ├── train.py               # 4 эксперимента на фолдах, финальная модель и Registry
│   └── download_artifacts.py  # Скачивание модели и артефактов из ClearML
├── ui/
│   └── streamlit_app.py       # Streamlit UI с интерактивной картой Москвы
├── tests/
│   ├── test_config.py         # Тесты конфигурации и env overrides
│   ├── test_preprocessing.py  # Тесты merge_clean и feature_engineering
│   └── test_api.py            # Тесты /health, /predict, 422 и сборки признаков
├── Dockerfile.inference       # Образ FastAPI (python:3.12-slim, non-root, --only main)
├── Dockerfile.ui              # Образ Streamlit (python:3.12-slim, non-root, --only ui)
├── compose.yaml               # Запуск api + ui одной командой
├── .dockerignore
├── .env.example
├── pyproject.toml
├── poetry.lock
├── MODEL_CARD.md
├── DATASET_CARD.md
└── REPORT.md
```
