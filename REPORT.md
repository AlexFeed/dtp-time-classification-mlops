# Итоговый отчёт о проверке курсового проекта

## 1. Идентификаторы проекта и артефактов
- **Репозиторий:** `https://github.com/AlexFeed/dtp-time-classification-mlops`
- **Итоговый Git tag:** `v1.0.0` (`https://github.com/AlexFeed/dtp-time-classification-mlops/releases/tag/v1.0.0`)
- **ClearML Project:** `dtp-time-classification`
- **ClearML Dataset `v1.0.0`:** `2bcd746149324e968c84a36b7ba0869b`
- **ClearML Dataset `v1.1.0`:** `55a27ced0aee4ab2ae30efc9f7c9f583`
  - Страница датасета: `https://app.clear.ml/datasets/simple/b36c492c425a44b3bd3d4c052d1c1002/experiments/55a27ced0aee4ab2ae30efc9f7c9f583`
- **ClearML Dataset `v2.0.0`:** `dbe7d4b5c9eb49708fc6234ebb002c49`
  - Страница датасета: `https://app.clear.ml/datasets/simple/b36c492c425a44b3bd3d4c052d1c1002/experiments/dbe7d4b5c9eb49708fc6234ebb002c49`
- **ClearML Final Task ID:** `9d929a75b57646f89abcdf3dd9462a89`
  - Страница эксперимента: `https://app.clear.ml/projects/1a9d45ccd9a441509738460f2efbd43a/experiments/9d929a75b57646f89abcdf3dd9462a89/output/log`
- **ClearML Output Model ID (`dtp-catboost-v1.0.0`):** `dd455815097d4d1a835e5c3dbd9ead0f`
  - Cloud URI: `https://files.clear.ml/dtp-time-classification/final_model_exp4_fe_clean_tuned_v2_0.9d929a75b57646f89abcdf3dd9462a89/models/final_catboost_model.cbm`
- **GitHub Actions CI:** `https://github.com/AlexFeed/dtp-time-classification-mlops/actions` *(конкретный `commit SHA` и ссылка на успешный прогон тега `v1.0.0` указываются в GitHub Release `v1.0.0` при сдаче)*

## 2. Соответствие требованиям курсовой

### Обязательные компоненты (80 баллов)
- **3.1 Git и воспроизводимое окружение (10/10):** ветки `feat/data-pipeline`, `feat/training`, `feat/inference-docker`, `feat/ci`, `feat/ui`, `docs/final-release` слиты через PR в `main`; Python `>=3.12,<3.13`; `pyproject.toml` + `poetry.lock`; `.gitignore`; финальный тег `v1.0.0`.
- **3.2 Docker (15/15):** `Dockerfile.inference` и `Dockerfile.ui` на `python:3.12-slim` (без `latest`), установка строго по `poetry.lock` (`--only main` / `--only ui`), non-root `appuser`, `.dockerignore`, `compose.yaml` (`docker compose up --build`), bind mount `./artifacts:/app/artifacts:ro`, работают `/health`, `/predict`, `/docs`.
- **3.3 Данные и эксперименты (15/15):** ClearML Datasets (`v1.0.0`, `v1.1.0`, `v2.0.0`), 4 сравнимых эксперимента на 3 фолдах `TimeSeriesSplit`, hold-out `final_test >= 2020-11-01`, выбор победителя по `mean_macro_f1`, загрузка модели в ClearML Model Registry.
- **3.4 Инференс-сервис и тесты (15/15):** FastAPI (`GET /health`, `POST /predict`, `/docs`), Pydantic-схемы с `Literal`-справочниками и обязательными полями, читаемый обработчик `422`, `model_version` в ответе, полный reuse препроцессинга, stateless, 13/13 автотестов `pytest` (покрытие `57.19%`).
- **3.5 Конфигурация и секреты (10/10):** `configs/config.yaml` (`clearml`, `data`, `train`, `inference`), `.env.example`, переносимые пути от `PROJECT_ROOT`, отсутствие секретов в Git и Docker-образах, ключи CI передаются через GitHub Actions Secrets.
- **3.6 Документация (10/10):** `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, Mermaid-схемы архитектуры и CI.
- **3.7 Материалы для сдачи (5/5):** данный `REPORT.md`, ссылки/ID и итоговый tag (демонстрация проводится вживую).

### Дополнительные компоненты (20 баллов)
- **4.1 Continuous Integration (10/10):** `.github/workflows/ci.yml` — `ruff check .`, скачивание реальных артефактов из ClearML, `pytest` + `junit.xml` + `coverage.xml` + `--cov-fail-under=55`, публикация отчётов, `docker build` с тегом `github.sha` (и тегом `v*`), smoke-test `/health` и очистка контейнера (`if: always()`), `concurrency` против дублирования PR-запусков.
- **4.5 Пользовательский интерфейс (10/10):** `ui/streamlit_app.py` в отдельном лёгком контейнере (`Dockerfile.ui`, порт `8501`), общается с FastAPI строго по HTTP (`/health`, `/predict`), интерактивная карта Москвы (`folium` + `streamlit-folium`), выпадающие списки из `app/schemas.py`, отображение `model_version`, вероятностей и читаемых ошибок `422`.

## 3. Результаты локальных проверок
- `poetry run ruff check .` → `All checks passed!`
- `poetry run pytest --cov=app --cov=src --cov-fail-under=55` → `13 passed`, итоговое покрытие **`57.19%`** (`app/schemas.py` 100%, `src/merge_clean.py` 100%, `src/config.py` 99%, `src/feature_engineering.py` 93%, `app/main.py` 87%).
- `docker compose up --build` → оба контейнера (`api` и `ui`) успешно стартуют, `api` проходит `healthcheck`.

## 4. Сценарий демонстрации проекта
1. Показать сборку/запуск через `docker compose up --build` (`api` + `ui`).
2. Показать успешный `GET http://localhost:8000/health`.
3. Выполнить один корректный `POST /predict` (в Swagger `/docs` или через Streamlit UI на `http://localhost:8501` с выбором точки на карте).
4. Выполнить один ошибочный запрос (например, убрать `accident_type` или задать `place_latitude: 999`) и показать контролируемый JSON-ответ `422`.

## 5. Идеи дальнейшего развития (вне рамок v1.0.0)
- Публикация Docker-образов в GitHub Container Registry (`ghcr.io`) на `push` в `main` / теге `v*` (переход от CI к CD).
- Подбор порогов классов для повышения `Macro F1` и добавление внешних признаков (почасовая погода, трафик).
- Мониторинг дрейфа входных признаков и распределений предсказаний в продакшене.
