FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

# Устанавливаем Poetry фиксированной мажорной версии
RUN pip install "poetry>=2.0,<3.0"

WORKDIR /app

# Сначала ставим только runtime-зависимости
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root

# Копируем только код сервиса, препроцессинга и конфиг (модель подключается через volume)
COPY app ./app
COPY src ./src
COPY configs ./configs

# Создаём non-root пользователя и точку монтирования артефактов
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
