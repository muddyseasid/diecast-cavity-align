FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

CMD ["python3", "-m", "diecast_cavity_align.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
