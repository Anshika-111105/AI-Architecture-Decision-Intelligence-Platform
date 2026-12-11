# ADIP API image. Build context: the repository root (see docker-compose.yml), because the API
# also needs the requirement extractor from ml/src/requirements.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/srv
WORKDIR /srv/api

COPY apps/api/requirements.txt .
RUN pip install -r requirements.txt

COPY apps/api/ .
# Only the pieces of the ML package the API calls, not datasets or notebooks.
COPY ml/__init__.py /srv/ml/__init__.py
COPY ml/src/__init__.py /srv/ml/src/__init__.py
COPY ml/src/requirements /srv/ml/src/requirements

# Run as an unprivileged user, not root.
RUN useradd --system --uid 10001 --no-create-home adip && chown -R adip /srv
USER adip

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# Apply database migrations, then start the server.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
