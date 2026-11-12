# Single image, two entry points: the Streamlit UI (default) and the FastAPI
# serving endpoint. Keeping them in one image means the model code that trained
# a pipeline is byte-identical to the code that serves it.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so the layer caches across source changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY app/ ./app/
COPY .streamlit/ ./.streamlit/
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
