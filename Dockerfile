FROM python:3.12-slim AS build
WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[embed]"
# Put the embedding model in the image, so a container starts without a download.
RUN python -c "from pathlib import Path; from ragapi.retrieval.embeddings import FastEmbedder; FastEmbedder(cache_dir=Path('/models'))"

FROM python:3.12-slim AS app
RUN useradd --uid 10001 --create-home app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=app /models /app/data/models
COPY evalsets ./evalsets
COPY scripts ./scripts
RUN chown app /app /app/data
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=4s --start-period=90s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=3)"]
CMD ["uvicorn", "--factory", "ragapi.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]

FROM app AS test
USER root
RUN pip install --no-cache-dir "fakeredis[lua]>=2.24" "pytest>=8" "pytest-asyncio>=0.24"
COPY pyproject.toml ./
COPY tests ./tests
USER app
CMD ["pytest", "-p", "no:cacheprovider"]

# Keep the application as the default target.
FROM app
