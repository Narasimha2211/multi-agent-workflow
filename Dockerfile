# One image for the API, worker, scheduler, UI, and migrations. docker-compose.yml chooses the command.

FROM python:3.12-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies change rarely, so they get their own layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# The local embedding model, so that a run never waits for a download. Chroma checks its SHA-256.
RUN HOME=/model .venv/bin/python -c "from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 \
import ONNXMiniLM_L6_V2 as Model; Model(preferred_providers=['CPUExecutionProvider'])(['load'])" \
  && rm /model/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.tar.gz

COPY src ./src
RUN uv sync --locked --no-dev


FROM python:3.12-slim-trixie
RUN useradd --uid 10001 --create-home maw && install -d -o maw -g maw /data/files
WORKDIR /app
COPY --from=build --chown=maw:maw /model/.cache /home/maw/.cache
COPY --from=build /app /app
COPY alembic.ini ./
COPY migrations ./migrations
COPY .streamlit ./.streamlit
COPY scripts/run_demo.py ./scripts/

# Inside a container, listening on all interfaces is needed. docker-compose.yml publishes ports on localhost only.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MAW_API_HOST=0.0.0.0 \
    MAW_WORKSPACE_FILES_DIR=/data/files \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0
USER 10001
EXPOSE 8100 8601
CMD ["python", "-m", "maw.api.main"]
