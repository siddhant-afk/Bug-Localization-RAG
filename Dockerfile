FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.10.4 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
COPY configs configs
COPY benchmarks/recent.json benchmarks/recent.json
COPY data/demo data/demo
RUN uv sync --frozen --no-dev && useradd --no-create-home app
# The volume belongs to root when first attached, so hand it over before dropping root.
CMD ["sh", "-c", "mkdir -p $BUGLOC_STATE && chown -R app $BUGLOC_STATE && exec setpriv --reuid=app --regid=app --clear-groups .venv/bin/bugloc demo --port 8080"]
