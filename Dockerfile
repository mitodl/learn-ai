# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# hadolint global ignore=DL3008,DL3042

FROM mitodl/ol-python-base:3.14@sha256:5eae692032a61a466257093478e389e05d9089e63d5cad48173a745f33a10978 AS deps
LABEL maintainer="ODL DevOps <mitx-devops@mit.edu>"

# learn-ai has no app-specific apt extras; all required packages are in
# mitodl/ol-python-base:3.14.

# Install Python dependencies before copying source so this layer is only
# invalidated when lock files change.
COPY --chown=mitodl:mitodl pyproject.toml uv.lock /src/

USER mitodl
WORKDIR /src
# BuildKit cache mount keeps the uv download cache across builds.
# --no-default-groups, not --no-dev: pyproject's `default-groups = "all"` also
# selects the prek group, which --no-dev leaves in.
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000 \
    uv sync --frozen --no-install-project --no-default-groups

# Every default group (dev and prek, per `default-groups = "all"`), the same
# set development installs, before any source so a source edit reuses it.
FROM deps AS deps-dev

RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000 \
    uv sync --frozen --no-install-project

FROM deps AS runtime

# Add project source.
USER root
COPY . /src
WORKDIR /src

# Write commit hash for runtime introspection.
ARG GIT_REF
RUN mkdir -p /src/static && echo "$GIT_REF" >> /src/static/hash.txt

# Run collectstatic. Fake env vars satisfy Django settings validation at
# build time; none of these values reach the runtime container. --no-sync:
# `uv run` otherwise syncs every default group (all of them, per pyproject)
# into /opt/venv first, putting the dev group into this stage.
RUN UV_PROJECT_ENVIRONMENT=/opt/venv \
    DATABASE_URL="postgres://postgres:postgres@localhost:5433/postgres" \
    MITOL_SECURE_SSL_REDIRECT="False" \
    MITOL_DB_DISABLE_SSL="True" \
    MITOL_FEATURES_DEFAULT="True" \
    CELERY_TASK_ALWAYS_EAGER="True" \
    CELERY_BROKER_URL="redis://localhost:6379/4" \
    CELERY_RESULT_BACKEND="redis://localhost:6379/4" \
    MITOL_APP_BASE_URL="http://localhost:8002/" \
    MAILGUN_KEY="fake_mailgun_key" \
    MAILGUN_SENDER_DOMAIN="other.fake.site" \
    MITOL_COOKIE_DOMAIN="localhost" \
    MITOL_COOKIE_NAME="cookie_monster" \
    uv run --no-sync python3 manage.py collectstatic --noinput --clear

USER mitodl

EXPOSE 8888
EXPOSE 8001
ENV PORT=8001
CMD ["sh", "-c", "exec granian --interface asgi --host 0.0.0.0 --port ${PORT:-8001} main.asgi:application"]

# ─── Azure CLI for the development target ─────────────────────────────────────
# Lets DefaultAzureCredential reach Azure OpenAI with an `az login` session (see
# "Azure OpenAI models" in the README). Opt-in because it adds about 700 MB.
# Built apart from the source so a source edit re-copies it rather than
# reinstalling it, and as mitodl so it leaves nothing root-owned in the shared
# uv cache.
FROM mitodl/ol-python-base:3.14@sha256:5eae692032a61a466257093478e389e05d9089e63d5cad48173a745f33a10978 AS azure-cli
ARG INSTALL_AZURE_CLI=false
ARG AZURE_CLI_VERSION=2.94.0
RUN install -d -o mitodl -g mitodl /opt/azure-cli
USER mitodl
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000 \
    if [ "$INSTALL_AZURE_CLI" = "true" ]; then \
      UV_TOOL_DIR=/opt/azure-cli/tools UV_TOOL_BIN_DIR=/opt/azure-cli/bin \
        uv tool install "azure-cli==${AZURE_CLI_VERSION}"; \
    fi

# ─── Development target ───────────────────────────────────────────────────────
FROM runtime AS development

RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000 \
    uv sync --frozen --no-install-project

COPY --from=azure-cli /opt/azure-cli /opt/azure-cli
ENV PATH="${PATH}:/opt/azure-cli/bin"
# So the named volume compose mounts over ~/.azure is owned by mitodl.
USER root
RUN install -d -o mitodl -g mitodl /home/mitodl/.azure
USER mitodl

# ─── Local-dev target (ol-infrastructure local-dev k8s/Tilt stack) ────────────
# FROM deps-dev, not development: development installs the default groups after
# the source, so every source edit would reinstall them and ship them as a new
# layer.
# The command and PORT come from the k8s manifest.
FROM deps-dev AS local-dev

# Owned by mitodl because Tilt's live update writes synced files as mitodl. No
# collectstatic: the webapp's collectstatic init container fills
# /src/staticfiles, an emptyDir, before the server starts. static/ is in
# STATICFILES_DIRS but not in the repo; management commands warn without it.
COPY --chown=mitodl:mitodl . /src
RUN mkdir -p /src/static

# Reload is set here rather than in the k8s manifest, which also runs the
# published image when there is no checkout to build. A short kill timeout stops
# a worker that won't exit from stalling a reload. Without
# RELOAD_IGNORE_WORKER_FAILURE, a save that breaks the import exits granian, and
# the restarted container comes back without the synced edits.
ENV GRANIAN_RELOAD=true \
    GRANIAN_RELOAD_IGNORE_WORKER_FAILURE=true \
    GRANIAN_WORKERS_KILL_TIMEOUT=1

# ─── Production target ───────────────────────────────────────────────────────
# MUST BE THE LAST STAGE. A build without --target produces the last stage, and
# that has to be the production image, not the development target above. Add
# new stages above this one.
FROM runtime AS production
