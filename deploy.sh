#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

COMPOSE="${COMPOSE:-docker compose}"
ENV_FILE="${ENV_FILE:-.env}"
BRANCH="${BRANCH:-}"
API_PORT="${API_PORT:-8000}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${API_PORT}/api/v1/health}"
SKIP_PULL="${SKIP_PULL:-0}"
SKIP_PIPELINE="${SKIP_PIPELINE:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
ALLOW_DIRTY="${DEPLOY_ALLOW_DIRTY:-0}"

log() {
  printf '\n[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"
}

fail() {
  printf '\nDeploy failed: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'USAGE'
CCTI deployment script

Run from the server-side repository directory:

  ./deploy.sh

Environment overrides:

  BRANCH=main              Checkout/pull a specific branch before deployment
  SKIP_PULL=1             Do not run git pull
  SKIP_BUILD=1            Do not rebuild Docker image
  SKIP_PIPELINE=1         Do not run the pipeline job
  API_PORT=8000           Port used for local health check
  HEALTH_URL=http://...   Override health check URL
  DEPLOY_ALLOW_DIRTY=1    Allow deployment with local uncommitted changes

USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

command -v docker >/dev/null 2>&1 || fail "docker is not installed or not in PATH."
$COMPOSE version >/dev/null 2>&1 || fail "'$COMPOSE' is unavailable. Install Docker Compose v2."

[[ -f "docker-compose.yml" ]] || fail "docker-compose.yml not found. Run this script from the CCTI repo root."
[[ -f "$ENV_FILE" ]] || fail "$ENV_FILE not found. Copy .env.example to .env and set production values."

if grep -q "replace-with-your-misp-api-key" "$ENV_FILE"; then
  fail "$ENV_FILE still contains the placeholder MISP_API_KEY."
fi

if [[ "$SKIP_PULL" != "1" && -d ".git" ]]; then
  if [[ "$ALLOW_DIRTY" != "1" ]]; then
    git diff --quiet || fail "working tree has uncommitted changes. Commit/stash them or set DEPLOY_ALLOW_DIRTY=1."
    git diff --cached --quiet || fail "index has staged changes. Commit/stash them or set DEPLOY_ALLOW_DIRTY=1."
  fi

  if [[ -n "$BRANCH" ]]; then
    log "Checking out branch: $BRANCH"
    git checkout "$BRANCH"
  fi

  log "Pulling latest code"
  git pull --ff-only
else
  log "Skipping git pull"
fi

if [[ "$SKIP_BUILD" != "1" ]]; then
  log "Building Docker image"
  $COMPOSE build
else
  log "Skipping Docker build"
fi

if [[ "$SKIP_PIPELINE" != "1" ]]; then
  log "Running CTI pipeline"
  $COMPOSE --profile jobs run --rm pipeline
else
  log "Skipping pipeline run"
fi

log "Starting API service"
$COMPOSE up -d api

log "Waiting for API health check: $HEALTH_URL"
for attempt in {1..30}; do
  if curl -fsS "$HEALTH_URL" >/dev/null; then
    log "Deployment complete. API is healthy."
    $COMPOSE ps
    exit 0
  fi
  sleep 2
done

log "API logs"
$COMPOSE logs --tail=80 api || true
fail "API health check did not pass after 60 seconds."
