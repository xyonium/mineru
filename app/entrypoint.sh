#!/usr/bin/env bash
set -euo pipefail

# Pass through explicit CLI subcommands (e.g. `docker run ... models show`)
if [ "$#" -gt 0 ]; then
  exec mineru-kit "$@"
fi

python3 /app/bootstrap.py

echo "[entrypoint] mineru-app wrapper v${MINERU_WRAPPER_VERSION:-unknown} starting (mode=${MINERU_MODE:-all})"

# MinerU 4.x treats even empty MINERU_* env vars (e.g. MINERU_MODEL_VLM_SERVER_URL=""
# injected by Docker Compose) as explicit overrides over config.yaml, wiping the
# generated remote VLM settings or failing Pydantic bool validation.
# Strip all empty MINERU_* variables before launching mineru-kit.
for _var in "${!MINERU_@}"; do
  if [ -z "${!_var}" ]; then
    unset "$_var"
  fi
done

MODE="${MINERU_MODE:-all}"
API_HOST="${MINERU_API_HOST:-0.0.0.0}"
API_PORT="${MINERU_API_PORT:-8000}"
API_STARTUP_TIMEOUT="${MINERU_API_STARTUP_TIMEOUT:-90}"
WEBUI_HOST="${MINERU_WEBUI_HOST:-0.0.0.0}"
WEBUI_PORT="${MINERU_WEBUI_PORT:-7860}"
TIER="${MINERU_TIER:-standard}"
# Job-level parallelism. The parse server handles ONE job at a time by default, which
# serialises every upload and leaves the GPU idle between requests. Measured on a single
# V100: 8 concurrent uploads take 8.4 s at concurrency=1 but 0.5 s at concurrency=8.
CONCURRENCY="${MINERU_CONCURRENCY:-8}"

API_ARGS=(
  api-server
  --host "$API_HOST"
  --port "$API_PORT"
  --tier "$TIER"
  --concurrency "$CONCURRENCY"
)
if [ -n "${MINERU_API_KEY:-}" ]; then
  API_ARGS+=(--api-key "$MINERU_API_KEY")
fi

# Resolve loopback connect host when API_HOST is wildcard 0.0.0.0 / ::
API_CONNECT_HOST="$API_HOST"
if [ "$API_CONNECT_HOST" = "0.0.0.0" ] || [ "$API_CONNECT_HOST" = "::" ]; then
  API_CONNECT_HOST="127.0.0.1"
fi

case "$MODE" in
  api)
    mineru-kit "${API_ARGS[@]}" &
    API_PID=$!
    trap 'kill -TERM "$API_PID" 2>/dev/null || true' TERM INT
    for _ in $(seq 1 "$API_STARTUP_TIMEOUT"); do
      if curl -sf --max-time 2 "http://${API_CONNECT_HOST}:${API_PORT}/v1/health" >/dev/null 2>&1; then
        break
      fi
      kill -0 "$API_PID" 2>/dev/null || exit 1
      sleep 1
    done
    if [ "${MINERU_WARMUP:-true}" != "false" ]; then
      ( python3 /app/warmup.py ) &
    fi
    wait "$API_PID"
    ;;

  webui)
    ARGS=(--server-name "$WEBUI_HOST" --server-port "$WEBUI_PORT")
    if [ -n "${MINERU_API_URL:-}" ]; then
      ARGS+=(--api-url "$MINERU_API_URL")
    else
      ARGS+=(--tier "$TIER")
    fi
    exec mineru-kit webui "${ARGS[@]}"
    ;;

  all)
    # Run V1 API server + thin Gradio WebUI sharing the same single API process
    mineru-kit "${API_ARGS[@]}" &
    API_PID=$!
    WEBUI_PID=""

    cleanup() {
      kill -TERM "$API_PID" ${WEBUI_PID:+"$WEBUI_PID"} 2>/dev/null || true
      wait "$API_PID" 2>/dev/null || true
      if [ -n "$WEBUI_PID" ]; then
        wait "$WEBUI_PID" 2>/dev/null || true
      fi
    }
    trap cleanup TERM INT

    echo "[entrypoint] Waiting for MinerU V1 API on http://${API_CONNECT_HOST}:${API_PORT}/v1/health ..."
    READY=0
    for _ in $(seq 1 "$API_STARTUP_TIMEOUT"); do
      if curl -sf --max-time 2 "http://${API_CONNECT_HOST}:${API_PORT}/v1/health" >/dev/null 2>&1; then
        READY=1
        break
      fi
      if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "[entrypoint] mineru-kit api-server exited prematurely." >&2
        exit 1
      fi
      sleep 1
    done

    if [ "$READY" -ne 1 ]; then
      echo "[entrypoint] Timed out after ${API_STARTUP_TIMEOUT}s waiting for mineru-kit api-server." >&2
      cleanup
      exit 1
    fi

    echo "[entrypoint] MinerU V1 API is ready; starting Gradio WebUI on ${WEBUI_HOST}:${WEBUI_PORT} ..."

    # Warm the VLM path in the background: the first parse after a restart otherwise pays
    # ~35 s while LocalAI loads the vLLM engine. Non-blocking and non-fatal.
    if [ "${MINERU_WARMUP:-true}" != "false" ]; then
      ( python3 /app/warmup.py ) &
    fi
    # Note: mineru-kit webui automatically reads MINERU_API_KEY env var for Bearer auth
    mineru-kit webui \
      --server-name "$WEBUI_HOST" \
      --server-port "$WEBUI_PORT" \
      --api-url "http://${API_CONNECT_HOST}:${API_PORT}" &
    WEBUI_PID=$!

    set +e
    wait -n "$API_PID" "$WEBUI_PID"
    EXIT_CODE=$?
    set -e
    cleanup
    exit "$EXIT_CODE"
    ;;

  *)
    echo "[entrypoint] Unknown MINERU_MODE: '${MODE}' (expected: api | webui | all)" >&2
    exit 1
    ;;
esac
