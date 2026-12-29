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
CONCURRENCY="${MINERU_CONCURRENCY:-8}"
# Maximum execution seconds per parse execution before MinerU latches task_timeout.
TASK_TIMEOUT="${MINERU_TASK_TIMEOUT:-7200}"
SHUTDOWN_GRACE_SECONDS="${MINERU_SHUTDOWN_GRACE_SECONDS:-15}"

API_ARGS=(
  api-server
  --host "$API_HOST"
  --port "$API_PORT"
  --tier "$TIER"
  --concurrency "$CONCURRENCY"
  --task-timeout "$TASK_TIMEOUT"
)
if [ -n "${MINERU_API_KEY:-}" ]; then
  API_ARGS+=(--api-key "$MINERU_API_KEY")
fi

# Resolve loopback connect host when API_HOST is wildcard 0.0.0.0 / ::
API_CONNECT_HOST="$API_HOST"
if [ "$API_CONNECT_HOST" = "0.0.0.0" ] || [ "$API_CONNECT_HOST" = "::" ]; then
  API_CONNECT_HOST="127.0.0.1"
fi

API_PID=""
WEBUI_PID=""
WATCHDOG_PID=""
WARMUP_PID=""
SHUTDOWN_SIGNALED=0
CLEANING_UP=0

cleanup() {
  if [ "${CLEANING_UP:-0}" -eq 1 ]; then
    return 0
  fi
  CLEANING_UP=1

  local pids=()
  local p
  for p in "${WATCHDOG_PID:-}" "${WARMUP_PID:-}" "${WEBUI_PID:-}" "${API_PID:-}"; do
    if [ -n "$p" ]; then
      pids+=("$p")
    fi
  done
  if [ "${#pids[@]}" -eq 0 ]; then
    return 0
  fi

  # 1) Graceful SIGTERM to all remaining children
  for p in "${pids[@]}"; do
    if kill -0 "$p" 2>/dev/null; then
      kill -TERM "$p" 2>/dev/null || true
    fi
  done

  # 2) Single bounded grace window. MinerU's ExecutionStore.shutdown() can hang in
  #    drain_future() waiting for stuck postprocess threads, so we never wait unboundedly.
  local elapsed=0
  while [ "$elapsed" -lt "$SHUTDOWN_GRACE_SECONDS" ]; do
    local any_alive=0
    for p in "${pids[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        any_alive=1
        break
      fi
    done
    if [ "$any_alive" -eq 0 ]; then
      break
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done

  # 3) Force-kill anything still alive
  for p in "${pids[@]}"; do
    if kill -0 "$p" 2>/dev/null; then
      echo "[entrypoint] PID ${p} still running after ${SHUTDOWN_GRACE_SECONDS}s; sending SIGKILL." >&2
      kill -KILL "$p" 2>/dev/null || true
    fi
  done
  for p in "${pids[@]}"; do
    wait "$p" 2>/dev/null || true
  done
}

on_exit() {
  local rc=$?
  trap - EXIT TERM INT
  cleanup
  if [ "${SHUTDOWN_SIGNALED:-0}" -eq 1 ]; then
    exit 0
  fi
  if [ "$rc" -eq 0 ]; then
    # Any unsignalled exit of a supervised child (even 0) should trigger restart: unless-stopped.
    exit 1
  fi
  exit "$rc"
}

trap on_exit EXIT
trap 'SHUTDOWN_SIGNALED=1; exit 0' TERM INT

wait_for_api() {
  local ready=0
  for _ in $(seq 1 "$API_STARTUP_TIMEOUT"); do
    if curl -sf --noproxy '*' --max-time 2 "http://${API_CONNECT_HOST}:${API_PORT}/v1/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
      echo "[entrypoint] mineru-kit api-server exited prematurely." >&2
      return 1
    fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    echo "[entrypoint] Timed out after ${API_STARTUP_TIMEOUT}s waiting for mineru-kit api-server." >&2
    return 1
  fi
  return 0
}

start_watchdog() {
  case "${MINERU_WATCHDOG_ENABLED:-true}" in
    0|false|FALSE|no|NO|off|OFF)
      WATCHDOG_PID=""
      return 0
      ;;
  esac
  python3 /app/health_guard.py &
  WATCHDOG_PID=$!
}

start_warmup() {
  if [ "${MINERU_WARMUP:-true}" != "false" ]; then
    ( exec python3 /app/warmup.py ) &
    WARMUP_PID=$!
  fi
}

collect_pids() {
  local p
  for p in "$@"; do
    if [ -n "$p" ]; then
      printf '%s\n' "$p"
    fi
  done
}

case "$MODE" in
  api)
    mineru-kit "${API_ARGS[@]}" &
    API_PID=$!
    wait_for_api || exit 1
    echo "[entrypoint] MinerU V1 API is ready on http://${API_CONNECT_HOST}:${API_PORT} ..."
    start_watchdog
    start_warmup
    mapfile -t SUPERVISED < <(collect_pids "$API_PID" "$WATCHDOG_PID")
    set +e
    wait -n "${SUPERVISED[@]}"
    EXIT_CODE=$?
    set -e
    exit "$EXIT_CODE"
    ;;

  webui)
    trap - EXIT TERM INT
    ARGS=(--server-name "$WEBUI_HOST" --server-port "$WEBUI_PORT")
    if [ -n "${MINERU_API_URL:-}" ]; then
      ARGS+=(--api-url "$MINERU_API_URL")
    else
      ARGS+=(--tier "$TIER")
    fi
    exec mineru-kit webui "${ARGS[@]}" --output-dir "${MINERU_WEBUI_OUTPUT_DIR:-/tmp/mineru-webui-output}"
    ;;

  all)
    mineru-kit "${API_ARGS[@]}" &
    API_PID=$!
    echo "[entrypoint] Waiting for MinerU V1 API on http://${API_CONNECT_HOST}:${API_PORT}/v1/health ..."
    wait_for_api || exit 1

    echo "[entrypoint] MinerU V1 API is ready; starting Gradio WebUI on ${WEBUI_HOST}:${WEBUI_PORT} ..."

    # Self-healing watchdog (only reacts after observing healthy state; restarts on latched task_timeout/engine_dead)
    start_watchdog
    start_warmup

    # Note: mineru-kit webui automatically reads MINERU_API_KEY env var for Bearer auth
    mineru-kit webui \
      --server-name "$WEBUI_HOST" \
      --server-port "$WEBUI_PORT" \
      --output-dir "${MINERU_WEBUI_OUTPUT_DIR:-/tmp/mineru-webui-output}" \
      --api-url "http://${API_CONNECT_HOST}:${API_PORT}" &
    WEBUI_PID=$!

    mapfile -t SUPERVISED < <(collect_pids "$API_PID" "$WEBUI_PID" "$WATCHDOG_PID")
    set +e
    wait -n "${SUPERVISED[@]}"
    EXIT_CODE=$?
    set -e
    exit "$EXIT_CODE"
    ;;

  *)
    echo "[entrypoint] Unknown MINERU_MODE: '${MODE}' (expected: api | webui | all)" >&2
    exit 1
    ;;
esac
