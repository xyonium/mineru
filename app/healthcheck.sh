#!/usr/bin/env bash
set -euo pipefail

case "${MINERU_MODE:-all}" in
  webui)
    exec curl -sf --max-time 3 "http://127.0.0.1:${MINERU_WEBUI_PORT:-7860}/" >/dev/null
    ;;
  *)
    exec curl -sf --max-time 3 "http://127.0.0.1:${MINERU_API_PORT:-8000}/v1/health" >/dev/null
    ;;
esac
