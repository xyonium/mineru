#!/usr/bin/env bash
set -euo pipefail

case "${MINERU_MODE:-all}" in
  webui)
    exec curl -sf --noproxy '*' --max-time 3 "http://127.0.0.1:${MINERU_WEBUI_PORT:-7860}/" >/dev/null
    ;;
  api)
    exec curl -sf --noproxy '*' --max-time 3 "http://127.0.0.1:${MINERU_API_PORT:-8000}/v1/health" >/dev/null
    ;;
  *)
    # all mode serves both V1 API and Gradio WebUI; keep strict (503 is NOT masked).
    curl -sf --noproxy '*' --max-time 2 "http://127.0.0.1:${MINERU_API_PORT:-8000}/v1/health" >/dev/null
    exec curl -sf --noproxy '*' --max-time 2 "http://127.0.0.1:${MINERU_WEBUI_PORT:-7860}/" >/dev/null
    ;;
esac
