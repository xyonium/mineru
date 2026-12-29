# Ultra-lightweight MinerU 4.x unified API + WebUI image (CPU / ONNX only)
# - No PyTorch, no CUDA, no bundled model weights
# - Includes `mineru[webui]` (from MinerU 4.5 WebUI lives in separate `mineru-webui` package;
#   plain `mineru` no longer pulls gradio and `mineru-kit webui` exits 1 without it).
# - Exact pin busts BuildKit pip-layer cache on version bumps and keeps mineru == mineru-webui.
# - Delegates heavy VLM inference (MinerU2.5-Pro) to LocalAI or any OpenAI-compatible VLM endpoint
# - Single image supports MINERU_MODE=api | webui | all

FROM python:3.12-slim

ARG MINERU_VERSION_SPEC="mineru[webui]==4.5.6"

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
        tini && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install base MinerU 4.x package only (ONNX + DocVortex + FastAPI V1 API + Gradio WebUI)
# Deliberately excludes [torch] and [full] extras to keep image lightweight (~1GB).
ENV PIP_ROOT_USER_ACTION=ignore
RUN python3 -m pip install --no-cache-dir "${MINERU_VERSION_SPEC}" && \
    python3 -m pip cache purge && \
    useradd --uid 10001 --create-home --shell /bin/bash mineru && \
    mkdir -p /data/mineru /app && \
    chown -R mineru:mineru /data/mineru /app

ENV PYTHONUNBUFFERED=1 \
    MINERU_WRAPPER_VERSION=4 \
    MINERU_HOME=/data/mineru \
    MINERU_UPDATE_CHECK_ENABLED=false \
    MINERU_MODE=all \
    MINERU_TIER=standard \
    MINERU_CONCURRENCY=8 \
    MINERU_TASK_TIMEOUT=7200 \
    # Self-healing watchdog: restarts container on latched task_timeout / engine_dead
    # 503s (30s confirmation window) or sustained engine_unavailable/unresponsive (>300s).
    MINERU_WATCHDOG_ENABLED=true \
    MINERU_WATCHDOG_INTERVAL=10 \
    MINERU_WATCHDOG_FATAL_THRESHOLD=3 \
    MINERU_WATCHDOG_TRANSIENT_TIMEOUT=300 \
    MINERU_WATCHDOG_MAX_RESTARTS=4 \
    MINERU_WATCHDOG_RESTART_WINDOW=900 \
    MINERU_WATCHDOG_STABLE_SECONDS=300 \
    MINERU_SHUTDOWN_GRACE_SECONDS=15 \
    # ONNX Runtime threads for the CPU-side layout/OCR models. MinerU defaults to
    # 4 intra / 1 inter, which leaves most cores idle: measured on 28 cores,
    # 64 pages went from 116 s to 79 s. Lower these on small machines.
    MINERU_INTRA_OP_NUM_THREADS=16 \
    MINERU_INTER_OP_NUM_THREADS=4 \
    MINERU_API_HOST=0.0.0.0 \
    MINERU_API_PORT=8000 \
    MINERU_API_STARTUP_TIMEOUT=90 \
    # Trust X-Forwarded-Proto only from the LAN reverse proxy/localhost so task
    # upload/result URLs keep https:// when TLS terminates at Traefik.
    FORWARDED_ALLOW_IPS=192.168.254.0/24,127.0.0.1,::1 \
    MINERU_API_KEY="" \
    MINERU_WEBUI_HOST=0.0.0.0 \
    MINERU_WEBUI_PORT=7860 \
    MINERU_SMALL_BACKEND=onnx \
    MINERU_ONNX_DEVICE=cpu \
    MINERU_MODEL_SOURCE=local \
    MINERU_AUTO_DOWNLOAD_SMALL_MODELS=true \
    MINERU_SMALL_MODEL_DOWNLOAD_SOURCE=auto \
    MINERU_MALLOC_TRIM=true \
    # LocalAI / remote VLM integration (empty URL by default; set via compose/.env)
    LOCALAI_URL="" \
    LOCALAI_API_KEY="" \
    LOCALAI_AUTO_PROVISION=true \
    LOCALAI_VLM_BACKEND=vllm-mineru \
    LOCALAI_VLM_BACKEND_URI="oci://ghcr.io/xyonium/mineru-localai-backend:cuda12" \
    LOCALAI_ALLOW_UNPATCHED_VLLM=false \
    LOCALAI_VLM_GPU_MEMORY_UTILIZATION=0.22 \
    LOCALAI_VLM_MAX_MODEL_LEN=8192 \
    LOCALAI_VLM_DTYPE=float16 \
    LOCALAI_VLM_NO_REPEAT_NGRAM_SIZE=100 \
    LOCALAI_VLM_ENFORCE_EAGER=true \
    LOCALAI_VLM_USE_LOCAL_FILES=false \
    LOCALAI_SYNC_WAIT=false \
    # Warm the VLM path once at startup so the first real upload is not the one paying
    # LocalAI's ~35 s vLLM engine load. Set MINERU_WARMUP=false to skip.
    MINERU_WARMUP=true \
    LOCALAI_SYNC_TIMEOUT=900 \
    LOCALAI_SYNC_REQUIRED=true \
    LOCALAI_FORCE_REIMPORT=false \
    # Optional MinerU 4.x LLM-aided post-processing (replaces legacy mineru.json llm-aided-config)
    MINERU_LLM_AIDED_BASE_URL="" \
    MINERU_LLM_AIDED_API_KEY="" \
    MINERU_LLM_AIDED_MODEL="" \
    MINERU_LLM_AIDED_ENABLE_THINKING="" \
    MINERU_LLM_AIDED_MAX_CONCURRENCY=16 \
    MINERU_LLM_AIDED_TITLE_LEVELING=false \
    MINERU_LLM_AIDED_CROSS_PAGE_TABLE_MERGE=false \
    # Generic webhook fallback (used when VLM_SYNC_PROVIDER=webhook or VLM_MODEL_SYNC_URL is set)
    VLM_SYNC_PROVIDER=auto \
    VLM_MODEL_SYNC_URL="" \
    VLM_MODEL_SYNC_API_KEY="" \
    VLM_MODEL_SYNC_ENGINE="" \
    VLM_MODEL_SYNC_SOURCE=huggingface \
    VLM_MODEL_SYNC_REQUIRED=false \
    VLM_MODEL_SYNC_TIMEOUT=60

WORKDIR /app
COPY --chown=mineru:mineru --chmod=755 bootstrap.py entrypoint.sh healthcheck.sh warmup.py health_guard.py /app/

USER mineru
EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=5m --retries=5 \
    CMD ["/app/healthcheck.sh"]

# -g forwards SIGTERM/SIGINT to the entire process group (including bootstrap.py)
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/app/entrypoint.sh"]
