# Custom LocalAI OCI backend: vllm-mineru
#
# Built directly on top of LocalAI v5.1.1's official pinned vLLM OCI backend images:
#   cuda12: quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
#   cuda13: quay.io/go-skynet/local-ai-backends@sha256:72b7bfee221e646a7b2ac66abf081cadf12f994c48ac2b23cf4279735a73dc09
#
# Two build targets:
#   - `overlay` (used for `:cuda13`): ~50KB overlay preserving upstream layers untouched
#   - `cu129`   (used for `:cuda12` / `:cuda12-v100`): fixes upstream cuda12-vllm's unpinned
#               cu130 regression by pinning torch==2.10.0+cu129 + torchvision==0.25.0+cu129 +
#               torchaudio==0.25.0+cu129 + vllm==0.19.1 (adds sm_70 Volta/V100 & CUDA 12.9
#               driver support while removing orphaned cu130 CUDA wheels)
#
# Both targets add MinerU2.5-Pro runtime patches:
#   1. Bundled standalone vLLM V1 NoRepeatNGramLogitsProcessor (zero extra pip deps)
#   2. Opt-in `options: ["skip_special_tokens:false"]` support (preserves <|box_start|>/<|ref_start|>/<fcel>)
#   3. Opt-in `options: ["no_repeat_ngram_size:<N>"]` auto-wiring for vLLM V1
#   4. Lifts legacy max_tokens=200 default cap in released OCI backend.py
#
# LocalAI generates its own `/metadata.json` on install, so we do NOT ship one.

ARG BASE_BACKEND_IMAGE=quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
ARG TORCH_VERSION=2.10.0+cu129
ARG TORCHVISION_VERSION=0.25.0+cu129
ARG TORCHAUDIO_VERSION=2.10.0+cu129
ARG VLLM_VERSION=0.19.1

FROM ${BASE_BACKEND_IMAGE} AS upstream

# ==============================================================================
# Shared patcher stage (for `overlay` target — never copies 10GB /venv)
# ==============================================================================
FROM python:3.12-slim AS patcher

COPY mineru_logits_processor.py /out/mineru_logits_processor.py
COPY patch_backend.py /tmp/patch_backend.py

RUN --mount=from=upstream,source=/,target=/upstream_ro,ro \
    cp /upstream_ro/backend.py /out/backend.py && \
    cp /upstream_ro/run.sh /out/run.sh && \
    python3 /tmp/patch_backend.py /out && \
    python3 -c 'import ast, glob, pathlib, sys; \
      [ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p) for p in ("/out/backend.py", "/out/mineru_logits_processor.py")]; \
      ifaces = glob.glob("/upstream_ro/venv/lib/python*/site-packages/vllm/v1/sample/logits_processor/interface.py"); \
      assert ifaces, "Upstream vLLM V1 logits_processor interface.py not found in /upstream_ro/venv"; \
      src = pathlib.Path(ifaces[0]).read_text(encoding="utf-8"); \
      [sys.exit(f"Missing symbol {s} in {ifaces[0]}") for s in ("class BatchUpdate", "class LogitsProcessor", "class MoveDirectionality") if s not in src]; \
      print("Verified vLLM V1 logits_processor interface:", ifaces[0])' && \
    bash -n /out/run.sh && \
    chmod +x /out/run.sh && \
    rm -rf /out/__pycache__

# ==============================================================================
# Target 1: `overlay` (CUDA 13 / sm_75..sm_120 — ultra-fast 50KB layer overlay)
# ==============================================================================
FROM ${BASE_BACKEND_IMAGE} AS overlay
COPY --from=patcher /out/ /

# ==============================================================================
# Target 2: `cu129` (TRUE CUDA 12.9 + V100 sm_70..sm_120 — fixes upstream cu130)
# ==============================================================================
FROM python:3.12-slim AS cu129-builder

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG VLLM_VERSION

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
COPY --from=upstream / /backend/
COPY mineru_logits_processor.py /backend/mineru_logits_processor.py
COPY patch_backend.py /tmp/patch_backend.py

RUN set -eux; \
    # 1. Point portable venv at /backend/python for build-time installation & verification
    sed -i 's|^home = .*|home = /backend/python|' /backend/venv/pyvenv.cfg; \
    ln -sf /backend/python/bin/python3 /backend/venv/bin/python3; \
    ln -sf python3 /backend/venv/bin/python; \
    # 2. Remove orphaned CUDA 13 packages left over from upstream's unpinned torch+cu130
    ORPHAN_CU13=$(/backend/venv/bin/python -c 'import importlib.metadata as m; \
      drop = { \
        "cuda-toolkit", "nvidia-cublas", "nvidia-cuda-cccl", "nvidia-cuda-crt", \
        "nvidia-cuda-cupti", "nvidia-cuda-nvcc", "nvidia-cuda-nvdisasm", \
        "nvidia-cuda-nvrtc", "nvidia-cuda-runtime", "nvidia-cudnn-cu13", \
        "nvidia-cufft", "nvidia-cufile", "nvidia-curand", "nvidia-cusolver", \
        "nvidia-cusparse", "nvidia-cusparselt-cu13", "nvidia-cutlass-dsl-libs-cu13", \
        "nvidia-nccl-cu13", "nvidia-nvjitlink", "nvidia-nvshmem-cu13", \
        "nvidia-nvtx", "nvidia-nvvm" \
      }; \
      installed = {d.metadata["Name"].lower() for d in m.distributions() if d.metadata and d.metadata["Name"]}; \
      print(" ".join(sorted(drop & installed)))'); \
    if [ -n "$ORPHAN_CU13" ]; then \
      uv pip uninstall --python /backend/venv/bin/python $ORPHAN_CU13; \
    fi; \
    # 3. Install pinned CUDA 12.9 + V100 (sm_70) torch stack + vLLM 0.19.1
    uv pip install --python /backend/venv/bin/python --no-cache \
      --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu129 \
      --index-strategy unsafe-best-match \
      --reinstall-package torch \
      --reinstall-package torchvision \
      --reinstall-package torchaudio \
      "torch==${TORCH_VERSION}" \
      "torchvision==${TORCHVISION_VERSION}" \
      "torchaudio==${TORCHAUDIO_VERSION}" \
      "vllm==${VLLM_VERSION}"; \
    # 4. Apply MinerU patches to backend.py and run.sh
    python3 /tmp/patch_backend.py /backend; \
    bash -n /backend/run.sh; \
    chmod +x /backend/run.sh; \
    # 5. Real runtime import & ABI verification inside the backend's own portable venv
    PYTHONPATH=/backend /backend/venv/bin/python -c 'import ast, pathlib, torch, vllm, grpc, backend_pb2, backend_pb2_grpc, mineru_logits_processor; \
      from vllm.engine.arg_utils import AsyncEngineArgs; \
      [ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p) for p in ("/backend/backend.py", "/backend/mineru_logits_processor.py")]; \
      assert torch.__version__ == "'"${TORCH_VERSION}"'", f"Unexpected torch: {torch.__version__}"; \
      arch_flags = (torch._C._cuda_getArchFlags() or "").split(); \
      assert "sm_70" in arch_flags, f"Missing sm_70 (V100) in torch arch flags: {arch_flags}"; \
      assert vllm.__version__ == "'"${VLLM_VERSION}"'", f"Unexpected vllm: {vllm.__version__}"; \
      assert hasattr(AsyncEngineArgs, "logits_processors"), "Missing AsyncEngineArgs.logits_processors"; \
      print("VERIFIED CU129/V100 BACKEND:", torch.__version__, arch_flags, "vllm=", vllm.__version__, "grpc=", grpc.__version__)' ; \
    # 6. Restore relocatable portable venv symlinks, pyvenv.cfg, and shebangs
    ln -sf ../../python/bin/python3 /backend/venv/bin/python3; \
    ln -sf python3 /backend/venv/bin/python; \
    sed -i 's|^home = .*|home = ../python|' /backend/venv/pyvenv.cfg; \
    python3 -c 'import pathlib; \
      for p in pathlib.Path("/backend/venv/bin").iterdir(): \
        if p.is_file() and not p.is_symlink(): \
          data = p.read_bytes(); \
          if data.startswith(b"#!/backend/venv/bin/python"): \
            nl = data.find(b"\n"); \
            if nl != -1: p.write_bytes(b"#!/usr/bin/env python3" + data[nl:])'; \
    rm -rf /tmp/patch_backend.py /backend/__pycache__ /root/.cache

# Split into two layers (base runtime vs venv) for faster parallel GHCR push/pull
FROM scratch AS cu129
COPY --from=cu129-builder /backend/python /python
COPY --from=cu129-builder /backend/lib /lib
COPY --from=cu129-builder /backend/common /common
COPY --from=cu129-builder /backend/venv /venv
COPY --from=cu129-builder /backend/backend.py /backend/backend_pb2.py /backend/backend_pb2_grpc.py /backend/backend.proto /backend/mineru_logits_processor.py /backend/run.sh /
