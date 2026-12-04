# Custom LocalAI OCI backend: vllm-mineru
#
# Built on LocalAI v5.1.1's official pinned vLLM OCI backend images:
#   cuda12: quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
#   cuda13: quay.io/go-skynet/local-ai-backends@sha256:72b7bfee221e646a7b2ac66abf081cadf12f994c48ac2b23cf4279735a73dc09
#
# Two build targets:
#   - `overlay` (published as `:cuda13`): ~50KB overlay, upstream layers untouched.
#   - `cu129`   (published as `:cuda12`, `:cuda12-v100`, `:cu129`): fixes upstream
#               cuda12-vllm's unpinned cu130 regression. Pins the exact combination
#               verified on Tesla V100 (SM 7.0) / driver 575 (CUDA 12.9):
#                   torch==2.10.0+cu129  (arch list includes sm_70)
#                   torchvision==0.25.0+cu129
#                   torchaudio==2.10.0+cu129
#                   vllm==0.19.1         (pins torch 2.10; ships V1 logits_processor)
#
# Both targets add the MinerU2.5-Pro runtime patches:
#   1. Bundled standalone vLLM V1 NoRepeatNGramLogitsProcessor (zero extra pip deps)
#   2. Opt-in `options: ["skip_special_tokens:false"]` (preserves <|box_start|>/<|ref_start|>/<fcel>)
#   3. Opt-in `options: ["no_repeat_ngram_size:<N>"]` auto-wiring for vLLM V1
#   4. Lifts the legacy max_tokens=200 default cap in the released OCI backend.py
#
# LocalAI generates its own `/metadata.json` on install, so we do NOT ship one.

ARG BASE_BACKEND_IMAGE=quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
ARG TORCH_VERSION=2.10.0+cu129
ARG TORCHVISION_VERSION=0.25.0+cu129
ARG TORCHAUDIO_VERSION=2.10.0+cu129
ARG VLLM_VERSION=0.19.1

FROM ${BASE_BACKEND_IMAGE} AS upstream

# ==============================================================================
# Shared patcher stage (for the `overlay` target — never copies the 10GB+ /venv)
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
# Target `overlay`: CUDA 13 / sm_75..sm_120 — ~50KB extra layer
# ==============================================================================
FROM ${BASE_BACKEND_IMAGE} AS overlay
COPY --from=patcher /out/ /

# ==============================================================================
# Target `cu129`: true CUDA 12.9 with V100 (sm_70) support
# ==============================================================================
FROM python:3.12-slim AS cu129-builder

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG VLLM_VERSION

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
COPY --from=upstream / /backend/
COPY mineru_logits_processor.py /backend/mineru_logits_processor.py
COPY patch_backend.py relocate_venv.py /tmp/

RUN set -eux; \
    # 1. Point the portable venv at /backend/python so build-time installs work
    python3 /tmp/relocate_venv.py --prepare /backend; \
    # 2. Drop the orphaned CUDA 13 wheels left behind by upstream's unpinned torch+cu130
    /backend/venv/bin/python -c 'import importlib.metadata as m, sys; \
      drop = {"cuda-toolkit","nvidia-cublas","nvidia-cuda-cccl","nvidia-cuda-crt", \
        "nvidia-cuda-cupti","nvidia-cuda-nvcc","nvidia-cuda-nvdisasm","nvidia-cuda-nvrtc", \
        "nvidia-cuda-runtime","nvidia-cudnn-cu13","nvidia-cufft","nvidia-cufile", \
        "nvidia-curand","nvidia-cusolver","nvidia-cusparse","nvidia-cusparselt-cu13", \
        "nvidia-cutlass-dsl-libs-cu13","nvidia-nccl-cu13","nvidia-nvjitlink", \
        "nvidia-nvshmem-cu13","nvidia-nvtx","nvidia-nvvm"}; \
      installed = {d.metadata["Name"].lower() for d in m.distributions() if d.metadata and d.metadata["Name"]}; \
      sys.stdout.write(" ".join(sorted(drop & installed)))' > /tmp/orphan_cu13.txt; \
    ORPHAN_CU13=$(cat /tmp/orphan_cu13.txt); \
    echo "Orphaned CUDA 13 packages: ${ORPHAN_CU13:-<none>}"; \
    if [ -n "$ORPHAN_CU13" ]; then \
      uv pip uninstall --python /backend/venv/bin/python $ORPHAN_CU13; \
    fi; \
    # 3. Pin CUDA 12.9 (sm_70) torch stack + vLLM 0.19.1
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
    # 4. Apply the MinerU patches
    python3 /tmp/patch_backend.py /backend; \
    bash -n /backend/run.sh; \
    chmod +x /backend/run.sh; \
    # 5. Runtime verification inside the backend's own venv (no GPU required on the runner)
    PYTHONPATH=/backend /backend/venv/bin/python -c 'import pathlib, torch, vllm, grpc, backend_pb2, backend_pb2_grpc, mineru_logits_processor; \
      from vllm.engine.arg_utils import AsyncEngineArgs; \
      src = pathlib.Path("/backend/backend.py").read_text(encoding="utf-8"); \
      assert "[vllm-mineru patch]" in src, "backend.py patch missing"; \
      assert torch.__version__ == "'"${TORCH_VERSION}"'", f"Unexpected torch: {torch.__version__}"; \
      arch_flags = (torch._C._cuda_getArchFlags() or "").split(); \
      assert "sm_70" in arch_flags, f"Missing sm_70 (V100) in torch arch flags: {arch_flags}"; \
      assert vllm.__version__ == "'"${VLLM_VERSION}"'", f"Unexpected vllm: {vllm.__version__}"; \
      assert hasattr(AsyncEngineArgs, "logits_processors"), "Missing AsyncEngineArgs.logits_processors"; \
      print("VERIFIED CU129/V100 BACKEND:", torch.__version__, arch_flags, "vllm=", vllm.__version__, "grpc=", grpc.__version__)'; \
    # 6. Restore the relocatable venv layout LocalAI expects after unpacking
    python3 /tmp/relocate_venv.py --finalize /backend; \
    grep -q '^home = ../python$' /backend/venv/pyvenv.cfg; \
    readlink /backend/venv/bin/python3 | grep -qx '../../python/bin/python3'; \
    rm -rf /tmp/patch_backend.py /tmp/relocate_venv.py /backend/__pycache__ /root/.cache

# Slim the runtime payload. Every removal below was verified on a Tesla V100 with a
# real MinerU2.5-Pro parse through LocalAI (see docs: `scripts/e2e_mineru_test.py`).
#   * /lib duplicates the CUDA runtime that the venv already provides via nvidia-* wheels
#     (2.2 GB unpacked / ~1.5 GB compressed). Verified: inference works without it.
#   * flashinfer_cubin ships precompiled kernels for sm_75+; vLLM on V100 (sm_70)
#     uses the Triton path instead (~1.1 GB compressed).
#   * Headers, CMake files, static archives and bytecode are build-time only.
# Deliberately KEPT (removing them breaks `import torch` with a missing .so):
#   cusparselt, nccl, nvshmem, cudnn, cublas, cusparse, cusolver, cufft, nvrtc, ...
RUN set -eux; \
    rm -rf /backend/lib; \
    SP=/backend/venv/lib/python3.10/site-packages; \
    rm -rf "$SP/flashinfer_cubin"; \
    rm -rf "$SP/torch/include" "$SP/torch/share/cmake"; \
    find "$SP/torch/lib" -maxdepth 1 -type f -name '*.a' -delete; \
    find /backend/venv -type d -name '__pycache__' -prune -exec rm -rf {} +; \
    find /backend/venv -type f -name '*.pyc' -delete; \
    /backend/venv/bin/python -c 'import torch, vllm; print("post-slim import OK:", torch.__version__, vllm.__version__)'

# Two layers (runtime + venv) so GHCR can push/pull them in parallel
FROM scratch AS cu129
COPY --from=cu129-builder /backend/python /python
COPY --from=cu129-builder /backend/common /common
COPY --from=cu129-builder /backend/venv /venv
COPY --from=cu129-builder /backend/backend.py /backend/backend_pb2.py /backend/backend_pb2_grpc.py /backend/backend.proto /backend/mineru_logits_processor.py /backend/run.sh /backend/Makefile /backend/install.sh /backend/package.sh /backend/README.md /
