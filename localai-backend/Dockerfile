# Custom LocalAI OCI backend: vllm-mineru
#
# Built directly on top of LocalAI v5.1.1's official pinned vLLM OCI backend image:
#   cuda12: quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
#   cuda13: quay.io/go-skynet/local-ai-backends@sha256:72b7bfee221e646a7b2ac66abf081cadf12f994c48ac2b23cf4279735a73dc09
#
# Adds ONLY a tiny overlay layer (~50KB) over the upstream FROM-scratch OCI backend
# (preserving original upstream compressed layers so builds finish in ~2 minutes instead
# of re-archiving 10GB+):
#   1. Bundled standalone vLLM V1 NoRepeatNGramLogitsProcessor (zero extra pip deps,
#      never mutates LocalAI's relocatable Python venv or CUDA/torch ABI)
#   2. Opt-in `options: ["skip_special_tokens:false"]` support (critical because
#      MinerU2.5-Pro's <|box_start|>/<|ref_start|>/<fcel> tokens are special=true)
#   3. Opt-in `options: ["no_repeat_ngram_size:100"]` auto-wiring for vLLM V1
#   4. Lifts legacy max_tokens=200 default cap in released OCI backend.py
#
# LocalAI generates its own `/metadata.json` on install, so we do NOT ship one.

ARG BASE_BACKEND_IMAGE=quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39

FROM ${BASE_BACKEND_IMAGE} AS upstream

FROM python:3.12-slim AS patcher

COPY mineru_logits_processor.py /out/mineru_logits_processor.py
COPY patch_backend.py /tmp/patch_backend.py

# Mount upstream read-only to avoid copying 10GB+ of /venv into builder:
# 1. Copy only backend.py & run.sh into /out and patch them cleanly
# 2. Verify syntax via ast.parse (no builder cpython-312.pyc artifacts)
# 3. Verify upstream vLLM V1 logits_processor interface symbols exist inside /upstream_ro/venv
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

# Overlay only the 3 patched/added files on top of upstream's existing FROM-scratch layers
FROM ${BASE_BACKEND_IMAGE}
COPY --from=patcher /out/ /
