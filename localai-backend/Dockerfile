# Custom LocalAI OCI backend: vllm-mineru
#
# Built directly on top of LocalAI v5.1.1's official pinned vLLM OCI backend image:
#   cuda12: quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39
#   cuda13: quay.io/go-skynet/local-ai-backends@sha256:72b7bfee221e646a7b2ac66abf081cadf12f994c48ac2b23cf4279735a73dc09
#
# Adds ONLY what stock LocalAI vLLM backend lacks for MinerU2.5-Pro:
#   1. Bundled standalone vLLM V1 NoRepeatNGramLogitsProcessor (zero extra pip deps,
#      never mutates LocalAI's relocatable Python venv or CUDA/torch ABI)
#   2. Opt-in `options: ["skip_special_tokens:false"]` support (critical because
#      MinerU2.5-Pro's <|box_start|>/<|ref_start|>/<fcel> tokens are special=true)
#   3. Opt-in `options: ["no_repeat_ngram_size:100"]` auto-wiring for vLLM V1
#
# Final stage is `FROM scratch` matching LocalAI's exact OCI backend packaging contract.
# LocalAI generates its own `/metadata.json` on install, so we do NOT ship one.

ARG BASE_BACKEND_IMAGE=quay.io/go-skynet/local-ai-backends@sha256:59113a129b4ff8ded8cd8bc4f54da3780016af8f20c0010b8ca452d518fa3b39

FROM ${BASE_BACKEND_IMAGE} AS upstream

FROM python:3.12-slim AS builder

COPY --from=upstream / /backend/
COPY mineru_logits_processor.py /backend/mineru_logits_processor.py
COPY patch_backend.py /tmp/patch_backend.py

# 1. Patch backend.py & run.sh cleanly
# 2. Verify syntax via ast.parse (avoids leaving builder cpython-312.pyc artifacts)
# 3. Verify upstream vLLM V1 logits_processor interface symbols exist inside the bundled venv
RUN python3 /tmp/patch_backend.py /backend && \
    python3 -c 'import ast, glob, pathlib, sys; \
      [ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p) for p in ("/backend/backend.py", "/backend/mineru_logits_processor.py")]; \
      ifaces = glob.glob("/backend/venv/lib/python*/site-packages/vllm/v1/sample/logits_processor/interface.py"); \
      assert ifaces, "Upstream vLLM V1 logits_processor interface.py not found in /backend/venv"; \
      src = pathlib.Path(ifaces[0]).read_text(encoding="utf-8"); \
      [sys.exit(f"Missing symbol {s} in {ifaces[0]}") for s in ("class BatchUpdate", "class LogitsProcessor", "class MoveDirectionality") if s not in src]; \
      print("Verified vLLM V1 logits_processor interface:", ifaces[0])' && \
    bash -n /backend/run.sh && \
    chmod +x /backend/run.sh && \
    rm -rf /tmp/patch_backend.py /backend/__pycache__

FROM scratch
COPY --from=builder /backend/ /
