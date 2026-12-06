#!/usr/bin/env python3
r"""Build-time patcher for LocalAI's vLLM backend to support MinerU2.5-Pro.

Supports both LocalAI vLLM backend.py generations:
- Newer (`return SamplingParams(**kwargs)`, post-50ba04681a)
- Released OCI (`sampling_params = SamplingParams(top_p=0.9, max_tokens=200)` + `return sampling_params`)

Applies four minimal, idempotent, assertion-guarded patches:
1. LoadModel(): parses opt-in `options:` entries strictly:
   - `skip_special_tokens:false|true` (critical for <|box_start|>/<|ref_start|>/<fcel>)
   - `no_repeat_ngram_size:<int>` (registers MinerUNoRepeatNGramLogitsProcessor on vLLM V1;
     fails LoadModel cleanly if vLLM lacks `logits_processors` support)
2. _build_sampling_params(): applies the configured `skip_special_tokens` and
   `extra_args["no_repeat_ngram_size"]` defaults onto vLLM SamplingParams, and
   removes the legacy 200-token silent truncation when `max_tokens` is omitted.
3. run.sh: exports absolute `PYTHONPATH` right after `backend_dir=$(dirname $0)` so
   BOTH normal gRPC mode AND multi-node `run.sh serve` mode expose `mineru_logits_processor`
   to spawned vLLM V1 EngineCore workers.
4. _predict(): strips the model's own outer LaTeX delimiters (`\[ ... \]`) and code
   fences on *recognition* replies. MinerU2.5-Pro wraps every formula in `\[ ... \]`;
   both MinerU's renderer (`docvortex` wraps content in `$...$`) and docling
   (`$$...$$` around FormulaItem.text) add their own delimiters, producing
   `$$\n\[...\]\n$$` nesting that breaks Markdown/MathML export. Only replies to
   recognised formula/code prompts are touched, so layout detection and plain text
   recognition are unaffected.
"""

from __future__ import annotations

import sys
from pathlib import Path

MARKER = "# [vllm-mineru patch]"

LOAD_MODEL_ANCHOR = "        try:\n            self.llm = AsyncLLMEngine.from_engine_args(engine_args)"

LOAD_MODEL_SNIPPET = """        # [vllm-mineru patch] Opt-in MinerU sampling & logits-processor options
        _mineru_opts = self._parse_options(request.Options)
        self.default_skip_special_tokens = None
        if "skip_special_tokens" in _mineru_opts:
            _raw_skip = str(_mineru_opts["skip_special_tokens"]).strip().lower()
            if _raw_skip in ("true", "1", "yes", "on"):
                self.default_skip_special_tokens = True
            elif _raw_skip in ("false", "0", "no", "off"):
                self.default_skip_special_tokens = False
            else:
                return backend_pb2.Result(
                    success=False,
                    message=f"[vllm-mineru] invalid boolean for skip_special_tokens: {_mineru_opts['skip_special_tokens']!r}",
                )
        self.default_no_repeat_ngram_size = 0
        if "no_repeat_ngram_size" in _mineru_opts:
            try:
                _parsed_ngram = int(_mineru_opts["no_repeat_ngram_size"])
            except (TypeError, ValueError):
                return backend_pb2.Result(
                    success=False,
                    message=f"[vllm-mineru] invalid integer for no_repeat_ngram_size: {_mineru_opts['no_repeat_ngram_size']!r}",
                )
            if _parsed_ngram < 0:
                return backend_pb2.Result(
                    success=False,
                    message=f"[vllm-mineru] no_repeat_ngram_size must be >= 0, got {_parsed_ngram}",
                )
            self.default_no_repeat_ngram_size = _parsed_ngram
        if self.default_no_repeat_ngram_size > 0:
            if not hasattr(engine_args, "logits_processors"):
                return backend_pb2.Result(
                    success=False,
                    message="[vllm-mineru] no_repeat_ngram_size requires vLLM V1 AsyncEngineArgs.logits_processors",
                )
            _lp_spec = "mineru_logits_processor:MinerUNoRepeatNGramLogitsProcessor"
            _raw_lps = engine_args.logits_processors
            if _raw_lps is None:
                _existing_lps = []
            elif isinstance(_raw_lps, (list, tuple)):
                _existing_lps = list(_raw_lps)
            else:
                return backend_pb2.Result(
                    success=False,
                    message=f"[vllm-mineru] unexpected logits_processors type: {type(_raw_lps).__name__}",
                )
            if _lp_spec not in _existing_lps:
                _existing_lps.append(_lp_spec)
                engine_args = dataclasses.replace(engine_args, logits_processors=_existing_lps)
            print(
                f"[vllm-mineru] Enabled {_lp_spec} (no_repeat_ngram_size={self.default_no_repeat_ngram_size})",
                file=sys.stderr,
            )

"""

SAMPLING_KWARGS_ANCHOR = "        return SamplingParams(**kwargs)"
SAMPLING_KWARGS_SNIPPET = """        # [vllm-mineru patch] Apply configured skip_special_tokens & no_repeat_ngram_size
        if getattr(self, "default_skip_special_tokens", None) is not None:
            kwargs.setdefault("skip_special_tokens", self.default_skip_special_tokens)
        _default_ngram = getattr(self, "default_no_repeat_ngram_size", 0)
        if _default_ngram and _default_ngram > 0:
            _extra_args = dict(kwargs.get("extra_args") or {})
            _extra_args.setdefault("no_repeat_ngram_size", _default_ngram)
            kwargs["extra_args"] = _extra_args

"""

LEGACY_MAX_TOKENS_LINE = "        sampling_params = SamplingParams(top_p=0.9, max_tokens=200)"
FIXED_MAX_TOKENS_LINE = "        sampling_params = SamplingParams(top_p=0.9, max_tokens=None)"

SAMPLING_OBJ_ANCHOR = "        return sampling_params"
SAMPLING_OBJ_SNIPPET = """        # [vllm-mineru patch] Apply configured skip_special_tokens & no_repeat_ngram_size
        if getattr(self, "default_skip_special_tokens", None) is not None and not getattr(
            request, "SkipSpecialTokens", False
        ):
            sampling_params.skip_special_tokens = self.default_skip_special_tokens
        _default_ngram = getattr(self, "default_no_repeat_ngram_size", 0)
        if _default_ngram and _default_ngram > 0:
            _extra_args = dict(getattr(sampling_params, "extra_args", None) or {})
            _extra_args.setdefault("no_repeat_ngram_size", _default_ngram)
            sampling_params.extra_args = _extra_args

"""

RUN_SH_ANCHOR = "backend_dir=$(dirname $0)"
RUN_SH_FALLBACK_ANCHOR = "startBackend $@"
RUN_SH_SNIPPET = """# [vllm-mineru patch] Expose backend directory on PYTHONPATH for vLLM V1 workers (both gRPC & serve modes)
_mineru_abs_backend_dir=$(cd "$backend_dir" && pwd)
export PYTHONPATH="${_mineru_abs_backend_dir}${PYTHONPATH:+:${PYTHONPATH}}"
"""

DELIM_MARKER = "# [vllm-mineru patch:delim]"

DELIM_HELPER_ANCHOR = "class BackendServicer(backend_pb2_grpc.BackendServicer):"
DELIM_HELPER_SNIPPET = r'''# [vllm-mineru patch:delim] Strip the model's own outer LaTeX/code wrappers.
#
# MinerU2.5-Pro emits formulas as `\\[ ... \\]`. Consumers add their own delimiters:
#   - MinerU/docvortex `_render_equation` -> `$$\n<content>\n$$`
#   - docling markdown serializer        -> `$$<FormulaItem.text>$$`
# so the model's wrapper ends up nested (`$$\n\\[...\\]\n$$`), which breaks
# Markdown/MathML export (KaTeX/latex2mathml render a literal `\\[`).
#
# Only *recognition* replies are normalised: the prompt must carry docling's
# `<formula>`/`<code>` enrichment tokens or MinerU's "\nFormula Recognition:".
# Layout detection (which legitimately returns box tokens) and plain text
# recognition are left untouched.
_DELIM_PROMPT_RE = re.compile(r"<(?:formula|code)>|Formula Recognition:")
_FORMULA_WRAP_RE = re.compile(r"^\s*\\\[(.*)\\\]\s*$", re.S)
_CODE_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+.-]*\s*\n(.*?)\n?```\s*$", re.S)


def _strip_outer_latex_wrappers(text):
    """Drop one layer of model-added outer wrappers, if present."""
    if not text:
        return text
    stripped = text.strip()
    match = _FORMULA_WRAP_RE.fullmatch(stripped)
    if match:
        inner = match.group(1)
        # Refuse to unwrap when the body still contains delimiters: that means the
        # reply held several formulas (or nested wrappers) and a greedy match would
        # splice them together.
        if "\\[" not in inner and "\\]" not in inner:
            return inner.strip()
    match = _CODE_FENCE_RE.fullmatch(stripped)
    if match:
        return match.group(1).rstrip()
    return text


'''

DELIM_INJECT_ANCHOR = """        chat_delta = backend_pb2.ChatDelta(
            content=content,"""
DELIM_INJECT_SNIPPET = """        # [vllm-mineru patch:delim] Strip model-added outer wrappers on recognition replies
        if content and _DELIM_PROMPT_RE.search(prompt or ""):
            _unwrapped = _strip_outer_latex_wrappers(content)
            if _unwrapped != content:
                content = _unwrapped

"""


def patch_backend_py(backend_py: Path) -> None:
    text = backend_py.read_text(encoding="utf-8")
    original = text

    if DELIM_MARKER in text:
        print(f"[patch_backend] {backend_py} already carries the delimiter patch; skipping that part.")
    else:
        text = _apply_delimiter_patch(text, backend_py)

    if MARKER in text:
        print(f"[patch_backend] {backend_py} already patched; skipping sampling patches.")
    else:
        text = _apply_sampling_patches(text, backend_py)

    if text != original:
        backend_py.write_text(text, encoding="utf-8")
        print(f"[patch_backend] Patched {backend_py} successfully.")


def _apply_delimiter_patch(text: str, backend_py: Path) -> str:
    """Insert the wrapper-stripping helper and its call site."""
    if "def _predict(" not in text:
        # Minimal fixtures / generation-only backends have no sampling loop to hook.
        print(f"[patch_backend] {backend_py} has no _predict(); delimiter patch not applicable.")
        return text
    if text.count(DELIM_HELPER_ANCHOR) != 1:
        raise RuntimeError(
            f"Expected exactly 1 {DELIM_HELPER_ANCHOR!r} anchor in {backend_py}, "
            f"found {text.count(DELIM_HELPER_ANCHOR)}"
        )
    if text.count(DELIM_INJECT_ANCHOR) != 1:
        raise RuntimeError(
            f"Expected exactly 1 chat_delta anchor in {backend_py}, "
            f"found {text.count(DELIM_INJECT_ANCHOR)}"
        )
    if "\nimport re\n" not in text:
        if text.count("\nimport json\n") != 1:
            raise RuntimeError(f"Expected exactly 1 `import json` in {backend_py}")
        text = text.replace("\nimport json\n", "\nimport json\nimport re\n", 1)

    text = text.replace(DELIM_HELPER_ANCHOR, DELIM_HELPER_SNIPPET + DELIM_HELPER_ANCHOR, 1)
    text = text.replace(DELIM_INJECT_ANCHOR, DELIM_INJECT_SNIPPET + DELIM_INJECT_ANCHOR, 1)
    return text


def _apply_sampling_patches(text: str, backend_py: Path) -> str:
    """Original three sampling/PYTHONPATH patches (renamed body)."""

    if "import dataclasses" not in text:
        raise RuntimeError(f"Expected `import dataclasses` in {backend_py}")
    if text.count(LOAD_MODEL_ANCHOR) != 1:
        raise RuntimeError(
            f"Expected exactly 1 LoadModel anchor in {backend_py}, found {text.count(LOAD_MODEL_ANCHOR)}"
        )

    text = text.replace(LOAD_MODEL_ANCHOR, LOAD_MODEL_SNIPPET + LOAD_MODEL_ANCHOR, 1)

    if text.count(SAMPLING_KWARGS_ANCHOR) == 1:
        text = text.replace(SAMPLING_KWARGS_ANCHOR, SAMPLING_KWARGS_SNIPPET + SAMPLING_KWARGS_ANCHOR, 1)
    elif text.count(SAMPLING_OBJ_ANCHOR) == 1:
        # Also lift the legacy 200-token cap so MinerU pages/tables aren't silently truncated
        if LEGACY_MAX_TOKENS_LINE in text:
            text = text.replace(LEGACY_MAX_TOKENS_LINE, FIXED_MAX_TOKENS_LINE, 1)
        text = text.replace(SAMPLING_OBJ_ANCHOR, SAMPLING_OBJ_SNIPPET + SAMPLING_OBJ_ANCHOR, 1)
    else:
        raise RuntimeError(
            f"Could not find unique SamplingParams return anchor in {backend_py} "
            f"(kwargs={text.count(SAMPLING_KWARGS_ANCHOR)}, obj={text.count(SAMPLING_OBJ_ANCHOR)})"
        )

    return text


def patch_run_sh(run_sh: Path) -> None:
    text = run_sh.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"[patch_backend] {run_sh} already patched; skipping.")
        return

    if RUN_SH_ANCHOR in text:
        text = text.replace(RUN_SH_ANCHOR, f"{RUN_SH_ANCHOR}\n\n{RUN_SH_SNIPPET}", 1)
    elif RUN_SH_FALLBACK_ANCHOR in text:
        text = text.replace(RUN_SH_FALLBACK_ANCHOR, f"{RUN_SH_SNIPPET}\n{RUN_SH_FALLBACK_ANCHOR}", 1)
    else:
        raise RuntimeError(f"Could not find {RUN_SH_ANCHOR!r} or {RUN_SH_FALLBACK_ANCHOR!r} in {run_sh}")

    run_sh.write_text(text, encoding="utf-8")
    print(f"[patch_backend] Patched {run_sh} successfully.")


def patch_backend_dir(backend_dir: Path) -> None:
    patch_backend_py(backend_dir / "backend.py")
    patch_run_sh(backend_dir / "run.sh")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <backend_dir>", file=sys.stderr)
        sys.exit(2)
    patch_backend_dir(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
