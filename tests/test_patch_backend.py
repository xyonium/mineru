from __future__ import annotations

import ast
import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_patcher():
    spec = importlib.util.spec_from_file_location("patch_backend", REPO_ROOT / "localai-backend" / "patch_backend.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOCK_UPSTREAM_BACKEND_PY = '''import dataclasses
import sys

_EXPLICIT_ZERO_FIELDS = ("Temperature", "Seed")


class backend_pb2:
    @staticmethod
    def Result(success=True, message=""):
        return {"success": success, "message": message}


@dataclasses.dataclass
class AsyncEngineArgs:
    model: str
    logits_processors: list | None = None


class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class AsyncLLMEngine:
    last_engine_args = None

    @classmethod
    def from_engine_args(cls, engine_args):
        cls.last_engine_args = engine_args
        return SimpleEngine()


class SimpleEngine:
    pass


class BackendServicer:
    def _parse_options(self, options_list):
        opts = {}
        for opt in options_list:
            if ":" not in opt:
                continue
            k, v = opt.split(":", 1)
            opts[k.strip().lstrip("-").replace("-", "_")] = v.strip()
        return opts

    def LoadModel(self, request):
        engine_args = AsyncEngineArgs(model=request.Model)
        try:
            self.llm = AsyncLLMEngine.from_engine_args(engine_args)
        except Exception as err:
            raise err
        return backend_pb2.Result(success=True, message="Model loaded successfully")

    def _build_sampling_params(self, request):
        request_to_sampling_params = {
            "Temperature": "temperature",
            "TopP": "top_p",
            "TopK": "top_k",
            "SkipSpecialTokens": "skip_special_tokens",
        }
        kwargs = {"top_p": 0.9, "max_tokens": None}
        for request_field, param_field in request_to_sampling_params.items():
            if hasattr(request, request_field):
                value = getattr(request, request_field)
                if request_field in _EXPLICIT_ZERO_FIELDS or value not in (None, 0, [], False):
                    kwargs[param_field] = value

        return SamplingParams(**kwargs)
'''

MOCK_UPSTREAM_RUN_SH = """#!/bin/bash
set -x
backend_dir=$(dirname $0)
if [ "${1:-}" = "serve" ]; then
    exec "${EDIR}/venv/bin/python" "${EDIR}/venv/bin/vllm" "$@"
fi
startBackend $@
"""


def test_patch_backend_py_and_run_sh_behavior_and_idempotency(tmp_path):
    patcher = load_patcher()
    backend_py = tmp_path / "backend.py"
    run_sh = tmp_path / "run.sh"
    backend_py.write_text(MOCK_UPSTREAM_BACKEND_PY, encoding="utf-8")
    run_sh.write_text(MOCK_UPSTREAM_RUN_SH, encoding="utf-8")

    # Apply patch twice to verify idempotency
    patcher.patch_backend_dir(tmp_path)
    first_backend_text = backend_py.read_text(encoding="utf-8")
    first_run_text = run_sh.read_text(encoding="utf-8")
    patcher.patch_backend_dir(tmp_path)
    assert backend_py.read_text(encoding="utf-8") == first_backend_text
    assert run_sh.read_text(encoding="utf-8") == first_run_text

    # Syntax AST check
    ast.parse(first_backend_text, filename=str(backend_py))

    # Load patched module and test MinerU options
    spec = importlib.util.spec_from_file_location("patched_backend", backend_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    svc = mod.BackendServicer()
    res = svc.LoadModel(
        SimpleNamespace(
            Model="opendatalab/MinerU2.5-Pro-2605-1.2B",
            Options=["skip_special_tokens:false", "no_repeat_ngram_size:100"],
        )
    )
    assert res["success"] is True
    assert mod.AsyncLLMEngine.last_engine_args.logits_processors == [
        "mineru_logits_processor:MinerUNoRepeatNGramLogitsProcessor"
    ]

    sp = svc._build_sampling_params(
        SimpleNamespace(Temperature=0.0, TopP=0.01, TopK=1, SkipSpecialTokens=False)
    )
    assert sp.kwargs["temperature"] == 0.0
    assert sp.kwargs["top_p"] == 0.01
    assert sp.kwargs["top_k"] == 1
    assert sp.kwargs["skip_special_tokens"] is False
    assert sp.kwargs["extra_args"] == {"no_repeat_ngram_size": 100}

    # Strict validation: typo in boolean or negative ngram must fail LoadModel cleanly
    bad_bool = svc.LoadModel(SimpleNamespace(Model="m", Options=["skip_special_tokens:typo"]))
    assert bad_bool["success"] is False
    assert "invalid boolean" in bad_bool["message"]

    bad_ngram = svc.LoadModel(SimpleNamespace(Model="m", Options=["no_repeat_ngram_size:-5"]))
    assert bad_ngram["success"] is False

    # Missing logits_processors on incompatible vLLM AsyncEngineArgs must fail cleanly
    @dataclasses.dataclass
    class OldEngineArgs:
        model: str

    orig_cls = mod.AsyncEngineArgs
    mod.AsyncEngineArgs = OldEngineArgs
    try:
        incompatible = svc.LoadModel(SimpleNamespace(Model="m", Options=["no_repeat_ngram_size:100"]))
        assert incompatible["success"] is False
        assert "logits_processors" in incompatible["message"]
    finally:
        mod.AsyncEngineArgs = orig_cls

    # Normal model without MinerU options keeps untouched upstream defaults
    svc2 = mod.BackendServicer()
    svc2.LoadModel(SimpleNamespace(Model="meta-llama/Llama-3", Options=[]))
    assert mod.AsyncLLMEngine.last_engine_args.logits_processors is None
    sp2 = svc2._build_sampling_params(
        SimpleNamespace(Temperature=0.7, TopP=0.9, TopK=40, SkipSpecialTokens=False)
    )
    assert "skip_special_tokens" not in sp2.kwargs
    assert "extra_args" not in sp2.kwargs

    # Verify run.sh sets PYTHONPATH BEFORE BOTH the `serve` branch AND `startBackend $@`
    assert "PYTHONPATH=" in first_run_text
    assert first_run_text.index("PYTHONPATH=") < first_run_text.index('if [ "${1:-}" = "serve" ]')
    assert first_run_text.index("PYTHONPATH=") < first_run_text.index("startBackend $@")


MOCK_LEGACY_BACKEND_PY = '''import dataclasses
import sys

_EXPLICIT_ZERO_FIELDS = ("Temperature", "Seed")


class backend_pb2:
    @staticmethod
    def Result(success=True, message=""):
        return {"success": success, "message": message}


@dataclasses.dataclass
class AsyncEngineArgs:
    model: str
    logits_processors: list | None = None


class SamplingParams:
    def __init__(self, top_p=0.9, max_tokens=200):
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.skip_special_tokens = True
        self.extra_args = None


class AsyncLLMEngine:
    last_engine_args = None

    @classmethod
    def from_engine_args(cls, engine_args):
        cls.last_engine_args = engine_args
        return object()


class BackendServicer:
    def _parse_options(self, options_list):
        opts = {}
        for opt in options_list:
            if ":" not in opt:
                continue
            k, v = opt.split(":", 1)
            opts[k.strip().lstrip("-").replace("-", "_")] = v.strip()
        return opts

    def LoadModel(self, request):
        engine_args = AsyncEngineArgs(model=request.Model)
        try:
            self.llm = AsyncLLMEngine.from_engine_args(engine_args)
        except Exception as err:
            raise err
        return backend_pb2.Result(success=True, message="Model loaded successfully")

    def _build_sampling_params(self, request):
        request_to_sampling_params = {
            "Temperature": "temperature",
            "TopP": "top_p",
            "TopK": "top_k",
            "Tokens": "max_tokens",
            "SkipSpecialTokens": "skip_special_tokens",
        }
        sampling_params = SamplingParams(top_p=0.9, max_tokens=200)
        for request_field, param_field in request_to_sampling_params.items():
            if hasattr(request, request_field):
                value = getattr(request, request_field)
                if request_field in _EXPLICIT_ZERO_FIELDS or value not in (None, 0, [], False):
                    setattr(sampling_params, param_field, value)

        return sampling_params
'''


def test_patch_legacy_released_oci_backend_py(tmp_path):
    """Covers LocalAI v5.1.1 released OCI image backend.py (return sampling_params + max_tokens=200 fix)."""
    patcher = load_patcher()
    backend_py = tmp_path / "backend.py"
    run_sh = tmp_path / "run.sh"
    backend_py.write_text(MOCK_LEGACY_BACKEND_PY, encoding="utf-8")
    run_sh.write_text(MOCK_UPSTREAM_RUN_SH, encoding="utf-8")

    patcher.patch_backend_dir(tmp_path)
    ast.parse(backend_py.read_text(encoding="utf-8"), filename=str(backend_py))

    spec = importlib.util.spec_from_file_location("patched_legacy_backend", backend_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    svc = mod.BackendServicer()
    res = svc.LoadModel(
        SimpleNamespace(
            Model="opendatalab/MinerU2.5-Pro-2605-1.2B",
            Options=["skip_special_tokens:false", "no_repeat_ngram_size:100"],
        )
    )
    assert res["success"] is True

    sp = svc._build_sampling_params(
        SimpleNamespace(Temperature=0.0, TopP=0.01, TopK=1, Tokens=0, SkipSpecialTokens=False)
    )
    assert sp.max_tokens is None
    assert sp.skip_special_tokens is False
    assert sp.extra_args == {"no_repeat_ngram_size": 100}



MOCK_REAL_SHAPE_BACKEND_PY = '''import dataclasses
import json


class backend_pb2:
    @staticmethod
    def Reply(**kwargs):
        return kwargs


class ChatDelta:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class backend_pb2_grpc:
    class BackendServicer:
        pass


class AsyncLLMEngine:
    @classmethod
    def from_engine_args(cls, engine_args):
        return cls()


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def _parse_options(self, options_list):
        return {}

    async def LoadModel(self, request, context):
        engine_args = engine_args
        try:
            self.llm = AsyncLLMEngine.from_engine_args(engine_args)
        except Exception:
            return None
        return None

    def _build_sampling_params(self, request):
        return SamplingParams(**kwargs)

    async def _predict(self, request, context, streaming=False):
        prompt = request.Prompt
        content = "stub"
        chat_delta = backend_pb2.ChatDelta(
            content=content,
        )
        yield backend_pb2.Reply(message=content, chat_deltas=[chat_delta])
'''


def _load_delim_helpers(patched_text: str) -> dict:
    """Extract the delimiter helpers from a patched backend.py and exec them."""
    import re as _re

    start = patched_text.find("_DELIM_TRAILING_SPECIALS = (")
    assert start != -1, "delimiter helper block missing"
    end = patched_text.find("class BackendServicer", start)
    assert end != -1
    namespace: dict = {"re": _re}
    exec(patched_text[start:end], namespace)  # noqa: S102 - test-only extraction
    return namespace


def test_delimiter_patch_strips_only_recognition_wrappers(tmp_path):
    patcher = load_patcher()
    backend_py = tmp_path / "backend.py"
    backend_py.write_text(MOCK_REAL_SHAPE_BACKEND_PY, encoding="utf-8")
    (tmp_path / "run.sh").write_text("#!/bin/sh\nbackend_dir=$(dirname $0)\n", encoding="utf-8")

    patcher.patch_backend_dir(tmp_path)
    patched = backend_py.read_text(encoding="utf-8")

    assert patched.count(patcher.DELIM_MARKER) == 2, "helper + call site expected"

    ns = _load_delim_helpers(patched)
    strip = ns["_strip_outer_latex_wrappers"]
    mode_for = ns["_delim_mode_for"]

    # Model-added outer wrappers are removed exactly once.
    assert strip(r"\[\mathbf{A}\]", "formula") == r"\mathbf{A}"
    assert strip("\\[\n\\operatorname{Attention}(Q,K,V) \\tag{1}\n\\]", "formula") == (
        "\\operatorname{Attention}(Q,K,V) \\tag{1}"
    )
    assert strip("```python\nimport os\n```", "code") == "import os"
    # A trailing special token must not defeat the match.
    assert strip(r"\[E=mc^2\]<|im_end|>", "formula") == "E=mc^2"

    # Bare LaTeX, empty replies, and multi-formula replies are left untouched.
    assert strip(r"x^2 + y^2", "formula") == r"x^2 + y^2"
    assert strip("", "formula") == ""
    multi = r"\[a\] and \[b\]"
    assert strip(multi, "formula") == multi
    # Mode dispatch: a formula request must not strip a code fence and vice versa.
    assert strip("```py\nx = 1\n```", "formula") == "```py\nx = 1\n```"
    assert strip(r"\[a=b\]", "code") == r"\[a=b\]"
    assert strip("anything", "") == "anything"

    # Idempotent: a second run must not duplicate the patch.
    patcher.patch_backend_dir(tmp_path)
    assert backend_py.read_text(encoding="utf-8") == patched


def test_delimiter_patch_skips_backend_without_predict(tmp_path):
    """Sampling-only fixtures (no sampling loop) must still patch cleanly."""
    patcher = load_patcher()
    backend_py = tmp_path / "backend.py"
    backend_py.write_text(MOCK_UPSTREAM_BACKEND_PY, encoding="utf-8")
    (tmp_path / "run.sh").write_text("#!/bin/sh\nbackend_dir=$(dirname $0)\n", encoding="utf-8")

    patcher.patch_backend_dir(tmp_path)
    patched = backend_py.read_text(encoding="utf-8")

    assert patcher.MARKER in patched
    assert patcher.DELIM_MARKER not in patched
    ast.parse(patched)
