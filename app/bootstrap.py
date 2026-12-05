#!/usr/bin/env python3
"""Container bootstrap for lightweight MinerU 4.x + LocalAI v5.x integration.

Responsibilities:
1. Dynamically introspect the installed MinerU version's model registry (never
   hardcoding model revisions such as 2605).
2. Generate $MINERU_HOME/config.yaml (mode 0600) pointing small models to local
   ONNX and VLM inference to the configured remote OpenAI-compatible server.
3. Verify and optionally download local ONNX small models only (tier=basic)
   into $MINERU_HOME/models; VLM weights are NEVER downloaded into this container.
4. Provision remote backend & model idempotently:
   - Provider "localai": ensures the backend (e.g. custom OCI `vllm-mineru`) is
     installed and verified runnable before importing the declarative model YAML
     via POST /models/import to trigger LocalAI's native download & scheduling.
   - Provider "webhook": POSTs the normalized VLM manifest JSON to VLM_MODEL_SYNC_URL
     for custom external model-manager backends.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import yaml

GALLERY_BACKENDS = {"llama-cpp", "vllm", "sglang", "transformers"}
TRANSIENT_HTTP_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    OSError,
)


def env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip()


def env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    val = env_str(name)
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        print(f"[bootstrap] Invalid int for {name}={val!r}, using default {default}", flush=True)
        return default


def env_float(name: str, default: float) -> float:
    val = env_str(name)
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        print(f"[bootstrap] Invalid float for {name}={val!r}, using default {default}", flush=True)
        return default


def sanitize_url_for_log(url: str) -> str:
    """Strip embedded userinfo credentials from URLs before logging."""
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    return urllib.parse.urlunsplit((parsed.scheme, f"***@{netloc}", parsed.path, parsed.query, parsed.fragment))


def write_private_file(path: Path, content: str) -> None:
    """Create/overwrite a file with 0600 permissions atomically (no 0644 window)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def sanitize_empty_mineru_env() -> list[str]:
    """Remove empty MINERU_* env vars so MinerU 4.x does not override config.yaml with ''.

    MinerU 4.x's `_collect_env_overrides()` maps every present `MINERU_*` env var
    (even when empty string '') onto its Pydantic Config, which wipes generated
    `model.vlm.server_url` / `model.vlm.model` and breaks bool fields like
    `llm_aided.enable_thinking`.
    """
    removed: list[str] = []
    for key in list(os.environ.keys()):
        if key.startswith("MINERU_") and os.environ.get(key) == "":
            del os.environ[key]
            removed.append(key)
    return removed


def _load_mineru_registry() -> tuple[str, Any, Any]:
    sanitize_empty_mineru_env()
    from mineru.model.registry import small_model_repo, vlm_model_repo
    from mineru.version import __version__ as mineru_version

    return mineru_version, small_model_repo, vlm_model_repo


def infer_engine_from_backend(backend_name: str) -> str:
    return "llama-cpp" if "llama" in backend_name.lower() else "vllm"


def resolve_sync_engine(backend_name: str | None = None) -> str:
    """Resolve VLM registry engine (`vllm` or `llama-cpp`), validating consistency."""
    backend = (backend_name if backend_name is not None else env_str("LOCALAI_VLM_BACKEND", "vllm-mineru")).strip()
    inferred = infer_engine_from_backend(backend)
    explicit = env_str("VLM_MODEL_SYNC_ENGINE").lower()

    if not explicit or explicit == "auto":
        return inferred

    # When using LocalAI auto-provisioning, prevent mismatched engine/backend combos
    # (e.g. VLM_MODEL_SYNC_ENGINE=vllm with LOCALAI_VLM_BACKEND=llama-cpp).
    provider = resolve_sync_provider()
    if provider == "localai":
        if inferred == "llama-cpp" and explicit != "llama-cpp":
            raise ValueError(
                f"Inconsistent configuration: LOCALAI_VLM_BACKEND={backend!r} requires GGUF "
                f"(VLM_MODEL_SYNC_ENGINE=llama-cpp or empty/auto), got {explicit!r}"
            )
        if inferred == "vllm" and explicit == "llama-cpp":
            raise ValueError(
                f"Inconsistent configuration: LOCALAI_VLM_BACKEND={backend!r} requires safetensors "
                f"(VLM_MODEL_SYNC_ENGINE=vllm or empty/auto), got {explicit!r}"
            )
    return explicit


def resolve_sync_provider() -> str:
    provider = env_str("VLM_SYNC_PROVIDER", "auto").lower()
    if provider == "auto":
        if env_str("VLM_MODEL_SYNC_URL"):
            return "webhook"
        if env_str("LOCALAI_URL") and env_bool("LOCALAI_AUTO_PROVISION", True):
            return "localai"
        return "none"
    return provider


def build_vlm_manifest(engine: str | None = None) -> dict[str, Any]:
    """Read required VLM model metadata directly from installed MinerU registry."""
    mineru_version, _, vlm_model_repo = _load_mineru_registry()
    target_engine = (engine or resolve_sync_engine()).strip() or "vllm"
    preferred_source = env_str("VLM_MODEL_SYNC_SOURCE", "huggingface") or "huggingface"
    vlm_repo = vlm_model_repo(target_engine)

    repos = dict(vlm_repo.repos)
    preferred_repo = repos.get(preferred_source) or repos.get("huggingface") or next(iter(repos.values()))
    required_files = dict(getattr(vlm_repo, "paths", {}) or {})

    return {
        "schema_version": "1.0",
        "mineru_version": mineru_version,
        "engine": target_engine,
        "model_name": vlm_repo.name,
        "repos": repos,
        "preferred_source": preferred_source,
        "preferred_repo": preferred_repo,
        "required_files": required_files,
        "vllm_extra": {
            "package": "mineru-vl-utils",
            "logits_processor": "mineru_logits_processor:MinerUNoRepeatNGramLogitsProcessor",
            "upstream_logits_processor": "mineru_vl_utils:MinerULogitsProcessor",
            "skip_special_tokens": False,
            "no_repeat_ngram_size": env_int("LOCALAI_VLM_NO_REPEAT_NGRAM_SIZE", 100),
        },
    }


def resolve_vlm_server_url() -> str:
    explicit = env_str("MINERU_MODEL_VLM_SERVER_URL")
    if explicit:
        return explicit
    localai_url = env_str("LOCALAI_URL").rstrip("/")
    if localai_url:
        return f"{localai_url}/v1"
    return ""


def resolve_vlm_api_key() -> str:
    return env_str("MINERU_MODEL_VLM_API_KEY") or env_str("LOCALAI_API_KEY")


def resolve_vlm_model_name(vlm_manifest: dict[str, Any]) -> str:
    return env_str("MINERU_MODEL_VLM_MODEL") or vlm_manifest["model_name"]


def write_config(mineru_home: Path, vlm_manifest: dict[str, Any]) -> Path:
    """Write MinerU 4.x config.yaml from environment + discovered model manifest."""
    mineru_home.mkdir(parents=True, exist_ok=True)
    config_path = mineru_home / "config.yaml"

    small_backend = env_str("MINERU_SMALL_BACKEND", "onnx")
    onnx_device = env_str("MINERU_ONNX_DEVICE", "cpu")
    vlm_server_url = resolve_vlm_server_url()
    vlm_api_key = resolve_vlm_api_key()
    vlm_model = resolve_vlm_model_name(vlm_manifest)

    cfg: dict[str, Any] = {
        "model": {
            "source": env_str("MINERU_MODEL_SOURCE", "local"),
            "base_dir": str(mineru_home / "models"),
            "small_backend": small_backend,
            "onnx_device": onnx_device,
            "vlm": {
                # When delegating VLM to a remote server_url, keep local engine as `auto`
                # so this lightweight CPU container never asserts local `vllm` is installed.
                "engine": "auto" if vlm_server_url else vlm_manifest["engine"],
            },
        }
    }

    if vlm_server_url:
        cfg["model"]["vlm"].update(
            {
                "server_url": vlm_server_url,
                "model": vlm_model,
                "http_timeout": env_int("MINERU_MODEL_VLM_HTTP_TIMEOUT", 600),
                "max_concurrency": env_int("MINERU_MODEL_VLM_MAX_CONCURRENCY", 16),
            }
        )
        if vlm_api_key:
            cfg["model"]["vlm"]["api_key"] = vlm_api_key

    # Optional MinerU 4.x LLM-aided post-processing (title_leveling / cross_page_table_cell_merge)
    llm_title = env_bool("MINERU_LLM_AIDED_TITLE_LEVELING", False)
    llm_table = env_bool("MINERU_LLM_AIDED_CROSS_PAGE_TABLE_MERGE", False)
    if llm_title or llm_table:
        llm_base_url = env_str("MINERU_LLM_AIDED_BASE_URL")
        llm_api_key = env_str("MINERU_LLM_AIDED_API_KEY") or env_str("MINERU_LLM_API_KEY")
        llm_model = env_str("MINERU_LLM_AIDED_MODEL")
        if not (llm_base_url and llm_api_key and llm_model):
            raise ValueError(
                "Enabling MINERU_LLM_AIDED_TITLE_LEVELING or MINERU_LLM_AIDED_CROSS_PAGE_TABLE_MERGE "
                "requires MINERU_LLM_AIDED_BASE_URL, MINERU_LLM_AIDED_API_KEY, and MINERU_LLM_AIDED_MODEL."
            )
        llm_cfg: dict[str, Any] = {
            "api_key": llm_api_key,
            "base_url": llm_base_url,
            "model": llm_model,
            "max_concurrency": max(1, env_int("MINERU_LLM_AIDED_MAX_CONCURRENCY", 16)),
            "features": {
                "title_leveling": llm_title,
                "cross_page_table_cell_merge": llm_table,
            },
        }
        enable_thinking_raw = env_str("MINERU_LLM_AIDED_ENABLE_THINKING").lower()
        if enable_thinking_raw in {"true", "1", "yes", "on"}:
            llm_cfg["enable_thinking"] = True
        elif enable_thinking_raw in {"false", "0", "no", "off"}:
            llm_cfg["enable_thinking"] = False
        cfg["llm_aided"] = llm_cfg

    write_private_file(config_path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(
        f"[bootstrap] Wrote {config_path} "
        f"(MinerU={vlm_manifest['mineru_version']}, small_backend={small_backend}, "
        f"vlm_server={sanitize_url_for_log(vlm_server_url) or '(local)'}, vlm_model={vlm_model})",
        flush=True,
    )
    return config_path


def ensure_local_small_models() -> None:
    """Verify and optionally download local ONNX small models (tier=basic only)."""
    tier = env_str("MINERU_TIER", "standard").lower()
    if tier == "flash":
        print("[bootstrap] MINERU_TIER=flash; skipping small-model download.", flush=True)
        return

    _, small_model_repo, _ = _load_mineru_registry()
    small_backend = env_str("MINERU_SMALL_BACKEND", "onnx")
    small_repo = small_model_repo(small_backend)

    verify_cmd = ["mineru-kit", "models", "verify", "--tier", "basic", "--small-backend", small_backend]
    if subprocess.run(verify_cmd, check=False).returncode == 0:
        print(f"[bootstrap] Local small models verified: {small_repo.name}", flush=True)
        return

    if not env_bool("MINERU_AUTO_DOWNLOAD_SMALL_MODELS", True):
        print(
            f"[bootstrap] WARNING: {small_repo.name} is missing and MINERU_AUTO_DOWNLOAD_SMALL_MODELS=false.",
            flush=True,
        )
        return

    source = env_str("MINERU_SMALL_MODEL_DOWNLOAD_SOURCE", "auto")
    print(f"[bootstrap] Downloading local small models ({small_repo.name}) from {source}...", flush=True)
    subprocess.run(
        [
            "mineru-kit",
            "models",
            "download",
            "--tier",
            "basic",
            "--small-backend",
            small_backend,
            "--source",
            source,
        ],
        check=True,
    )


def build_localai_model_config(vlm_manifest: dict[str, Any]) -> dict[str, Any]:
    """Build a LocalAI v5.x declarative ModelConfig dict for the current MinerU VLM."""
    backend = env_str("LOCALAI_VLM_BACKEND", "vllm-mineru")
    model_name = resolve_vlm_model_name(vlm_manifest)
    hf_repo = vlm_manifest["repos"].get("huggingface") or vlm_manifest["preferred_repo"]

    if "llama" in backend.lower():
        if vlm_manifest.get("engine") != "llama-cpp":
            raise ValueError(
                f"Cannot generate llama-cpp model config from non-GGUF manifest engine={vlm_manifest.get('engine')!r}"
            )
        files = vlm_manifest.get("required_files") or {}
        main_file = files.get("main") or f"{vlm_manifest['model_name']}-Q8_0.gguf"
        mmproj_file = files.get("mmproj") or f"mmproj-{vlm_manifest['model_name']}-Q8_0.gguf"
        hf_base = f"https://huggingface.co/{hf_repo}/resolve/main"
        return {
            "name": model_name,
            "backend": backend,
            "description": f"MinerU {vlm_manifest['mineru_version']} VLM ({hf_repo}) managed via LocalAI",
            "known_usecases": ["FLAG_CHAT", "FLAG_VISION"],
            "parameters": {
                "model": f"llama-cpp/models/{main_file}",
                "temperature": 0.0,
                "top_p": 0.01,
                "top_k": 1,
            },
            "mmproj": f"llama-cpp/mmproj/{mmproj_file}",
            "download_files": [
                {"filename": f"llama-cpp/models/{main_file}", "uri": f"{hf_base}/{main_file}"},
                {"filename": f"llama-cpp/mmproj/{mmproj_file}", "uri": f"{hf_base}/{mmproj_file}"},
            ],
            "context_size": env_int("LOCALAI_VLM_MAX_MODEL_LEN", 16384),
            "gpu_layers": 99,
            "f16": True,
            "mmap": True,
            "flash_attention": "true",
            "template": {"use_tokenizer_template": True},
            "options": ["use_jinja:true", "cache_reuse:256", "parallel:4"],
        }

    # Guard against accidentally selecting stock unpatched `vllm` (which strips special tokens
    # like <|box_start|>/<|ref_start|>/<fcel> and lacks NoRepeatNGramLogitsProcessor).
    if backend.lower() == "vllm" and not env_bool("LOCALAI_ALLOW_UNPATCHED_VLLM", False):
        raise ValueError(
            "LOCALAI_VLM_BACKEND='vllm' uses LocalAI's unpatched vLLM backend, which strips "
            "MinerU2.5-Pro special tokens (<|box_start|>/<|ref_start|>/<fcel>) and lacks "
            "NoRepeatNGramLogitsProcessor. Use 'vllm-mineru' (recommended), 'llama-cpp', or set "
            "LOCALAI_ALLOW_UNPATCHED_VLLM=true to explicitly override."
        )

    gpu_util = env_float("LOCALAI_VLM_GPU_MEMORY_UTILIZATION", 0.22)
    max_model_len = env_int("LOCALAI_VLM_MAX_MODEL_LEN", 8192)
    # float16 on purpose: Volta/sm_70 rejects bf16 at config time (vLLM raises below sm_80).
    dtype = env_str("LOCALAI_VLM_DTYPE", "float16")
    ngram_size = env_int("LOCALAI_VLM_NO_REPEAT_NGRAM_SIZE", 100)
    # CUDA graphs do work on V100 but measured no gain for this workload and cost
    # ~100 s of extra startup, so eager is the default (override per deployment).
    enforce_eager = env_bool("LOCALAI_VLM_ENFORCE_EAGER", True)
    use_local_files = env_bool("LOCALAI_VLM_USE_LOCAL_FILES", False)

    options = ["skip_special_tokens:false"]
    if ngram_size > 0:
        options.append(f"no_repeat_ngram_size:{ngram_size}")

    config: dict[str, Any] = {
        "name": model_name,
        "backend": backend,
        "description": f"MinerU {vlm_manifest['mineru_version']} VLM ({hf_repo}) via {backend}",
        "known_usecases": ["FLAG_CHAT", "FLAG_VISION"],
        "parameters": {
            "model": vlm_manifest["model_name"] if use_local_files else hf_repo,
            "temperature": 0.0,
            "top_p": 0.01,
            "top_k": 1,
        },
        "gpu_memory_utilization": gpu_util,
        "max_model_len": max_model_len,
        "dtype": dtype,
        "enforce_eager": enforce_eager,
        "trust_remote_code": False,
        "template": {
            "use_tokenizer_template": True,
        },
        # Passed directly to vLLM AsyncEngineArgs (avoids injecting unsupported audio:1 into Qwen2VL)
        "engine_args": {
            "limit_mm_per_prompt": {
                "image": 1,
                "video": 0,
            },
        },
        "options": options,
    }
    if not use_local_files:
        # Explicit artifacts: block ensures LocalAI auto-materializes the HF repo
        # snapshot on POST /models/import even for custom backend names like vllm-mineru.
        config["artifacts"] = [
            {
                "name": "model",
                "target": "model",
                "source": {
                    "type": "huggingface",
                    "repo": hf_repo,
                },
            }
        ]
    return config


class LocalAIClient:
    """Minimal stdlib HTTP client for LocalAI v5.x management APIs."""

    def __init__(self, base_url: str, api_key: str = "", timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | str | bytes | None = None,
        content_type: str = "application/json",
        timeout: int | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data: bytes | None = None
        if isinstance(payload, bytes):
            data = payload
        elif isinstance(payload, str):
            data = payload.encode("utf-8")
        elif payload is not None:
            data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(content_type if data is not None else None),
            method=method,
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}

    def list_installed_backends(self) -> set[str]:
        """Parse installed backend names & aliases (handles both lower & PascalCase LocalAI JSON)."""
        items = self.request_json("GET", "/backends")
        if not isinstance(items, list):
            return set()
        names: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("name", "Name", "alias", "Alias"):
                val = item.get(key)
                if val:
                    names.add(str(val).strip().lower())
            for meta_key in ("metadata", "Metadata"):
                meta = item.get(meta_key)
                if isinstance(meta, dict):
                    for key in ("name", "Name", "alias", "Alias"):
                        val = meta.get(key)
                        if val:
                            names.add(str(val).strip().lower())
        return names

    def list_models(self) -> set[str]:
        resp = self.request_json("GET", "/v1/models")
        if not isinstance(resp, dict):
            return set()
        return {
            str(m["id"]).strip()
            for m in resp.get("data", [])
            if isinstance(m, dict) and m.get("id")
        }

    def install_backend(self, backend_name: str, backend_uri: str = "") -> tuple[str | None, str]:
        """Install external OCI backend or gallery backend. Returns (job_id, poll_path)."""
        if backend_uri:
            resp = self.request_json(
                "POST",
                "/api/backends/install-external",
                {"uri": backend_uri, "name": backend_name, "alias": ""},
            )
            job_id = resp.get("jobID") or resp.get("id") or resp.get("uuid")
            return (str(job_id) if job_id else None), f"/api/backends/job/{job_id}"

        resp = self.request_json("POST", "/backends/apply", {"id": backend_name})
        job_id = resp.get("id") or resp.get("jobID") or resp.get("uuid")
        return (str(job_id) if job_id else None), f"/backends/jobs/{job_id}"

    def import_model_yaml(self, yaml_text: str) -> tuple[str | None, str]:
        """Import a raw YAML model definition via POST /models/import."""
        resp = self.request_json(
            "POST",
            "/models/import",
            payload=yaml_text,
            content_type="application/x-yaml",
            timeout=60,
        )
        job_id = resp.get("uuid") or resp.get("id") or resp.get("jobID")
        return (str(job_id) if job_id else None), f"/api/models/job/{job_id}"

    def wait_for_job(
        self,
        poll_path: str,
        label: str,
        timeout: int,
        *,
        poll_interval: float = 3.0,
        max_consecutive_errors: int = 5,
    ) -> None:
        """Poll a LocalAI gallery/import job until verified success, or raise on failure/cancel/timeout."""
        deadline = time.monotonic() + timeout
        last_log = 0.0
        consecutive_errors = 0

        while time.monotonic() < deadline:
            try:
                status = self.request_json("GET", poll_path)
                consecutive_errors = 0
            except TRANSIENT_HTTP_ERRORS as exc:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"LocalAI job [{label}] poll failed {consecutive_errors} consecutive times: {exc}"
                    ) from exc
                backoff = min(poll_interval * (2 ** (consecutive_errors - 1)), 15.0)
                print(
                    f"[bootstrap] Transient error polling LocalAI job [{label}] "
                    f"({consecutive_errors}/{max_consecutive_errors}): {exc}; retrying in {backoff:.1f}s",
                    flush=True,
                )
                time.sleep(backoff)
                continue

            if not isinstance(status, dict):
                time.sleep(poll_interval)
                continue

            error = status.get("error")
            if error:
                raise RuntimeError(f"LocalAI job [{label}] failed: {error}")

            cancelled = bool(status.get("cancelled"))
            unconfirmed = bool(status.get("unconfirmed"))
            completed = bool(status.get("completed"))
            processed = bool(status.get("processed"))
            deletion = bool(status.get("deletion"))
            progress = status.get("progress", 0)
            message = str(status.get("message") or "")
            message_lower = message.strip().lower()

            if cancelled or message_lower in {"cancelled", "canceled", "paused"}:
                raise RuntimeError(f"LocalAI job [{label}] was cancelled/paused (message={message!r})")

            if unconfirmed:
                raise RuntimeError(f"LocalAI job [{label}] ended unconfirmed (message={message!r})")

            now = time.monotonic()
            if now - last_log >= 15.0 or completed or processed:
                print(
                    f"[bootstrap] LocalAI job [{label}]: progress={progress}% "
                    f"processed={processed} message={message!r}",
                    flush=True,
                )
                last_log = now

            if completed or (
                processed
                and not deletion
                and (progress == 100 or message_lower == "completed")
                and message_lower == "completed"
            ):
                return

            if processed:
                raise RuntimeError(
                    f"LocalAI job [{label}] ended in terminal non-success state: "
                    f"progress={progress}, deletion={deletion}, message={message!r}"
                )

            time.sleep(poll_interval)

        raise TimeoutError(f"Timed out after {timeout}s waiting for LocalAI job [{label}] ({poll_path})")


def sync_localai(vlm_manifest: dict[str, Any], mineru_home: Path) -> None:
    """Provision backend + model on LocalAI v5.x idempotently."""
    localai_url = env_str("LOCALAI_URL").rstrip("/")
    if not localai_url:
        print("[bootstrap] LOCALAI_URL is empty; skipping LocalAI auto-provisioning.", flush=True)
        return

    api_key = resolve_vlm_api_key()
    if not api_key:
        print(
            f"[bootstrap] WARNING: LOCALAI_URL ({sanitize_url_for_log(localai_url)}) is configured "
            "without LOCALAI_API_KEY; ensure your LocalAI instance is private or authenticated.",
            flush=True,
        )

    backend_name = env_str("LOCALAI_VLM_BACKEND", "vllm-mineru")
    backend_uri = env_str("LOCALAI_VLM_BACKEND_URI")
    if backend_name.lower() in GALLERY_BACKENDS:
        backend_uri = ""

    wait_for_model = env_bool("LOCALAI_SYNC_WAIT", False)
    timeout = env_int("LOCALAI_SYNC_TIMEOUT", 900)
    force_reimport = env_bool("LOCALAI_FORCE_REIMPORT", False)

    model_cfg = build_localai_model_config(vlm_manifest)
    model_name = model_cfg["name"]
    yaml_text = yaml.safe_dump(model_cfg, sort_keys=False, allow_unicode=True)

    # Save rendered LocalAI model YAML for inspection / GitOps reference
    (mineru_home / "localai-model.yaml").write_text(yaml_text, encoding="utf-8")

    client = LocalAIClient(localai_url, api_key=api_key)

    # 1. Ensure backend is installed & verified BEFORE importing the model.
    #    Backend readiness is always awaited (never skipped by LOCALAI_SYNC_WAIT=false)
    #    so LocalAI won't race and attempt to look up custom `vllm-mineru` in the official gallery.
    installed_backends = client.list_installed_backends()
    if backend_name.lower() in installed_backends:
        print(f"[bootstrap] LocalAI backend already installed: {backend_name}", flush=True)
    else:
        print(
            f"[bootstrap] Installing LocalAI backend {backend_name!r} "
            f"(uri={backend_uri or 'official-gallery'})...",
            flush=True,
        )
        job_id, poll_path = client.install_backend(backend_name, backend_uri=backend_uri)
        if job_id:
            client.wait_for_job(poll_path, f"backend:{backend_name}", timeout=timeout)
        installed_backends = client.list_installed_backends()
        if backend_name.lower() not in installed_backends:
            raise RuntimeError(
                f"LocalAI backend {backend_name!r} install job finished, "
                "but backend is still not listed by GET /backends"
            )
        print(f"[bootstrap] Verified LocalAI backend installed: {backend_name}", flush=True)

    # 2. Ensure model is imported & downloaded
    installed_models = client.list_models()
    if model_name in installed_models and not force_reimport:
        print(f"[bootstrap] LocalAI model already registered: {model_name}", flush=True)
        return

    print(
        f"[bootstrap] Importing LocalAI model {model_name!r} "
        f"(backend={backend_name}, repo={vlm_manifest['preferred_repo']})...",
        flush=True,
    )
    job_id, poll_path = client.import_model_yaml(yaml_text)
    if job_id and wait_for_model:
        client.wait_for_job(poll_path, f"model:{model_name}", timeout=timeout)
        installed_models = client.list_models()
        if model_name not in installed_models:
            raise RuntimeError(
                f"LocalAI model {model_name!r} import job finished, "
                "but model is not listed by GET /v1/models"
            )
        print(f"[bootstrap] Verified LocalAI model ready: {model_name}", flush=True)
    elif job_id:
        print(
            f"[bootstrap] LocalAI model download queued: job={job_id} "
            "(LOCALAI_SYNC_WAIT=false; VLM requests will succeed once LocalAI finishes downloading)",
            flush=True,
        )
    else:
        print(f"[bootstrap] LocalAI model {model_name!r} created synchronously.", flush=True)


def sync_webhook(vlm_manifest: dict[str, Any]) -> None:
    """Generic webhook hook for custom external model-manager APIs."""
    sync_url = env_str("VLM_MODEL_SYNC_URL")
    if not sync_url:
        print(
            "[bootstrap] VLM_MODEL_SYNC_URL is unset; skipping webhook sync. "
            f"Expected VLM: {vlm_manifest['model_name']} ({vlm_manifest['preferred_repo']})",
            flush=True,
        )
        return

    timeout = env_int("VLM_MODEL_SYNC_TIMEOUT", 60)
    api_key = env_str("VLM_MODEL_SYNC_API_KEY")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        sync_url,
        data=json.dumps(vlm_manifest).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    print(
        f"[bootstrap] POST {sanitize_url_for_log(sync_url)} -> {vlm_manifest['preferred_repo']}",
        flush=True,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        print(f"[bootstrap] Webhook sync completed with HTTP {resp.status}", flush=True)


def sync_remote_vlm_model(vlm_manifest: dict[str, Any], mineru_home: Path) -> None:
    """Dispatch remote VLM provisioning according to VLM_SYNC_PROVIDER."""
    provider = resolve_sync_provider()

    if provider == "none":
        print(
            f"[bootstrap] Remote VLM auto-provision disabled (provider=none). "
            f"Expected VLM: {vlm_manifest['model_name']}",
            flush=True,
        )
        return

    default_required = provider == "localai"
    required = env_bool(
        "LOCALAI_SYNC_REQUIRED" if provider == "localai" else "VLM_MODEL_SYNC_REQUIRED",
        default_required,
    )
    try:
        if provider == "localai":
            sync_localai(vlm_manifest, mineru_home)
        elif provider == "webhook":
            sync_webhook(vlm_manifest)
        else:
            raise ValueError(f"Unknown VLM_SYNC_PROVIDER={provider!r} (expected: auto | localai | webhook | none)")
    except (*TRANSIENT_HTTP_ERRORS, RuntimeError, ValueError) as exc:
        msg = f"[bootstrap] Remote VLM sync ({provider}) failed: {exc}"
        if required:
            print(f"{msg} [FATAL: sync required]", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"{msg} [non-fatal, continuing startup]", flush=True)


def main() -> None:
    mineru_home = Path(env_str("MINERU_HOME", "/data/mineru"))
    vlm_manifest = build_vlm_manifest()

    mineru_home.mkdir(parents=True, exist_ok=True)
    (mineru_home / "expected-vlm-model.json").write_text(
        json.dumps(vlm_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    write_config(mineru_home, vlm_manifest)

    mode = env_str("MINERU_MODE", "all").lower()
    # Pure WebUI talking to an external mineru-api does not need local small models or VLM sync
    if mode != "webui" or not env_str("MINERU_API_URL"):
        ensure_local_small_models()
        sync_remote_vlm_model(vlm_manifest, mineru_home)


if __name__ == "__main__":
    main()
