from __future__ import annotations

import http.server
import importlib.util
import json
import socketserver
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_bootstrap_module():
    spec = importlib.util.spec_from_file_location("mineru_bootstrap", REPO_ROOT / "app" / "bootstrap.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class FakeModelRepo:
    name: str
    repos: dict[str, str]
    paths: dict[str, str] = field(default_factory=dict)


def _fake_registry(vlm_name="MinerU2.5-Pro-2605-1.2B", hf_repo="opendatalab/MinerU2.5-Pro-2605-1.2B"):
    small = FakeModelRepo(
        name="MinerU-4_models_onnx",
        repos={"huggingface": "opendatalab/MinerU-4_models_onnx", "modelscope": "OpenDataLab/MinerU-4_models_onnx"},
    )
    vllm_vlm = FakeModelRepo(
        name=vlm_name,
        repos={"huggingface": hf_repo, "modelscope": hf_repo.replace("opendatalab/", "OpenDataLab/")},
    )
    gguf_vlm = FakeModelRepo(
        name=f"{vlm_name}-GGUF",
        repos={"huggingface": f"jinzhenj/{vlm_name}-GGUF", "modelscope": f"jinzhenj/{vlm_name}-GGUF"},
        paths={"main": f"{vlm_name}-Q8_0.gguf", "mmproj": f"mmproj-{vlm_name}-Q8_0.gguf"},
    )

    def small_repo(backend: str | None = None):
        return small

    def vlm_repo(engine: str | None = None):
        return gguf_vlm if engine == "llama-cpp" else vllm_vlm

    return ("4.3.0", small_repo, vlm_repo)


def test_dynamic_manifest_tracks_future_model_version(monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(
        bootstrap,
        "_load_mineru_registry",
        lambda: _fake_registry("MinerU2.5-Pro-2609-1.2B", "opendatalab/MinerU2.5-Pro-2609-1.2B"),
    )
    monkeypatch.setenv("LOCALAI_VLM_BACKEND", "vllm-mineru")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
    monkeypatch.setenv("VLM_MODEL_SYNC_SOURCE", "huggingface")

    manifest = bootstrap.build_vlm_manifest()
    assert manifest["mineru_version"] == "4.3.0"
    assert manifest["engine"] == "vllm"
    assert manifest["model_name"] == "MinerU2.5-Pro-2609-1.2B"
    assert manifest["preferred_repo"] == "opendatalab/MinerU2.5-Pro-2609-1.2B"
    assert manifest["vllm_extra"]["skip_special_tokens"] is False


def test_llamacpp_auto_resolves_gguf_repo_without_explicit_engine(monkeypatch):
    """Regression test for Kimi High #1: empty VLM_MODEL_SYNC_ENGINE must resolve llama-cpp GGUF repo."""
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("LOCALAI_URL", "https://localai.example.com")
    monkeypatch.setenv("LOCALAI_VLM_BACKEND", "llama-cpp")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
    monkeypatch.delenv("MINERU_MODEL_VLM_MODEL", raising=False)

    manifest = bootstrap.build_vlm_manifest()
    assert manifest["engine"] == "llama-cpp"
    assert manifest["preferred_repo"] == "jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF"

    cfg = bootstrap.build_localai_model_config(manifest)
    assert cfg["backend"] == "llama-cpp"
    assert cfg["download_files"][0]["uri"] == (
        "https://huggingface.co/jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF/resolve/main/MinerU2.5-Pro-2605-1.2B-Q8_0.gguf"
    )
    assert cfg["download_files"][1]["uri"] == (
        "https://huggingface.co/jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF/resolve/main/mmproj-MinerU2.5-Pro-2605-1.2B-Q8_0.gguf"
    )


def test_mismatched_sync_engine_and_backend_fails_fast(monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("LOCALAI_URL", "https://localai.example.com")
    monkeypatch.setenv("LOCALAI_AUTO_PROVISION", "true")
    monkeypatch.setenv("VLM_SYNC_PROVIDER", "auto")
    monkeypatch.delenv("VLM_MODEL_SYNC_URL", raising=False)
    monkeypatch.setenv("LOCALAI_VLM_BACKEND", "llama-cpp")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "vllm")

    with pytest.raises(ValueError, match="Inconsistent configuration"):
        bootstrap.build_vlm_manifest()


def test_unpatched_stock_vllm_backend_rejected_by_default(monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("LOCALAI_VLM_BACKEND", "vllm")
    monkeypatch.setenv("LOCALAI_ALLOW_UNPATCHED_VLLM", "false")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")

    manifest = bootstrap.build_vlm_manifest()
    with pytest.raises(ValueError, match="unpatched vLLM backend"):
        bootstrap.build_localai_model_config(manifest)

    monkeypatch.setenv("LOCALAI_ALLOW_UNPATCHED_VLLM", "true")
    cfg = bootstrap.build_localai_model_config(manifest)
    assert cfg["backend"] == "vllm"


def test_write_config_permissions_priority_and_no_secret_in_logs(tmp_path, monkeypatch, capsys):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.delenv("MINERU_MODEL_VLM_SERVER_URL", raising=False)
    monkeypatch.delenv("MINERU_MODEL_VLM_MODEL", raising=False)
    monkeypatch.setenv("LOCALAI_URL", "https://user:topsecret@localai.example.com/")
    monkeypatch.setenv("LOCALAI_API_KEY", "localai-secret-123")
    monkeypatch.setenv("MINERU_MODEL_VLM_API_KEY", "explicit-override-key-456")

    manifest = bootstrap.build_vlm_manifest("vllm")
    cfg_path = bootstrap.write_config(tmp_path, manifest)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert cfg["model"]["small_backend"] == "onnx"
    assert cfg["model"]["vlm"]["engine"] == "auto"
    assert cfg["model"]["vlm"]["server_url"] == "https://user:topsecret@localai.example.com/v1"
    assert cfg["model"]["vlm"]["api_key"] == "explicit-override-key-456"
    assert cfg["model"]["vlm"]["model"] == "MinerU2.5-Pro-2605-1.2B"
    assert (cfg_path.stat().st_mode & 0o777) == 0o600

    out = capsys.readouterr().out
    assert "topsecret" not in out
    assert "explicit-override-key-456" not in out
    assert "localai-secret-123" not in out


class _MockLocalAIState:
    def __init__(self, backends=None, models=None, job_status=None, fail_first_polls: int = 0):
        # Use REAL LocalAI v5.1.1 lowercase JSON keys (name/alias)
        self.backends: list[dict[str, Any]] = list(backends or [])
        self.models: list[str] = list(models or [])
        self.calls: list[tuple[str, str, Any]] = []
        self.job_polls = 0
        self.job_status = job_status
        self.fail_first_polls = fail_first_polls


def _start_mock_server(state: _MockLocalAIState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, body: Any):
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            state.calls.append(("GET", self.path, None))
            if self.path == "/backends":
                self._send_json(200, state.backends)
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": m} for m in state.models]})
            elif self.path.startswith(("/api/backends/job/", "/backends/jobs/", "/api/models/job/")):
                state.job_polls += 1
                if state.job_polls <= state.fail_first_polls:
                    self._send_json(502, {"error": "temporary gateway error"})
                    return
                if state.job_status is not None:
                    self._send_json(200, state.job_status)
                else:
                    self._send_json(200, {"progress": 100, "processed": True, "deletion": False, "message": "completed"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            ct = self.headers.get("Content-Type", "")
            payload = json.loads(raw) if "json" in ct and raw else raw
            state.calls.append(("POST", self.path, payload))

            if self.path == "/api/backends/install-external":
                state.backends.append({"name": payload["name"], "alias": payload.get("alias", ""), "uri": payload["uri"]})
                self._send_json(200, {"jobID": "backend-job-1", "message": "External backend installation started"})
            elif self.path == "/backends/apply":
                state.backends.append({"name": payload["id"], "alias": payload["id"]})
                self._send_json(200, {"id": "gallery-backend-job-1", "status_url": "/backends/jobs/gallery-backend-job-1"})
            elif self.path == "/models/import":
                parsed = yaml.safe_load(raw)
                state.models.append(parsed["name"])
                self._send_json(200, {"uuid": "model-job-1", "status": "/models/jobs/model-job-1"})
            elif self.path == "/webhook/ensure":
                self._send_json(202, {"status": "queued", "model": payload["model_name"]})
            else:
                self._send_json(404, {"error": "not found"})

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_sync_localai_lowercase_backends_fresh_idempotent_and_upgrade(tmp_path, monkeypatch):
    """Regression test for GLM H1: real lowercase LocalAI /backends JSON must be idempotent."""
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState(
        backends=[{"name": "cuda12-llama-cpp", "alias": "llama-cpp"}],
        models=["qwen3-embedding-0.6b"],
    )
    server, url = _start_mock_server(state)
    try:
        monkeypatch.setenv("LOCALAI_URL", url)
        monkeypatch.setenv("LOCALAI_API_KEY", "test-key")
        monkeypatch.setenv("LOCALAI_VLM_BACKEND", "vllm-mineru")
        monkeypatch.setenv("LOCALAI_VLM_BACKEND_URI", "oci://ghcr.io/xyonium/mineru-localai-backend:cuda12")
        monkeypatch.setenv("LOCALAI_SYNC_WAIT", "true")
        monkeypatch.setenv("LOCALAI_SYNC_TIMEOUT", "30")
        monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
        monkeypatch.delenv("VLM_MODEL_SYNC_URL", raising=False)
        monkeypatch.delenv("MINERU_MODEL_VLM_MODEL", raising=False)

        # 1. Fresh install: installs backend, waits, re-verifies GET /backends, then imports model
        monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
        manifest_2605 = bootstrap.build_vlm_manifest()
        bootstrap.sync_localai(manifest_2605, tmp_path)

        post_paths = [p for m, p, _ in state.calls if m == "POST"]
        assert post_paths == ["/api/backends/install-external", "/models/import"]
        assert (tmp_path / "localai-model.yaml").exists()

        # 2. Idempotent second run: ZERO POST requests (real lowercase backend recognized!)
        state.calls.clear()
        bootstrap.sync_localai(manifest_2605, tmp_path)
        assert [p for m, p, _ in state.calls if m == "POST"] == []

        # 3. Simulated future MinerU upgrade to 2609: skips backend install, imports 2609 model
        state.calls.clear()
        monkeypatch.setattr(
            bootstrap,
            "_load_mineru_registry",
            lambda: _fake_registry("MinerU2.5-Pro-2609-1.2B", "opendatalab/MinerU2.5-Pro-2609-1.2B"),
        )
        manifest_2609 = bootstrap.build_vlm_manifest()
        bootstrap.sync_localai(manifest_2609, tmp_path)
        post_calls = [(p, body) for m, p, body in state.calls if m == "POST"]
        assert len(post_calls) == 1
        assert post_calls[0][0] == "/models/import"
        imported = yaml.safe_load(post_calls[0][1])
        assert imported["name"] == "MinerU2.5-Pro-2609-1.2B"
        assert imported["artifacts"][0]["source"]["repo"] == "opendatalab/MinerU2.5-Pro-2609-1.2B"
    finally:
        server.shutdown()
        server.server_close()


def test_sync_localai_non_blocking_still_awaits_backend_before_model_import(tmp_path, monkeypatch):
    """Regression test for Kimi High #2: LOCALAI_SYNC_WAIT=false must still await backend install."""
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState(backends=[], models=[])
    server, url = _start_mock_server(state)
    try:
        monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
        monkeypatch.setenv("LOCALAI_URL", url)
        monkeypatch.setenv("LOCALAI_VLM_BACKEND", "vllm-mineru")
        monkeypatch.setenv("LOCALAI_VLM_BACKEND_URI", "oci://ghcr.io/xyonium/mineru-localai-backend:cuda12")
        monkeypatch.setenv("LOCALAI_SYNC_WAIT", "false")
        monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
        monkeypatch.delenv("VLM_MODEL_SYNC_URL", raising=False)
        monkeypatch.delenv("MINERU_MODEL_VLM_MODEL", raising=False)

        bootstrap.sync_localai(bootstrap.build_vlm_manifest(), tmp_path)

        # Sequence must be: install backend -> poll backend job -> re-verify /backends -> import model (no model poll!)
        methods_paths = [(m, p) for m, p, _ in state.calls]
        idx_backend_post = methods_paths.index(("POST", "/api/backends/install-external"))
        idx_backend_poll = methods_paths.index(("GET", "/api/backends/job/backend-job-1"))
        idx_model_post = methods_paths.index(("POST", "/models/import"))
        assert idx_backend_post < idx_backend_poll < idx_model_post
        assert ("GET", "/api/models/job/model-job-1") not in methods_paths
    finally:
        server.shutdown()
        server.server_close()


def test_sync_localai_gallery_backend_apply(tmp_path, monkeypatch):
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState(backends=[], models=[])
    server, url = _start_mock_server(state)
    try:
        monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
        monkeypatch.setenv("LOCALAI_URL", url)
        monkeypatch.setenv("LOCALAI_VLM_BACKEND", "llama-cpp")
        monkeypatch.setenv("LOCALAI_VLM_BACKEND_URI", "oci://ghcr.io/xyonium/mineru-localai-backend:cuda13")
        monkeypatch.setenv("LOCALAI_SYNC_WAIT", "false")
        monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
        monkeypatch.delenv("VLM_MODEL_SYNC_URL", raising=False)
        monkeypatch.delenv("MINERU_MODEL_VLM_MODEL", raising=False)

        bootstrap.sync_localai(bootstrap.build_vlm_manifest(), tmp_path)
        post_paths = [p for m, p, _ in state.calls if m == "POST"]
        assert post_paths == ["/backends/apply", "/models/import"]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "bad_status,expected_msg",
    [
        ({"progress": 50, "processed": True, "error": "disk full"}, "disk full"),
        ({"progress": 0, "processed": True, "cancelled": True, "message": "cancelled"}, "cancelled"),
        ({"progress": 0, "processed": True, "message": "paused"}, "cancelled/paused"),
        ({"progress": 100, "processed": True, "unconfirmed": True, "message": "worker lost"}, "unconfirmed"),
        ({"progress": 100, "processed": True, "message": "already being processed by another instance"}, "terminal non-success"),
    ],
)
def test_wait_for_job_rejects_failure_cancel_unconfirmed_and_non_success(bad_status, expected_msg):
    """Regression test for Kimi High #3 & GLM M6."""
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState(job_status=bad_status)
    server, url = _start_mock_server(state)
    try:
        client = bootstrap.LocalAIClient(url)
        with pytest.raises(RuntimeError, match=expected_msg):
            client.wait_for_job("/api/models/job/123", "test-job", timeout=5, poll_interval=0.05)
    finally:
        server.shutdown()
        server.server_close()


def test_wait_for_job_retries_transient_errors_then_succeeds():
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState(fail_first_polls=2)
    server, url = _start_mock_server(state)
    try:
        client = bootstrap.LocalAIClient(url)
        client.wait_for_job("/api/models/job/123", "retry-job", timeout=10, poll_interval=0.05)
        assert state.job_polls == 3
    finally:
        server.shutdown()
        server.server_close()


def test_sync_required_true_exits_nonzero_on_failure(tmp_path, monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("LOCALAI_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LOCALAI_SYNC_REQUIRED", "true")
    monkeypatch.setenv("VLM_SYNC_PROVIDER", "localai")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
    monkeypatch.delenv("VLM_MODEL_SYNC_URL", raising=False)

    manifest = bootstrap.build_vlm_manifest()
    with pytest.raises(SystemExit) as exc:
        bootstrap.sync_remote_vlm_model(manifest, tmp_path)
    assert exc.value.code == 1


def test_sync_webhook_fallback(tmp_path, monkeypatch):
    bootstrap = load_bootstrap_module()
    state = _MockLocalAIState()
    server, url = _start_mock_server(state)
    try:
        monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
        monkeypatch.setenv("VLM_SYNC_PROVIDER", "auto")
        monkeypatch.setenv("VLM_MODEL_SYNC_URL", f"{url}/webhook/ensure")
        monkeypatch.setenv("LOCALAI_URL", url)
        monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")

        manifest = bootstrap.build_vlm_manifest()
        bootstrap.sync_remote_vlm_model(manifest, tmp_path)

        post_calls = [(p, body) for m, p, body in state.calls if m == "POST"]
        assert len(post_calls) == 1
        assert post_calls[0][0] == "/webhook/ensure"
        assert post_calls[0][1]["model_name"] == "MinerU2.5-Pro-2605-1.2B"
    finally:
        server.shutdown()
        server.server_close()


def test_main_webui_external_api_skips_downloads_and_sync(tmp_path, monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("MINERU_HOME", str(tmp_path))
    monkeypatch.setenv("MINERU_MODE", "webui")
    monkeypatch.setenv("MINERU_API_URL", "http://mineru-api:8000")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")

    called = {"small": False, "remote": False}
    monkeypatch.setattr(bootstrap, "ensure_local_small_models", lambda: called.__setitem__("small", True))
    monkeypatch.setattr(bootstrap, "sync_remote_vlm_model", lambda *_: called.__setitem__("remote", True))

    bootstrap.main()
    assert called == {"small": False, "remote": False}
    assert (tmp_path / "config.yaml").exists()
    assert (tmp_path / "expected-vlm-model.json").exists()


def test_write_config_llm_aided_and_local_files_mode(tmp_path, monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setattr(bootstrap, "_load_mineru_registry", lambda: _fake_registry())
    monkeypatch.setenv("LOCALAI_URL", "https://localai.example.com")
    monkeypatch.setenv("LOCALAI_VLM_BACKEND", "vllm-mineru")
    monkeypatch.setenv("LOCALAI_VLM_DTYPE", "float16")
    monkeypatch.setenv("LOCALAI_VLM_ENFORCE_EAGER", "true")
    monkeypatch.setenv("LOCALAI_VLM_USE_LOCAL_FILES", "true")
    monkeypatch.setenv("VLM_MODEL_SYNC_ENGINE", "")
    monkeypatch.setenv("MINERU_LLM_AIDED_TITLE_LEVELING", "true")
    monkeypatch.setenv("MINERU_LLM_AIDED_CROSS_PAGE_TABLE_MERGE", "true")
    monkeypatch.setenv("MINERU_LLM_AIDED_BASE_URL", "http://llm-proxy.internal/v1")
    monkeypatch.setenv("MINERU_LLM_AIDED_API_KEY", "sk-llm-aided")
    monkeypatch.setenv("MINERU_LLM_AIDED_MODEL", "gemini-flash-lite")
    monkeypatch.setenv("MINERU_LLM_AIDED_ENABLE_THINKING", "false")

    manifest = bootstrap.build_vlm_manifest()
    cfg_path = bootstrap.write_config(tmp_path, manifest)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert cfg["llm_aided"]["base_url"] == "http://llm-proxy.internal/v1"
    assert cfg["llm_aided"]["model"] == "gemini-flash-lite"
    assert cfg["llm_aided"]["enable_thinking"] is False
    assert cfg["llm_aided"]["features"] == {
        "title_leveling": True,
        "cross_page_table_cell_merge": True,
    }

    localai_cfg = bootstrap.build_localai_model_config(manifest)
    assert "artifacts" not in localai_cfg
    assert localai_cfg["parameters"]["model"] == "MinerU2.5-Pro-2605-1.2B"
    assert localai_cfg["dtype"] == "float16"
    assert localai_cfg["enforce_eager"] is True


def test_sanitize_empty_mineru_env_strips_only_empty_mineru_vars(monkeypatch):
    bootstrap = load_bootstrap_module()
    monkeypatch.setenv("MINERU_MODEL_VLM_SERVER_URL", "")
    monkeypatch.setenv("MINERU_LLM_AIDED_ENABLE_THINKING", "")
    monkeypatch.setenv("MINERU_HOME", "/data/mineru")
    monkeypatch.setenv("OTHER_EMPTY_VAR", "")

    removed = bootstrap.sanitize_empty_mineru_env()
    assert "MINERU_MODEL_VLM_SERVER_URL" in removed
    assert "MINERU_LLM_AIDED_ENABLE_THINKING" in removed
    assert "MINERU_HOME" not in removed
    assert "OTHER_EMPTY_VAR" not in removed
    assert "MINERU_MODEL_VLM_SERVER_URL" not in bootstrap.os.environ
    assert bootstrap.os.environ["MINERU_HOME"] == "/data/mineru"
    assert bootstrap.os.environ["OTHER_EMPTY_VAR"] == ""


def test_warmup_module_is_wired_into_the_image():
    entry = (REPO_ROOT / "app" / "entrypoint.sh").read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "app" / "Dockerfile").read_text(encoding="utf-8")
    warmup = (REPO_ROOT / "app" / "warmup.py").read_text(encoding="utf-8")

    # The warmup script must ship in the image and be started from the entrypoint.
    assert "warmup.py" in dockerfile
    assert "python3 /app/warmup.py" in entry
    assert "MINERU_WARMUP" in entry
    # It reuses the public V1 API instead of poking at internals.
    assert "/v1/tasks" in warmup
    assert "sha256sum" in warmup
