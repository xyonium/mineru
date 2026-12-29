from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_localai_yaml_manifests_valid():
    vllm_cfg = yaml.safe_load((REPO_ROOT / "localai" / "mineru2.5-pro-vllm.yaml").read_text(encoding="utf-8"))
    assert vllm_cfg["backend"] == "vllm-mineru"
    assert vllm_cfg["artifacts"][0]["source"]["type"] == "huggingface"
    assert vllm_cfg["template"]["use_tokenizer_template"] is True
    assert "skip_special_tokens:false" in vllm_cfg["options"]
    assert "no_repeat_ngram_size:100" in vllm_cfg["options"]
    assert "audio" not in vllm_cfg["engine_args"]["limit_mm_per_prompt"]

    llama_cfg = yaml.safe_load((REPO_ROOT / "localai" / "mineru2.5-pro-llamacpp.yaml").read_text(encoding="utf-8"))
    assert llama_cfg["backend"] == "llama-cpp"
    assert len(llama_cfg["download_files"]) == 2
    assert llama_cfg["template"]["use_tokenizer_template"] is True


def test_arcane_gitops_bundle_and_security_hygiene():
    compose_raw = (REPO_ROOT / "deploy" / "compose.yaml").read_text(encoding="utf-8")
    # Public/third-party hostnames stay out of tracked compose defaults; the only
    # intentional site-specific default is the LAN address of this deployment's own
    # LocalAI instance (MINERU_MODEL_VLM_SERVER_URL), which must not go out via Traefik.
    assert "localai.savorcare.com" not in compose_raw
    for line in compose_raw.splitlines():
        if "savorcare.com" in line and line.lstrip().startswith(("LOCALAI_URL", "MINERU_IMAGE")):
            raise AssertionError(f"unexpected hostname default: {line.strip()}")
    # Use `${VAR-default}` (without colon) so explicit empty overrides work
    assert ":-" not in compose_raw

    compose = yaml.safe_load(compose_raw)
    svc = compose["services"]["mineru"]
    assert "container_name" not in svc
    # Images are pulled through the internal registry cache by default
    assert "jcr.savorcare.com/ghcr/xyonium/mineru-app" in svc["image"]
    assert "MINERU_IMAGE" in svc["image"]
    assert svc["environment"]["LOCALAI_URL"] == "${LOCALAI_URL-}"
    assert svc["environment"]["LOCALAI_VLM_BACKEND"] == "${LOCALAI_VLM_BACKEND-vllm-mineru}"
    assert svc["environment"]["VLM_MODEL_SYNC_ENGINE"] == "${VLM_MODEL_SYNC_ENGINE-}"
    # Reverse proxy terminates TLS; uvicorn must trust X-Forwarded-Proto from it
    assert svc["environment"]["FORWARDED_ALLOW_IPS"] == "${FORWARDED_ALLOW_IPS-192.168.254.0/24,127.0.0.1,::1}"
    assert svc["healthcheck"]["test"] == ["CMD", "/app/healthcheck.sh"]
    assert svc["environment"]["MINERU_TASK_TIMEOUT"] == "${MINERU_TASK_TIMEOUT-7200}"
    assert svc["environment"]["MINERU_WATCHDOG_ENABLED"] == "${MINERU_WATCHDOG_ENABLED-true}"
    assert int(svc["healthcheck"]["timeout"]) >= 10
    assert "127.0.0.1:8800" in svc["ports"][0]
    assert "no-new-privileges:true" in svc["security_opt"]
    assert "ALL" in svc["cap_drop"]

    gitops = json.loads((REPO_ROOT / "deploy" / "arcane-gitops.json").read_text(encoding="utf-8"))
    assert isinstance(gitops, list) and len(gitops) == 1
    assert gitops[0]["branch"] == "main"
    assert gitops[0]["dockerComposePath"] == "deploy/compose.yaml"
    assert gitops[0]["syncDirectory"] is True
    assert gitops[0]["redeployAfterSync"] is True

    # Guard against accidental secrets in .env.example or any tracked deploy/.env
    for env_file in [REPO_ROOT / "deploy" / ".env.example", REPO_ROOT / "deploy" / ".env"]:
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            m = re.match(r"^([A-Z0-9_]*API_KEY)=(.*)$", stripped)
            assert not (m and m.group(2).strip()), f"Non-empty secret in {env_file}: {m.group(1)}"


def test_repo_hygiene_dockerfiles_workflows_and_shell_scripts():
    assert (REPO_ROOT / ".gitignore").exists()
    assert (REPO_ROOT / ".dockerignore").exists()
    assert "deploy/.env" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    # LocalAI backend Dockerfile must pin upstream OCI digest, support cu129/V100 sm_70, and NOT ship metadata.json
    backend_df = (REPO_ROOT / "localai-backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "@sha256:" in backend_df
    assert "2.10.0+cu129" in backend_df
    assert "0.19.1" in backend_df
    assert '"sm_70"' in backend_df
    # Slimming: duplicate CUDA runtime bundle and sm_75+ cubins are dropped
    assert "rm -rf /backend/lib" in backend_df
    assert "flashinfer_cubin" in backend_df
    assert "post-slim import OK" in backend_df
    assert not (REPO_ROOT / "localai-backend" / "metadata.json").exists()

    # App Dockerfile must run non-root with tini -g and built-in HEALTHCHECK
    app_df = (REPO_ROOT / "app" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER mineru" in app_df
    assert '"/usr/bin/tini", "-g"' in app_df
    assert "HEALTHCHECK" in app_df

    for wf in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert "jobs" in parsed
        assert "concurrency" in parsed

    for script in (REPO_ROOT / "app" / "entrypoint.sh", REPO_ROOT / "app" / "healthcheck.sh"):
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"{script}: {res.stderr}"

def test_traefik_file_provider_config():
    cfg = yaml.safe_load((REPO_ROOT / "deploy" / "traefik" / "mineru.yml").read_text(encoding="utf-8"))
    routers = cfg["http"]["routers"]
    services = cfg["http"]["services"]
    assert routers["mineru"]["rule"] == "Host(`mineru.savorcare.com`)"
    assert routers["mineru"]["entryPoints"] == ["websecure"]
    # No certResolver: must reuse the default TLS store
    assert routers["mineru"]["tls"] == {}
    assert "certResolver" not in routers["mineru"]["tls"]
    # API shares the WebUI hostname under the disjoint /v1 path prefix
    assert routers["mineru-api"]["rule"] == "Host(`mineru.savorcare.com`) && PathPrefix(`/v1/`)"
    assert routers["mineru-api"]["tls"] == {}
    assert routers["mineru-api"]["priority"] > routers["mineru"]["priority"]
    assert "mineru-api-http" not in routers
    # HTTP is handled by the host-wide redirect router
    assert routers["mineruhttp"]["middlewares"] == ["mineru-redirect-https"]
    assert services["mineru-api"]["loadBalancer"]["servers"][0]["url"] == "http://gpu.savorcare.com:8800"
    assert services["mineru"]["loadBalancer"]["servers"][0]["url"] == "http://gpu.savorcare.com:7860"


def test_traefik_readme_documents_both_providers():
    text = (REPO_ROOT / "deploy" / "traefik" / "README.md").read_text(encoding="utf-8")
    assert "file provider" in text
    assert "Docker provider" in text or "container labels" in text
    assert "certresolver" in text.lower() or "certResolver" in text
    assert not (REPO_ROOT / "deploy" / "traefik" / "mineru-docker-labels.yml.txt").exists()
