from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DF_PATH = REPO_ROOT / "app" / "Dockerfile"
APP_WF_PATH = REPO_ROOT / ".github" / "workflows" / "build-mineru-app.yml"


def _dockerfile_default_spec() -> str:
    text = APP_DF_PATH.read_text(encoding="utf-8")
    m = re.search(r'^ARG MINERU_VERSION_SPEC="([^"]+)"', text, re.MULTILINE)
    assert m, "Dockerfile must define ARG MINERU_VERSION_SPEC"
    return m.group(1)


def test_app_dockerfile_pins_mineru_with_webui_extra():
    """MinerU 4.5 moved Gradio/WebUI into mineru-webui (mineru[webui]); base `mineru` alone breaks `mineru-kit webui`.

    Pinning an exact version also busts BuildKit pip-layer cache on version bumps while keeping
    mineru and mineru-webui versions identical (mineru-webui pins mineru==<same version>).
    """
    spec = _dockerfile_default_spec()
    assert spec.startswith("mineru[webui]"), f"WebUI extra missing from {spec!r}"
    assert "==" in spec, f"Spec should pin an exact version, got {spec!r}"
    assert spec == "mineru[webui]==4.5.6"


def _validate_step_script(wf: dict) -> str:
    for step in wf["jobs"]["build"]["steps"]:
        if step.get("name") == "Validate mineru_version_spec input":
            return step["run"]
    raise AssertionError("Validate mineru_version_spec input step not found")


def test_workflow_version_spec_defaults_and_shell_validation_allow_extras():
    wf = yaml.safe_load(APP_WF_PATH.read_text(encoding="utf-8"))
    default_spec = "mineru[webui]==4.5.6"

    inputs = wf[True]["workflow_dispatch"]["inputs"]
    input_default = inputs["mineru_version_spec"]["default"]
    assert input_default == default_spec
    assert "push_latest" in inputs, "Manual workflow_dispatch must have explicit opt-in to publish :latest"
    assert inputs["push_latest"].get("default") is False

    script = _validate_step_script(wf)
    assert default_spec in script, "schedule (empty inputs) fallback in Validate step must also use the default spec"

    # Execute the actual CI Validate step in bash with SPEC + GITHUB_ENV set, not just the regex.
    import tempfile

    def matches(spec: str) -> bool:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "github_env"
            env_file.touch()
            cmd = ["bash", "-c", 'set -euo pipefail\nSPEC="$1"\nGITHUB_ENV="$2"\n' + script, "bash", spec, str(env_file)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                return False
            written = dict(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
            assert written.get("MINERU_VERSION_SPEC") == spec
            return True

    assert matches(default_spec), f"Validate step rejects default spec {default_spec!r}"
    assert matches("mineru[webui]>=4.5,<5")
    assert not matches("mineru==4.5.6; echo pwned")
    assert not matches("$(id)")
    # Multiline injection into $GITHUB_ENV must be rejected (no newline/tab in PATTERN)
    assert not matches("mineru[webui]==4.5.6\nINJECTED_KEY=evil")
    assert not matches("mineru[webui]==4.5.6\t")


def test_workflow_smoke_tests_before_push_and_disables_attestation():
    raw = APP_WF_PATH.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    steps = wf["jobs"]["build"]["steps"]
    names = [s.get("name", "") for s in steps]

    build_idx = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("docker/build-push-action"))
    build_with = steps[build_idx].get("with") or {}
    assert build_with.get("provenance") is False, "provenance:false avoids attestation-only index digest churn (fake Arcane updates)"
    assert build_with.get("sbom") is False
    assert build_with.get("load") is True, "load:true is needed to run smoke checks on the local image before pushing"
    assert build_with.get("push") is False, "Must not push unverified images; push happens after smoke tests pass"

    # A smoke step running against the built image must exist and run BEFORE any push step.
    smoke_indices = [
        i for i, s in enumerate(steps)
        if "smoke" in (s.get("name", "").lower()) and "docker run" in (s.get("run") or "")
    ]
    assert smoke_indices, "Expected a smoke-check step running `docker run` on the built image"
    smoke_idx = smoke_indices[0]

    push_indices = [
        i for i, s in enumerate(steps)
        if s is not steps[build_idx] and "docker push" in (s.get("run") or "")
    ]
    assert push_indices, "Expected an explicit `docker push` step after smoke checks"
    for p_idx in push_indices:
        assert p_idx > smoke_idx, f"Push step '{names[p_idx]}' must run after smoke checks"

    # Smoke check must verify webui dependency and keep the image lightweight (no torch).
    smoke_run = steps[smoke_idx]["run"]
    assert "_require_webui" in smoke_run or "mineru_webui" in smoke_run
    assert "torch" in smoke_run, "Smoke test should assert PyTorch was not pulled into the lightweight CPU image"
    # Avoid `docker run ... | grep -q` SIGPIPE (exit 141) under bash pipefail; also assert --task-timeout flag
    non_comment = "\n".join(line for line in smoke_run.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"\|\s*grep", non_comment), "Pipe `docker run` output into a variable before grep to avoid SIGPIPE under pipefail"
    assert "--task-timeout" in smoke_run

    # Push steps must not run on pull_request events.
    for p_idx in push_indices:
        cond = steps[p_idx].get("if", "")
        assert "pull_request" in cond and "!=" in cond, f"Push step must skip pull_request (if={cond!r})"


def test_app_context_has_dockerignore():
    app_di = REPO_ROOT / "app" / ".dockerignore"
    assert app_di.exists(), "context is ./app, so root .dockerignore is ignored; app/.dockerignore is required"
    text = app_di.read_text(encoding="utf-8")
    assert "__pycache__" in text
