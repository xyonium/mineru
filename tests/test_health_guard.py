from __future__ import annotations

import http.server
import importlib.util
import json
import socketserver
import subprocess
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_guard_module():
    spec = importlib.util.spec_from_file_location("mineru_health_guard", REPO_ROOT / "app" / "health_guard.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _503(code: str) -> bytes:
    return json.dumps({"error": {"code": code, "message": code}}).encode()


def test_watchdog_ignores_errors_before_first_healthy():
    mod = load_guard_module()
    wd = mod.Watchdog(fatal_threshold=3, transient_timeout=60.0, max_restarts=4, window_seconds=900, stable_seconds=300)
    assert wd.observe(None, b"", now=0.0, wall=0.0) is None
    assert wd.observe(503, _503("task_timeout"), now=1.0, wall=1.0) is None
    assert wd.observe(503, _503("task_timeout"), now=1000.0, wall=1000.0) is None


def test_watchdog_restarts_on_latched_task_timeout_after_healthy():
    mod = load_guard_module()
    wd = mod.Watchdog(fatal_threshold=3, transient_timeout=600.0, max_restarts=4, window_seconds=900, stable_seconds=300)
    assert wd.observe(200, b'{"status":"ok"}', now=0.0, wall=0.0) is None

    assert wd.observe(503, _503("task_timeout"), now=1.0, wall=1.0) is None
    assert wd.observe(503, _503("task_timeout"), now=2.0, wall=2.0) is None
    assert wd.observe(200, b'{"status":"ok"}', now=3.0, wall=3.0) is None

    assert wd.observe(503, _503("task_timeout"), now=4.0, wall=4.0) is None
    assert wd.observe(503, _503("task_timeout"), now=5.0, wall=5.0) is None
    reason = wd.observe(503, _503("task_timeout"), now=6.0, wall=6.0)
    assert reason is not None and "task_timeout" in reason


def test_watchdog_treats_engine_unavailable_and_network_errors_as_transient():
    mod = load_guard_module()
    wd = mod.Watchdog(fatal_threshold=3, transient_timeout=600.0, max_restarts=4, window_seconds=900, stable_seconds=300)
    wd.observe(200, b'{"status":"ok"}', now=0.0, wall=0.0)

    assert wd.observe(503, _503("engine_unavailable"), now=10.0, wall=10.0) is None
    assert wd.observe(503, _503("engine_unavailable"), now=150.0, wall=150.0) is None
    assert wd.observe(None, b"", now=200.0, wall=200.0) is None
    assert wd.observe(200, b'{"status":"ok"}', now=210.0, wall=210.0) is None
    assert wd.observe(503, _503("server_shutting_down"), now=300.0, wall=300.0) is None

    # Sustained transient beyond threshold -> restart
    reason = wd.observe(503, _503("engine_unavailable"), now=901.0, wall=901.0)
    assert reason is not None and ("engine_unavailable" in reason or "transient" in reason or "degraded" in reason)


def test_watchdog_handles_engine_dead_as_fatal():
    mod = load_guard_module()
    wd = mod.Watchdog(fatal_threshold=2, transient_timeout=600.0, max_restarts=4, window_seconds=900, stable_seconds=300)
    wd.observe(200, b'{"status":"ok"}', now=0.0, wall=0.0)
    assert wd.observe(503, _503("engine_dead"), now=1.0, wall=1.0) is None
    reason = wd.observe(503, _503("engine_dead"), now=2.0, wall=2.0)
    assert reason is not None and "engine_dead" in reason


def test_watchdog_restart_budget_exhaustion_stops_suicide_until_stable_recovery():
    mod = load_guard_module()
    wd = mod.Watchdog(
        fatal_threshold=1,
        transient_timeout=600.0,
        max_restarts=2,
        window_seconds=900,
        stable_seconds=120,
        restart_times=[100.0, 150.0],  # pre-existing persisted restarts inside window
    )
    wd.observe(200, b'{"status":"ok"}', now=0.0, wall=200.0)
    # Budget exhausted (2 restarts already in last 900s) -> must NOT return restart reason; enters degraded/skip mode
    assert wd.observe(503, _503("engine_dead"), now=1.0, wall=201.0) is None
    # Sustained healthy for stable_seconds resets the budget
    wd.observe(200, b'{"status":"ok"}', now=2.0, wall=202.0)
    wd.observe(200, b'{"status":"ok"}', now=125.0, wall=325.0)
    # Now budget available again -> next fatal streak triggers restart
    reason = wd.observe(503, _503("engine_dead"), now=126.0, wall=326.0)
    assert reason is not None
    assert len(wd.restart_times) >= 1 and wd.restart_times[-1] == 326.0


def test_watchdog_persisted_restart_budget_file(tmp_path):
    mod = load_guard_module()
    f = tmp_path / "restarts.json"
    f.write_text("[100.0, 200.0]", encoding="utf-8")
    loaded = mod.load_restart_times(f)
    assert loaded == [100.0, 200.0]
    mod.save_restart_times(f, [100.0, 200.0, 300.0])
    assert mod.load_restart_times(f) == [100.0, 200.0, 300.0]
    # Missing / corrupt file -> empty list (never crash watchdog)
    assert mod.load_restart_times(tmp_path / "missing.json") == []
    (tmp_path / "bad.json").write_text("{broken", encoding="utf-8")
    assert mod.load_restart_times(tmp_path / "bad.json") == []


def test_watchdog_enabled_and_proxy_bypass():
    mod = load_guard_module()
    import os

    os.environ.pop("MINERU_WATCHDOG_ENABLED", None)
    assert mod.enabled_from_env() is True
    os.environ["MINERU_WATCHDOG_ENABLED"] = "false"
    assert mod.enabled_from_env() is False
    os.environ.pop("MINERU_WATCHDOG_ENABLED", None)

    # Must bypass HTTP_PROXY/http_proxy env vars for loopback health probes
    src = (REPO_ROOT / "app" / "health_guard.py").read_text(encoding="utf-8")
    assert "ProxyHandler({})" in src


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        statuses = self.server.statuses  # type: ignore[attr-defined]
        code = statuses.get(self.path, 404)
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}' if code == 200 else b"{}")

    def log_message(self, *args):  # silence test server
        pass


def _start_server(statuses: dict[str, int]):
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    httpd.statuses = statuses  # type: ignore[attr-defined]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, httpd.server_address[1]


def _run_healthcheck(mode: str, api_port: int, webui_port: int, extra_env: dict | None = None) -> int:
    env = {"PATH": "/usr/bin:/bin", "MINERU_MODE": mode, "MINERU_API_PORT": str(api_port), "MINERU_WEBUI_PORT": str(webui_port)}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(["bash", str(REPO_ROOT / "app" / "healthcheck.sh")], env=env, capture_output=True).returncode


def test_healthcheck_all_mode_checks_both_api_and_webui():
    httpd, port = _start_server({"/v1/health": 200, "/": 200})
    try:
        assert _run_healthcheck("all", port, port) == 0
        httpd.statuses = {"/v1/health": 200, "/": 500}
        assert _run_healthcheck("all", port, port) != 0
        httpd.statuses = {"/v1/health": 503, "/": 200}
        assert _run_healthcheck("all", port, port) != 0
        # api-only mode must not require webui
        httpd.statuses = {"/v1/health": 200, "/": 500}
        assert _run_healthcheck("api", port, port) == 0
        # Must bypass proxy env vars for 127.0.0.1
        httpd.statuses = {"/v1/health": 200, "/": 200}
        assert _run_healthcheck("all", port, port, extra_env={"http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1"}) == 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_entrypoint_and_dockerfile_wire_watchdog_and_task_timeout():
    ep = (REPO_ROOT / "app" / "entrypoint.sh").read_text(encoding="utf-8")
    assert "MINERU_TASK_TIMEOUT" in ep
    assert "--task-timeout" in ep
    assert "health_guard.py" in ep
    assert "WATCHDOG_PID" in ep
    assert "WATCHDOG_ENABLED" in ep
    assert "SIGKILL" in ep or "kill -KILL" in ep or "kill -9" in ep
    assert "--noproxy '*'" in ep or '--noproxy "*"' in ep
    # Must only pass non-empty PIDs to wait -n
    assert 'wait -n "$API_PID" "$WEBUI_PID"' not in ep

    df = (REPO_ROOT / "app" / "Dockerfile").read_text(encoding="utf-8")
    assert "health_guard.py" in df
    assert "MINERU_TASK_TIMEOUT=7200" in df

    compose = (REPO_ROOT / "deploy" / "compose.yaml").read_text(encoding="utf-8")
    assert 'MINERU_TASK_TIMEOUT: "${MINERU_TASK_TIMEOUT-7200}"' in compose
    assert ":-" not in compose
