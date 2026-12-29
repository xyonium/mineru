#!/usr/bin/env python3
"""Container self-healing watchdog for MinerU's latching health states.

Why this exists:
MinerU's `ExecutionStore._fail_timeout()` sets `self._timeout_error` permanently
("先发布终态并拒绝接单...") and `engine_error` is also sticky. Once latched, BOTH
`/v1/health` and new task submissions return HTTP 503 forever. Standalone
`mineru-kit api-server` also hangs on SIGTERM in `drain_future` when a worker thread
is stuck, and Docker's `restart: unless-stopped` never restarts an `unhealthy`
container whose main process is still running.

Behavior (only after the API has served at least one 200):
- Fatal latched 503 codes (`task_timeout`, `engine_dead`, model preload failures):
  after `fatal_threshold` consecutive hits (default 3 × 10s = 30s window, leaving
  clients time to read `GET /v1/tasks/{id}` failed status), exit with code 1 so
  `entrypoint.sh` terminates the remaining processes and Docker restarts us.
- Transient states (`engine_unavailable` while LocalAI reloads VLM, `server_shutting_down`,
  connection timeouts): tolerated up to `transient_timeout` seconds (default 300s).
- Crash-loop budget: if too many watchdog restarts occur within `window_seconds`
  (persisted in MINERU_HOME across container restarts), stop self-terminating and
  let Docker healthcheck surface `unhealthy` instead of masking a persistent outage.
  The budget resets after `stable_seconds` of continuous 200 responses.

HTTP probes bypass HTTP_PROXY/http_proxy so local loopback checks never go to a proxy.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

FATAL_503_CODES = frozenset(
    {
        "task_timeout",
        "engine_dead",
        "model_preload_failed",
        "model_preload_dependency_missing",
        "model_preload_files_missing",
        "model_preload_device_unavailable",
    }
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(message: str) -> None:
    print(f"[watchdog] {message}", flush=True)


def enabled_from_env() -> bool:
    return os.environ.get("MINERU_WATCHDOG_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def load_restart_times(path: Path) -> list[float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [float(x) for x in data if isinstance(x, (int, float))]


def save_restart_times(path: Path, times: list[float]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(times), encoding="utf-8")
    except OSError as exc:
        log(f"warning: could not persist restart budget file {path}: {exc}")


def error_code_of(body: bytes) -> str:
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeDecodeError):
        return ""
    if not isinstance(data, dict):
        return ""
    err = data.get("error")
    if isinstance(err, dict):
        code = err.get("code")
        return str(code) if code else ""
    return ""


class Watchdog:
    """Pure state machine; returns a restart reason string when a container restart is permitted."""

    def __init__(
        self,
        fatal_threshold: int = 3,
        transient_timeout: float = 300.0,
        max_restarts: int = 4,
        window_seconds: float = 900.0,
        stable_seconds: float = 300.0,
        restart_times: list[float] | None = None,
    ) -> None:
        self.fatal_threshold = max(1, fatal_threshold)
        self.transient_timeout = max(1.0, transient_timeout)
        self.max_restarts = max(1, max_restarts)
        self.window_seconds = max(1.0, window_seconds)
        self.stable_seconds = max(1.0, stable_seconds)
        self.restart_times: list[float] = list(restart_times or [])
        self._armed = False
        self._fatal_hits = 0
        self._transient_since: float | None = None
        self._healthy_since: float | None = None
        self._budget_notice_at: float = 0.0

    def _request_restart(self, reason: str, wall: float) -> str | None:
        self.restart_times = [t for t in self.restart_times if wall - t < self.window_seconds]
        if len(self.restart_times) >= self.max_restarts:
            if wall - self._budget_notice_at >= 60.0:
                self._budget_notice_at = wall
                log(
                    f"CRITICAL: restart budget exhausted ({len(self.restart_times)} restarts in "
                    f"{self.window_seconds:.0f}s); suppressing auto-restart so Docker reports unhealthy"
                )
            return None
        self.restart_times.append(wall)
        return reason

    def observe(self, status_code: int | None, body: bytes, now: float, wall: float | None = None) -> str | None:
        if wall is None:
            wall = time.time()
        if status_code == 200:
            if not self._armed:
                self._armed = True
                log("API observed healthy; watchdog armed")
            self._fatal_hits = 0
            self._transient_since = None
            if self._healthy_since is None:
                self._healthy_since = wall
            elif self.restart_times and wall - self._healthy_since >= self.stable_seconds:
                self.restart_times.clear()
                log("API stable and healthy; restart budget reset")
            return None

        self._healthy_since = None
        # Never restart before the API has once been healthy (startup handled by entrypoint/healthcheck).
        if not self._armed:
            return None

        code = error_code_of(body)
        if status_code == 503 and code in FATAL_503_CODES:
            self._transient_since = None
            self._fatal_hits += 1
            if self._fatal_hits >= self.fatal_threshold:
                return self._request_restart(
                    f"unrecoverable /v1/health 503 code={code} "
                    f"({self._fatal_hits} consecutive checks); API requires process restart",
                    wall,
                )
            log(f"fatal 503 code={code} seen ({self._fatal_hits}/{self.fatal_threshold}); confirming...")
            return None

        # Transient: engine_unavailable (LocalAI model loading), server_shutting_down, network timeouts, etc.
        self._fatal_hits = 0
        if self._transient_since is None:
            self._transient_since = now
        duration = now - self._transient_since
        if duration >= self.transient_timeout:
            return self._request_restart(
                f"/v1/health degraded/transient (status={status_code}, code={code or 'n/a'}, engine_unavailable or unreachable) "
                f"for {duration:.0f}s (threshold {self.transient_timeout:.0f}s)",
                wall,
            )
        return None


def fetch_health(url: str, timeout: float = 5.0) -> tuple[int | None, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except OSError:
            body = b""
        return int(exc.code), body
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, b""


def main() -> int:
    if not enabled_from_env():
        log("disabled by MINERU_WATCHDOG_ENABLED=false")
        return 0

    interval = _env_float("MINERU_WATCHDOG_INTERVAL", 10.0)
    timeout = min(5.0, max(1.0, interval - 1.0)) if interval > 2.0 else interval / 2.0
    state_file = Path(os.environ.get("MINERU_HOME", "/data/mineru")) / ".health_guard_restarts.json"
    window_seconds = _env_float("MINERU_WATCHDOG_RESTART_WINDOW", 900.0)

    wall_now = time.time()
    persisted = [t for t in load_restart_times(state_file) if wall_now - t < window_seconds]
    wd = Watchdog(
        fatal_threshold=_env_int("MINERU_WATCHDOG_FATAL_THRESHOLD", 3),
        transient_timeout=_env_float("MINERU_WATCHDOG_TRANSIENT_TIMEOUT", 300.0),
        max_restarts=_env_int("MINERU_WATCHDOG_MAX_RESTARTS", 4),
        window_seconds=window_seconds,
        stable_seconds=_env_float("MINERU_WATCHDOG_STABLE_SECONDS", 300.0),
        restart_times=persisted,
    )
    last_persisted = list(wd.restart_times)

    host = os.environ.get("MINERU_API_HOST", "0.0.0.0")
    if host in {"0.0.0.0", "::", ""}:
        host = "127.0.0.1"
    port = os.environ.get("MINERU_API_PORT", "8000")
    url = f"http://{host}:{port}/v1/health"

    stop_event = threading.Event()

    def _on_term(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    log(
        f"watching {url} (interval={interval:.0f}s, fatal_threshold={wd.fatal_threshold}, "
        f"transient_timeout={wd.transient_timeout:.0f}s, max_restarts={wd.max_restarts}/{wd.window_seconds:.0f}s)"
    )
    while not stop_event.is_set():
        if stop_event.wait(interval):
            break
        status_code, body = fetch_health(url, timeout=timeout)
        reason = wd.observe(status_code, body, time.monotonic(), wall=time.time())
        if wd.restart_times != last_persisted:
            save_restart_times(state_file, wd.restart_times)
            last_persisted = list(wd.restart_times)
        if reason:
            save_restart_times(state_file, wd.restart_times)
            log(f"SELF-HEALING TRIGGERED: {reason}. Exiting container for clean restart.")
            return 1
    log("received shutdown signal; exiting cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
