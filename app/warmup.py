#!/usr/bin/env python3
"""Warm the VLM path once at container start.

The first MinerU parse after a restart pays for LocalAI loading the vLLM engine
(``init engine (profile, create kv cache, warmup model)`` takes ~30-35 s on a V100).
That cost is paid by whichever user happens to upload first, which is the worst place
for it.

This module runs in the background right after the V1 API is healthy and performs one
real, tiny parse so that:

* MinerU has parsed at least one document (imports, torch/onnx warmup, tokenizer),
* LocalAI has loaded the ``vllm-mineru`` backend and captured its vLLM engine,
* the OpenAI-compatible connection to the remote VLM is established.

It deliberately reuses the public V1 API (create task -> PUT upload -> poll) so it
exercises exactly the same code path as a genuine request, and it never blocks
container startup: the API and WebUI are already serving while this runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


def log(message: str) -> None:
    print(f"[warmup] {message}", flush=True)


def enabled() -> bool:
    return os.environ.get("MINERU_WARMUP", "true").strip().lower() not in {"0", "false", "no", "off"}


def make_png(size: int = 96) -> bytes:
    """Deterministic, tiny, valid PNG with some ink so the VLM has something to look at."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(size):
        raw.append(0)  # filter type: none
        for x in range(size):
            ink = (x // 8 + y // 8) % 2 == 0
            raw.extend((18, 18, 18) if ink else (250, 250, 250))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    return png


class Client:
    def __init__(self, base: str, api_key: str, timeout: float = 30.0) -> None:
        self.base = base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def request(self, method: str, path: str, body: dict | None = None, data: bytes | None = None, ctype: str = "application/json"):
        payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(
            self.base + path,
            data=payload,
            method=method,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": ctype},
        )
        # Bypass HTTP_PROXY so loopback probes never route through an external proxy
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}


def warm_once(base: str, api_key: str, tier: str) -> float:
    client = Client(base, api_key)
    blob = make_png()
    digest = hashlib.sha256(blob).hexdigest()
    entry = {"file_name": "warmup.png", "bytes": len(blob), "sha256sum": digest}

    started = time.time()
    task = client.request("POST", "/v1/tasks", {"tier": tier, "files": [entry]})
    for item in task.get("files", []):
        upload = item.get("upload")
        if not upload:
            continue  # already known to the server (content-addressed), nothing to upload
        req = urllib.request.Request(
            upload["url"],
            data=blob,
            method="PUT",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/octet-stream"},
        )
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120).read()

    task_id = task["task_id"]
    deadline = started + float(os.environ.get("MINERU_WARMUP_TIMEOUT", "300"))
    status = "unknown"
    while time.time() < deadline:
        payload = client.request("GET", f"/v1/tasks/{task_id}")
        status = payload.get("status", "unknown")
        if status in {"completed", "failed", "cancelled"}:
            break
        time.sleep(1.0)
    return time.time() - started if status == "completed" else -1.0


def main() -> int:
    if not enabled():
        log("skipped (MINERU_WARMUP is off)")
        return 0

    host = os.environ.get("MINERU_API_HOST", "0.0.0.0")
    if host in {"0.0.0.0", "::", ""}:
        host = "127.0.0.1"
    port = os.environ.get("MINERU_API_PORT", "8000")
    base = os.environ.get("MINERU_WARMUP_API_URL", f"http://{host}:{port}")
    api_key = os.environ.get("MINERU_API_KEY", "")
    # Warm the tier that ordinary requests use (Open WebUI sends `standard`), not
    # necessarily the deployment ceiling reported by MINERU_TIER.
    tier = os.environ.get("MINERU_WARMUP_TIER", "standard")

    if not api_key:
        log("skipped: MINERU_API_KEY is not set, cannot call the V1 API")
        return 0

    log(f"warming VLM path with one tiny parse (tier={tier}) ...")
    try:
        elapsed = warm_once(base, api_key, tier)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        log(f"warmup failed (non-fatal): {type(exc).__name__}: {exc}")
        return 0

    if elapsed < 0:
        log("warmup parse did not complete; first real request will pay the cold start")
    else:
        log(f"warmup finished in {elapsed:.1f}s - the engine is resident, first real parse is warm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
