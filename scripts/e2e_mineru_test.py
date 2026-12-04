"""End-to-end test driver for the deployed MinerU 4.x V1 API (run on the Docker host)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

CONTAINER = "mineru-mineru-1"
BASE = "http://127.0.0.1:8800"

PNG_SCRIPT = """
import base64, io
from PIL import Image, ImageDraw
img = Image.new("RGB", (900, 300), "white")
d = ImageDraw.Draw(img)
d.text((40, 60), "MinerU E2E Test 2026", fill="black")
d.text((40, 120), "Invoice No: INV-77742", fill="black")
d.text((40, 180), "Total: USD 1234.56", fill="black")
buf = io.BytesIO()
img.save(buf, format="PNG")
print(base64.b64encode(buf.getvalue()).decode())
"""


def api_key() -> str:
    out = subprocess.run(
        ["docker", "exec", CONTAINER, "printenv", "MINERU_API_KEY"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


KEY = api_key()
HEADERS = {"Content-Type": "application/json"}
if KEY:
    HEADERS["Authorization"] = f"Bearer {KEY}"


def call(method: str, path: str, body=None, raw: bool = False, timeout: int = 900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers=HEADERS, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code} on {method} {path}: {exc.read()[:400]!r}")
        raise
    if raw:
        return payload
    return json.loads(payload) if payload.strip() else {}


def build_png() -> bytes:
    import base64

    out = subprocess.run(
        ["docker", "exec", CONTAINER, "python3", "-c", PNG_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )
    return base64.b64decode(out.stdout.strip())


def main() -> int:
    png = build_png()
    sha = hashlib.sha256(png).hexdigest()
    print(f"PNG bytes={len(png)} sha256={sha[:16]}...")
    print(f"auth={'bearer' if KEY else 'none'}")

    tiers = call("GET", "/v1/tiers")
    print("tiers:", json.dumps(tiers)[:300])
    models = call("GET", "/v1/models")
    print("models:", json.dumps(models)[:300])

    print("POST /v1/tasks (tier=standard) ...", flush=True)
    task = call("POST", "/v1/tasks", {"tier": "standard", "files": [{"file_name": "e2e-test.png", "bytes": len(png), "sha256sum": sha}]})
    tid = task.get("task_id") or task.get("id")
    print("task_id:", tid, "| keys:", list(task.keys()))

    for entry in task.get("files") or []:
        upload = entry.get("upload") or {}
        url = upload.get("url")
        print("upload target:", url)
        if not url:
            continue
        if url.startswith("/"):
            url = BASE + url
        put_headers = dict(upload.get("headers") or {"Content-Type": "application/octet-stream"})
        if KEY:
            put_headers["Authorization"] = f"Bearer {KEY}"
        req = urllib.request.Request(url, data=png, headers=put_headers, method="PUT")
        with urllib.request.urlopen(req, timeout=300) as resp:
            print("  upload ->", resp.status)

    status = {}
    for i in range(150):
        status = call("GET", f"/v1/tasks/{tid}")
        state = status.get("status")
        if i % 4 == 0 or state in ("completed", "failed", "canceled"):
            print(f"  [{i}] status={state}", flush=True)
        if state in ("completed", "failed", "canceled"):
            break
        time.sleep(4)

    print("FINAL status:", status.get("status"))
    print("FINAL payload:", json.dumps({k: v for k, v in status.items() if k != "files"}, ensure_ascii=False)[:800])

    for entry in status.get("files") or []:
        print("file:", json.dumps(entry, ensure_ascii=False)[:500])
        fid = entry.get("file_id")
        if not fid:
            continue
        for fmt in ("markdown", "json"):
            try:
                body = call("GET", f"/v1/files/{fid}/content?format={fmt}", raw=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  {fmt} fetch failed: {exc}")
                continue
            text = body.decode("utf-8", "replace")
            print(f"=== {fmt.upper()} (first 1000 chars) ===")
            print(text[:1000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
