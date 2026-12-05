"""Time a single real-ish page through the MinerU V1 API.

Usage: python3 page_timing.py /tmp/a4page.png [--repeat N] [--base URL]
Prints the API's own duration_ms plus wall time, so batching knobs can be A/B'd.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def api_key() -> str:
    key = os.environ.get("MINERU_API_KEY")
    if key:
        return key
    out = subprocess.run(
        ["docker", "exec", "mineru-mineru-1", "printenv", "MINERU_API_KEY"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--base", default=os.environ.get("MINERU_BASE", "http://127.0.0.1:8800"))
    ap.add_argument("--tier", default=os.environ.get("MINERU_TIER_REQ", "standard"))
    args = ap.parse_args()

    base = args.base.rstrip("/")
    key = api_key()
    blob = open(args.path, "rb").read()

    def call(method, path, body=None, data=None, ctype="application/json"):
        payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(base + path, data=payload, method=method,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read() or b"{}")

    for i in range(args.repeat):
        digest = hashlib.sha256(blob).hexdigest()
        started = time.time()
        task = call("POST", "/v1/tasks", {"tier": args.tier,
                                          "files": [{"file_name": f"page-{i}.png", "bytes": len(blob), "sha256sum": digest}]})
        for item in task["files"]:
            if "upload" in item:
                req = urllib.request.Request(item["upload"]["url"], data=blob, method="PUT",
                                             headers={"Authorization": f"Bearer {key}",
                                                      "Content-Type": "application/octet-stream"})
                urllib.request.urlopen(req, timeout=120).read()
        status = "unknown"
        while time.time() - started < 900:
            payload = call("GET", f"/v1/tasks/{task['task_id']}")
            status = payload.get("status")
            if status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.25)
        wall = time.time() - started
        durs = [f.get("parse", {}).get("duration_ms") for f in payload.get("files", [])]
        print(f"run {i + 1}: status={status} wall={wall:.2f}s api_duration_ms={durs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
