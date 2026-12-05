"""Submit N distinct page images concurrently and report throughput.

Usage: python3 bench_pages.py /tmp/page0.png /tmp/page1.png ... [--tier standard]
Env: MINERU_BASE, MINERU_API_KEY
"""

import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("MINERU_BASE", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ["MINERU_API_KEY"]
TIER = os.environ.get("TIER", "standard")
PATHS = [a for a in sys.argv[1:] if not a.startswith("--")]


def call(method, path, body=None, data=None, ctype="application/json"):
    payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=payload, method=method,
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read() or b"{}")


def one(path: str) -> float:
    blob = open(path, "rb").read()
    digest = hashlib.sha256(blob).hexdigest()
    started = time.time()
    task = call("POST", "/v1/tasks", {"tier": TIER,
                                      "files": [{"file_name": os.path.basename(path),
                                                 "bytes": len(blob), "sha256sum": digest}]})
    for item in task["files"]:
        if "upload" in item:
            req = urllib.request.Request(item["upload"]["url"], data=blob, method="PUT",
                                         headers={"Authorization": "Bearer " + KEY,
                                                  "Content-Type": "application/octet-stream"})
            urllib.request.urlopen(req, timeout=300).read()
    while time.time() - started < 900:
        payload = call("GET", "/v1/tasks/" + task["task_id"])
        if payload.get("status") in ("completed", "failed", "cancelled"):
            if payload.get("status") != "completed":
                print("  request failed:", json.dumps(payload)[:200])
                return 0.0
            return time.time() - started
        time.sleep(0.25)
    return 0.0


started = time.time()
with cf.ThreadPoolExecutor(len(PATHS)) as pool:
    each = list(pool.map(one, PATHS))
wall = time.time() - started
ok = [d for d in each if d > 0]
print("pages=%d ok=%d wall=%.2fs mean=%.2fs p_max=%.2fs throughput=%.2f pages/s" % (
    len(PATHS), len(ok), wall, (sum(ok) / len(ok)) if ok else 0.0,
    max(ok) if ok else 0.0, len(PATHS) / wall if wall else 0.0))
