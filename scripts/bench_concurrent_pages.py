"""Submit N concurrent single-page jobs and report aggregate throughput.

Usage: python3 conc_pages.py /tmp/a4page.png 8
Env: MINERU_BASE (default http://127.0.0.1:8001), MINERU_API_KEY (required)
"""

import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("MINERU_BASE", "http://127.0.0.1:8001").rstrip("/")
KEY = os.environ["MINERU_API_KEY"]
PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/a4page.png"
JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 8

# Each job needs *distinct* bytes: MinerU dedupes by sha256 and would otherwise answer
# from cache, which makes a concurrency benchmark look 10x faster than reality.
try:
    import io

    from PIL import Image, ImageDraw

    with Image.open(PATH) as _img:
        _base = _img.convert("L")

    def make_blob(index: int) -> bytes:
        img = _base.copy()
        draw = ImageDraw.Draw(img)
        draw.rectangle([(index * 7) % 200, 40 + (index * 11) % 200,
                        (index * 7) % 200 + 12, 52 + (index * 11) % 200], fill=0)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    BLOBS = [make_blob(i) for i in range(JOBS)]
except Exception:  # PIL missing: fall back to the raw file (dedupe caveat applies)
    with open(PATH, "rb") as fh:
        BLOBS = [fh.read()] * JOBS

DIGESTS = [hashlib.sha256(b).hexdigest() for b in BLOBS]


def call(method, path, body=None, data=None, ctype="application/json"):
    payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(
        BASE + path, data=payload, method=method,
        headers={"Authorization": "Bearer " + KEY, "Content-Type": ctype},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read() or b"{}")


def one(index: int) -> float:
    started = time.time()
    blob = BLOBS[index]
    task = call("POST", "/v1/tasks", {
        "tier": "standard",
        "files": [{"file_name": f"p{index}.png", "bytes": len(blob), "sha256sum": DIGESTS[index]}],
    })
    for item in task["files"]:
        if "upload" in item:
            req = urllib.request.Request(
                item["upload"]["url"], data=blob, method="PUT",
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/octet-stream"},
            )
            urllib.request.urlopen(req, timeout=300).read()
    while time.time() - started < 900:
        payload = call("GET", "/v1/tasks/" + task["task_id"])
        if payload.get("status") in ("completed", "failed", "cancelled"):
            return time.time() - started
        time.sleep(0.25)
    return 0.0


started = time.time()
with cf.ThreadPoolExecutor(JOBS) as pool:
    each = list(pool.map(one, range(JOBS)))
wall = time.time() - started
ok = [d for d in each if d > 0]
print("jobs=%d ok=%d wall=%.2fs mean=%.2fs throughput=%.2f pages/s" % (
    JOBS, len(ok), wall, (sum(ok) / len(ok)) if ok else 0.0, JOBS / wall if wall else 0.0))
