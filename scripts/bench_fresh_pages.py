"""Generate N distinct A4-like pages (fresh content per run) and parse them concurrently.

Cache-safe: MinerU caches parse results by file sha256, so every measurement run must use
new pixel content. Nonce is derived from the clock.

Usage: python3 bench_fresh_pages.py N [--tier standard]
Env: MINERU_BASE, MINERU_API_KEY
"""

import concurrent.futures as cf
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

BASE = os.environ.get("MINERU_BASE", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ["MINERU_API_KEY"]
TIER = os.environ.get("TIER", "standard")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
NONCE = int(time.time() * 1000) % 1000000

W, H = 1654, 2339


def make_png(path: str, gap: int, offset: int) -> None:
    buf = bytearray()
    for y in range(H):
        buf.append(0)
        row_ink = 120 < y < 2200 and ((y - 120) % gap) < 14
        for x in range(W):
            ink = False
            if row_ink and 180 < x < W - 180:
                line = (y - 120) // gap
                ink = ((x + line * 7 + offset) // 11) % 9 != 0
            buf.append(30 if ink else 245)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(buf), 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(data)


def call(method, path, body=None, data=None, ctype="application/json"):
    payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=payload, method=method,
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read() or b"{}")


def one(path: str) -> float:
    with open(path, "rb") as fh:
        blob = fh.read()
    started = time.time()
    task = call("POST", "/v1/tasks", {"tier": TIER, "files": [{
        "file_name": os.path.basename(path), "bytes": len(blob),
        "sha256sum": hashlib.sha256(blob).hexdigest()}]})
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


paths = []
for i in range(N):
    path = f"/tmp/fresh_{NONCE}_{i}.png"
    make_png(path, 24 + (NONCE + i) % 9, (NONCE * 7 + i * 13) % 997)
    paths.append(path)

started = time.time()
with cf.ThreadPoolExecutor(N) as pool:
    each = list(pool.map(one, paths))
wall = time.time() - started
ok = [d for d in each if d > 0]
print("nonce=%d pages=%d ok=%d wall=%.2fs mean=%.2fs p_max=%.2fs throughput=%.2f pages/s" % (
    NONCE, N, len(ok), wall, (sum(ok) / len(ok)) if ok else 0.0,
    max(ok) if ok else 0.0, N / wall if wall else 0.0))

for p in paths:
    try:
        os.unlink(p)
    except OSError:
        pass
