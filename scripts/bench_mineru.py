"""Benchmark MinerU parse throughput with several files in one job.

Usage: python3 bench_mineru.py [--files N] [--repeat R] [--base URL]
Prints per-run wall time and per-file duration_ms from the API payload.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib

BASE = os.environ.get("MINERU_BASE", "http://127.0.0.1:8800")


def api_key() -> str:
    key = os.environ.get("MINERU_API_KEY")
    if key:
        return key
    out = subprocess.run(
        ["docker", "exec", "mineru-mineru-1", "printenv", "MINERU_API_KEY"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


KEY = api_key()
# Unique per process so server-side content-addressed caching cannot short-circuit a run.
SALT = int(time.time() * 1000) % 100000


def call(method, path, body=None, raw=None, content_type="application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read()[:300].decode("utf-8", "replace")}


def make_png(seed: int) -> bytes:
    """Tiny valid PNG whose content varies per seed (so caches cannot collapse them)."""

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    w = h = 64
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((seed * 37 % 256, x * 3 % 256, y * 5 % 256))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def run_once(seq: int, files: int) -> float:
    blobs = [make_png((SALT + seq * 100 + i) % 100000) for i in range(files)]
    entries = [
        {"file_name": f"bench-{seq}-{i}.png", "bytes": len(b), "sha256sum": hashlib.sha256(b).hexdigest()}
        for i, b in enumerate(blobs)
    ]
    start = time.time()
    status, task = call("POST", "/v1/tasks", {"tier": "standard", "files": entries})
    if status != 202:
        print("  task create failed:", status, task)
        return 0.0
    for entry, blob in zip(task["files"], blobs):
        # The server dedupes identical content: already-known files come back without an
        # upload slot, which is fine for benchmarking the parse path.
        if "upload" not in entry:
            continue
        up = entry["upload"]["url"]
        req = urllib.request.Request(
            up, data=blob, method="PUT", headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/octet-stream"}
        )
        urllib.request.urlopen(req, timeout=120).read()

    task_id = task["task_id"]
    for _ in range(2400):
        _, payload = call("GET", f"/v1/tasks/{task_id}")
        if payload.get("status") in ("completed", "failed", "cancelled"):
            if payload.get("status") != "completed":
                print("  request failed:", json.dumps(payload)[:200])
            break
        time.sleep(0.25)
    wall = time.time() - start
    durs = [f.get("parse", {}).get("duration_ms") for f in payload.get("files", [])]
    print(f"  status={payload.get('status')} wall={wall:.2f}s per_file={durs}")
    return wall


def run_parallel(seq: int, jobs: int) -> float:
    """Submit `jobs` single-file jobs concurrently - this mirrors real usage (one upload
    per request) and is what exercises the API's --concurrency setting."""
    import concurrent.futures as cf

    blobs = [make_png((SALT + seq * 1000 + i) % 100000) for i in range(jobs)]
    started = time.time()

    def submit(idx: int) -> float:
        blob = blobs[idx]
        entry = {"file_name": f"par-{seq}-{idx}.png", "bytes": len(blob), "sha256sum": hashlib.sha256(blob).hexdigest()}
        t0 = time.time()
        status, task = call("POST", "/v1/tasks", {"tier": "standard", "files": [entry]})
        if status != 202:
            return 0.0
        for item in task["files"]:
            if "upload" in item:
                req = urllib.request.Request(
                    item["upload"]["url"], data=blob, method="PUT",
                    headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/octet-stream"},
                )
                urllib.request.urlopen(req, timeout=120).read()
        deadline = time.time() + 600
        while time.time() < deadline:
            _, payload = call("GET", f"/v1/tasks/{task['task_id']}")
            if payload.get("status") in ("completed", "failed", "cancelled"):
                return time.time() - t0
            time.sleep(0.2)
        return 0.0

    with cf.ThreadPoolExecutor(jobs) as pool:
        each = list(pool.map(submit, range(jobs)))
    wall = time.time() - started
    ok = [d for d in each if d]
    print(f"  jobs={jobs} ok={len(ok)} wall={wall:.2f}s per_job_mean={sum(ok)/len(ok) if ok else 0:.2f}s")
    return wall


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=0, help="instead of one N-file job, submit N concurrent 1-file jobs")
    args = ap.parse_args()
    if args.jobs:
        walls = []
        for seq in range(args.repeat):
            print(f"parallel run {seq + 1}/{args.repeat}, concurrent jobs={args.jobs}")
            walls.append(run_parallel(seq, args.jobs))
        ok = [w for w in walls if w]
        if ok:
            print(f"SUMMARY concurrent_jobs={args.jobs} runs={len(ok)} mean_wall={sum(ok)/len(ok):.2f}s best={min(ok):.2f}s throughput={args.jobs/(sum(ok)/len(ok)):.2f} files/s")
        return 0
    walls = []
    for seq in range(args.repeat):
        print(f"run {seq + 1}/{args.repeat}, files={args.files}")
        walls.append(run_once(seq, args.files))
    ok = [w for w in walls if w]
    if ok:
        print(f"SUMMARY files={args.files} runs={len(ok)} mean={sum(ok)/len(ok):.2f}s best={min(ok):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
