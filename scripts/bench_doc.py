"""Time one document (PDF) through the MinerU V1 API.

Usage: python3 bench_doc.py /tmp/sa233.pdf [--pages N] [--tier standard]
Env: MINERU_BASE, MINERU_API_KEY
"""

import hashlib
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("MINERU_BASE", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ["MINERU_API_KEY"]
TIER = os.environ.get("TIER", "standard")
PATH = sys.argv[1]
PAGES = None
for i, arg in enumerate(sys.argv):
    if arg == "--pages" and i + 1 < len(sys.argv):
        PAGES = sys.argv[i + 1]


def call(method, path, body=None, data=None, ctype="application/json"):
    payload = data if data is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=payload, method=method,
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read() or b"{}")


with open(PATH, "rb") as fh:
    blob = fh.read()

entry = {"file_name": os.path.basename(PATH), "bytes": len(blob), "sha256sum": hashlib.sha256(blob).hexdigest()}
if PAGES:
    entry["page_range"] = PAGES

started = time.time()
task = call("POST", "/v1/tasks", {"tier": TIER, "files": [entry]})
print("task:", task.get("task_id"), "files:", [(f["file_name"], f.get("status")) for f in task.get("files", [])], flush=True)
for item in task["files"]:
    if "upload" in item:
        req = urllib.request.Request(item["upload"]["url"], data=blob, method="PUT",
                                     headers={"Authorization": "Bearer " + KEY,
                                              "Content-Type": "application/octet-stream"})
        urllib.request.urlopen(req, timeout=900).read()
        print("uploaded %.1f MB" % (len(blob) / 1e6), flush=True)

last = ""
while time.time() - started < 3600:
    payload = call("GET", "/v1/tasks/" + task["task_id"])
    progress = payload.get("progress") or {}
    stamp = "%s %s" % (payload.get("status"), progress)
    if stamp != last:
        print("  t=%6.1fs %s" % (time.time() - started, stamp), flush=True)
        last = stamp
    if payload.get("status") in ("completed", "failed", "cancelled"):
        break
    time.sleep(2)

wall = time.time() - started
f = (payload.get("files") or [{}])[0]
parse = f.get("parse") or {}
print("RESULT status=%s wall=%.1fs duration_ms=%s tier=%s" % (
    payload.get("status"), wall, parse.get("duration_ms"), parse.get("tier")))
