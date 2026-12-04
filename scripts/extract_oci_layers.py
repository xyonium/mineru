#!/usr/bin/env python3
"""Extract already-downloaded OCI layers into the LocalAI backends volume.

Run inside a container that has both directories mounted, e.g.:

    docker run --rm \
      -v /var/tmp/mineru-pull:/src:ro \
      -v localai_backends:/backends \
      -v /tmp/extract_layers.py:/extract.py:ro \
      -e TARGET_NAME=vllm-mineru \
      -e IMAGE_URI=ghcr.io/xyonium/mineru-localai-backend:cuda12 \
      python:3.12-slim python3 /extract.py

Layers are applied in the order given on the command line (lowest first), honouring
OCI `.wh.` whiteouts, then ownership is handed to LocalAI's runtime uid.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

SRC = Path(os.environ.get("SRC", "/src"))
BACKENDS = Path(os.environ.get("BACKENDS", "/backends"))
TARGET_NAME = os.environ["TARGET_NAME"]
IMAGE_URI = os.environ.get("IMAGE_URI", "")
CONFIG_DIGEST = os.environ.get("CONFIG_DIGEST", "")
OWNER_UID = int(os.environ.get("OWNER_UID", "10001"))
OWNER_GID = int(os.environ.get("OWNER_GID", "10001"))


def apply_layer(blob: Path, target: Path) -> None:
    with tarfile.open(blob, mode="r:*") as tar:
        members = tar.getmembers()
        for member in members:
            base = os.path.basename(member.name)
            if not base.startswith(".wh."):
                continue
            victim = target / os.path.dirname(member.name) / base[len(".wh.") :]
            if victim.is_symlink() or victim.is_file():
                victim.unlink(missing_ok=True)
            elif victim.is_dir():
                shutil.rmtree(victim, ignore_errors=True)
        tar.extractall(target, members=[m for m in members if not os.path.basename(m.name).startswith(".wh.")], filter="data")


def main() -> int:
    blobs = [Path(arg) for arg in sys.argv[1:]]
    if not blobs:
        print("usage: extract_layers.py <layer.tar> ...", file=sys.stderr)
        return 2
    for blob in blobs:
        if not blob.is_file():
            print(f"missing layer: {blob}", file=sys.stderr)
            return 3

    target = BACKENDS / TARGET_NAME
    if target.exists():
        backup = BACKENDS / f"{TARGET_NAME}.bak"
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        print(f"backing up {target} -> {backup}", flush=True)
        shutil.copytree(target, backup, symlinks=True)
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    for blob in blobs:
        print(f"applying {blob.name[:27]} ({blob.stat().st_size / 1e6:.1f} MB)", flush=True)
        apply_layer(blob, target)

    run_sh = target / "run.sh"
    if run_sh.exists():
        run_sh.chmod(0o755)

    metadata = {
        "name": TARGET_NAME,
        "alias": TARGET_NAME,
        "uri": IMAGE_URI,
        "gallery_url": f"oci://{IMAGE_URI}" if IMAGE_URI and not IMAGE_URI.startswith("oci://") else IMAGE_URI,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "digest": CONFIG_DIGEST,
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    for root, dirs, files in os.walk(target):
        for name in dirs + files:
            path = os.path.join(root, name)
            try:
                os.lchown(path, OWNER_UID, OWNER_GID)
            except PermissionError:
                pass
    os.lchown(target, OWNER_UID, OWNER_GID)

    print(f"extracted {len(blobs)} layers into {target}", flush=True)
    for entry in sorted(target.iterdir())[:12]:
        print(f"  {entry.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
