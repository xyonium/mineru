#!/usr/bin/env python3
"""Fast OCI backend installer for LocalAI when the registry proxy times out.

`jcr.savorcare.com` (and similar caching proxies) return HTTP 504 on the multi-GB
blob of the vLLM backend images, so LocalAI's own `POST /api/backends/install-external`
fails. ghcr.io serves the same blobs fine, but at ~0.6 MB/s on a single connection
(≈3.5 h for 7.5 GB).

This script downloads the image with N parallel ranged GETs (≈6 MB/s measured,
so ~20 min), verifies every layer digest, then applies the layers in order into
LocalAI's backend directory exactly like `gallery.InstallBackend` does, and writes
the `metadata.json` LocalAI expects.

Usage (on the Docker host):

    python3 install_localai_backend_fast.py \
        --image xyonium/mineru-localai-backend:cuda12 \
        --target /backends/vllm-mineru \
        --workdir /var/tmp/mineru-backend-pull \
        --connections 16 \
        --docker-container localai-api-1

After it finishes, restart LocalAI (or use --restart).
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import http.client
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REGISTRY = "ghcr.io"
MANIFEST_ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    ]
)
CHUNK = 16 * 1024 * 1024
READ_TIMEOUT = 45  # seconds; ghcr sometimes stalls mid-range, fail fast and resume


def log(msg: str) -> None:
    print(f"[fast-install] {msg}", flush=True)


def parse_ref(ref: str, default_registry: str = DEFAULT_REGISTRY) -> tuple[str, str, str]:
    """Split `registry/repo:tag` into (registry, repository, tag)."""
    tag = "latest"
    ref = ref.replace("oci://", "").strip()
    if ":" in ref.rsplit("/", 1)[-1]:
        ref, tag = ref.rsplit(":", 1)
    if "/" not in ref:
        raise SystemExit(f"invalid image reference: {ref}")
    first, rest = ref.split("/", 1)
    if "." in first or ":" in first or first == "localhost":
        registry, repository = first, rest
    else:
        registry, repository = default_registry, ref
    return registry, repository, tag


class Registry:
    def __init__(self, host: str) -> None:
        self.host = host
        self._token: str | None = None
        self._token_repo: str | None = None

    def token(self, repository: str) -> str:
        if self._token and self._token_repo == repository:
            return self._token
        url = f"https://{self.host}/token?scope=repository:{repository}:pull"
        with urllib.request.urlopen(url, timeout=60) as resp:
            token = json.loads(resp.read())["token"]
        self._token, self._token_repo = token, repository
        return token

    def _request(self, url: str, repository: str, **extra) -> urllib.request.Request:
        headers = {"Authorization": f"Bearer {self.token(repository)}"}
        headers.update(extra.pop("headers", {}))
        return urllib.request.Request(url, headers=headers, **extra)

    def manifest(self, repository: str, tag: str) -> dict:
        url = f"https://{self.host}/v2/{repository}/manifests/{tag}"
        req = self._request(url, repository, headers={"Accept": MANIFEST_ACCEPT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        if data.get("mediaType", "").endswith(("index.v1+json", "manifest.list.v2+json")):
            for entry in data.get("manifests", []):
                if entry.get("platform", {}).get("architecture") == "amd64":
                    return self.manifest(repository, entry["digest"])
            raise SystemExit("no linux/amd64 manifest found in image index")
        return data

    def blob_range(self, repository: str, digest: str, start: int, end: int) -> bytes:
        """Fetch bytes [start, end] inclusive, resuming after short/aborted reads."""
        url = f"https://{self.host}/v2/{repository}/blobs/{digest}"
        buf = bytearray()
        pos = start
        errors = 0
        while pos <= end:
            req = self._request(url, repository, headers={"Range": f"bytes={pos}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=READ_TIMEOUT) as resp:
                    while True:
                        block = resp.read(1024 * 1024)
                        if not block:
                            break
                        buf.extend(block)
                        pos += len(block)
                        if pos > end:
                            break
            except http.client.IncompleteRead as exc:
                partial = exc.partial or b""
                buf.extend(partial)
                pos += len(partial)
                errors += 1
                if errors > 12:
                    raise
                time.sleep(1)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                errors += 1
                if errors > 12:
                    raise
                log(f"    retry {digest[:19]} @{pos}: {exc}")
                time.sleep(min(2 * errors, 10))
        return bytes(buf)


def download_blob(reg: Registry, repository: str, digest: str, size: int, dest: Path, connections: int) -> None:
    if dest.exists() and dest.stat().st_size == size and _sha256(dest) == digest.split(":", 1)[1]:
        log(f"  cached {digest[:19]} ({size / 1e6:.0f} MB)")
        return

    chunk_dir = dest.with_suffix(dest.suffix + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(i, min(i + CHUNK, size) - 1) for i in range(0, size, CHUNK)]
    pending = []
    for idx, (first, last) in enumerate(ranges):
        chunk_file = chunk_dir / f"{idx:05d}"
        expected = last - first + 1
        if chunk_file.exists() and chunk_file.stat().st_size == expected:
            continue
        pending.append((idx, first, last, expected, chunk_file))

    if pending:
        log(
            f"  downloading {digest[:19]} ({size / 1e6:.0f} MB) with {connections} connections "
            f"({len(pending)}/{len(ranges)} chunks to fetch)"
        )
    else:
        log(f"  all {len(ranges)} chunks already on disk for {digest[:19]}")

    started = time.time()
    done = [sum((chunk_dir / f'{i:05d}').stat().st_size for i in range(len(ranges)) if (chunk_dir / f'{i:05d}').exists())]

    def fetch(item):
        idx, first, last, expected, chunk_file = item
        data = reg.blob_range(repository, digest, first, last)
        if len(data) != expected:
            raise SystemExit(f"short read on chunk {idx} of {digest}: {len(data)} != {expected}")
        tmp = chunk_file.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(chunk_file)
        done[0] += len(data)
        elapsed = max(time.time() - started, 0.001)
        if done[0] // (512 * 1024 * 1024) != (done[0] - len(data)) // (512 * 1024 * 1024):
            log(f"    {done[0] / 1e9:.2f}/{size / 1e9:.2f} GB ({done[0] / 1e6 / elapsed:.1f} MB/s)")

    if pending:
        with futures.ThreadPoolExecutor(connections) as pool:
            list(pool.map(fetch, pending))

    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as out:
        for idx, (first, last) in enumerate(ranges):
            chunk_file = chunk_dir / f"{idx:05d}"
            out.write(chunk_file.read_bytes())

    actual = _sha256(tmp)
    expected_sha = digest.split(":", 1)[1]
    if actual != expected_sha:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"digest mismatch for {digest}: got {actual}")
    tmp.replace(dest)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    log(f"  verified {digest[:19]} in {time.time() - started:.0f}s")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_layer(blob: Path, target: Path) -> None:
    """Extract one layer, honouring OCI whiteouts."""
    with tarfile.open(blob, mode="r:*") as tar:
        members = tar.getmembers()
        for member in members:
            name = member.name
            base = os.path.basename(name)
            parent = target / os.path.dirname(name)
            if base.startswith(".wh."):
                victim = parent / base[len(".wh.") :]
                if victim.exists():
                    shutil.rmtree(victim, ignore_errors=True) if victim.is_dir() else victim.unlink(missing_ok=True)
        regular = [m for m in members if not os.path.basename(m.name).startswith(".wh.")]
        tar.extractall(target, members=regular, filter="data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="image reference, e.g. xyonium/mineru-localai-backend:cuda12")
    parser.add_argument("--target", required=True, help="backend directory, e.g. /backends/vllm-mineru")
    parser.add_argument("--workdir", default="/var/tmp/localai-backend-pull")
    parser.add_argument("--connections", type=int, default=4, help="parallel range requests (4-6 works best on ghcr)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="size of each ranged request in MB")
    parser.add_argument("--registry", default=DEFAULT_REGISTRY, help="default registry when the ref omits one")
    parser.add_argument("--restart", metavar="CONTAINER", help="docker container to restart afterwards")
    parser.add_argument(
        "--docker-volume",
        help="extract through a helper container into this Docker volume instead of writing --target "
        "directly (needed when /backends is root-owned on the host, e.g. localai_backends)",
    )
    parser.add_argument("--helper-image", default="python:3.12-slim", help="image used for --docker-volume extraction")
    parser.add_argument("--owner-uid", type=int, default=10001)
    parser.add_argument("--owner-gid", type=int, default=10001)
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="download and verify layers into --workdir, then exit (extract on the target host later)",
    )
    args = parser.parse_args(argv)

    global CHUNK
    CHUNK = max(1, args.chunk_mb) * 1024 * 1024
    registry_host, repository, tag = parse_ref(args.image, args.registry)
    log(f"resolving {registry_host}/{repository}:{tag}")
    reg = Registry(registry_host)
    manifest = reg.manifest(repository, tag)
    layers = manifest.get("layers", [])
    total = sum(layer["size"] for layer in layers)
    log(f"{len(layers)} layers, {total / 1e9:.2f} GB total")

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    target = Path(args.target)

    blobs: list[Path] = []
    for index, layer in enumerate(layers):
        digest = layer["digest"]
        dest = work / digest.replace(":", "_")
        log(f"layer {index} {digest[:19]} ({layer['size'] / 1e6:.1f} MB)")
        if not args.dry_run:
            download_blob(reg, repository, digest, layer["size"], dest, args.connections)
        blobs.append(dest)

    if args.dry_run:
        log("dry run complete")
        return 0

    if args.download_only:
        log(f"download-only: layers verified in {work}")
        for blob in blobs:
            log(f"  {blob} ({blob.stat().st_size / 1e6:.1f} MB)")
        return 0

    config_digest = manifest.get("config", {}).get("digest", "")
    image_uri = f"{registry_host}/{repository}:{tag}"

    if args.docker_volume:
        extractor = Path(__file__).with_name("extract_oci_layers.py")
        if not extractor.exists():
            raise SystemExit(f"extract_oci_layers.py not found next to this script ({extractor})")
        log(f"extracting into docker volume {args.docker_volume} via {args.helper_image}")
        cmd = [
            "docker", "run", "--rm",
            "-v", f"{work}:/src:ro",
            "-v", f"{args.docker_volume}:/backends",
            "-v", f"{extractor}:/extract.py:ro",
            "-e", f"TARGET_NAME={Path(args.target).name}",
            "-e", f"IMAGE_URI={image_uri}",
            "-e", f"CONFIG_DIGEST={config_digest}",
            "-e", f"OWNER_UID={args.owner_uid}",
            "-e", f"OWNER_GID={args.owner_gid}",
            args.helper_image, "python3", "/extract.py",
            *[f"/src/{blob.name}" for blob in blobs],
        ]
        subprocess.run(cmd, check=True)
    else:
        if target.exists():
            backup = target.with_name(target.name + ".bak")
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            log(f"backing up existing backend to {backup}")
            shutil.copytree(target, backup, symlinks=True)
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

        log(f"extracting into {target}")
        for blob in blobs:
            apply_layer(blob, target)

        run_sh = target / "run.sh"
        if run_sh.exists():
            run_sh.chmod(run_sh.stat().st_mode | 0o111)

        metadata = {
            "name": target.name,
            "alias": target.name,
            "uri": image_uri,
            "gallery_url": f"oci://{image_uri}",
            "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "digest": config_digest,
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {target / 'metadata.json'}")

        venv_python = target / "venv" / "bin" / "python"
        if venv_python.exists() or venv_python.is_symlink():
            verify = subprocess.run(
                [str(venv_python), "-c", "import torch, vllm; print(torch.__version__, vllm.__version__)"],
                capture_output=True,
                text=True,
                cwd=str(target),
                env={**os.environ, "PYTHONPATH": str(target)},
            )
            log(f"venv check: {verify.stdout.strip() or verify.stderr.strip()[:300]}")
            if verify.returncode != 0:
                log("WARNING: venv python cannot import torch/vllm; inspect before use")

    if args.restart:
        log(f"restarting container {args.restart}")
        subprocess.run(["docker", "restart", args.restart], check=True)

    if not args.keep_workdir:
        shutil.rmtree(work, ignore_errors=True)
        log("cleaned workdir")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
