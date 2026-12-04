#!/usr/bin/env python3
"""Bring an already-installed LocalAI vllm-mineru backend in line with the published image.

Earlier builds of `ghcr.io/xyonium/mineru-localai-backend:cuda12` inherited the
upstream image's unpinned CUDA 13 wheels and their venv was not relocatable. Rather
than re-downloading ~7.5 GB, this performs the same normalisation in place:

1. Uninstall the orphaned CUDA 13 packages (torch is already the pinned cu129 build).
2. Restore the relocatable venv layout (`../../python/bin/python3`, `home = ../python`,
   `#!/usr/bin/env python3` shebangs) via `relocate_venv.py`.

It refuses to run unless the backend already has the expected torch/vLLM versions,
so it can never "fix" a genuinely broken environment into a silently different one.

Usage (on the Docker host, inside the LocalAI container's backend directory):

    python3 cleanup_installed_backend.py --backend /backends/vllm-mineru --dry-run
    python3 cleanup_installed_backend.py --backend /backends/vllm-mineru --apply
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ORPHAN_CU13 = (
    "cuda-toolkit",
    "nvidia-cublas",
    "nvidia-cuda-cccl",
    "nvidia-cuda-crt",
    "nvidia-cuda-cupti",
    "nvidia-cuda-nvcc",
    "nvidia-cuda-nvdisasm",
    "nvidia-cuda-nvrtc",
    "nvidia-cuda-runtime",
    "nvidia-cudnn-cu13",
    "nvidia-cufft",
    "nvidia-cufile",
    "nvidia-curand",
    "nvidia-cusolver",
    "nvidia-cusparse",
    "nvidia-cusparselt-cu13",
    "nvidia-cutlass-dsl-libs-cu13",
    "nvidia-nccl-cu13",
    "nvidia-nvjitlink",
    "nvidia-nvshmem-cu13",
    "nvidia-nvtx",
    "nvidia-nvvm",
)

EXPECTED_TORCH_PREFIX = "2.10.0"
EXPECTED_VLLM = "0.19.1"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, help="backend directory, e.g. /backends/vllm-mineru")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    backend = Path(args.backend)
    python = backend / "venv" / "bin" / "python"
    if not python.exists():
        print(f"error: {python} not found; is {backend} a LocalAI backend dir?", file=sys.stderr)
        return 2

    probe = run(
        [
            str(python),
            "-c",
            "import torch, vllm; print(torch.__version__); print(vllm.__version__)",
        ]
    )
    if probe.returncode != 0:
        print(f"error: cannot import torch/vllm:\n{probe.stderr}", file=sys.stderr)
        return 2
    torch_version, vllm_version = (probe.stdout.strip().splitlines() + ["", ""])[:2]
    print(f"current torch={torch_version} vllm={vllm_version}")
    if not torch_version.startswith(EXPECTED_TORCH_PREFIX) or vllm_version != EXPECTED_VLLM:
        print(
            f"error: expected torch {EXPECTED_TORCH_PREFIX}* + vllm {EXPECTED_VLLM}; "
            "refusing to modify a differently-pinned environment.",
            file=sys.stderr,
        )
        return 3

    listed = run([str(python), "-m", "pip", "list", "--format=freeze"])
    installed = {line.split("==", 1)[0].strip().lower() for line in listed.stdout.splitlines() if "==" in line}
    present = [name for name in ORPHAN_CU13 if name in installed]
    print(f"orphaned CUDA 13 packages present ({len(present)}): {', '.join(present) or '<none>'}")

    if args.dry_run:
        print("dry run: no changes made")
        return 0

    if present:
        uninstall = run([str(python), "-m", "pip", "uninstall", "-y", *present])
        if uninstall.returncode != 0:
            print(f"error: pip uninstall failed:\n{uninstall.stderr}", file=sys.stderr)
            return 4
        print(f"uninstalled {len(present)} orphaned CUDA 13 package(s)")

    relocate = Path(__file__).with_name("relocate_venv.py")
    if relocate.exists():
        finalize = run([sys.executable, str(relocate), "--finalize", str(backend)])
        print(finalize.stdout.strip() or finalize.stderr.strip())
        if finalize.returncode != 0:
            return 5
    else:
        print(f"warning: {relocate} not found; skipped venv relocation", file=sys.stderr)

    check = run([str(python), "-c", "import torch, vllm; print(torch.__version__, vllm.__version__)"])
    print(f"final check: {check.stdout.strip() or check.stderr.strip()}")
    return 0 if check.returncode == 0 else 6


if __name__ == "__main__":
    sys.exit(main())
