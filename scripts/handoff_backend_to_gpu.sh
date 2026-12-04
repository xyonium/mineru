#!/usr/bin/env bash
# Runs on dockerno1: waits for the download-only pull to finish, ships the verified
# layers to the GPU host over the LAN, then extracts them into the localai_backends
# Docker volume and restarts LocalAI there.
set -uo pipefail

LOG=/var/tmp/mineru-dl.log
WORK=/var/tmp/mineru-pull
GPU=eli@gpu
REMOTE_WORK=/var/tmp/mineru-pull2

echo "[handoff] waiting for download to finish (log: $LOG)"
for _ in $(seq 1 240); do
  if grep -q "download-only: layers verified" "$LOG" 2>/dev/null; then
    echo "[handoff] download finished"
    break
  fi
  if ! pgrep -f "install_fast_dn.py" >/dev/null 2>&1; then
    if grep -q "download-only: layers verified" "$LOG" 2>/dev/null; then
      echo "[handoff] download finished"
      break
    fi
    echo "[handoff] ERROR: downloader exited without verifying layers" >&2
    tail -n 20 "$LOG" >&2
    exit 1
  fi
  sleep 15
done

LAYERS=$(ls "$WORK"/sha256_* 2>/dev/null | grep -v '\.chunks$' | grep -v '\.part$')
if [ -z "$LAYERS" ]; then
  echo "[handoff] ERROR: no verified layers found in $WORK" >&2
  exit 1
fi
echo "[handoff] shipping $(echo "$LAYERS" | wc -l) layers to $GPU:$REMOTE_WORK"
ssh -o BatchMode=yes "$GPU" "mkdir -p $REMOTE_WORK"
rsync -a --info=progress2 $LAYERS "$GPU:$REMOTE_WORK/" || exit 1

echo "[handoff] extracting on $GPU"
ssh -o BatchMode=yes "$GPU" "
  docker run --rm \
    -v $REMOTE_WORK:/src:ro \
    -v localai_backends:/backends \
    -v /tmp/extract_layers.py:/extract.py:ro \
    -e TARGET_NAME=vllm-mineru \
    -e IMAGE_URI=ghcr.io/xyonium/mineru-localai-backend:cuda12 \
    -e CONFIG_DIGEST=\$(python3 - <<'PY'
import json, urllib.request
with urllib.request.urlopen('https://ghcr.io/token?scope=repository:xyonium/mineru-localai-backend:pull', timeout=30) as r:
    t = json.loads(r.read())['token']
acc = 'application/vnd.oci.image.manifest.v1+json,application/vnd.oci.image.index.v1+json'
req = urllib.request.Request('https://ghcr.io/v2/xyonium/mineru-localai-backend/manifests/cuda12',
                             headers={'Authorization': 'Bearer ' + t, 'Accept': acc})
m = json.loads(urllib.request.urlopen(req, timeout=60).read())
print(m['config']['digest'])
PY
) \
    python:3.12-slim python3 /extract.py \$(ls $REMOTE_WORK/sha256_* | sort | tr '\n' ' ')
  docker restart localai-api-1
"
echo "[handoff] done"
