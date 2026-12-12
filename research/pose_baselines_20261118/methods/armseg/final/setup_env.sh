#!/usr/bin/env bash
# Recreate the armseg environment (frozen 2026-11-18) on a fresh RunPod pytorch pod (CUDA 12.8 base image).
#
#   bash setup_env.sh [VENV]        default VENV=/workspace/pb/methods/armseg/venv
#
# Exact versions: final/requirements.lock.txt (pip freeze of the development venv on pose-c):
# Python 3.11.11, torch 2.8.0+cu128, torchvision 0.23.0+cu128, ultralytics 8.4.215, numpy 2.2.6, scipy 1.17.1,
# scikit-image 0.25.2, opencv-python 5.1.0.95. The GPU driver must support CUDA 12.8 (development pod: 595.112.07).
# The predictor needs no network access at run time (weights are local files; ultralytics settings/telemetry off).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${1:-/workspace/pb/methods/armseg/venv}"
LOCK="$HERE/requirements.lock.txt"
if [ -e "$VENV" ]; then echo "refusing: $VENV already exists (remove it first or pass another path)"; exit 1; fi

command -v uv >/dev/null 2>&1 || python3 -m pip install --quiet "uv==0.13.9"
# python 3.11.11: the system interpreter if it is exactly that version, otherwise a uv-managed one
if command -v python3.11 >/dev/null 2>&1 && [ "$(python3.11 -c 'import platform;print(platform.python_version())')" = 3.11.11 ]; then
  PY=python3.11
else
  PY=3.11.11
fi
uv venv --seed --python "$PY" "$VENV"

# everything except the two OpenCV wheels (both ship the cv2 module; the dev venv has opencv-python's on top)
grep -v -E '^(opencv-python|opencv-python-headless)==' "$LOCK" > "$VENV/req_main.txt"
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -r "$VENV/req_main.txt"
uv pip install --python "$VENV/bin/python" --no-deps "$(grep '^opencv-python-headless==' "$LOCK")"
uv pip install --python "$VENV/bin/python" --no-deps --reinstall "$(grep '^opencv-python==' "$LOCK")"

"$VENV/bin/python" - <<'PY'
import cv2, numpy, scipy, skimage, torch, torchvision, ultralytics
v = dict(torch=torch.__version__, torchvision=torchvision.__version__, ultralytics=ultralytics.__version__,
         numpy=numpy.__version__, scipy=scipy.__version__, skimage=skimage.__version__, cv2=cv2.__version__)
print(v, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available() and torch.cuda.get_device_name(0))
assert v["torch"] == "2.8.0+cu128" and v["ultralytics"] == "8.4.215" and v["cv2"].startswith("5.1.0"), v
PY
"$VENV/bin/yolo" settings sync=False >/dev/null 2>&1 || true
echo "environment ready: $VENV"
