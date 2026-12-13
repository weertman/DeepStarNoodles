#!/usr/bin/env bash
# Recreate the DeepLabCut baseline environment (frozen 2026-11-19) on a fresh RunPod pytorch pod (CUDA 12.8 base image).
#
#   bash setup_env.sh [VENV]        default VENV=/workspace/pb/methods/dlc/venv
#
# Exact versions: final/requirements.lock.txt (freeze of the development venv on pose-c, 100 packages):
# Python 3.11.11, deeplabcut 3.0.2 (PyTorch engine), torch 2.7.1+cu128, torchvision 0.22.1+cu128, timm 1.0.31,
# numpy 2.4.6, scipy 1.17.1, albumentations 1.4.3, opencv-python-headless 5.1.0.95, tables 3.11.1.
# The GPU driver must support CUDA 12.8 (development pod: A40, driver 595.112.07).
# The predictor needs no network access at run time (weights are local files in final/weights/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${1:-/workspace/pb/methods/dlc/venv}"
LOCK="$HERE/requirements.lock.txt"
if [ -e "$VENV" ]; then echo "refusing: $VENV already exists (remove it first or pass another path)"; exit 1; fi

command -v uv >/dev/null 2>&1 || python3 -m pip install --quiet "uv==0.13.9"
# python 3.11.11: the system interpreter if it is exactly that version, otherwise a uv-managed one
if command -v python3.11 >/dev/null 2>&1 && [ "$(python3.11 -c 'import platform;print(platform.python_version())')" = 3.11.11 ]; then
  PY=python3.11
else
  PY=3.11.11
fi
uv venv --python "$PY" "$VENV"

# --no-deps: install exactly the locked set (deeplabcut 3.0.2's own metadata would otherwise pull other versions)
uv pip install --python "$VENV/bin/python" --no-deps --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -r "$LOCK"

"$VENV/bin/python" - <<'PY'
import cv2, numpy, scipy, timm, torch, torchvision, deeplabcut
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner  # noqa: F401
v = dict(deeplabcut=deeplabcut.__version__, torch=torch.__version__, torchvision=torchvision.__version__,
         timm=timm.__version__, numpy=numpy.__version__, scipy=scipy.__version__, cv2=cv2.__version__)
print(v, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available() and torch.cuda.get_device_name(0))
assert v["deeplabcut"] == "3.0.2" and v["torch"] == "2.7.1+cu128" and v["timm"] == "1.0.31", v
PY
echo "environment ready: $VENV"
