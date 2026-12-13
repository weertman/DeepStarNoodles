#!/usr/bin/env bash
# Recreate the Keypoint R-CNN baseline environment on a fresh RunPod pytorch pod (CUDA 12.8 base image).
#   bash /workspace/pb/methods/keypoint_rcnn/final/setup_env.sh
# Creates /workspace/pb/methods/keypoint_rcnn/venv (CPython 3.11, uv) with the exact versions used for training,
# val scoring and timing on pose-a (pip wheels bundle CUDA 12.8 runtime libraries; needs an NVIDIA driver >= 570).
# The system python is not touched. Weights are expected at final/weights/s_e10e12e13.pt (see README.md).
set -euo pipefail
MK=/workspace/pb/methods/keypoint_rcnn
VENV=${VENV:-$MK/venv}   # override only to test this script into a scratch folder
PY=${PYTHON:-python3.11}

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --quiet "uv==0.13.9" || pip install --quiet "uv==0.13.9"
fi
if ! command -v "$PY" >/dev/null 2>&1; then
  uv python install 3.11.11
  PY=3.11.11
fi
[ -x "$VENV/bin/python" ] || uv venv --python "$PY" "$VENV"

uv pip install --python "$VENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" "triton==3.3.1" \
  "nvidia-cublas-cu12==12.8.3.14" "nvidia-cuda-cupti-cu12==12.8.57" "nvidia-cuda-nvrtc-cu12==12.8.61" \
  "nvidia-cuda-runtime-cu12==12.8.57" "nvidia-cudnn-cu12==9.7.1.26" "nvidia-cufft-cu12==11.3.3.41" \
  "nvidia-cufile-cu12==1.13.0.11" "nvidia-curand-cu12==10.3.9.55" "nvidia-cusolver-cu12==11.7.2.55" \
  "nvidia-cusparse-cu12==12.5.7.53" "nvidia-cusparselt-cu12==0.6.3" "nvidia-nccl-cu12==2.26.2" \
  "nvidia-nvjitlink-cu12==12.8.61" "nvidia-nvtx-cu12==12.8.55" \
  "numpy==2.1.3" "opencv-python-headless==4.10.0.84" "pillow==11.0.0" "scipy==1.14.1" \
  "filelock==4.2.4" "fsspec==2026.9.0" "jinja2==3.1.6" "markupsafe==3.0.3" "mpmath==1.3.0" \
  "networkx==3.6.1" "setuptools==78.1.0" "sympy==1.14.0" "typing-extensions==4.16.0"

"$VENV/bin/python" - <<'PY'
import torch, torchvision, cv2, numpy, scipy, PIL
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchvision", torchvision.__version__,
      "cv2", cv2.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__, "pillow", PIL.__version__)
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
echo "venv ready: $VENV"
