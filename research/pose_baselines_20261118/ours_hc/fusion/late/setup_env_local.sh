#!/usr/bin/env bash
# Recreate the exact yolo_pose environment on a fresh RunPod pytorch pod (CUDA 12.8 base image, Ubuntu 22.04).
#   bash setup_env.sh                  -> /workspace/pb/methods/yolo_pose/venv
#   VENV=/some/other/venv bash setup_env.sh
# Pinned: python 3.11, torch 2.15.0 (+cu132 wheel from PyPI, bundles its own CUDA 13.2 runtime), torchvision 0.29.2,
# ultralytics 8.4.215, numpy 2.4.6, opencv-python 5.1.0.95 and every other package below (pip freeze of the venv
# the baseline was developed and verified in on pose-a).
# Host requirement: torch 2.15.0 is published only with CUDA 13.2 (and CPU) builds, so the HOST NVIDIA driver must
# support CUDA 13 (driver >= 580; pose-a has 595.112.07). The container's CUDA 12.8 toolkit is not used.
set -euo pipefail
VENV="${VENV:-$CAMPAIGN/ours_hc/fusion/late/yolo_venv}"
HERE="$CAMPAIGN/methods/yolo_pose/final"

drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
echo "host NVIDIA driver: ${drv:-none}"
if [ -z "$drv" ] || [ "${drv%%.*}" -lt 580 ]; then
  echo "ERROR: torch 2.15.0+cu132 needs an NVIDIA driver >= 580 (CUDA 13); this host has '${drv:-none}'." >&2
  echo "       Use a pod whose host driver is >= 580 to time the exact environment." >&2
  exit 1
fi

if [ -e "$VENV" ]; then echo "ERROR: $VENV exists; remove it or set VENV=..." >&2; exit 1; fi
PY=$(command -v python3.11 || true)
if [ -n "$PY" ]; then
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q uv==0.13.9
  UV="$VENV/bin/uv"
else  # no system python 3.11: let uv fetch it
  python3 -m pip install -q --user uv==0.13.9
  UV="$HOME/.local/bin/uv"
  "$UV" venv --python 3.11 "$VENV"
fi

LOCK="$(mktemp)"
cat > "$LOCK" <<'REQ'
anyio==4.16.0
certifi==2026.10.23
charset-normalizer==3.5.2
contourpy==1.3.3
cuda-bindings==13.5.0
cuda-pathfinder==1.9.0
cuda-toolkit==13.2.2
cycler==0.12.1
filelock==4.2.12
fonttools==4.68.0
fsspec==2026.9.0
h11==0.16.0
httpcore==1.0.9
httpx==0.28.1
idna==3.20
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.4
matplotlib==3.11.2
mpmath==1.3.0
networkx==3.6.1
numpy==2.4.6
nvidia-cublas==13.4.1.3
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-cupti==13.2.86
nvidia-cuda-nvrtc==13.2.86
nvidia-cuda-runtime==13.2.86
nvidia-cudnn-cu13==9.26.0.51
nvidia-cufft==12.2.0.57
nvidia-cufile==1.17.1.22
nvidia-cusolver==12.2.0.11
nvidia-cusparse==12.7.10.12
nvidia-cusparselt-cu13==0.8.1
nvidia-ml-py==13.615.71
nvidia-nccl-cu13==2.30.7
nvidia-nvjitlink==13.5.37
nvidia-nvshmem-cu13==3.7.2
nvidia-nvtx==13.2.86
opencv-python==5.1.0.95
packaging==26.3
pillow==13.0.0
polars==2.1.0
polars-runtime-32==2.1.0
psutil==7.2.2
pyparsing==3.3.3
python-dateutil==4.0.0
requests==2.34.2
scipy==1.17.1
sympy==1.14.0
torch==2.15.0
torchvision==0.29.2
triton==3.9.0
typing_extensions==4.16.0
tzdata==2026.6
ultralytics==8.4.215
ultralytics-platform==0.1.111
ultralytics-thop==2.2.5
urllib3==2.8.0
uv==0.13.9
REQ
"$UV" pip install --python "$VENV/bin/python" --index-url https://pypi.org/simple -r "$LOCK"
rm -f "$LOCK"

"$VENV/bin/python" - <<'PY'
import sys, numpy, cv2, torch, torchvision, ultralytics
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| torchvision", torchvision.__version__, "| ultralytics", ultralytics.__version__,
      "| numpy", numpy.__version__, "| opencv", cv2.__version__)
assert torch.__version__ == "2.15.0+cu132" and ultralytics.__version__ == "8.4.215", "version mismatch"
assert torch.cuda.is_available(), "CUDA not available"
print("GPU:", torch.cuda.get_device_name(0))
PY
W="$HERE/weights/best.pt"
if [ -f "$W" ]; then
  "$VENV/bin/python" - "$HERE" <<'PY'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from predictor import Predictor
p = Predictor("cuda", weights=sys.argv[1] + "/weights/best.pt")
print("predictor smoke test OK:", len(p.predict([np.full((512, 512, 3), 128, np.uint8)])[0]), "arms on a grey crop")
PY
fi
echo "environment ready: $VENV"
