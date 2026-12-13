#!/usr/bin/env bash
# Recreate the exact SLEAP (sleap-nn 0.3.5) inference environment on a fresh RunPod pytorch pod.
#
#   bash /workspace/pb/methods/sleap/final/setup_env.sh            # -> /workspace/pb/methods/sleap/venv
#   VENV=/x/venv SYSLIB=/x/syslib ENV_SH=/x/env.sh bash setup_env.sh   # elsewhere (how it was tested on pose-b)
#
# Needs: this final/ folder at /workspace/pb/methods/sleap/final (predictor.py, config.json, requirements.txt,
# syslib_debs/, weights/) and internet access (PyPI; uv fetches CPython 3.11.11 if the image lacks it).
# Nothing outside /workspace/pb/methods/sleap is changed except `pip install uv` into the system python when uv
# is missing (the brief allows it) and the uv download cache in ~/.cache/uv.
#
# Pins: every package of the original venv (requirements.txt = `uv pip freeze` of
# /workspace/pb/methods/sleap/venv on pose-b, 2026-11-19), incl. torch 2.15.0 (PyPI build, CUDA 13.2,
# torch.version.cuda == "13.2"). torch 2.15.0 exists only as a CUDA 13.2 build, which needs an NVIDIA driver that
# supports CUDA >= 13.0 (>= 580). The CUDA 12.8 base image does not matter (the wheel brings its own CUDA
# libraries); the host driver does. pose-a/b/c run driver 595.112.07 (CUDA 13.2). If the driver is older the
# script stops, unless ALLOW_CU128_FALLBACK=1, which installs torch 2.11.0+cu128 / torchvision 0.26.0+cu128
# instead (NOT the validated versions; say so next to any number measured with it).
#
# skia-python (imported by sleap-io) needs libEGL/libGL. They are not installed system-wide: the five Ubuntu
# 22.04 debs shipped in syslib_debs/ are unpacked into $M/syslib/root and put on LD_LIBRARY_PATH by
# $ENV_SH (default $M/final/env.sh), which this script writes. Source it before running the predictor.
set -euo pipefail
M=/workspace/pb/methods/sleap
F=$M/final
VENV=${VENV:-$M/venv}
SYSLIB=${SYSLIB:-$M/syslib/root}
ENV_SH=${ENV_SH:-$F/env.sh}
PY_VERSION=3.11.11
UV_VERSION=0.13.9

# 1. driver check (torch 2.15.0+cu132)
FALLBACK=0
if command -v nvidia-smi >/dev/null; then
  CUDA_DRV=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}')
  echo "driver CUDA version: ${CUDA_DRV:-unknown}"
  if [ -n "${CUDA_DRV:-}" ] && [ "${CUDA_DRV%%.*}" -lt 13 ]; then
    if [ "${ALLOW_CU128_FALLBACK:-0}" = 1 ]; then FALLBACK=1; echo "WARNING: driver < CUDA 13, installing the cu128 fallback (not the validated torch)";
    else echo "ERROR: torch 2.15.0+cu132 needs a driver with CUDA >= 13.0 (found $CUDA_DRV). Set ALLOW_CU128_FALLBACK=1 to install torch 2.11.0+cu128."; exit 1; fi
  fi
fi

# 2. uv
if ! command -v uv >/dev/null; then python3 -m pip install -q "uv==$UV_VERSION"; fi
uv --version

# 3. venv with the exact python
if [ -e "$VENV" ]; then echo "$VENV exists; remove it first to rebuild"; exit 1; fi
uv venv --python "$PY_VERSION" "$VENV"

# 4. packages, exact versions (no resolution: --no-deps on the full frozen list)
REQ=$F/requirements.txt
if [ "$FALLBACK" = 1 ]; then
  grep -vE '^(torch|torchvision|triton|nvidia-|cuda-)' "$REQ" > /tmp/sleap_req_nocuda.txt
  uv pip install --python "$VENV/bin/python" --no-deps -r /tmp/sleap_req_nocuda.txt
  uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.11.0+cu128 torchvision==0.26.0+cu128
else
  uv pip install --python "$VENV/bin/python" --no-deps -r "$REQ"
fi

# 5. libEGL/libGL for skia, unpacked locally (no apt, no system change)
mkdir -p "$SYSLIB"
for d in "$F"/syslib_debs/*.deb; do dpkg -x "$d" "$SYSLIB"; done

# 6. env.sh to source before running
cat > "$ENV_SH" <<ENV
# source before running the frozen SLEAP predictor (written by setup_env.sh)
source $VENV/bin/activate
export LD_LIBRARY_PATH=$SYSLIB/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1
ENV

# 7. smoke test: imports, CUDA, and the frozen predictor on one blank crop
source "$ENV_SH"
python - <<'PY'
import json, sys, importlib.util, numpy as np, torch
import sleap_nn, sleap_io
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
      "sleap-nn", sleap_nn.__version__, "sleap-io", sleap_io.__version__, "gpu",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
F = "/workspace/pb/methods/sleap/final"
spec = importlib.util.spec_from_file_location("p", f"{F}/predictor.py"); m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P = m.Predictor("cuda" if torch.cuda.is_available() else "cpu", **json.load(open(f"{F}/config.json")))
print("smoke test ok:", [len(a) for a in P.predict([np.zeros((512, 512, 3), np.uint8)])], "arms on a blank crop")
PY
echo "done: source $ENV_SH, then cd /workspace/pb && python harness/run_predictor.py --predictor $F/predictor.py --config $F/config.json ..."
