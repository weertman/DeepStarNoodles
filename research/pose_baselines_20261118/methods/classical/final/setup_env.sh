#!/usr/bin/env bash
# Recreate the classical baseline's environment on a fresh RunPod pytorch pod (CUDA 12.8 base image).
# CPU only: no torch, no CUDA. Python 3.12.3 (the development venv's interpreter) is fetched by uv as a managed
# build, so the pod's system python (3.11 on the RunPod image; the scorer uses it) is not touched.
#
#   bash /workspace/pb/methods/classical/final/setup_env.sh
#   cd /workspace/pb && methods/classical/venv/bin/python harness/run_predictor.py \
#       --predictor methods/classical/final/predictor.py --config methods/classical/final/config.json \
#       --labels data/val.jsonl --out /tmp/classical_val.json --device cpu --batch 16
set -euo pipefail
D=/workspace/pb/methods/classical
UV_VERSION=0.13.9
PY_VERSION=3.12.3

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install "uv==${UV_VERSION}"
fi
uv python install "${PY_VERSION}"
uv venv --clear --python "${PY_VERSION}" "${D}/venv"
uv pip install --python "${D}/venv/bin/python" -r "${D}/final/requirements.txt"

"${D}/venv/bin/python" - <<'PY'
import sys, numpy, scipy, sklearn, skimage, cv2, PIL, threadpoolctl
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| scipy", scipy.__version__,
      "| scikit-learn", sklearn.__version__, "| scikit-image", skimage.__version__, "| opencv", cv2.__version__,
      "| pillow", PIL.__version__, "| threadpoolctl", threadpoolctl.__version__)
assert sys.version.split()[0] == "3.12.3" and sklearn.__version__ == "1.9.1"  # the pickled models need sklearn 1.9.1
PY
