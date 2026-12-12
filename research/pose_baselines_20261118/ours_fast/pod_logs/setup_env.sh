#!/usr/bin/env bash
# venv for deepstarnoodles-inference 0.5.0.dev14 (git archive of commit 8885ead) with the package's pins:
# torch 2.8.0 / torchvision 0.23.0 (cu128, README "Install"), then constraints-cuda128.txt + requirements-runtime.txt.
set -euo pipefail
D=/workspace/pb/bench/ours_fast
export UV_LINK_MODE=hardlink UV_CACHE_DIR=$D/uvcache
cd $D
uv venv --python /usr/bin/python3.11 venv
uv pip install --python venv/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python venv/bin/python -c pkg/constraints-cuda128.txt -r pkg/requirements-runtime.txt
uv pip install --python venv/bin/python -c pkg/constraints-cuda128.txt -c pkg/requirements-runtime.txt ./pkg
venv/bin/python -c "import torch, importlib.metadata as m; assert torch.__version__.startswith('2.8.0+cu128'), torch.__version__; print(torch.__version__, m.version('deepstarnoodles-inference'), m.version('triton'))"
uv pip freeze --python venv/bin/python > venv_freeze.txt
