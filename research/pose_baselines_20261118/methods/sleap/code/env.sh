# source this on the pod: venv + locally extracted libEGL/libGL (skia needs them; system untouched)
M=/workspace/pb/methods/sleap
source $M/venv/bin/activate
export LD_LIBRARY_PATH=$M/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1
