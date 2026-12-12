#!/usr/bin/env bash
# readout helper: rd.sh <name> <python args...>  (venv + syslibs as in verify_val.sh)
M=/workspace/pb/methods/sleap; R=$M/final/readout
source $M/venv/bin/activate
export LD_LIBRARY_PATH=$M/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /workspace/pb; n=$1; shift
python "$@" > $R/$n.out 2> $R/$n.err; echo "exit $?" >> $R/$n.out
