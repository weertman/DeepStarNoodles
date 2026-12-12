#!/bin/bash
# Extra configs added after the first batch showed emit_hi=0.31 re-introduces count flicker.
L=$CAMPAIGN/ours_hc/temporal/verify_combo/cheap_fixes
PY=$PY
cd $L
run() { $PY run_local.py --module $L/combo_fix.py --name $1 --internals --nproc 16 --kwargs "$2" > logs/$1.log 2>&1; tail -1 logs/$1.log; }
run emit40 '{"emit_hi": 0.40}'
run lo20_emit40 '{"tau_lo": 0.20, "emit_hi": 0.40}'
echo MOREDONE
