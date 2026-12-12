#!/bin/bash
# Harness runs of the combination with the two cheap byte_hyst fixes (and the unchanged base for reproduction).
L=$CAMPAIGN/ours_hc/temporal/verify_combo/cheap_fixes
PY=$PY
cd $L
run() { $PY run_local.py --module $L/combo_fix.py --name $1 --internals --nproc 24 --kwargs "$2" > logs/$1.log 2>&1; tail -1 logs/$1.log; }
run base '{}'
run lo20 '{"tau_lo": 0.20}'
run emit31 '{"emit_hi": 0.31}'
run lo20_emit31 '{"tau_lo": 0.20, "emit_hi": 0.31}'
run lo15_emit31 '{"tau_lo": 0.15, "emit_hi": 0.31}'
run lo25_emit31 '{"tau_lo": 0.25, "emit_hi": 0.31}'
run lo20_emit35 '{"tau_lo": 0.20, "emit_hi": 0.35}'
echo ALLDONE
