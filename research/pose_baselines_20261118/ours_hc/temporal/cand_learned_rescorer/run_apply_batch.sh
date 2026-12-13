#!/bin/sh
# usage: run_apply_batch.sh LOG model1 model2 ...  (sequential apply.py + harness evaluate)
LOG=$1; shift
for m in "$@"; do $PY apply.py --model $m 2>&1 | grep -v -i warn | tail -1 >> $LOG; done
echo DONE >> $LOG
