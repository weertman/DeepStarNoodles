#!/bin/sh
# usage: run_apply_theta.sh LOG model theta1 theta2 ...
LOG=$1; M=$2; shift 2
for t in "$@"; do $PY apply.py --model $M --theta $t 2>&1 | grep -v -i warn | tail -1 >> $LOG; done
echo DONE >> $LOG
