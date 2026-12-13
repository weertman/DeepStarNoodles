#!/usr/bin/env bash
# Wait (no killing) until the earlier benchmark list (tmux session bench5, list_3) has finished, then run list_baseA.txt.
B=/workspace/pb/bench
while tmux has-session -t bench5 2>/dev/null || pgrep -f "bench_wrap.py" >/dev/null; do sleep 30; done
echo "== $(date -Is) earlier list finished; starting base list"
bash $B/runlist.sh $B/list_baseA.txt > $B/out/list_baseA.log 2>&1
echo "== $(date -Is) phase A done"
