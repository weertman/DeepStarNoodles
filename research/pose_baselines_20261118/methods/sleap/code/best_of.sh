#!/usr/bin/env bash
# best_of.sh <sweep jsonl>... : best row (by F1) of each sweep
for f in "$@"; do [ -s $f ] && python3 -c "
import json;r=[json.loads(l) for l in open('$f')];x=max(r,key=lambda x:x['f1']);print('$f'.split('/')[-1],{k:x.get(k) for k in ('min_score','dedup_px','min_nodes','precision','recall','f1','group_macro_f1')})"; done
