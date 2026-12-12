#!/usr/bin/env python3
"""best_by.py <sweep.jsonl> [key...]: best row (F1) per value combination of the given keys."""
import json, sys
r = [json.loads(l) for l in open(sys.argv[1])]; keys = sys.argv[2:]
groups = {}
for x in r:
    groups.setdefault(tuple(x.get(k) for k in keys), []).append(x)
for g, xs in sorted(groups.items(), key=lambda kv: str(kv[0])):
    b = max(xs, key=lambda x: x["f1"])
    print(sys.argv[1].split("/")[-1], dict(zip(keys, g)), {k: b.get(k) for k in ("min_score", "dedup_px", "precision", "recall", "f1", "group_macro_f1")})
