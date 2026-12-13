"""Per-crop error table for a prediction file: python ana_crops.py preds.json [max_arms]"""
import json, sys
sys.path.insert(0, '/workspace/pb/core_snapshot')
import numpy as np
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open('/workspace/pb/data/val.jsonl')]
pred = json.load(open(sys.argv[1])); mx = int(sys.argv[2]) if len(sys.argv) > 2 else 99
out = []
for r in rows:
    gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
    if len(gt) > mx: continue
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r['uid']]]
    m = match_arms([d for d in dec if len(d) >= 2], gt, 8.0)
    L = np.median([np.linalg.norm(np.diff(g, axis=0), axis=1).sum() for g in gt])
    out.append((m['fp'] + m['fn'], r['uid'], r['source_family'], r['split_group_id'], len(gt), m['tp'], m['fp'], m['fn'], round(float(L)), len(r.get('ignore') or [])))
out.sort(reverse=True)
tot = np.array([o[5:8] for o in out]).sum(0); print('crops', len(out), 'tp fp fn', tot)
for o in out[:30]: print(*o[1:])
from collections import Counter
c = Counter(); e = Counter()
for o in out: c[o[2]] += 1; e[o[2]] += o[0]
print({k: (c[k], e[k]) for k in c})
