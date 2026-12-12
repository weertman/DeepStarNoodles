import json, sys, numpy as np
sys.path.insert(0, sys.argv[1] + "/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open(sys.argv[1] + "/data/val.jsonl")]
pred = json.load(open(sys.argv[2]))
recs = []; crop = []
for r in rows:
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]] if len(d) >= 2]
    m = match_arms(dec, gt, 8.0)
    mg = {j for _, j, _ in m["matches"]}
    L = [np.linalg.norm(np.diff(g, axis=0), axis=1).sum() for g in gt]
    med = np.median(L)
    for j, l in enumerate(L):
        recs.append((l, l / med, j in mg, med))
    crop.append((r["source_family"], len(gt), m["tp"], m["fp"], m["fn"], med, r["orig_size"][0]))
R = np.array([(a, b, c, d) for a, b, c, d in recs], float)
print("recall by GT arm length (px):")
for lo, hi in [(0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 999)]:
    s = (R[:, 0] >= lo) & (R[:, 0] < hi); print(f"  {lo}-{hi}: n {s.sum()} rec {R[s, 2].mean():.3f}")
print("recall by arm length / crop median:")
for lo, hi in [(0, .5), (.5, .8), (.8, 1.2), (1.2, 9)]:
    s = (R[:, 1] >= lo) & (R[:, 1] < hi); print(f"  {lo}-{hi}: n {s.sum()} rec {R[s, 2].mean():.3f}")
print("recall by crop median arm length:")
for lo, hi in [(0, 50), (50, 80), (80, 120), (120, 180), (180, 999)]:
    s = (R[:, 3] >= lo) & (R[:, 3] < hi); print(f"  {lo}-{hi}: n {s.sum()} rec {R[s, 2].mean():.3f}")
from collections import defaultdict
d = defaultdict(lambda: np.zeros(4))
for fam, n, tp, fp, fn, med, osz in crop:
    d[fam] += [1, tp, fp, fn]
for k, (c, tp, fp, fn) in d.items():
    print(k, int(c), "P %.3f R %.3f F1 %.3f" % (tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)))
