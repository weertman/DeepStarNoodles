import sys, pickle, numpy as np, collections
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/rescore")
import hc, feats
tag = sys.argv[1]
arms = pickle.load(open(f"$CAMPAIGN/ours_hc/lenses/rescore/dumps/val_{tag}.pkl", "rb"))
cat = collections.Counter(); stops = collections.Counter(); fpstop = collections.Counter()
for r in hc.ROWS:
    A = arms[r["uid"]]; gt = [np.asarray(g, float) for g in r["arms_gt"]]
    C = feats.gt_cost(A, gt); m = feats.greedy_match(C, 8)
    tp = [i for i in range(len(A)) if m[i] >= 0]
    for i, a in enumerate(A):
        stops[a["stop_reason"]] += 1
        if m[i] >= 0: continue
        fpstop[a["stop_reason"]] += 1
        mc = C[i].min() if C.shape[1] else 99
        # duplicate of a TP?
        dup = any(feats.pair_mats([np.asarray(a["polyline"]), np.asarray(A[j]["polyline"])], np.zeros((2, 8)))[0][0, 1] < 8 for j in tp)
        if dup: cat["dup_of_tp"] += 1
        elif mc <= 8: cat["near_gt_but_taken"] += 1
        elif mc <= 12: cat["near_miss_8_12"] += 1
        elif mc <= 20: cat["miss_12_20"] += 1
        else: cat["spurious_gt>20"] += 1
print(cat, sum(cat.values())); print("stops", stops); print("fp stops", fpstop)
