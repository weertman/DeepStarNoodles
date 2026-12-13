"""Build per-arm feature tables + labels for a dump. usage: build.py SPLIT TAG
Saves tables/<split>_<tag>.pkl with X, names, crop index, labels (match8 on full set, match4, min gt cost),
plus per-crop pair matrices."""
import sys, pickle, time, numpy as np, torch
D = "$CAMPAIGN/ours_hc"
sys.path.insert(0, D); sys.path.insert(0, D + "/lenses/rescore")
import hc, feats
torch.set_num_threads(8)
split, tag = sys.argv[1], sys.argv[2]; FAST = len(sys.argv) > 3 and sys.argv[3] == "fast"
arms = pickle.load(open(f"{D}/lenses/rescore/dumps/{split}_{tag}.pkl", "rb"))
rows = hc.rows(split)
out = []
t_feat = 0.0
for r in rows:
    raw = torch.load(f"{hc.SPLITS[split][1]}/{r['uid']}.pt")["raw"]
    A = arms[r["uid"]]; gt = [np.asarray(g, float) for g in r["arms_gt"]]
    t = time.time(); X, P = (feats.arm_features_fast(A, raw.numpy()) if FAST else feats.arm_features(A, raw)); t_feat += time.time() - t
    C = feats.gt_cost(A, gt)
    out.append(dict(uid=r["uid"], group=r["split_group_id"], X=X, C=C, ngt=len(gt), P={k: v for k, v in P.items() if k != "rs"}))
pickle.dump(dict(names=feats.FAST_NAMES if FAST else feats.FEAT_NAMES, crops=out), open(f"{D}/lenses/rescore/tables/{split}_{tag}{'_fast' if FAST else ''}.pkl", "wb"))
print(split, tag, "crops", len(out), "arms", sum(len(c["X"]) for c in out), "feat ms/crop", round(1000 * t_feat / len(out), 2))
