"""Per assembly: keypoints (score >= thr), and purity = share of its keypoints whose nearest GT arm is the majority arm;
also whether the bodypart order runs base->tip along that arm (index of nearest GT point increasing)."""
import json, pickle, sys, numpy as np
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb")); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
nk, pur, mono = [], [], []
for r, q in zip(rows[:150], raw[:150]):
    gts = [np.asarray(g) for g in r["arms_gt"]]
    G = np.concatenate(gts); lab = np.concatenate([np.full(len(g), i) for i, g in enumerate(gts)])
    pos = np.concatenate([np.arange(len(g)) for g in gts])
    for ind in q:
        ok = (ind[:, 2] >= thr) & (ind[:, 0] >= 0)
        if ok.sum() < 2: continue
        P = ind[ok, :2]; j = np.linalg.norm(P[:, None] - G[None], axis=2).argmin(1)
        l = lab[j]; maj = np.bincount(l).argmax()
        nk.append(ok.sum()); pur.append(np.mean(l == maj))
        pp = pos[j][l == maj]
        if len(pp) >= 3: mono.append(np.mean(np.diff(pp) > 0))
print("assemblies/crop", len(nk) / 150, "mean kpts", np.mean(nk), "purity", np.mean(pur), "frac pure", np.mean(np.array(pur) == 1), "monotone base->tip", np.mean(mono))
