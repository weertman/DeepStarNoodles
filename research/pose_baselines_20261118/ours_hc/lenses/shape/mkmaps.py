"""Compact per-split map cache for post-processing: sigmoid support, sigmoid centreline, tanh dx, tanh dy (float16)."""
import sys, numpy as np, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
split = sys.argv[1]
uids = [r["uid"] for r in hc.rows(split)]
M = np.zeros((len(uids), 4, 512, 512), np.float16)
for k, u in enumerate(uids):
    raw = torch.load(hc.SPLITS[split][1] / f"{u}.pt")["raw"][:4].float()
    M[k, 0:2] = torch.sigmoid(raw[0:2]).numpy(); M[k, 2:4] = torch.tanh(raw[2:4]).numpy()
np.save(f"$SCRATCH/maps_{split}.npy", M)
open(f"$SCRATCH/maps_{split}.uids", "w").write("\n".join(uids))
