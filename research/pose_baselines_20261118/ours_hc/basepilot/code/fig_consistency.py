"""Figure: (a) ring2 base moves on train; (b) Hydra base-peak offset along the arm, human vs ring2 (changed train crops);
(c) human base residual about the crop's own ring vs model-consensus base error on val (scale comparison)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from geom import B, crop_geometry
H = [json.loads(l) for l in open(B / "data/train.jsonl")]; R = [json.loads(l) for l in open("../labels/train_ring2.jsonl")]
changed = [i for i, (h, r) in enumerate(zip(H, R)) if h["arms_raw"] != r["arms_raw"]]
mv = np.concatenate([[np.linalg.norm(np.array(a[0]) - np.array(b[0])) for a, b in zip(H[i]["arms_raw"], R[i]["arms_raw"])] for i in changed])
zh = np.load("../results/hydra_profile_train_human.npz"); zr = np.load("../results/hydra_profile_train_ring2.npz")
m = np.isin(zh["crop"], changed)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(mv, bins=np.arange(0, 12.25, 0.25), color="0.3"); ax[0].set_xlabel("base move (px)"); ax[0].set_ylabel("arms")
ax[0].set_title("ring2 moves (train, changed crops)")
bins = np.arange(-12, 12.25, 0.5)
ax[1].hist(zh["s_peak"][m], bins=bins, histtype="step", color="tab:red", label="human base")
ax[1].hist(zr["s_peak"][m], bins=bins, histtype="step", color="tab:blue", label="ring2 base")
ax[1].set_xlabel("Hydra base-heat peak, along arm (px; <0 inward)"); ax[1].legend(frameon=False); ax[1].set_title("image check (train)")
dec = json.load(open("../results/val_base_decomp.json"))
vals = [("human: residual about\nown ring (train, MAD)", 1.4826 * 0.85), ("model vs human\nwithin crop (val sd)", dec["along_axis"]["within_crop_sd"]),
        ("model vs human\nbetween crops (val sd)", dec["along_axis"]["between_crop_sd"])]
ax[2].bar(range(3), [v for _, v in vals], color="0.3"); ax[2].set_xticks(range(3)); ax[2].set_xticklabels([k for k, _ in vals], fontsize=7)
ax[2].set_ylabel("px (along arm)"); ax[2].set_title("where base scatter lives")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("../figs/consistency.png", dpi=110)
