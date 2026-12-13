"""Stage-2 readout: val monitor (no NMS, approximate scorer) vs epoch for every 80-epoch run and the E25 control,
plus the train/val gap where measured. Writes ../curves.png."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S2 = Path(__file__).resolve().parents[1]
runs = [("E25 control", S2.parent / "stage1/runs/r3d_long_ep80"), ("(a) strong aug", S2 / "runs/s2a_strongaug"),
        ("(b) 768 input", S2 / "runs/s2b_in768"), ("(c) COCO trunk init", S2 / "runs/s2c_cocoinit"),
        ("(d) stride-2 heads", S2 / "runs/s2d_s2heads"), ("(e) Hydra distillation", S2 / "runs/s2e_distill"),
        ("(a)+(e)", S2 / "runs/s2f_strong_distill")]
cols = ["#222222", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for (name, d), c in zip(runs, cols):
    f = d / "monitor.json"
    if not f.exists():
        continue
    m = json.loads(f.read_text())
    ep = [r["epoch"] for r in m]
    ls = "--" if name.startswith("E25") else "-"
    ax[0].plot(ep, [r["f1_8"] for r in m], ls, color=c, marker="o", ms=3, label=name)
    ax[1].plot(ep, [r["f1_4"] for r in m], ls, color=c, marker="o", ms=3, label=name)
for a, t in zip(ax, ("F1 at 8 px", "F1 at 4 px (best tau)")):
    a.set_xlabel("epoch"); a.set_title(t); a.grid(alpha=0.3)
ax[0].set_ylabel("val monitor (no NMS)"); ax[0].set_ylim(0.67, 0.80); ax[1].set_ylim(0.49, 0.64)
ax[1].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(S2 / "curves.png", dpi=110)
print("ok")
