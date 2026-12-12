"""Val: dense evidence at the GT tip vs at the GT mid-arm point, by outcome (published-Hydra cache, val only)."""
import json, sys, numpy as np, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc")
sys.path.insert(0, "$CAMPAIGN/ours_hc/fusion/design")
import hc
torch.set_num_threads(12)
src = open("$CAMPAIGN/ours_hc/fusion/design/comp.py").read()
ns = {}; exec(src.split("rec = []")[0], ns); matched = ns["matched"]; ours = ns["ours"]; yolo = ns["yolo"]
def arcpt(g, f):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = f * s[-1]
    return np.array([np.interp(t, s, g[:, 0]), np.interp(t, s, g[:, 1])])
def peak(m, xy, r=3):
    x, y = int(round(xy[0])), int(round(xy[1])); H, W = m.shape
    return float(m[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)].max())
rows = []
for r in hc.ROWS:
    raw = torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt")["raw"].float()
    sup, cl, tip = torch.sigmoid(raw[0]).numpy(), torch.sigmoid(raw[1]).numpy(), torch.sigmoid(raw[9]).numpy()
    gt = [np.asarray(g, float) for g in r["arms_gt"]]
    mo, my = matched(ours[r["uid"]], gt), matched(yolo[r["uid"]], gt)
    for j, g in enumerate(gt):
        rows.append(dict(tip=peak(tip, g[-1]), mid_sup=peak(sup, arcpt(g, 0.5), 1), mid_cl=peak(cl, arcpt(g, 0.5), 2),
                         a40_sup=peak(sup, arcpt(g, 0.4), 1), o=j in mo, y=j in my))
tip = np.array([a["tip"] for a in rows]); ms = np.array([a["mid_sup"] for a in rows]); mc = np.array([a["mid_cl"] for a in rows])
o = np.array([a["o"] for a in rows]); y = np.array([a["y"] for a in rows])
print("arms", len(rows))
for lo, hi in [(0, .1), (.1, .2), (.2, .5), (.5, 1.01)]:
    s = (tip >= lo) & (tip < hi)
    print(f"tip heat [{lo},{hi}): n {s.sum():4d} | R ours {o[s].mean():.3f} R yolo {y[s].mean():.3f} | mid support>0.5 {np.mean(ms[s] > .5):.3f} mid centreline>0.3 {np.mean(mc[s] > .3):.3f}")
miss = ~o & ~y
print(f"missed by both: n {miss.sum()} | tip heat<0.1 {np.mean(tip[miss] < .1):.3f} | of those mid support>0.5 {np.mean(ms[miss & (tip < .1)] > .5):.3f}")
s = ~o & y
print(f"yolo-only: n {s.sum()} | tip heat<0.2 {np.mean(tip[s] < .2):.3f} | mid support>0.5 {np.mean(ms[s] > .5):.3f}")
json.dump(dict(n=len(rows)), open("seedcov.json", "w"))
