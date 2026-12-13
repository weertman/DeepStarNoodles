exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
from collections import Counter
ROWS = {r["uid"]: r for r in hc.rows("val")}
cat = Counter(); fp = Counter()
for u, arms in CAND.items():
    sel = [a for a in arms if a["p"] >= 0.85]
    kept = nms_pair(dedup_ordered(sel, lambda a: a["p4"]), lambda a: a["p4"], 0.5)
    gt = [np.asarray(g, float) for g in ROWS[u]["arms_gt"]]
    if not gt: fp["no_gt"] += len(kept); continue
    Ck = np.array([[0.5*sum(onesided(a["_rs"], g)[:2]) for g in gt] for a in kept]) if kept else np.zeros((0, len(gt)))
    Ca = np.array([[0.5*sum(onesided(a["_rs"], g)[:2]) for g in gt] for a in arms]) if arms else np.zeros((0, len(gt)))
    pairs = sorted((Ck[i, j], i, j) for i in range(len(kept)) for j in range(len(gt)))
    ui, uj = set(), set()
    for c, i, j in pairs:
        if c > 8: break
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j)
    for j in range(len(gt)):
        if j in uj: continue
        if len(Ck) and Ck[:, j].min() <= 8: cat["kept_pred_near_but_assigned_elsewhere"] += 1; continue
        if not len(Ca) or Ca[:, j].min() > 8: cat["no_candidate"] += 1; continue
        best = arms[int(np.argmin(Ca[:, j]))]
        if best["p"] < 0.85: cat["clf_rejected"] += 1
        else: cat["removed_by_dedup/nms"] += 1
    for i in range(len(kept)):
        if i in ui: continue
        if Ck[i].min() <= 8: fp["dup_of_matched"] += 1
        elif Ck[i].min() <= 12: fp["near_miss_8-12"] += 1
        else: fp["far"] += 1
print("misses", cat, sum(cat.values())); print("fps", fp, sum(fp.values()))
