exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
EX = pickle.load(open(f"{SCR}/extra_val.pkl", "rb"))
ROWS = {r["uid"]: r for r in hc.rows("val")}
nmiss = hit = 0; tot_ex = 0; good_ex = 0; pinv_hit = []; pinv_all = []
for u, arms in CAND.items():
    sel = [a for a in arms if a["p"] >= 0.85]
    kept = nms_pair(dedup_ordered(sel, lambda a: a["p4"]), lambda a: a["p4"], 0.5)
    gt = [np.asarray(g, float) for g in ROWS[u]["arms_gt"]]
    ex = arms_from_walkers(EX[u], d["HF"][u], invalid_thr=None, emit_lost=True, dedup=False)
    prep(ex); tot_ex += len(ex)
    if not gt: continue
    Ck = np.array([[0.5*sum(onesided(a["_rs"], g)[:2]) for g in gt] for a in kept]) if kept else np.full((1, len(gt)), 99.)
    for a in ex:
        c = [0.5*sum(onesided(a["_rs"], g)[:2]) for g in gt]; pinv_all.append(a["p_invalid"])
        j = int(np.argmin(c))
        if c[j] <= 8:
            good_ex += 1
            if Ck[:, j].min() > 8: hit += 1; pinv_hit.append(a["p_invalid"])
print("extra cands", tot_ex, "within 8 of some GT", good_ex, "within 8 of a GT the best decode misses (approx)", hit)
print("p_inv of hits", np.round(np.percentile(pinv_hit, [10, 50, 90]), 2) if pinv_hit else None, "all", np.round(np.percentile(pinv_all, [10, 50, 90]), 2))
