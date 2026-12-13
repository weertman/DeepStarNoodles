p4 = np.load(f"{SCR}/pv_{tag}_4px.npy"); k = 0
for u in d["W"]:
    for a in CAND[u]: a["p4"] = float(p4[k]); k += 1
def geo_nms_id(arms, okey, r_hard, r_soft, id_thr):
    order = sorted(arms, key=okey, reverse=True); kept = []
    for a in order:
        ok = True
        for b in kept:
            c = chamfer(a["polyline"], b["polyline"])
            if c < r_hard or (c < r_soft and np.linalg.norm(a["identity"] - b["identity"]) < id_thr):
                ok = False; break
        if ok: kept.append(a)
    return kept
from sup import chamfer
def run2(tau, okey, name, nms=lambda k, o: geo_nms(k, o, 8)):
    preds = {}
    for u, arms in CAND.items():
        sel = [a for a in arms if a["p"] >= tau]
        kept = dedup_ordered(sel, okey)
        kept = nms(kept, okey)
        preds[u] = [a["polyline"] for a in kept]
    s = hc.score(preds); print(name, tau, sum(len(v) for v in preds.values()), {k: float(v) for k, v in s.items()}, flush=True)
    return s
run2(0.9, lambda a: a["p4"], "ord_p4")
run2(0.9, lambda a: a["p4"] + a["p"], "ord_p4+p8")
run2(0.85, lambda a: a["p4"], "ord_p4")
for rh, rs, it in ((6, 8, 1.2), (6, 10, 1.2), (5, 8, 1.2), (8, 10, 1.2), (6, 8, 0.7)):
    run2(0.9, lambda a: a["p4"], f"idnms{rh},{rs},{it}", lambda k, o: geo_nms_id(k, o, rh, rs, it))
