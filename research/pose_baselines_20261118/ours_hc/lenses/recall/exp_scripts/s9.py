exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
BASEK = {}
for u, arms in CAND.items():
    sel = [a for a in arms if a["p"] >= 0.85]
    BASEK[u] = nms_pair(dedup_ordered(sel, lambda a: a["p4"]), lambda a: a["p4"], 0.5)
def tier2(t2, r2, mode="sym"):
    preds = {}
    for u, arms in CAND.items():
        kept = list(BASEK[u])
        for b in sorted([a for a in arms if t2 <= a["p"] < 0.85], key=lambda a: -a["p4"]):
            ok = True
            for a in kept:
                ba, ab, _ = onesided(b["_rs"], a["_rs"])
                c = ba if mode == "one" else 0.5 * (ab + ba)
                if c < r2: ok = False; break
            if ok: kept.append(b)
        preds[u] = [a["polyline"] for a in kept]
    s = hc.score(preds); print("tier2", t2, r2, mode, sum(len(v) for v in preds.values()), {k: float(v) for k, v in s.items()}, flush=True)
for t2 in (0.5, 0.7):
    for r2 in (12, 20):
        tier2(t2, r2)
for t2 in (0.5, 0.7):
    for r2 in (6, 10):
        tier2(t2, r2, "one")
