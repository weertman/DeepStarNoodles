exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
import json
ROWS = hc.rows("val")
new = {}; base = {}
for u, arms in CAND.items():
    sel = [a for a in arms if a["p"] >= 0.9]
    new[u] = [a["polyline"] for a in nms_pair(dedup_ordered(sel, lambda a: a["p4"]), lambda a: a["p4"], 0.4)]
bp, _, _ = decode(d); base = bp
json.dump({u: [np.asarray(p).tolist() for p in v] for u, v in new.items()}, open("val_preds_best.json", "w"))
def counts(preds):
    out = {}
    for r in ROWS:
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(p, float) for p in preds[r["uid"]] if len(p) >= 2]
        out[r["uid"]] = np.array(hc._match(dec, gt, (4, 8)))
    return out
cn, cb = counts(new), counts(base)
groups = {}
for r in ROWS: groups.setdefault(r["split_group_id"], []).append(r["uid"])
G = list(groups); rng = np.random.default_rng(20261120)
Sn = np.array([sum(cn[u] for u in groups[g]) for g in G]); Sb = np.array([sum(cb[u] for u in groups[g]) for g in G])
def f1(S):  # S (..., tol, 3)
    tp, fp, fn = S[..., 0], S[..., 1], S[..., 2]; return 2 * tp / (2 * tp + fp + fn)
D = []
for _ in range(2000):
    idx = rng.integers(0, len(G), len(G))
    D.append(f1(Sn[idx].sum(0)) - f1(Sb[idx].sum(0)))
D = np.array(D)
print("dF1 (new - published) @4, @8:", f1(Sn.sum(0)) - f1(Sb.sum(0)), "95% CI", np.percentile(D, [2.5, 97.5], axis=0).T.tolist(), "groups", len(G))
fam = {}
for r in ROWS: fam.setdefault(r["source_family"], []).append(r["uid"])
for k, us in fam.items():
    a = sum(cn[u] for u in us); b = sum(cb[u] for u in us)
    print(k, len(us), "F1@8 new/pub %.4f/%.4f" % (f1(a)[1], f1(b)[1]), "R@8 new/pub %.3f/%.3f" % (a[1,0]/(a[1,0]+a[1,2]), b[1,0]/(b[1,0]+b[1,2])), "F1@4 %.4f/%.4f" % (f1(a)[0], f1(b)[0]))
