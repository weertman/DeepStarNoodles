"""Paired group bootstrap on val (180 split_group_id groups, 2000 draws): final vs published and vs YOLO26s-pose."""
import json, numpy as np, pickle
import lib, ev, hc
rows = hc.rows("val"); G = ev.gt("val")
Y = json.load(open(lib.B / "methods/yolo_pose/final/val_preds_base.json"))
base = lib.load_dump("val", "base")
M = {"final_e2e": json.load(open(lib.ST / "val_preds.json")),
     "published": {u: [a["polyline"] for a in A] for u, A in base.items()},
     "yolo26s_pose": {u: Y.get(u, []) for u in G}}
tols = (2, 3, 4, 5, 6, 8)
cnt = {}
for k, P in M.items():
    cnt[k] = np.array([ev.match_counts(ev.cost([p for p in map(lambda q: np.asarray(q, float).reshape(-1, 2), P[r["uid"]]) if len(p) >= 2], G[r["uid"]]), tols) for r in rows])  # crops x tols x 3
groups = np.array([r["split_group_id"] for r in rows]); ug = np.unique(groups); gi = [np.nonzero(groups == g)[0] for g in ug]
f1 = lambda c: 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
rng = np.random.default_rng(20261120); draws = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
out = {"point": {k: dict(zip(map(str, tols), np.round(f1(c.sum(0)), 4).tolist())) for k, c in cnt.items()}}
fam = np.array([r["source_family"] for r in rows])
out["by_family"] = {f: {k: dict(zip(map(str, tols), np.round(f1(c[fam == f].sum(0)), 4).tolist())) for k, c in cnt.items()} for f in np.unique(fam)}
out["n_crops_by_family"] = {f: int((fam == f).sum()) for f in np.unique(fam)}
for a, b in [("final_e2e", "published"), ("final_e2e", "yolo26s_pose"), ("published", "yolo26s_pose")]:
    d0 = f1(cnt[a].sum(0)) - f1(cnt[b].sum(0))
    ds = np.array([f1(cnt[a][ix].sum(0)) - f1(cnt[b][ix].sum(0)) for ix in draws])
    out[f"{a} - {b}"] = {str(t): dict(delta=round(float(d0[i]), 4), lo=round(float(np.percentile(ds[:, i], 2.5)), 4),
                                      hi=round(float(np.percentile(ds[:, i], 97.5)), 4), p_le0=round(float((ds[:, i] <= 0).mean()), 4)) for i, t in enumerate(tols)}
print(json.dumps(out, indent=1)); json.dump(out, open(lib.ST / "bootstrap_val.json", "w"), indent=1)
