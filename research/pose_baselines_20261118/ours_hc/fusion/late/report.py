"""Chosen late-fusion configuration on val: predictions file, P/R/F1 at 2-8 px, union-recall accounting,
paired group bootstrap (180 groups, 2000 draws) vs stage 1 (end-to-end val_preds.json) and vs YOLO26s-pose base,
and CPU cost of the fusion post-processing vs the stage-1 post-processing (single thread, CPU maps, batches of 8).
usage: report.py MODEL TO TY DUP MERGE ENDFIX"""
import sys, pickle, time, json
import numpy as np, torch
from threadpoolctl import threadpool_limits
import fl, ev, hc
from fl import HERE
from s1dec import endfix, rescore, feats
from s1dec.feats import greedy_match

mname, TO, TY, DUP, MERGE, EFM = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
B = HERE.parents[2]
d = pickle.load(open(HERE / f"final_{mname}_{TO}-{TY}_{DUP}.pkl", "rb"))
P = d["fixed"][f"{MERGE}|{EFM}"] if EFM != "none" else d["outs"][MERGE]
preds = {u: [np.asarray(p, float).round(3).tolist() for p in v] for u, v in P.items()}
json.dump(preds, open(HERE / "val_preds_fused.json", "w"))
out = {"config": dict(model=mname, thr_ours=TO, thr_yolo=TY, dup=DUP, merge=MERGE, endfix=EFM)}
out["val"] = ev.score_polys(preds, "val"); out["val_hc_check"] = hc.score(preds, tols=(4, 8))
print("fused", out["val"], "\nhc check", out["val_hc_check"], flush=True)

rows = hc.rows("val"); G = ev.gt("val")
Y = json.load(open(B / "methods/yolo_pose/final/val_preds_base.json"))
S = json.load(open(B / "ours_hc/stage1/val_preds.json"))
Mth = {"fused": preds, "stage1": S, "yolo": {u: Y.get(u, []) for u in G}}
arr = lambda ps: [p for p in (np.asarray(q, float).reshape(-1, 2) for q in ps) if len(p) >= 2]
for k in ("stage1", "yolo"): out[f"val_{k}"] = ev.score_polys(Mth[k], "val")

# union-recall accounting (8 px and 4 px): which GT arms each final output finds
for tol in (8, 4):
    hit = {}
    for k, Pk in Mth.items():
        h = []
        for r in rows:
            C = ev.cost(arr(Pk[r["uid"]]), G[r["uid"]]); m = greedy_match(C, tol) if C.size else -np.ones(len(C), int)
            x = np.zeros(len(G[r["uid"]]), bool); x[m[m >= 0]] = True; h.append(x)
        hit[k] = np.concatenate(h)
    o, y, f = hit["stage1"], hit["yolo"], hit["fused"]; n = len(o)
    cat = {"both": o & y, "stage1_only": o & ~y, "yolo_only": ~o & y, "neither": ~o & ~y}
    out[f"union_{tol}"] = dict(n_gt=n, union_recall=round(float((o | y).mean()), 4), stage1_recall=round(float(o.mean()), 4),
                               yolo_recall=round(float(y.mean()), 4), fused_recall=round(float(f.mean()), 4),
                               realised_of_extra=round(float((f.mean() - o.mean()) / max((o | y).mean() - o.mean(), 1e-9)), 4),
                               by_category={c: dict(n=int(m.sum()), fused_found=int((f & m).sum())) for c, m in cat.items()})
    print(tol, out[f"union_{tol}"], flush=True)

# paired group bootstrap
tols = ev.TOLS
cnt = {k: np.array([ev.match_counts(ev.cost(arr(Pk[r["uid"]]), G[r["uid"]]), tols) for r in rows]) for k, Pk in Mth.items()}
groups = np.array([r["split_group_id"] for r in rows]); ug = np.unique(groups); gi = [np.nonzero(groups == g)[0] for g in ug]
f1 = lambda c: 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
rng = np.random.default_rng(20261120); draws = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
out["n_groups"] = len(ug)
for a, b in (("fused", "stage1"), ("fused", "yolo")):
    d0 = f1(cnt[a].sum(0)) - f1(cnt[b].sum(0)); ds = np.array([f1(cnt[a][ix].sum(0)) - f1(cnt[b][ix].sum(0)) for ix in draws])
    out[f"boot_{a}-{b}"] = {str(t): dict(delta=round(float(d0[i]), 4), lo=round(float(np.percentile(ds[:, i], 2.5)), 4),
                                         hi=round(float(np.percentile(ds[:, i], 97.5)), 4), p_le0=round(float((ds[:, i] <= 0).mean()), 4))
                            for i, t in enumerate(tols)}
    print(a, b, out[f"boot_{a}-{b}"], flush=True)

# ---- timing: fusion post vs stage-1 post, single thread, CPU maps, batches of 8 (cache loading excluded)
VA = fl.load("val"); M = pickle.load(open(HERE / "exp1_models.pkl", "rb"))["models"][mname]
R1 = rescore.Rescorer(); EF = endfix.EndFix.load(blend=20.0, limit_threads=False)
uids = VA["uids"][:240]
raws = {u: torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"] for u in uids}
import build_lib as bl
t_s1 = t_fu = 0.0; mism = set()
with threadpool_limits(1):
    for rep in range(2):
        t_s1 = t_fu = 0.0
        for i in range(0, len(uids), 8):
            ub = uids[i:i + 8]; A = [VA["crops"][u]["arms_o"] for u in ub]; rn = [raws[u].numpy() for u in ub]
            t = time.perf_counter()
            k = R1(A, rn); _ = EF.batch(torch.stack([raws[u] for u in ub]), k)
            t_s1 += time.perf_counter() - t
            t = time.perf_counter()
            fo = bl.fuse_batch(ub, VA, rn, torch.stack([raws[u] for u in ub]), M, R1, EF, TO, TY, DUP, MERGE)
            t_fu += time.perf_counter() - t
            for u, ps in zip(ub, fo):
                ref = [np.asarray(x, float) for x in P[u]]
                same = len(ps) == len(ref) and all(len(a) == len(b) and np.abs(a - b).max() < 1e-3 for a, b in zip(ps, ref))
                if not same: mism.add(u)
out["deploy_equivalence_mismatched_crops"] = f"{len(mism)} of {len(uids)}"; print("equivalence mismatches", len(mism), "of", len(uids))
out["timing_ms_per_crop"] = dict(stage1_post=round(1000 * t_s1 / len(uids), 2), fusion_post=round(1000 * t_fu / len(uids), 2))
o_ms, y_ms = 1000 / 57, 1000 / 76
tot = o_ms + y_ms + out["timing_ms_per_crop"]["fusion_post"] - out["timing_ms_per_crop"]["stage1_post"]
out["cost"] = dict(ours_ms=round(o_ms, 2), yolo_ms=round(y_ms, 2), fused_ms=round(tot, 2), fused_crops_per_s=round(1000 / tot, 1))
print(out["timing_ms_per_crop"], out["cost"])
json.dump(out, open(HERE / "report_val.json", "w"), indent=1, default=float)
