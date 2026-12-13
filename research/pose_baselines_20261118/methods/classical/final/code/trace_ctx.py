"""Trace-level auto-context: a second trace classifier that sees the first classifier's scores of the
competing candidates in the same crop (overlap, angular neighbours, length relative to the confident arms).

dump:   python trace_ctx.py dump --probs P.npz --split train --clf runs/px07/trace_clf_i.pkl --out X.pkl
        (candidate pool, stage-1 trace features, min Chamfer to GT, polylines; per crop)
fit:    python trace_ctx.py fit --dumps a.pkl[,b.pkl] --out ctx.pkl   (5-fold OOF stage-1 scores, then stage 2)
eval:   python trace_ctx.py eval --dump val.pkl --model ctx.pkl --thr ...  (local scorer, val)
"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_clf import candidates, trace_features
from scoring import resample, chamfer, match_arms

DATA = Path("$CAMPAIGN/data")
Z = None; ROWS = None; CCFG = None


Z2 = None


TB = None


def _init(path, split, ccfg, path2="", tb=""):
    global Z, ROWS, CCFG, Z2, TB
    if tb:  # round 6: px33 tip / base caches -> tb trace features (+ tb candidates if ccfg["tb_cands"])
        zt, zb = [np.load(p_) for p_ in tb.split(",")]
        TB = ({u: i for i, u in enumerate(zt["uids"])}, zt["dist"], zb["dist"])
    z = np.load(path); Z = (z["uids"], z["tube"], z["disc"])
    if path2:  # round 4: second arm-centre map for extra candidates (features stay on the first map)
        Z2 = []
        for pp in path2.split(","):  # several secondary maps allowed (comma separated)
            z2 = np.load(pp); assert (z2["uids"] == z["uids"]).all(); Z2.append(z2["tube"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    ROWS = [rows[u] for u in Z[0]]; CCFG = ccfg


def crop_data(pt, pd, ccfg):
    polys, meta = candidates(pt, pd, ccfg)
    F = trace_features(polys, meta)
    return dict(polys=[np.asarray(q, np.float32) for q in polys], F=F, c=np.asarray(meta["c"], np.float32),
                rd=float(meta["rd"]), R=meta["R"])


def _dump(i):
    if Z2 is not None:
        from trace_clf import candidates_multi
        pt = Z[1][i].astype(np.float32)
        polys, meta = candidates_multi([pt] + [m[i].astype(np.float32) for m in Z2], Z[2][i].astype(np.float32), CCFG)
        if TB is not None:
            from trace_clf import add_tb_candidates
            from tbfeat import tb_features, n_peaks
            j = TB[0][str(Z[0][i])]
            T = np.clip(TB[1][j].astype(np.float32), 0, 1); Bm = np.clip(TB[2][j].astype(np.float32), 0, 1)
            if CCFG.get("tb_cands"):
                polys, meta = add_tb_candidates(polys, meta, T, Bm, CCFG)
            F = trace_features(polys, meta)
            F = np.concatenate([F, tb_features(polys, T, Bm, n_peaks(T))], 1) if len(polys) else np.zeros((0, F.shape[1] + 11), np.float32)
        d = dict(polys=[np.asarray(q, np.float32) for q in polys], F=F if TB is not None else trace_features(polys, meta),
                 c=np.asarray(meta["c"], np.float32), rd=float(meta["rd"]), R=meta["R"])
    else:
        d = crop_data(Z[1][i].astype(np.float32), Z[2][i].astype(np.float32), CCFG)
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    y = np.array([min([chamfer(resample(q), g) for g in gt] + [99.0]) for q in d["polys"]], np.float32)
    # ridge-sampled profile not needed later; drop the map to keep dumps small
    d.pop("R")
    d.update(y=y, uid=str(Z[0][i]), group=ROWS[i]["split_group_id"], gt=gt, ccfg=CCFG)
    return d


def ctx_features(d, s):
    """Relational features for every candidate given stage-1 scores s (same order as d['polys'])."""
    polys = d["polys"]; n = len(polys)
    if n == 0:
        return np.zeros((0, 22), np.float32)
    c = d["c"]; rd = max(d["rd"], 3.0)
    H = W = 512
    rs = [resample(q, 2.0) for q in polys]
    Ls = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() if len(q) > 1 else 0.0 for q in polys])
    # base angle and mean direction
    base = np.array([q[0] for q in polys]); tip = np.array([q[-1] for q in polys])
    mid = np.array([r[len(r) // 2] for r in rs])
    ang_b = np.arctan2(base[:, 1] - c[1], base[:, 0] - c[0])
    ang_m = np.arctan2(mid[:, 1] - c[1], mid[:, 0] - c[0])
    # pairwise overlap: fraction of k's points within 4 px of j
    masks = []
    for q in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=9)
        masks.append(m)
    ov = np.zeros((n, n), np.float32)
    for k, r in enumerate(rs):
        qi = np.clip(np.round(r).astype(int), 0, 511)
        for j in range(n):
            if j != k:
                ov[k, j] = masks[j][qi[:, 1], qi[:, 0]].mean()
    hi = s >= 0.5
    nhi = int(hi.sum())
    medL_hi = float(np.median(Ls[hi])) if nhi else float(np.median(Ls))
    # greedy selection with the stage-1 scores (as the decoder would do) -> selected set
    order = np.argsort(-s); sel = []
    for k in order:
        if s[k] < 0.3:
            break
        if any(ov[k, j] > 0.3 for j in sel):
            continue
        sel.append(k)
    sel = np.array(sel, int)
    nsel = len(sel)
    if nsel >= 2:
        sa = np.sort(ang_m[sel]); gaps = np.diff(np.r_[sa, sa[0] + 2 * np.pi])
        med_gap = float(np.median(gaps))
    else:
        med_gap = 2 * np.pi
    out = []
    for k in range(n):
        olap = np.maximum(ov[k], ov[:, k])
        comp = olap > 0.3
        smax_comp = float(s[comp].max()) if comp.any() else 0.0
        ncomp = int(comp.sum())
        rank_comp = int((s[comp] > s[k]).sum()) if comp.any() else 0
        # angular neighbours among higher-scoring candidates
        da = np.abs(np.angle(np.exp(1j * (ang_m - ang_m[k]))))
        hs = (s > s[k]) & (np.arange(n) != k)
        dmin_hi = float(da[hs].min()) if hs.any() else np.pi
        ss = np.array([j for j in sel if j != k], int)
        dmin_sel = float(da[ss].min()) if len(ss) else np.pi
        olap_sel = float(olap[ss].max()) if len(ss) else 0.0
        in_sel = float(k in set(sel.tolist()))
        # number of higher-scored candidates within +-10 deg
        nnear = int(((da < np.deg2rad(10)) & hs).sum())
        # mean distance from this trace to the nearest selected trace (point-wise)
        if len(ss):
            dd = min(float(np.sqrt(((rs[k][:, None] - rs[j][None]) ** 2).sum(-1)).min(1).mean()) for j in ss)
        else:
            dd = 99.0
        out.append([s[k], smax_comp, s[k] - smax_comp, ncomp, rank_comp, dmin_hi / max(med_gap, 1e-3),
                    np.rad2deg(dmin_hi), np.rad2deg(dmin_sel), dmin_sel / max(med_gap, 1e-3), olap_sel, in_sel,
                    nnear, min(dd, 99.0), Ls[k] / max(medL_hi, 1.0), nhi, nsel, np.rad2deg(med_gap),
                    float(np.mean(s)), float(np.sort(s)[::-1][:20].sum()),
                    np.linalg.norm(base[k] - c) / rd, np.linalg.norm(tip[k] - c) / max(medL_hi, 1.0),
                    float(np.abs(np.angle(np.exp(1j * (ang_b[k] - ang_m[k])))))])
    return np.array(out, np.float32)


def select(d, score, thr, nms_frac=0.3, nms_r=3):
    m = np.zeros((512, 512), np.uint8); out = []
    for k in np.argsort(-score):
        if score[k] < thr:
            break
        q = d["polys"][k]
        qi = np.clip(np.round(q).astype(int), 0, 511)
        if m[qi[:, 1], qi[:, 0]].mean() > nms_frac:
            continue
        out.append(q)
        cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=2 * nms_r + 1)
    return out


def hgb(iters=300, lr=0.05, leaves=31):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=lr, max_leaf_nodes=leaves, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=30, random_state=0)


def oof_scores(D, tol=8.0, folds=5, **kw):
    """5-fold (by crop) out-of-fold stage-1 scores; returns list of per-crop score arrays + full-data model."""
    idx = np.arange(len(D)); fold = idx % folds
    S = [None] * len(D)
    for f in range(folds):
        tr = [i for i in idx if fold[i] != f]
        X = np.concatenate([D[i]["F"] for i in tr]); y = np.concatenate([D[i]["y"] for i in tr]) <= tol
        clf = hgb(**kw).fit(X, y)
        for i in idx[fold == f]:
            S[i] = clf.predict_proba(D[i]["F"])[:, 1] if len(D[i]["F"]) else np.zeros(0)
    X = np.concatenate([d["F"] for d in D]); y = np.concatenate([d["y"] for d in D]) <= tol
    return S, hgb(**kw).fit(X, y)


def evaluate(D, scores, thr, nms_frac=0.3, nms_r=3):
    tp = fp = fn = 0; groups = {}
    for d, s in zip(D, scores):
        sel = select(d, s, thr, nms_frac, nms_r)
        m = match_arms(sel, d["gt"])
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        g = groups.setdefault(d["group"], np.zeros(3)); g += [m["tp"], m["fp"], m["fn"]]
    f = lambda a, b, c_: 2 * a / max(2 * a + b + c_, 1)
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), f(tp, fp, fn), float(np.mean([f(*g) for g in groups.values()]))


def _ctx(args):
    d, s = args
    return ctx_features(d, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--probs"); ap.add_argument("--split", default="train")
    ap.add_argument("--clf"); ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--dumps"); ap.add_argument("--val"); ap.add_argument("--leaves", type=int, default=31); ap.add_argument("--cfg", default="{}")
    ap.add_argument("--probs2", default="")
    ap.add_argument("--tb", default="", help="round 6: TIP.npz,BASE.npz (px33 caches)")
    a = ap.parse_args()
    if a.mode == "dump":
        ccfg = {**pickle.load(open(a.clf, "rb"))["cfg"], **json.loads(a.cfg)}
        n = len(np.load(a.probs)["uids"])
        with Pool(a.procs, initializer=_init, initargs=(a.probs, a.split, ccfg, a.probs2, a.tb)) as pool:
            D = pool.map(_dump, range(n), chunksize=4)
        pickle.dump(D, open(a.out, "wb"))
        print("dumped", len(D), "crops", sum(len(d["polys"]) for d in D), "candidates")
    elif a.mode == "fit1":
        D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
        V = pickle.load(open(a.val, "rb"))
        X = np.concatenate([d["F"] for d in D if len(d["F"])]); y = np.concatenate([d["y"] for d in D if len(d["F"])]) <= 8.0
        print("traces", len(y), "pos", int(y.sum()), flush=True)
        clf1 = hgb(leaves=a.leaves).fit(X, y)
        Sv = [clf1.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
        for thr in (0.25, 0.3, 0.35, 0.4, 0.45):
            print("stage1 val thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
        pickle.dump({"clf": clf1, "cfg": D[0].get("ccfg")}, open(a.out, "wb"))
    elif a.mode == "fit":
        D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
        V = pickle.load(open(a.val, "rb"))
        S, clf1 = oof_scores(D, leaves=a.leaves)
        Sv = [clf1.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
        for thr in (0.25, 0.3, 0.35, 0.4):
            print("stage1 val thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
        with Pool(a.procs) as pool:
            C = pool.map(_ctx, list(zip(D, S)), chunksize=4)
            Cv = pool.map(_ctx, list(zip(V, Sv)), chunksize=4)
        X = np.concatenate([np.concatenate([d["F"], c], 1) for d, c in zip(D, C) if len(d["F"])])
        y = np.concatenate([d["y"] for d in D if len(d["F"])]) <= 8.0
        clf2 = hgb(leaves=a.leaves).fit(X, y)
        S2 = [clf2.predict_proba(np.concatenate([d["F"], c], 1))[:, 1] if len(d["F"]) else np.zeros(0) for d, c in zip(V, Cv)]
        for thr in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            print("stage2 val thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, S2, thr), flush=True)
        pickle.dump({"clf1": clf1, "clf2": clf2, "ccfg": D[0].get("ccfg")}, open(a.out, "wb"))
