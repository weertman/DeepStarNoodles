#!/usr/bin/env python3
"""Learned rescoring of ensemble vote clusters, evaluated out-of-fold (GroupKFold by split_group_id) on val.

    venv/bin/python code/rescore.py --dump runs/rescore/X1.pkl --tag X1

Hypothesis: the vote score s (mean of per-member best scores) is one number; per-member scores, cluster agreement
(miou), geometry relative to the crop (length / median arm length, base distance to the animal centre) and overlap
with higher-scored clusters (duplicates) should separate true arms from false ones better, raising recall at equal
precision. Labels: a cluster is positive if the scorer's greedy matching of ALL candidate clusters of the crop to
arms_gt matches it. Every reported F1 uses out-of-fold probabilities only (no crop's own labels touch its scores).
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/pb/core_snapshot")
import predictor as P
from deepstarnoodles.evaluate_decode import match_arms

PB = Path("/workspace/pb")


def plen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def nn1(a, b):
    """one-sided mean NN distance a -> b and fraction of a within 4 px of b."""
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)
    return float(d.mean()), float((d < 4).mean())


def features(cl, ref_thr, n_members):
    """cl: clusters of one crop in descending s. Returns (F, polys)."""
    if not cl:
        return np.zeros((0, 0)), []
    polys = [c["poly"].astype(np.float64) for c in cl]
    s = np.array([c["s"] for c in cl])
    ref = [i for i in range(len(cl)) if s[i] >= ref_thr] or [0]
    rp = P.orient_base_to_tip([polys[i] for i in ref])
    c0 = np.median(np.stack([p[0] for p in rp]), 0) if len(rp) >= 3 else np.mean(np.vstack(rp), 0)
    medL = float(np.median([plen(p) for p in rp])) + 1e-6
    medB = float(np.median([np.linalg.norm(p[0] - c0) for p in rp])) + 1.0
    F = []
    G = 4  # member groups of 4 (lineage x scale), flips inside a group
    for i, c in enumerate(cl):
        p = polys[i]; L = plen(p)
        d0, d1 = np.linalg.norm(p[0] - c0), np.linalg.norm(p[-1] - c0)
        b, t = min(d0, d1), max(d0, d1)
        ms = c["ms"]
        grp = ms[: (len(ms) // G) * G].reshape(-1, G)
        dup_d, dup_f, dup_s = 99.0, 0.0, 0.0
        for j in range(i):
            if np.abs(polys[j] - p.mean(0)).min() > 200:
                continue
            dd, ff = nn1(p, polys[j])
            if dd < dup_d:
                dup_d, dup_f, dup_s = dd, ff, s[j]
        F.append([c["s"], ms.max(), (ms > 0).mean(), ms.std(), *grp.mean(1), *(grp > 0).mean(1),
                  c["n"] / n_members, c["miou"], c["area"] / max(L, 1), L, L / medL, b / medB, t / medB, (t - b) / max(L, 1),
                  min(dup_d, 30), dup_f, dup_s, i, s[i] / s[0], len(ref), medL])
    return np.asarray(F, np.float64), polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--tag", default="X1")
    ap.add_argument("--floor", type=float, default=0.02, help="drop clusters with s below this before rescoring")
    ap.add_argument("--ref", type=float, default=0.175)
    ap.add_argument("--model", default="hgb")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--label", default="score", choices=["score", "dist"])
    a = ap.parse_args()
    D = pickle.load(open(a.dump, "rb"))
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(PB / "data/val.jsonl")}
    M = len(D["members"])
    cfg = {**P.DEFAULTS, "extend": 0, "far_ratio": 3.0}
    X, Y, Gid, Cid, polys_all = [], [], [], [], []
    gt_all = []
    for ci, (uid, cl) in enumerate(zip(D["uids"], D["clusters"])):
        cl = [c for c in cl if c["s"] >= a.floor]
        r = rows[uid]; gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        gt_all.append(gt)
        F, polys = features(cl, a.ref, M)
        polys_all.append(polys)
        if not cl:
            continue
        if a.label == "dist":
            m = match_arms(polys, gt, 8.0)
            y = np.zeros(len(cl)); y[[i for i, _, _ in m["matches"]]] = 1
        else:   # "score": in descending vote score, each cluster takes its closest unused GT arm within 8 px
            from deepstarnoodles.evaluate_decode import chamfer, _resample_polyline
            used = set(); y = np.zeros(len(cl))
            for i, p in enumerate(polys):
                dd = _resample_polyline(p, spacing=2.0)
                cs = [(chamfer(dd, g), j) for j, g in enumerate(gt) if j not in used]
                if cs:
                    c, j = min(cs)
                    if c <= 8.0:
                        used.add(j); y[i] = 1
        X.append(F); Y.append(y); Gid += [r["split_group_id"]] * len(cl); Cid += [ci] * len(cl)
    X = np.vstack(X); Y = np.concatenate(Y); Gid = np.asarray(Gid); Cid = np.asarray(Cid)
    print("clusters", len(Y), "positives", int(Y.sum()), "gt arms", sum(len(g) for g in gt_all), flush=True)

    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(Y))
    for seed in range(3 if a.model == "hgb" else 1):
        for tr, te in GroupKFold(5).split(X, Y, Gid):
            if a.model == "hgb":
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                                     l2_regularization=1.0, random_state=seed)
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            clf.fit(X[tr], Y[tr]); oof[te] += clf.predict_proba(X[te])[:, 1]
        if a.model != "hgb":
            break
    oof /= (3 if a.model == "hgb" else 1)

    def evaluate(score, thr):
        tp = fp = fn = 0; out = {}
        for ci, uid in enumerate(D["uids"]):
            idx = np.nonzero(Cid == ci)[0]
            sel = [k for k in idx if score[k] >= thr]
            sel = sorted(sel, key=lambda k: -score[k])
            ps = [polys_all[ci][k - idx[0]] for k in sel]
            ps = P.finalize(ps, cfg)
            m = match_arms(ps, gt_all[ci], 8.0)
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; out[uid] = ps
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        return p, r, 2 * p * r / max(p + r, 1e-9), out

    base = X[:, 0]
    p, r, f, _ = evaluate(base, a.ref)
    print(f"baseline vote s>={a.ref}: P {p:.4f} R {r:.4f} F1 {f:.4f}", flush=True)
    best = (0, None)
    for thr in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        p, r, f, out = evaluate(oof, thr)
        print(f"{a.model} oof thr {thr}: P {p:.4f} R {r:.4f} F1 {f:.4f}", flush=True)
        if f > best[0]:
            best = (f, thr, out)
    if a.write:
        od = Path("/workspace/pb/methods/armseg/runs/rescore"); od.mkdir(parents=True, exist_ok=True)
        pf = od / f"{a.tag}_{a.model}_oof_thr{best[1]}.json"
        pf.write_text(json.dumps({u: [np.round(q, 2).tolist() for q in ps] for u, ps in best[2].items()}))
        print("wrote", pf)


if __name__ == "__main__":
    main()
