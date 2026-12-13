"""Trace-level classifier: hand-crafted features of each candidate arm trace -> P(real arm).
Candidates come from track() with permissive filters; labels = matched to an annotated arm (paper rule, 8 px).
python trace_clf.py train --probs runs/px06/train_probs.npz --split train --out runs/px06/trace_clf.pkl --cfg '{...}'
"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from track import track, _sample
from scoring import match_arms

DATA = Path("$CAMPAIGN/data")


def trace_features(polys, meta):
    R, pd, c, rd = meta["R"], meta["pd"], meta["c"], meta["rd"]
    n = len(polys)
    if n == 0:
        return np.zeros((0, 28 + 5 * int(meta.get('xfeat', 0) >= 1) + 4 * int(meta.get('xfeat', 0) >= 2)), np.float32)
    Ls = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in polys])
    medL = float(np.median(Ls)); maxL = float(Ls.max())
    feats = []
    import cv2
    H, W = R.shape
    tot = np.zeros((H, W), np.int32)
    m = np.zeros((H, W), np.uint8)
    for q in polys:
        m[:] = 0
        cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=9)
        tot += m
    rank = np.argsort(np.argsort(-Ls))
    sid = np.asarray(meta.get("seed_id", list(range(n))))
    vthr = np.asarray(meta.get("var_thr", [0.0] * n), np.float32)
    seedmax = {s_: Ls[sid == s_].max() for s_ in set(sid.tolist())}
    nseeds = len(seedmax)
    for k, q in enumerate(polys):
        r = _sample(R, q); p = _sample(pd, q)
        L = Ls[k]
        d = np.diff(q, axis=0); ang = np.arctan2(d[:, 1], d[:, 0])
        turn = np.abs(np.angle(np.exp(1j * np.diff(ang)))).sum() if len(ang) > 1 else 0.0
        chord = np.linalg.norm(q[-1] - q[0])
        tail = r[int(len(r) * 0.7):] if len(r) > 3 else r
        qi = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
        ov = (tot[qi[:, 1], qi[:, 0]] > 1).mean()
        base_r = np.linalg.norm(q[0] - c)
        tip_r = np.linalg.norm(q[-1] - c)
        feats.append([L, L / max(medL, 1), L / max(maxL, 1), L / max(rd, 3), rank[k] / n, n, rd,
                      r.mean(), r.min(), np.percentile(r, 10), r.std(), tail.mean(), r[-1],
                      meta["seed"][k], p.mean(), turn / max(L, 1), chord / max(L, 1), ov,
                      base_r / max(rd, 3), tip_r / max(L, 1), np.linalg.norm(c - np.array([W / 2, H / 2])) / W,
                      (tip_r - base_r) / max(L, 1), float((R > 0.5).mean()), min(q[-1][0], W - q[-1][0], q[-1][1], H - q[-1][1]),
                      vthr[k], L / max(seedmax[sid[k]], 1), nseeds, meta.get('src', [0] * n)[k]])
        if meta.get("xfeat", 0):
            dd = np.gradient(q, axis=0); dd /= np.linalg.norm(dd, axis=1, keepdims=True) + 1e-6
            nrm = np.stack([-dd[:, 1], dd[:, 0]], 1)
            side = np.maximum(_sample(R, q + 6 * nrm), _sample(R, q - 6 * nrm))
            side2 = np.maximum(_sample(R, q + 12 * nrm), _sample(R, q - 12 * nrm))
            feats[-1] += [float((r - side).mean()), float((r - side2).mean()), float((r < 0.3).mean()),
                          float(np.abs(np.angle(np.exp(1j * np.diff(ang)))).max()) if len(ang) > 1 else 0.0,
                          float(_sample(pd, q[:1])[0])]
        if meta.get("xfeat", 0) >= 2:
            feats[-1] += [meta["trim_a"][k], meta["trim_b"][k], float(np.linalg.norm(q[0] - c) / max(rd, 3)),
                          float(_sample(R, q[-1:] + 4 * (q[-1:] - q[-2:-1]) / (np.linalg.norm(q[-1] - q[-2]) + 1e-6))[0]) if len(q) > 1 else 0.0]
    return np.array(feats, np.float32)


Z = None; ROWS = None; CFG = None


def _init(path, split, cfg):
    global Z, ROWS, CFG
    z = np.load(path); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    ROWS = [rows[u] for u in Z[0]]; CFG = cfg


def _work(i):
    if CFG.get("skel_t"):
        polys, meta = candidates(Z[1][i].astype(np.float32), Z[2][i].astype(np.float32), CFG)
    else:
        polys, meta = track(Z[1][i].astype(np.float32), Z[2][i].astype(np.float32), return_meta=True, **CFG)
    F = trace_features(polys, meta)
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    y = np.zeros(len(polys), np.float32)
    if CFG.get("variants") or CFG.get("skel_t"):
        from scoring import chamfer, resample
        for a, q in enumerate(polys):
            qq = resample(q)
            y[a] = min([chamfer(qq, g) for g in gt] + [99.0])  # min chamfer; label derived below
    else:
        m = match_arms(polys, gt)
        y[:] = 99.0
        for a, _, c in m["matches"]:
            y[a] = c
    return F, y, ROWS[i]["split_group_id"]


def collect(path, split, cfg, procs=16):
    n = len(np.load(path)["uids"])
    with Pool(procs, initializer=_init, initargs=(path, split, cfg)) as pool:
        return pool.map(_work, range(n), chunksize=4)


_CLF_CACHE = {}


def track_clf(p_tube, p_disc, trace_clf=None, clf_thr=0.5, **cfg):
    """Candidate traces (cfg) filtered by the trace classifier at probability clf_thr."""
    if trace_clf not in _CLF_CACHE:
        _CLF_CACHE[trace_clf] = pickle.load(open(trace_clf, "rb"))
    d = _CLF_CACHE[trace_clf]
    tcfg = {**d["cfg"], **{k: v for k, v in cfg.items() if k not in ("method",)}}
    polys, meta = track(p_tube, p_disc, return_meta=True, **tcfg)
    if not polys:
        return []
    pr = d["clf"].predict_proba(trace_features(polys, meta))[:, 1]
    if not tcfg.get("variants"):
        return [q for q, p in zip(polys, pr) if p >= clf_thr]
    best = {}
    for k, s_ in enumerate(meta["seed_id"]):
        if s_ not in best or pr[k] > pr[best[s_]]:
            best[s_] = k
    return [polys[k] for k in sorted(best.values()) if pr[k] >= clf_thr]


# ---------------- union of candidate generators (tracker variants + skeleton paths) ----------------
def candidates(p_tube, p_disc, cfg):
    """Tracker candidates (with length variants) plus skeleton-graph paths at the thresholds in cfg['skel_t']."""
    from decompose import decompose
    tcfg = {k: v for k, v in cfg.items() if k not in ("skel_t", "skel_cfg", "method", "trace_clf", "clf_thr", "nms_px", "nms_frac", "track_extra", "xfeat", "nms_r", "return_meta", "trim", "geo", "geo_tips_t", "geo_ridge", "geo_ridge_only")}
    polys, meta = track(p_tube, p_disc, return_meta=True, **tcfg)
    polys = list(polys)
    seed = list(meta["seed"]); sid = list(meta["seed_id"]); vthr = list(meta["var_thr"])
    src = [0] * len(polys)
    nxt = (max(sid) + 1) if sid else 0
    for extra in cfg.get("track_extra", []):
        p2, m2 = track(p_tube, p_disc, **{**tcfg, **extra, "return_meta": True})
        for q, sv, s2, vt in zip(p2, m2["seed"], m2["seed_id"], m2["var_thr"]):
            polys.append(q); seed.append(sv); sid.append(nxt + s2); vthr.append(vt); src.append(2)
        nxt += (max(m2["seed_id"]) + 1) if m2["seed_id"] else 0
    for t in cfg.get("skel_t", []):
        sk = decompose(p_tube, p_disc, t_tube=t, t_mean=0, min_arm_len=cfg.get("min_len", 15), **cfg.get("skel_cfg", {}))
        for q in sk:
            q = np.asarray(q, np.float32)
            polys.append(q); seed.append(float(_sample(meta["R"], q[:1])[0])); sid.append(nxt); nxt += 1
            vthr.append(-t); src.append(1)
    if cfg.get("geo"):
        # geodesic minimal paths (cost 1/(eps+p)^power) from the disc centre to every distinct candidate tip
        tips0 = [p_[-1] for p_ in polys]
        for tt in cfg.get("geo_tips_t", []):
            tips0 += skeleton_endpoints(meta["R"], meta["disc"], tt)
        for gi, pw in enumerate([] if cfg.get("geo_ridge_only") else cfg["geo"] if isinstance(cfg["geo"], (list, tuple)) else [cfg["geo"]]):
            for q in geodesic_paths(meta["R"], meta["disc"], meta["c"], tips0, pw):
                polys.append(q); seed.append(float(_sample(meta["R"], q[:1])[0])); sid.append(nxt); nxt += 1
                vthr.append(-1.0 - gi); src.append(3 + gi)
        if cfg.get("geo_ridge"):
            # round 3: geodesic paths on a ridge-centred cost (tube prob x normalised Hessian ridge strength)
            Rr = ridge_map(meta["R"], float(cfg["geo_ridge"]))
            for q in geodesic_paths(Rr, meta["disc"], meta["c"], tips0, 1.0):
                polys.append(q); seed.append(float(_sample(meta["R"], q[:1])[0])); sid.append(nxt); nxt += 1
                vthr.append(-5.0); src.append(5)
    ta = [0.0] * len(polys); tb = [1.0] * len(polys)
    if cfg.get("trim"):
        # trimmed variants of every candidate: drop a px at the base, keep fraction b of the length
        from scoring import resample
        n0 = len(polys)
        for k in range(n0):
            r = resample(polys[k], 1.0); n = len(r)
            for a_ in cfg["trim"].get("base", [0]):
                for b_ in cfg["trim"].get("tip", [1.0]):
                    if a_ == 0 and b_ == 1.0:
                        continue
                    i0 = int(a_); i1 = int(round(n * b_))
                    if i1 - i0 < max(cfg.get("min_len", 15), 4):
                        continue
                    polys.append(r[i0:i1].astype(np.float32)); seed.append(seed[k]); sid.append(sid[k]); vthr.append(vthr[k])
                    src.append(src[k]); ta.append(float(a_)); tb.append(float(b_))
    meta = dict(meta, seed=seed, seed_id=sid, var_thr=vthr, src=src, xfeat=cfg.get('xfeat', 0), trim_a=ta, trim_b=tb)
    return polys, meta


def ridge_map(R, sigma=2.0):
    import cv2
    g = cv2.GaussianBlur(R.astype(np.float32), (0, 0), sigma)
    hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4; hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
    hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
    l2 = (hxx + hyy) / 2 - np.sqrt((hxx - hyy) ** 2 / 4 + hxy ** 2)
    rid = np.maximum(-l2, 0) * sigma * sigma
    rid = rid / max(float(np.percentile(rid[R > 0.5], 90)) if (R > 0.5).any() else 1.0, 1e-4)
    return np.clip(R, 0, 1) * np.clip(rid, 0, 1)


def skeleton_endpoints(R, disc, t, min_r=10):
    from skimage.morphology import skeletonize
    from scipy import ndimage as ndi
    m = (R > t) | disc
    lab, n = ndi.label(m)
    keep = np.unique(lab[disc & (lab > 0)])
    m = np.isin(lab, keep[keep > 0]) & ~disc
    sk = skeletonize(m)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    ys, xs = np.nonzero(sk & (nb == 2))
    return [np.array([x, y], np.float32) for x, y in zip(xs, ys)]


def geodesic_paths(R, disc, c, tips, power=1.0, min_px=8):
    from skimage.graph import MCP_Geometric
    cost = 1.0 / (0.02 + np.clip(R, 0, 1)) ** float(power)
    cost[disc] = 1e-3
    mcp = MCP_Geometric(cost)
    H, W = R.shape
    mcp.find_costs([(int(np.clip(round(c[1]), 0, H - 1)), int(np.clip(round(c[0]), 0, W - 1)))])
    out, seen = [], []
    for t in tips:
        x, y = int(np.clip(round(t[0]), 0, W - 1)), int(np.clip(round(t[1]), 0, H - 1))
        if any(abs(x - a) <= 3 and abs(y - b) <= 3 for a, b in seen):
            continue
        seen.append((x, y))
        p = np.array(mcp.traceback((y, x)), np.float32)[:, ::-1]
        p = p[~disc[p[:, 1].astype(int), p[:, 0].astype(int)]]
        if len(p) >= min_px:
            out.append(np.ascontiguousarray(p))
    return out


def _overlap(q, m):
    H, W = m.shape
    qi = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
    return float(m[qi[:, 1], qi[:, 0]].mean())


def union_clf(p_tube, p_disc, trace_clf=None, clf_thr=0.5, nms_frac=0.5, nms_r=4, **cfg):
    import cv2
    if trace_clf not in _CLF_CACHE:
        _CLF_CACHE[trace_clf] = pickle.load(open(trace_clf, "rb"))
    d = _CLF_CACHE[trace_clf]
    ccfg = {**d["cfg"], **{k: v for k, v in cfg.items() if k != "method"}}
    polys, meta = candidates(p_tube, p_disc, ccfg)
    if not polys:
        return []
    Fz = trace_features(polys, meta)
    pr = d["clf"].predict(Fz) if d.get("target") == "reg" else d["clf"].predict_proba(Fz)[:, 1]
    m = np.zeros(p_tube.shape, np.uint8); out = []
    for k in np.argsort(-pr):
        if pr[k] < clf_thr:
            break
        if _overlap(polys[k], m) > nms_frac:
            continue
        out.append(polys[k])
        cv2.polylines(m, [np.round(polys[k]).astype(np.int32)], False, 1, thickness=2 * nms_r + 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--probs"); ap.add_argument("--split", default="train")
    ap.add_argument("--out"); ap.add_argument("--cfg", default="{}")
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31); ap.add_argument("--save-xy", default="")
    ap.add_argument("--target", default="bin"); ap.add_argument("--label-tol", type=float, default=8.0)
    a = ap.parse_args()
    cfg = json.loads(a.cfg)
    res = collect(a.probs, a.split, cfg)
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    if a.save_xy:
        np.savez(a.save_xy, X=X, y=y)
    if a.target == "reg":
        from sklearn.ensemble import HistGradientBoostingRegressor
        yr = -np.minimum(y, 24.0)
        clf = HistGradientBoostingRegressor(max_iter=a.iters, learning_rate=a.lr, max_leaf_nodes=a.leaves, random_state=0)
        clf.fit(X, yr)
        pickle.dump({"clf": clf, "cfg": cfg, "target": "reg"}, open(a.out, "wb")); print("reg done"); sys.exit()
    y = (y <= a.label_tol).astype(np.int8)
    print("traces", len(y), "positives", int(y.sum()))
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=a.lr, max_leaf_nodes=a.leaves, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=30, random_state=0)
    clf.fit(X, y)
    print("iters", clf.n_iter_)
    pickle.dump({"clf": clf, "cfg": cfg}, open(a.out, "wb"))



# ---------------- round 4: candidates from several arm-centre maps, features on the first ----------------
def candidates_multi(maps, p_disc, cfg):
    """Candidate pool = union of candidates(m) over the maps; every trace is described on maps[0]."""
    polys, meta = candidates(maps[0], p_disc, cfg)
    polys = list(polys)
    seed, sid, vthr, src = list(meta["seed"]), list(meta["seed_id"]), list(meta["var_thr"]), list(meta["src"])
    ta, tb = list(meta["trim_a"]), list(meta["trim_b"])
    nxt = (max(sid) + 1) if sid else 0
    for k, mk in enumerate(maps[1:], 1):
        p2, m2 = candidates(mk, p_disc, cfg)
        for j, q in enumerate(p2):
            polys.append(q); seed.append(float(_sample(meta["R"], np.asarray(q, np.float32)[:1])[0]))
            sid.append(nxt + m2["seed_id"][j]); vthr.append(m2["var_thr"][j]); src.append(m2["src"][j] + 10 * k)
            ta.append(0.0); tb.append(1.0)
        nxt += (max(m2["seed_id"]) + 1) if m2["seed_id"] else 0
    meta = dict(meta, seed=seed, seed_id=sid, var_thr=vthr, src=src, trim_a=ta, trim_b=tb)
    return polys, meta


def add_tb_candidates(polys, meta, T, Bm, cfg):
    """Round 6: append disc-free tip-peak -> base-peak minimal paths (tbcand.tb_paths) on the smoothed primary map."""
    from tbcand import tb_paths
    new = tb_paths(meta["R"], T, Bm, t_tip=cfg.get("tb_t", 0.35), t_base=cfg.get("tb_t", 0.35), k_base=cfg.get("tb_k", 1))
    polys = list(polys) + new
    nxt = (max(meta["seed_id"]) + 1) if len(meta["seed_id"]) else 0
    meta = dict(meta, seed=list(meta["seed"]) + [float(_sample(meta["R"], q[:1])[0]) for q in new],
                seed_id=list(meta["seed_id"]) + list(range(nxt, nxt + len(new))), var_thr=list(meta["var_thr"]) + [-7.0] * len(new),
                src=list(meta["src"]) + [7] * len(new), trim_a=list(meta["trim_a"]) + [0.0] * len(new),
                trim_b=list(meta["trim_b"]) + [1.0] * len(new))
    return polys, meta


def union_clf_multi(maps, p_disc, trace_clf=None, clf_thr=0.5, nms_frac=0.5, nms_r=4, tb_maps=None, **cfg):
    import cv2
    if trace_clf not in _CLF_CACHE:
        _CLF_CACHE[trace_clf] = pickle.load(open(trace_clf, "rb"))
    d = _CLF_CACHE[trace_clf]
    ccfg = {**d["cfg"], **{k: v for k, v in cfg.items() if k != "method"}}
    polys, meta = candidates_multi(maps, p_disc, ccfg)
    if tb_maps is not None and ccfg.get("tb_cands"):
        polys, meta = add_tb_candidates(polys, meta, tb_maps[0], tb_maps[1], ccfg)
    if not polys:
        return []
    F = trace_features(polys, meta)
    if tb_maps is not None:  # round 6: px33 tip / base proximity features
        from tbfeat import tb_features, n_peaks
        F = np.concatenate([F, tb_features(polys, tb_maps[0], tb_maps[1], n_peaks(tb_maps[0]))], 1)
    pr = d["clf"].predict_proba(F)[:, 1]
    m = np.zeros(maps[0].shape, np.uint8); out = []
    for k in np.argsort(-pr):
        if pr[k] < clf_thr:
            break
        if _overlap(polys[k], m) > nms_frac:
            continue
        out.append(polys[k])
        cv2.polylines(m, [np.round(polys[k]).astype(np.int32)], False, 1, thickness=2 * nms_r + 1)
    return out
