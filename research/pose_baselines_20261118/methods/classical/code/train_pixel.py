"""Train a pixel classifier (gradient-boosted trees over the filter bank) on train masks from arms_raw.

python train_pixel.py --out runs/<exp>/model.pkl --n-images 1500 [--tube-r 3 --band 10]
"""
import argparse, json, os, pickle, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from features import compute_features, rasterize_labels, context_features, geo_context, sibling_context, polar_context  # noqa: E402

DATA = Path("$CAMPAIGN/data")
A = None
S1 = None


def _init(stage1, stage1_cfg=""):
    global S1
    if stage1_cfg:
        import os; os.environ['OMP_NUM_THREADS'] = '1'
        from predictor import Predictor
        S1 = Predictor('cpu', threads=1, **json.load(open(stage1_cfg)))
    elif stage1:
        import os; os.environ['OMP_NUM_THREADS'] = '1'
        from predictor import Predictor
        S1 = Predictor('cpu', model=stage1, threads=1)


def work(args):
    i, row = args
    rng = np.random.default_rng(1000 + i)
    img = cv2.cvtColor(cv2.imread(str(DATA / row["image"])), cv2.COLOR_BGR2RGB)
    F = compute_features(img, sigmas=A.sigmas, orient_sigmas=A.orient_sigmas, extra=A.extra)
    if S1 is not None:
        pt, pdd = S1.prob_maps(img)
        F = np.concatenate([F, context_features(pt, pdd)] + ([geo_context(pt, pdd)] if A.geo else [])
                           + ([sibling_context(S1._maps)] if A.stage1_cfg else [])
                           + ([polar_context(pt, pdd)] if getattr(A, "polar", 0) else []), -1)
    lab = rasterize_labels(row, A.tube_r, A.band)
    out_X, out_y = [], []
    # hard negatives: background within 40 px of an arm
    near = np.zeros(lab.shape, np.uint8)
    for a in row["arms_raw"]:
        if len(a) >= 2:
            cv2.polylines(near, [np.round(np.asarray(a)).astype(np.int32)], False, 1, thickness=81)
    if A.target == "dist":
        # round 3: regression target = distance to the nearest annotated centreline, clipped at A.dmax
        cl = np.ones(lab.shape, np.uint8)
        for a in row["arms_raw"]:
            if len(a) >= 2:
                cv2.polylines(cl, [np.round(np.asarray(a)).astype(np.int32)], False, 0, thickness=1)
        DT = np.minimum(cv2.distanceTransform(cl, cv2.DIST_L2, 5), A.dmax).astype(np.float32)
    if A.target == "cdist":
        # round 4: regression target = distance to the disc centre (centroid of the annotated arm bases), clip A.dmax
        bs = np.array([np.asarray(a[0], np.float32) for a in row["arms_raw"] if len(a) >= 1])
        gc = bs.mean(0)
        yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
        DT = np.minimum(np.sqrt((xx - gc[0]) ** 2 + (yy - gc[1]) ** 2), A.dmax).astype(np.float32)
    if A.target == "multi":
        # round 4: one feature pass, three targets (class, centreline distance, separation score) at the sep samples
        cl = np.ones(lab.shape, np.uint8)
        for a in row["arms_raw"]:
            if len(a) >= 2:
                cv2.polylines(cl, [np.round(np.asarray(a)).astype(np.int32)], False, 0, thickness=1)
        DTd = np.minimum(cv2.distanceTransform(cl, cv2.DIST_L2, 5), A.dmax).astype(np.float32)
    if A.target in ("sep", "multi"):
        # round 4: instance-separation target = (1 - d1/dmax)+ * (d2 - d1) / (d2 + d1 + 1), d1/d2 = distance to the
        # nearest / second-nearest annotated arm centreline: 1 on an isolated centreline, ~0 midway between touching arms
        dts = []
        for a in row["arms_raw"]:
            if len(a) >= 2:
                cl = np.ones(lab.shape, np.uint8)
                cv2.polylines(cl, [np.round(np.asarray(a)).astype(np.int32)], False, 0, thickness=1)
                dts.append(cv2.distanceTransform(cl, cv2.DIST_L2, 5))
        dts.append(np.full(lab.shape, 1e3, np.float32)); dts.append(np.full(lab.shape, 1e3, np.float32))
        dd = np.partition(np.stack(dts), 1, axis=0)
        d1, d2 = dd[0], dd[1]
        DT = (np.clip(1 - d1 / A.dmax, 0, 1) * np.clip((d2 - d1) / (d2 + d1 + 1), 0, 1)).astype(np.float32)
        gap = (d1 >= 2) & (d1 <= 8) & ((d2 - d1) / (d2 + d1 + 1) < 0.4) & (lab != 2)
    if A.target == "tb":
        # round 6: tip and base proximity targets (cone 1 - d/dmax around every annotated arm's last / first point)
        H_, W_ = lab.shape
        tipm = np.ones((H_, W_), np.uint8); basem = np.ones((H_, W_), np.uint8)
        for a in row["arms_raw"]:
            if len(a) >= 2:
                q = np.round(np.asarray(a)).astype(int)
                tx, ty = np.clip(q[-1], 0, [W_ - 1, H_ - 1]); bx, by = np.clip(q[0], 0, [W_ - 1, H_ - 1])
                tipm[ty, tx] = 0; basem[by, bx] = 0
        TIP = np.clip(1 - cv2.distanceTransform(tipm, cv2.DIST_L2, 5) / A.dmax, 0, 1).astype(np.float32)
        BAS = np.clip(1 - cv2.distanceTransform(basem, cv2.DIST_L2, 5) / A.dmax, 0, 1).astype(np.float32)
    SPECS = ((1, A.n_tube, None), (2, A.n_disc, None), (0, A.n_bg // 2, near > 0), (0, A.n_bg // 2, None))
    if A.target in ("sep", "multi"):
        SPECS += ((-1, A.n_gap, None),)
    if A.target == "tb":
        SPECS += ((-2, 300, None), (-3, 300, None))  # round 6: extra samples inside the tip / base cones
    for cls, n, extra in SPECS:
        m = (lab == cls) if cls >= 0 else gap if cls == -1 else (TIP > 0) if cls == -2 else (BAS > 0)
        if extra is not None:
            m &= extra
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        k = rng.choice(len(ys), min(n, len(ys)), replace=False)
        out_X.append(F[ys[k], xs[k]])
        if A.target == "tb":
            out_y.append(np.stack([TIP[ys[k], xs[k]], BAS[ys[k], xs[k]]], 1))
        elif A.target == "multi":
            out_y.append(np.stack([lab[ys[k], xs[k]].astype(np.float32), DTd[ys[k], xs[k]], DT[ys[k], xs[k]]], 1))
        elif A.target in ("dist", "cdist", "sep"):
            out_y.append(DT[ys[k], xs[k]])
        else:
            out_y.append(np.full(len(k), cls, np.int8))
    return np.concatenate(out_X), np.concatenate(out_y)


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=1500)
    ap.add_argument("--tube-r", type=int, default=3)
    ap.add_argument("--band", type=int, default=10)
    ap.add_argument("--n-tube", type=int, default=500)
    ap.add_argument("--n-disc", type=int, default=200)
    ap.add_argument("--n-bg", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--sigmas", default="1,2,4,8,16")
    ap.add_argument("--orient-sigmas", default="2,4,8")
    ap.add_argument("--stage1", default="")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--only-first", type=int, default=0, help="use only the seed-0 subset of this size (stage-1 crops)")
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--extra", type=int, default=0, help="add texture/colour-context features")
    ap.add_argument("--skip", type=int, default=0, help="with --only-first: drop the first K crops of the subset (held out for the trace classifier)")
    ap.add_argument("--exclude-first", type=int, default=0, help="exclude the images the stage-1 model saw (its --n-images, seed 0)")
    ap.add_argument("--geo", type=int, default=0, help="add geo_context features of the stage-1 maps (round 3)")
    ap.add_argument("--target", default="cls", help="cls (3 classes) or dist (distance-to-centreline regression)")
    ap.add_argument("--dmax", type=float, default=12.0)
    ap.add_argument("--n-gap", type=int, default=300, help="sep target: extra samples between touching arms")
    ap.add_argument("--polar", type=int, default=0, help="round 5: add polar_context features of the stage-3 map")
    ap.add_argument("--stage1-cfg", default="", help="round 4: JSON Predictor config of a stage-3 multi-map predictor")
    A = ap.parse_args()
    A.sigmas = tuple(float(x) for x in A.sigmas.split(','))
    A.orient_sigmas = tuple(float(x) for x in A.orient_sigmas.split(','))
    rows = [json.loads(l) for l in open(DATA / "train.jsonl")]
    rng = np.random.default_rng(0)
    if A.only_first:
        idx = np.random.default_rng(0).choice(len(rows), A.only_first, replace=False)[A.skip:A.skip + A.n_images]
    elif A.exclude_first:
        ex = set(np.random.default_rng(0).choice(len(rows), A.exclude_first, replace=False).tolist())
        pool_idx = np.array([i for i in range(len(rows)) if i not in ex])
        idx = np.random.default_rng(1).choice(pool_idx, min(A.n_images, len(pool_idx)), replace=False)
    else:
        idx = rng.choice(len(rows), min(A.n_images, len(rows)), replace=False)
    t = time.time()
    with Pool(A.procs, initializer=_init, initargs=(A.stage1, A.stage1_cfg)) as p:
        res = p.map(work, [(int(i), rows[i]) for i in idx], chunksize=4)
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    if A.target == "tb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        print(f"samples {len(y)} feats {X.shape[1]} in {time.time()-t:.0f}s", flush=True)
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        base = A.out[:-4] if A.out.endswith(".pkl") else A.out
        for j, nm in ((0, "tip"), (1, "base")):
            r = HistGradientBoostingRegressor(max_iter=A.iters, max_leaf_nodes=A.leaves, learning_rate=A.lr, early_stopping=True,
                                              validation_fraction=0.05, n_iter_no_change=A.patience, random_state=0).fit(X, y[:, j])
            print(f"{nm} iters {r.n_iter_} R2 {r.score(X[::20], y[::20, j]):.4f}", flush=True)
            pickle.dump({"clf": r, "args": vars(A), "target": "dist"}, open(base + f"_{nm}.pkl", "wb"))
        return
    if A.target == "multi":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        print(f"samples {len(y)} feats {X.shape[1]} in {time.time()-t:.0f}s", flush=True)
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        base = A.out[:-4] if A.out.endswith(".pkl") else A.out
        yc = y[:, 0].astype(np.int8); ok = yc >= 0  # gap samples in the unlabelled band are regression-only
        clf = HistGradientBoostingClassifier(max_iter=A.iters, max_leaf_nodes=A.leaves, learning_rate=A.lr, early_stopping=True,
                                             validation_fraction=0.05, n_iter_no_change=A.patience, random_state=0).fit(X[ok], yc[ok])
        print(f"cls n {ok.sum()} iters {clf.n_iter_} train acc {clf.score(X[ok][::20], yc[ok][::20]):.4f}", flush=True)
        pickle.dump({"clf": clf, "args": vars(A)}, open(base + "_cls.pkl", "wb"))
        for j, nm in ((1, "dist"), (2, "sep")):
            r = HistGradientBoostingRegressor(max_iter=A.iters, max_leaf_nodes=A.leaves, learning_rate=A.lr, early_stopping=True,
                                              validation_fraction=0.05, n_iter_no_change=A.patience, random_state=0).fit(X, y[:, j])
            print(f"{nm} iters {r.n_iter_} R2 {r.score(X[::20], y[::20, j]):.4f}", flush=True)
            pickle.dump({"clf": r, "args": vars(A), "target": "dist"}, open(base + f"_{nm}.pkl", "wb"))
        return
    if A.target not in ("dist", "cdist", "sep"):
        print(f"samples {len(y)} feats {X.shape[1]} class counts {np.bincount(y)} in {time.time()-t:.0f}s", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    t = time.time()
    if A.target in ("dist", "cdist", "sep"):
        print(f"samples {len(y)} feats {X.shape[1]} target mean {y.mean():.2f}", flush=True)
        clf = HistGradientBoostingRegressor(max_iter=A.iters, max_leaf_nodes=A.leaves, learning_rate=A.lr,
                                            early_stopping=True, validation_fraction=0.05, n_iter_no_change=A.patience,
                                            random_state=0)
        clf.fit(X, y)
        print(f"fit {time.time()-t:.0f}s iters {clf.n_iter_} R2 {clf.score(X[::20], y[::20]):.4f}", flush=True)
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        pickle.dump({"clf": clf, "args": vars(A), "target": "dist"}, open(A.out, "wb"))
        return
    clf = HistGradientBoostingClassifier(max_iter=A.iters, max_leaf_nodes=A.leaves, learning_rate=A.lr,
                                         early_stopping=True, validation_fraction=0.05, n_iter_no_change=A.patience, l2_regularization=A.l2,
                                         random_state=0)
    clf.fit(X, y)
    print(f"fit {time.time()-t:.0f}s iters {clf.n_iter_} train acc {clf.score(X[::20], y[::20]):.4f}", flush=True)
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"clf": clf, "args": vars(A)}, open(A.out, "wb"))


if __name__ == "__main__":
    main()
