#!/usr/bin/env python3
"""Run a DLC snapshot on val, cache raw assemblies, grid-search post-processing (val), write the best
predictions JSON and score it with harness/score.py.

    python evaluate.py --cfg cfg.json --out runs/<exp>/eval [--grid] [--raw cached_raw.pkl]
cfg.json: Predictor kwargs (proj, shuffle, snapshot, predictor, assembler, pthr, ...).
"""
import argparse, itertools, json, os, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PB = Path(os.environ.get("PB_ROOT", "/workspace/pb"))   # PB_ROOT=<local base> to run the grid off-pod
sys.path.insert(0, str(PB / "core_snapshot"))
from deepstarnoodles.evaluate_decode import match_arms, _resample_polyline  # noqa: E402
from predictor import poses_to_arms  # noqa: E402


def fast_tp(dec, gt, tol=8.0):
    """Same greedy closest-first one-to-one matching as match_arms, with vectorised Chamfer."""
    if not dec or not gt:
        return 0
    dd = [_resample_polyline(d, spacing=2.0) for d in dec]
    D = np.concatenate(dd); G = np.concatenate(gt)
    ds = np.r_[0, np.cumsum([len(x) for x in dd])[:-1]]; gs = np.r_[0, np.cumsum([len(x) for x in gt])[:-1]]
    D = D.astype(np.float64); G = G.astype(np.float64)
    d2 = np.maximum((D * D).sum(1)[:, None] + (G * G).sum(1)[None, :] - 2.0 * D @ G.T, 0.0)
    a = np.sqrt(np.minimum.reduceat(d2, gs, axis=1))            # (nD, nGarms): dec pt -> nearest in gt arm j
    b = np.sqrt(np.minimum.reduceat(d2, ds, axis=0))            # (nDarms, nG)
    ma = np.add.reduceat(a, ds, axis=0) / np.array([len(x) for x in dd])[:, None]
    mb = np.add.reduceat(b, gs, axis=1) / np.array([len(x) for x in gt])[None, :]
    c = 0.5 * (ma + mb)
    tp = 0; used_d = set(); used_g = set()
    for k in np.lexsort((np.arange(c.size) % c.shape[1], np.arange(c.size) // c.shape[1], c.ravel())):
        i, j = divmod(int(k), c.shape[1])
        if c[i, j] > tol:
            break
        if i in used_d or j in used_g:
            continue
        tp += 1; used_d.add(i); used_g.add(j)
    return tp


def f1_of(rows, arms_per_img):
    tp = fp = fn = 0
    for r, arms in zip(rows, arms_per_img):
        gt = r["_gt"] if "_gt" in r else [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [a.astype(np.float32) for a in arms if len(a) >= 2]
        t = fast_tp(dec, gt)
        tp += t; fp += len(dec) - t; fn += len(gt) - t
    p = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return 2 * p * rc / max(p + rc, 1e-9), p, rc


_G = None


def _grid_one(d):
    rows, raw = _G
    f, p, r = f1_of(rows, [[x for x, _ in poses_to_arms(q, **d)] for q in raw])
    return (f, p, r, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--grid", action="store_true"); ap.add_argument("--raw")
    ap.add_argument("--grid-full", action="store_true", help="the round-1 grid (256 settings); default is a 24-setting grid "
                    "around the settings round 1 selected")
    ap.add_argument("--pool", type=int, default=4, help="grid worker processes (pose-c has a 7.65-CPU quota shared "
                    "with training; run big grids off-pod from raw.pkl)")
    ap.add_argument("--grid-dekr", action="store_true", help="grid for DEKR outputs (lower thresholds, Chamfer dedupe)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.cfg).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(PB / "data" / "val.jsonl")]
    for r in rows:
        r["_gt"] = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    if a.raw:
        raw = pickle.load(open(a.raw, "rb")); t_inf = None
    else:
        import importlib
        Predictor = importlib.import_module(cfg.get("module", "predictor")).Predictor
        pred = Predictor("cuda", **cfg)
        imgs = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]
        t = time.time(); raw = []
        for i in range(0, len(imgs), 16):
            raw += pred.raw(imgs[i:i + 16])
            if cfg.get("module") == "ctd_predictor":
                raw[-16:] = [np.nan_to_num(q, nan=-1.0) for q in raw[-16:]]
        t_inf = time.time() - t
        pickle.dump(raw, open(out / "raw.pkl", "wb"))
        print("snapshot", pred.snapshot, "inference s", round(t_inf, 1), "crops/s", round(len(imgs) / t_inf, 1))
    pp = {k: cfg[k] for k in ("pthr", "min_kpts", "dedupe_px", "smooth", "extend_base", "ring_px", "max_ext_px", "f0",
                                    "extrap_base", "arm_thr")
          if k in cfg}
    if a.grid:
        from multiprocessing import Pool
        K = raw[0].shape[1]
        f0 = cfg.get("f0", 0.0)
        bases = [dict(extend_base=False), dict(extend_base=True, ring_px=8.0)]
        if f0 > 0:
            bases = [dict(extrap_base=True, f0=f0), dict(extend_base=True, ring_px=8.0, f0=f0),
                     dict(extend_base=True, ring_px=16.0, f0=f0)]
        grid = [dict(pthr=pt, min_kpts=mk, dedupe_px=dd, smooth=sm, arm_thr=at, **bm)
                for pt, mk, dd, sm, at, bm in itertools.product(
                    [0.02, 0.1, 0.2, 0.3], sorted({2, 3, max(2, K // 2), max(2, K - 2)}), [0.0, 5.0], [2],
                    [0.0, 0.3, 0.4, 0.5], bases)]
        if not a.grid_full:
            grid = [dict(pthr=pt, min_kpts=mk, dedupe_px=dd, smooth=2, arm_thr=at, extend_base=True, ring_px=8.0)
                    for pt, mk, dd, at in itertools.product([0.02, 0.2], [3, 4], [0.0, 5.0], [0.3, 0.4, 0.5])]
        if not a.grid_full:
            grid = [dict(pthr=pt, min_kpts=mk, dedupe_px=dd, smooth=2, arm_thr=at, extend_base=True, ring_px=8.0)
                    for pt, mk, dd, at in itertools.product([0.02, 0.2], [3, 4], [0.0, 5.0], [0.3, 0.4, 0.5])]
        if a.grid_dekr:   # DEKR: every arm has all K regressed points; scores are centre (x heatmap) scores
            grid = [dict(pthr=pt, min_kpts=mk, dedupe_px=dd, smooth=2, arm_thr=at, extend_base=False)
                    for pt, mk, dd, at in itertools.product([0.0, 0.05, 0.1, 0.2], [4, 6], [0.0, 5.0, 8.0],
                                                            [0.0, 0.1, 0.2, 0.3])]
        if cfg.get("module") == "ctd_predictor":   # CTD scores are per arm (rescaled by DLC), so pthr = arm score
            grid = [dict(pthr=pt, min_kpts=2, dedupe_px=dd, smooth=2, arm_thr=0.0, **bm)
                    for pt, dd, bm in itertools.product([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
                                                        [0.0, 4.0, 6.0, 8.0, 10.0], bases)]
        global _G
        _G = (rows, raw)
        with Pool(a.pool) as pool:
            res = pool.map(_grid_one, grid)
        res.sort(key=lambda x: -x[0])
        for f, p, r, d in res[:8]:
            print(f"F1 {f:.4f} P {p:.4f} R {r:.4f} {d}")
        pp = res[0][3]
        (out / "grid.json").write_text(json.dumps([[f, p, r, d] for f, p, r, d in res], indent=0))
    preds = {r["uid"]: [np.round(x, 3).tolist() for x, _ in poses_to_arms(q, **pp)] for r, q in zip(rows, raw)}
    (out / "preds_val.json").write_text(json.dumps(preds))
    (out / "postproc.json").write_text(json.dumps(pp))
    subprocess.run([sys.executable, str(PB / "harness" / "score.py"), "--pred",
                    str(out / "preds_val.json"), "--split", "val", "--out", str(out / "metrics.json")],
                   check=True, stdout=subprocess.DEVNULL)
    m = json.loads((out / "metrics.json").read_text())
    print(json.dumps({k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1", "chamfer_median_px",
                                         "arm_count_mae")}), json.dumps(m["by_arm_count"]), "postproc", pp,
          "infer_s", t_inf)


if __name__ == "__main__":
    main()
