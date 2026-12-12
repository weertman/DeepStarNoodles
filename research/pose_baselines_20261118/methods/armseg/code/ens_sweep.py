#!/usr/bin/env python3
"""Ensemble / flip-TTA sweep: run several members (weights, imgsz, flip) once on val at low conf, then fuse and score.

    venv/bin/python code/ens_sweep.py --exp ens --tag e003e006 \
        --members '[{"weights":"runs/e003/weights/final_ep36.pt","imgsz":768},{"weights":"runs/e006/weights/final30.pt","imgsz":512}]' \
        --grid '{"fuse":["cat","vote"],"conf":[0.15,0.2,0.25],"mask_nms":[0.3]}'

Fusion (masks sorted by score over all members):
  cat : plain greedy mask NMS over the pooled masks, conf on each member's own score.
  vote: greedy clustering; a leader absorbs every unassigned mask with IoU > mask_nms; fused score =
        sum over members of the best absorbed score of that member / n_members (agreement-weighted, like WBF);
        keep clusters with fused score >= conf; mask = leader's mask (fmask "top") or the pixel majority of the
        members' best masks (fmask "avg").
"""
import argparse, itertools, json, pickle, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P

ROOT = Path("/workspace/pb/methods/armseg"); PB = Path("/workspace/pb")
G = {}


def unpack(b):
    return np.unpackbits(b)[:512 * 512].reshape(512, 512).astype(bool)


def work(args):
    i, cfg = args
    masks, scores, mid, iou = G["data"][i]
    if masks is None:
        return []
    M = G["M"]
    w = np.asarray(cfg.get("weights_m") or [1.0] * M, float)
    if cfg["fuse"] == "cat":
        sel = np.nonzero(scores >= cfg["conf"])[0]
        keep, sup = [], np.zeros(len(scores), bool)
        for j in sel:
            if sup[j]:
                continue
            keep.append(j); sup |= iou[j].toarray().ravel() > cfg["mask_nms"]
        fm = [unpack(masks[j]) for j in keep]
    else:
        floor = cfg.get("mconf", 0.05)
        cand = np.nonzero(scores >= floor)[0]
        used = np.zeros(len(scores), bool); used[scores < floor] = True
        fm, fs = [], []
        for j in cand:
            if used[j]:
                continue
            mem = np.nonzero((~used) & (iou[j].toarray().ravel() > cfg["mask_nms"]))[0]
            mem = np.union1d(mem, [j])
            used[mem] = True
            best = {}
            for k in mem:                       # best (highest-score) member per model
                if mid[k] not in best or scores[k] > scores[best[mid[k]]]:
                    best[mid[k]] = k
            s = sum(w[m] * scores[k] for m, k in best.items()) / w.sum()
            if s < min(cfg["conf"], cfg.get("conf_short", 1.0)):
                continue
            if cfg.get("fmask", "top") == "avg" and len(best) > 1:
                acc = sum(w[m] * unpack(masks[k]).astype(np.float32) for m, k in best.items())
                fm.append(acc >= cfg.get("fmask_thr", 0.5) * sum(w[m] for m in best))
            else:
                fm.append(unpack(masks[j]))
            fs.append(s)
        o = np.argsort(-np.asarray(fs)) if fs else []
        fm = [fm[k] for k in o]; fs = [fs[k] for k in o]
        if cfg.get("conf_short", 1.0) < cfg["conf"]:
            return P.short_conf_filter([P.centreline(m, cfg) for m in fm], fs, cfg)
    return [p for p in (P.centreline(m, cfg) for m in fm) if p is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="ens"); ap.add_argument("--tag", default="")
    ap.add_argument("--members", required=True, help='JSON list of {"weights","imgsz","flip" (none|h|v|hv)}')
    ap.add_argument("--min-conf", type=float, default=0.05); ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--grid", default="{}"); ap.add_argument("--base", default='{"extend":0,"far_ratio":3}')
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--load-floor", type=float, default=0.0, help="drop cached member masks below this score at load")
    ap.add_argument("--bs", type=int, default=16, help="inference batch size for uncached members")
    ap.add_argument("--cache-only", action="store_true", help="only compute missing member caches, no fusion")
    a = ap.parse_args()
    import os
    if os.environ.get("ARMSEG_MEMFRAC") and torch.cuda.is_available():   # stay inside our share of the shared GPU
        torch.cuda.set_per_process_memory_fraction(float(os.environ["ARMSEG_MEMFRAC"]))
    rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
    imgs = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]
    members = json.loads(a.members)
    per = [[] for _ in rows]
    t = time.time()
    cdir = ROOT / "runs" / "ens" / "cache"; cdir.mkdir(parents=True, exist_ok=True)
    for mi, mem in enumerate(members):
        key = f'{mem["weights"].replace("/", "_")}_{mem["imgsz"]}_{mem.get("flip", "none")}_{a.min_conf}_{a.iou}_{a.max_det}.pkl'
        if a.cache_only and (cdir / key).exists():
            print("cached", key, flush=True); continue
        if (cdir / key).exists():                 # cached raw member output (packed masks, scores) per crop
            for k, (pk, s) in enumerate(pickle.load(open(cdir / key, "rb"))):
                if pk is not None:
                    keep = s >= a.load_floor             # drop the lowest-score masks to bound host RAM
                    if keep.any():
                        per[k].append((pk[keep], s[keep], np.full(int(keep.sum()), mi)))
            print("cached", key, flush=True)
            continue
        store = [(None, None)] * len(imgs)
        pr = P.Predictor("cuda", weights=str(ROOT / mem["weights"]), imgsz=mem["imgsz"], conf=a.min_conf, iou=a.iou, max_det=a.max_det)
        code = mem.get("flip", "none"); tr = code.startswith("t"); code = code[1:] if tr else code
        fl = {"none": (), "": (), "h": (1,), "v": (0,), "hv": (0, 1)}[code]
        for k in range(0, len(imgs), a.bs):
            batch = [im.transpose(1, 0, 2) if tr else im for im in imgs[k:k + a.bs]]
            batch = [np.ascontiguousarray(np.flip(im, axis=fl)) if fl else np.ascontiguousarray(im) for im in batch]
            for q, (m, s) in enumerate(pr.raw(batch)):
                if m is None:
                    continue
                if fl:
                    m = torch.flip(m, dims=tuple(d + 1 for d in fl))
                if tr:
                    m = m.transpose(1, 2).contiguous()
                pk = np.packbits(m.flatten(1).cpu().numpy(), axis=1); sc = s.float().cpu().numpy()
                store[k + q] = (pk, sc)
                if not a.cache_only:
                    per[k + q].append((pk, sc, np.full(len(s), mi)))
        del pr; torch.cuda.empty_cache()
        pickle.dump(store, open(cdir / key, "wb"))
    if a.cache_only:
        print("cache-only done", round(time.time() - t, 1)); return
    data = []
    for i in range(len(per)):
        lst, per[i] = per[i], None               # free the per-member copies as we go (pod memory limit 50 GB)
        if not lst:
            data.append((None, None, None, None)); continue
        pk = np.concatenate([x[0] for x in lst]); s = np.concatenate([x[1] for x in lst]); mid = np.concatenate([x[2] for x in lst])
        o = np.argsort(-s, kind="stable"); pk, s, mid = pk[o], s[o], mid[o]
        f = torch.from_numpy(np.unpackbits(pk, axis=1)[:, :512 * 512]).cuda().float()
        inter = (f @ f.T).float(); ar = f.float().sum(1)
        iou = inter / (ar[:, None] + ar[None] - inter).clamp(min=1)
        iou[iou < 0.1] = 0                     # sparse on host (pod RAM limit 50 GB); fusion thresholds are >= 0.1
        iou = csr_matrix(iou.cpu().numpy())
        del f, inter
        data.append((pk, s, mid, iou))
        del lst
    t_inf = time.time() - t
    G["data"] = data; G["M"] = len(members)
    base = {**P.DEFAULTS, **json.loads(a.base)}
    grid = json.loads(a.grid); keys = list(grid)
    out = ROOT / "runs" / a.exp / "sweep"; out.mkdir(parents=True, exist_ok=True)
    results = []
    with Pool(a.procs) as pool:
        for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            cfg = {**base, **dict(zip(keys, vals))}
            polys = pool.map(work, [(i, cfg) for i in range(len(rows))], chunksize=4)
            polys = [P.finalize(p, cfg) for p in polys]
            tag = (a.tag + "_" if a.tag else "") + "_".join(f"{k}{v}" for k, v in zip(keys, vals)).replace(" ", "")
            pf = out / f"{tag}.json"
            pf.write_text(json.dumps({r["uid"]: [np.round(p, 2).tolist() for p in ps] for r, ps in zip(rows, polys)}))
            mf = out / f"{tag}.metrics.json"
            subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(pf), "--split", "val", "--out", str(mf)],
                           check=True, stdout=subprocess.DEVNULL, cwd=str(PB))
            m = json.loads(mf.read_text())
            results.append((m["f1"], tag))
            print(f"{tag:55s} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} gF1 {m['group_macro_f1']:.4f} "
                  f"[{m['by_arm_count']['3-7']['f1']:.3f} {m['by_arm_count']['8-12']['f1']:.3f} {m['by_arm_count']['13+']['f1']:.3f}] "
                  f"ch {m['chamfer_median_px']}", flush=True)
    results.sort(key=lambda x: -x[0])
    print("BEST", results[0][1], results[0][0], "raw inference s", round(t_inf, 1))


if __name__ == "__main__":
    main()
