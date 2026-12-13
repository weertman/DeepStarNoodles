#!/usr/bin/env python3
"""Run one model once on val (low conf), then sweep post-processing and score each setting with harness/score.py.

    venv/bin/python code/sweep.py --exp e001 --weights runs/e001/weights/best.pt --grid '{"conf":[0.2,0.3],"mask_nms":[0.3,0.5]}'
Writes runs/<exp>/sweep/<tag>.json (preds) + .metrics.json and prints a table; the best by F1 -> runs/<exp>/best_post.json
"""
import argparse, itertools, json, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P

ROOT = Path("/workspace/pb/methods/armseg"); PB = Path("/workspace/pb")
G = {}


def work(args):
    i, cfg = args
    masks, scores, ov = G["data"][i]
    if masks is None:
        return []
    iou = ov[1] if cfg.get("nms_mode", "iou") == "iom" else ov[0]
    sel = np.nonzero(scores >= cfg["conf"])[0]
    keep = []
    if cfg["mask_nms"] < 1:
        sup = np.zeros(len(scores), bool)
        for j in sel:                       # sel is already score-sorted (descending)
            if sup[j]:
                continue
            keep.append(j); sup |= iou[j] > cfg["mask_nms"]
    else:
        keep = list(sel)
    polys = [p for p in (P.centreline(np.unpackbits(masks[j])[:512 * 512].reshape(512, 512).astype(bool), cfg) for j in keep) if p is not None]
    return polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=512); ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--grid", default="{}"); ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--tag", default=""); ap.add_argument("--base", default="{}")
    ap.add_argument("--iou", type=float, default=0.7); ap.add_argument("--retina", type=int, default=1); ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cuda or cpu (cpu keeps snapshot scoring off the shared GPU)")
    ap.add_argument("--raw", default="{}", help="extra Predictor config affecting the raw pass, e.g. mask_thr, box_pad")
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(16)
    rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
    imgs = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]
    pr = P.Predictor(a.device, weights=str(ROOT / a.weights), imgsz=a.imgsz, conf=a.min_conf, iou=a.iou, retina=bool(a.retina), tta=a.tta, **json.loads(a.raw))
    t = time.time(); data = []
    for k in range(0, len(imgs), 16):
        for m, s in pr.raw(imgs[k:k + 16]):
            if m is None:
                data.append((None, None, None)); continue
            o = torch.argsort(s, descending=True); m = m[o]; s = s[o]
            f = m.flatten(1).float() if m.is_cuda else m.flatten(1).to(torch.float16).float(); inter = f @ f.T; ar = f.sum(1)
            iou = (inter / (ar[:, None] + ar[None] - inter).clamp(min=1)).cpu().numpy()
            iom = (inter / torch.minimum(ar[:, None], ar[None]).clamp(min=1)).cpu().numpy()
            data.append((np.packbits(m.flatten(1).cpu().numpy(), axis=1), s.float().cpu().numpy(), (iou, iom)))
    t_inf = time.time() - t
    G["data"] = data
    base = {**P.DEFAULTS, **json.loads(a.base)}
    grid = json.loads(a.grid)
    keys = list(grid)
    out = ROOT / "runs" / a.exp / "sweep"; out.mkdir(parents=True, exist_ok=True)
    results = []
    with Pool(a.procs) as pool:
        for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            cfg = {**base, **dict(zip(keys, vals))}
            polys = pool.map(work, [(i, cfg) for i in range(len(rows))], chunksize=4)
            polys = [P.finalize(p, cfg) for p in polys]
            tag = (a.tag + "_" if a.tag else "") + "_".join(f"{k}{v}" for k, v in zip(keys, vals)) or "default"
            pf = out / f"{tag}.json"
            pf.write_text(json.dumps({r["uid"]: [np.round(p, 2).tolist() for p in ps] for r, ps in zip(rows, polys)}))
            mf = out / f"{tag}.metrics.json"
            subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(pf), "--split", "val", "--out", str(mf)],
                           check=True, stdout=subprocess.DEVNULL, cwd=str(PB))
            m = json.loads(mf.read_text())
            results.append((m["f1"], tag, cfg, m))
            print(f"{tag:40s} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} gF1 {m['group_macro_f1']:.4f} "
                  f"[{m['by_arm_count']['3-7']['f1']:.3f} {m['by_arm_count']['8-12']['f1']:.3f} {m['by_arm_count']['13+']['f1']:.3f}] "
                  f"ch {m['chamfer_median_px']} cntMAE {m['arm_count_mae']}", flush=True)
    results.sort(key=lambda x: -x[0])
    f1, tag, cfg, m = results[0]
    bp = ROOT / "runs" / a.exp / "best_post.json"
    prev = json.loads(bp.read_text()) if bp.exists() else None
    if prev is None or prev["metrics"]["f1"] < f1:
        bp.write_text(json.dumps({"tag": tag, "cfg": {**cfg, "weights": str(ROOT / a.weights), "imgsz": a.imgsz, "iou": a.iou, "retina": bool(a.retina), "tta": a.tta, **json.loads(a.raw)},
                                  "metrics": m, "infer_s_val_raw": round(t_inf, 1)}, indent=1))
    print("BEST", tag, f1, "raw inference s", round(t_inf, 1))


if __name__ == "__main__":
    main()
