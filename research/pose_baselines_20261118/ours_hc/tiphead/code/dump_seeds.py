#!/usr/bin/env python3
"""Tip seeds {uid: (n,3) x, y, score} for val and train1000 from a trained tip head (or the published tip map).

  $PY dump_seeds.py --head ../runs/NAME/head_e08.pt --out ../seeds/NAME_e08 [--nms-px 0]
  $PY dump_seeds.py --published --out ../seeds/published      # deepstarnoodles find_peaks(sigmoid tip, 0.05, NMS 4)
Inputs are the stage-1 caches' preprocessed images (cache_val / cache_train1000 "x"), i.e. what the tracer reads.
Also writes val point metrics (evalpts.full_report) to <out>/val_points.json.
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiplib, evalpts  # noqa: E402
from deepstarnoodles.decode import find_peaks  # noqa: E402
B = tiplib.B


def uids(split):
    f = {"val": B / "data/val.jsonl", "train1000": B / "data/train_sub1000.jsonl"}[split]
    return [json.loads(l)["uid"] for l in open(f)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--head"); ap.add_argument("--published", action="store_true")
    ap.add_argument("--cache-root", help="with --published: read raw[9] from <root>/val and <root>/train1000 (another Hydra's eval_seeds cache)")
    ap.add_argument("--out", required=True); ap.add_argument("--nms-px", type=float, default=0.0)
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--save-logits", action="store_true", help="full-mode head: also write <out>/<split>.npz (uids, f16 512-px tip logits)")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = "cuda"
    cache = {"val": B / "ours_hc/cache_val", "train1000": B / "ours_hc/cache_train1000"}
    if a.cache_root: cache = {"val": Path(a.cache_root) / "val", "train1000": Path(a.cache_root) / "train1000"}
    SD = {}   # --published: points for the report with the head decode (NMS 3, 5x5 centroid) as in the T1 table
    if not a.published:
        ck = torch.load(a.head, map_location="cpu"); mode = ck["mode"]
        trunk = tiplib.load_trunk(dev); head = tiplib.TipHead(mode).to(dev); head.load_state_dict(ck["head"]); head.eval()
    for split in ("val", "train1000"):
        U = uids(split); S = {}; LG = []
        for i in range(0, len(U), 16):
            d = [torch.load(cache[split] / f"{u}.pt") for u in U[i:i + 16]]
            if a.published:
                for u, e in zip(U[i:i + 16], d):
                    h = torch.sigmoid(e["raw"][9]).numpy()
                    S[u] = find_peaks(h, max(a.thr, 0.05), 4).astype(np.float32)
                    if split == "val": SD[u] = tiplib.decode(e["raw"][9][None].numpy(), "full", thr=a.thr)
                continue
            x = torch.stack([e["x"] for e in d]).to(dev).float()
            with torch.no_grad():
                y = head(tiplib.trunk_features(trunk, x)).float().cpu().numpy()
            for u, v in zip(U[i:i + 16], y): S[u] = tiplib.decode(v, mode, thr=a.thr, nms_px=a.nms_px)
            if a.save_logits: LG.append(y[:, 0].astype(np.float16))
        pickle.dump(S, open(out / f"{split}.pkl", "wb"))
        if LG: np.savez(out / f"{split}.npz", uids=np.array(U), logits=np.concatenate(LG))
        print(split, len(S), "crops", sum(len(v) for v in S.values()), "seeds >= thr", flush=True)
        if split == "val":
            rep = evalpts.full_report(SD if SD else S); json.dump(rep, open(out / "val_points.json", "w"), indent=1)
            print(evalpts.line(rep, str(out.name)), flush=True)
        else:   # train1000 tip recall (train-val gap of the head), kp protocol without strata
            import kp
            rows = [json.loads(l) for l in open(B / "data/train_sub1000.jsonl")]
            tot = {r: [0, 0, 0] for r in (4, 8)}
            for r_ in rows:
                g = np.array([a_[-1] for a_ in r_["arms_raw"]], float).reshape(-1, 2)
                for thr in (0.2,):
                    P = S[r_["uid"]]; P = P[P[:, 2] >= thr]
                    for rad in (4, 8):
                        pi, gi, _ = kp.match(P, g, rad); tot[rad][0] += len(pi); tot[rad][1] += len(P); tot[rad][2] += len(g)
            print("train1000 @thr0.2 (no ignore drop):", {rad: dict(p=round(t[0] / max(t[1], 1), 4), r=round(t[0] / max(t[2], 1), 4)) for rad, t in tot.items()}, flush=True)


if __name__ == "__main__":
    main()
