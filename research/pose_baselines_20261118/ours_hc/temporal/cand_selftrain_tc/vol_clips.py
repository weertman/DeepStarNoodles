#!/usr/bin/env python3
"""Diagnostic (not used for selection): per-proposal score volatility on the evaluation clips and on the unlabelled
training runs, for H9 and fine-tuned checkpoints, with links FIXED from H9's probs (same pairs for every model).

python vol_clips.py label=ckpt[:which] ...   (label 'h9' = H9's own branch)  -> results/vol_clips.json (appended)
Metrics per set: med / mean |dp| of linked proposals with p in [0.1, 0.6] in either frame (H9's p decides the subset),
threshold crossings (tau 0.31) of linked proposals per transition.
"""
import json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_tc as T  # noqa: E402
from eval_ckpt import load_branch  # noqa: E402
sys.path.insert(0, str(HERE.parent / "harness"))
from common import clip_frames, available_clips  # noqa: E402


def clip_meta(c):
    fr = clip_frames(c)
    crops = [f["crop"] for f in fr]
    dt = 0.5 if c.startswith("flip") else 1.0
    nxt = np.array([i + 1 < len(fr) and abs(fr[i + 1]["time_s"] - fr[i]["time_s"] - dt) < 0.01 for i in range(len(fr))])
    return crops, nxt


def main():
    dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
    specs = [s.split("=") for s in sys.argv[1:]]
    sets = {f"clip_{c}": clip_meta(c) for c in available_clips()}
    _, run, crops_u, nxt_u, _ = T.unlab_index()
    sets["unlab"] = (crops_u, nxt_u)
    br9 = load_branch(dev)
    out_p = HERE / "results" / "vol_clips.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name, (crops, nxt) in sets.items():
        M = T.mm(name)
        p9 = T.probs_all(br9, M, dev, bs=16)
        pp, pn, _, _ = T.relink_fast(p9, M, crops, nxt, 4.0, dev)
        for label, ck in specs:
            if label == "h9":
                p = p9
            else:
                path, _, which = ck.partition(":")
                p = T.probs_all(load_branch(dev, path, which or "ema"), M, dev, bs=16)
            d, cross, ntr, near = [], 0, 0, 0
            for i in np.nonzero(nxt)[0]:
                lk = pn[i]; ok = lk >= 0
                a9, b9 = p9[i][ok], p9[i + 1][lk[ok]]
                a, b = p[i][ok], p[i + 1][lk[ok]]
                sel = ((a9 >= .1) & (a9 <= .6)) | ((b9 >= .1) & (b9 <= .6))
                d.append(np.abs(a - b)[sel]); cross += int(((a >= T.TAU) != (b >= T.TAU)).sum()); ntr += 1
                near += int(((p[i] > T.TAU - .1) & (p[i] < T.TAU + .1)).sum())
            d = np.concatenate(d)
            res.setdefault(label, {})[name] = dict(med_dp=round(float(np.median(d)), 4), mean_dp=round(float(d.mean()), 4),
                                                    cross_per_tr=round(cross / ntr, 3), near_tau_per_frame=round(near / ntr, 2))
            print(label, name, res[label][name], flush=True)
    out_p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
