#!/usr/bin/env python3
"""Val-only tau sweep (NMS 5) for a score branch on cached val inputs.  python tau_sweep.py label=ckpt|h9 ... -> results/tau_sweep.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_tc as T
from eval_ckpt import load_branch
from core import nms_keep, polylines, val_f1
dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
rows = [json.loads(l) for l in open(T.ROOT / "data" / "val.jsonl")]
Vm = T.mm("val"); out_p = HERE / "results" / "tau_sweep.json"
res = json.loads(out_p.read_text()) if out_p.exists() else {}
for spec in sys.argv[1:]:
    lab, ck = spec.split("=")
    br = load_branch(dev, None if ck == "h9" else ck)
    C, Pp = [], []
    with torch.no_grad():
        for b in range(0, len(rows), 16):
            x = T.take(Vm, slice(b, b + 16), dev); C.append(x["ctrl"]); Pp.append(torch.sigmoid(br.logits(*(x[k] for k in T.KEYS))))
    res[lab] = {}
    for tau in (0.26, 0.28, 0.29, 0.30, 0.31, 0.32, 0.34):
        pl = []
        for c, p in zip(C, Pp):
            pl += polylines(c, nms_keep(c, p, tau))
        v = val_f1(pl, rows); res[lab][str(tau)] = dict(f1_8=v[8]["f1"], f1_4=v[4]["f1"], r_8=v[8]["r"], arms=round(float(np.mean([len(q) for q in pl])), 3))
        print(lab, tau, res[lab][str(tau)], flush=True)
out_p.write_text(json.dumps(res, indent=1))
