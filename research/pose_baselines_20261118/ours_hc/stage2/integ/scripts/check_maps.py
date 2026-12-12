"""Compare final/predictor.py ensemble maps with D_hydra's cached ens4e120_tta8 val maps on a few crops."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np, torch
from PIL import Image
B = Path("$CAMPAIGN")
fin = B / "ours_hc/stage2/final"
spec = importlib.util.spec_from_file_location("p", fin / "predictor.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = json.load(open(sys.argv[1])); cache = Path(sys.argv[2])
P = m.Predictor("cuda", **cfg)
rows = [json.loads(l) for l in open(B / "data/val.jsonl")][:8]
imgs = [np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows]
x = P.hydras[0].preprocess_batch(imgs).to(P.device)
raw = P.maps(x).cpu()
for k, r in enumerate(rows):
    c = torch.load(cache / f"{r['uid']}.pt")
    d = (raw[k] - c["raw"]).abs()
    print(r["uid"], "geom max", float(d[:10].max()), "mean", float(d[:10].mean()), "emb max", float(d[10:].max()), "x", float((x[k].cpu() - c["x"].float()).abs().max()))
