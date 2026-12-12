#!/usr/bin/env python3
"""Apply a trained heads.pt (train_heads.py) to collected candidate sets.
    predict_heads.py --heads runs/NAME --data tta8_val tta8_train1000 --out-dir runs/NAME_on_tta8
Writes <out-dir>/pred_val.npz for the first set (evalh's input name) and pred_<set>.npz for every set."""
import argparse, pickle, sys, shutil
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_heads as TH, heads as H  # noqa

ap = argparse.ArgumentParser(); ap.add_argument("--heads", required=True); ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out-dir", required=True); a = ap.parse_args()
ck = torch.load(HERE / a.heads / "heads.pt", map_location="cpu", weights_only=False); ar = ck["args"]
uh, up = not ar["no_hidden"], not ar["no_patch"]
eb, et = H.EndHead(use_hidden=uh, use_patch=up), H.EndHead(use_hidden=uh, use_patch=up)
nq = ck["q"]["mlp.6.weight"].shape[0]
q = H.QualHead(len(TH.COLS), use_hidden=uh, use_patch=up, n_out=nq)
for m, k in ((eb, "eb"), (et, "et"), (q, "q")): m.load_state_dict(ck[k]); m.cuda().eval()
out = HERE / a.out_dir; out.mkdir(parents=True, exist_ok=True)
for i, s in enumerate(a.data):
    D = pickle.load(open(HERE / f"data/{s}.pkl", "rb")); P = TH.predict((eb, et, q), TH.tens(D, "cpu"))
    np.savez(out / f"pred_{s}.npz", **P)
    if i == 0: shutil.copy(out / f"pred_{s}.npz", out / "pred_val.npz")
    print(s, len(P["q"]), flush=True)
