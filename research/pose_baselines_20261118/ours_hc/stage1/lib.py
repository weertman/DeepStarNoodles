"""Shared loaders for the stage-1 integration (lens code imported read-only)."""
import sys, pickle, json
from pathlib import Path
import numpy as np, torch
B = Path("$CAMPAIGN")
L = B / "ours_hc/lenses"
for p in [B / "ours_hc", L / "rescore", L / "bases", L / "shape", L / "dedup"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import hc
ST = B / "ours_hc/stage1"

def iter_raw(split, uids):
    d = hc.SPLITS[split][1]
    for u in uids:
        yield u, torch.load(d / f"{u}.pt")["raw"]

def load_dump(split, tag):
    return pickle.load(open(ST / f"dumps/{split}_{tag}.pkl", "rb"))

def nnz(x): return np.nan_to_num(x, nan=0, posinf=99, neginf=-99)
