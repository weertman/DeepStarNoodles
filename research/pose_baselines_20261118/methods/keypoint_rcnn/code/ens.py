#!/usr/bin/env python
"""Model ensemble on val: decode every view of several dump_cands.py files (Viterbi beta), fuse all views of all
models with common.fuse_views (score = sum / n_views).  val only.
    python ens.py out_raw.pt beta fuse_dist cands_a.pt cands_b.pt ..."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fuse_views  # noqa: E402
import redecode_lib as R  # noqa: E402
torch.set_num_threads(2)
out, beta, fd = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
dec = []
for f in sys.argv[4:]:
    D = torch.load(f, weights_only=False)
    dec += [[R.decode(d, c, beta) for d, c in zip(v["raw"], v["cands"])] for v in D["views"]]
res = [fuse_views([dv[i] for dv in dec], fd) for i in range(len(dec[0]))]
torch.save(res, out); print("saved", len(res), "views", len(dec))
