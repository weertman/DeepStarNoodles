#!/usr/bin/env python3
"""Re-run finalize() variants on an existing val prediction file and score each:
    post_from_preds.py preds.json '{"split":[0,0.3,0.5]}' [base-json]"""
import itertools, json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P
PB = Path("/workspace/pb")
src = Path(sys.argv[1]).resolve(); grid = json.loads(sys.argv[2]); base = {**P.DEFAULTS, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})}
pred = json.loads(src.read_text())
keys = list(grid)
for vals in itertools.product(*[grid[k] for k in keys]):
    cfg = {**base, **dict(zip(keys, vals))}
    out = {u: [np.round(q, 2).tolist() for q in P.finalize([np.asarray(p, float) for p in ps], cfg)] for u, ps in pred.items()}
    tag = "_".join(f"{k}{v}" for k, v in zip(keys, vals))
    pf = src.with_name(src.stem + "__" + tag + ".json"); pf.write_text(json.dumps(out))
    mf = pf.with_suffix(".metrics.json")
    subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(pf), "--split", "val", "--out", str(mf)], check=True, stdout=subprocess.DEVNULL, cwd=str(PB))
    m = json.loads(mf.read_text())
    print(f"{tag:30s} P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} gF1 {m['group_macro_f1']:.4f} "
          f"[{m['by_arm_count']['3-7']['f1']:.3f} {m['by_arm_count']['8-12']['f1']:.3f} {m['by_arm_count']['13+']['f1']:.3f}] n={sum(len(v) for v in out.values())}", flush=True)
