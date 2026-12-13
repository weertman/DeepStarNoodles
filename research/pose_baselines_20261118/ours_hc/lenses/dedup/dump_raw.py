"""Trace a split with the published tracer, built-in duplicate suppression OFF, and pickle the raw arm dicts.

usage: python dump_raw.py val|train1000 [name] [key=value overrides...]
Post-hoc rules are then evaluated on CPU from the pickle (built-in suppression reproduced in posthoc.py).
"""
import sys, pickle, time
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc, torch
from pathlib import Path
OUT = Path(__file__).resolve().parent / "raw"
OUT.mkdir(exist_ok=True)
split = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "nosup"
ov = {}
for kv in sys.argv[3:]:
    k, v = kv.split("=")
    ov[k] = None if v == "None" else (v == "True" if v in ("True", "False") else (float(v) if "." in v else int(v)))
ov.setdefault("suppress_duplicates", False)
torch.set_num_threads(8)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda", **ov)
print(params)
t = time.time()
arms = hc.trace(cache, tracer, params)
print("trace s", time.time() - t)
pickle.dump(arms, open(OUT / f"{split}_{name}.pkl", "wb"))
