"""How to apply the dedup lens result end to end (GPU trace + CPU post-processing).

    CUDA_VISIBLE_DEVICES=1 python apply_example.py val
"""
import sys
sys.path.insert(0, "$CAMPAIGN/ours_hc")
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/dedup")
import hc
from dedup import dedup_arms

split = sys.argv[1] if len(sys.argv) > 1 else "val"
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda", suppress_duplicates=False)    # 1) built-in suppression OFF
arms = hc.trace(cache, tracer, params)
arms = {u: dedup_arms(a, cache[u]["raw"]) for u, a in arms.items()}  # 2) learned dedup (needs the crop's raw Hydra output)
print(hc.score({u: [a["polyline"] for a in v] for u, v in arms.items()}, split=split))
