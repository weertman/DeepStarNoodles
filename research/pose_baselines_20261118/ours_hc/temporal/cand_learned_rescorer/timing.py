"""Added latency per frame of the post-processor (CPU, one process, OMP 1): features + LINK + GBDT + decode, on the
cached clip units (I/O of the cache excluded)."""
import os, sys, time
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import cand  # noqa: E402
from api import iter_units  # noqa: E402
model = sys.argv[1]
for name, ctx, frames in iter_units('h9', ('clips',), True, clips=['flip_i2', 'sleepy_t04A']):
    M = cand._model(model)
    t0 = time.perf_counter(); cand.process(frames, ctx, model); dt = time.perf_counter() - t0
    print(f'{name}: {len(frames)} frames {dt:.1f}s -> {1000 * dt / len(frames):.1f} ms/frame (causal: per-frame cost, LINK looks back 5 frames)')
