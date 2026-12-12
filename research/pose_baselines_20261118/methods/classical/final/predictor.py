"""Frozen classical baseline (exp c38_px29_tipbase_bag5) behind the common harness interface.

    Predictor(device, weights_dir="weights", **config).predict(list of uint8 512x512x3 RGB) -> per image a list of
    N x 2 float polylines (512-px crop coordinates, base -> tip).

No neural networks and no GPU: `device` is accepted for the interface and ignored. Everything after image decoding
(filter bank, four auto-context gradient-boosted pixel stages, candidate arm generation, trace classifier, overlap
removal) runs inside predict(). A batch is spread over `workers` single-thread processes (one image each); a batch of
one image runs in the main process with `threads` threads.

weights_dir is relative to this file's folder (or absolute); model paths in the config are relative to weights_dir.
The implementation is code/ (a frozen copy of methods/classical/code at the freeze, path handling added).
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import predictor as _impl  # noqa: E402  (final/code/predictor.py; the harness loads this file under another name)


def available_cpus(cap=16):
    """CPUs this process may use: the CPU affinity mask and, in a container, the cgroup v2 CPU quota; capped (the
    development machine allowed 16)."""
    n = len(os.sched_getaffinity(0))
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(per))))
    except (OSError, ValueError):
        pass
    return max(1, min(cap, n))


class Predictor(_impl.Predictor):
    def __init__(self, device="cpu", weights_dir="weights", workers="auto", threads="auto", max_cpus=16, **config):
        w = Path(weights_dir)
        os.environ["CLASSICAL_WEIGHTS"] = str(w if w.is_absolute() else HERE / w)  # inherited by forked workers
        n = available_cpus(int(max_cpus))
        workers = n if workers == "auto" else int(workers)
        threads = n if threads == "auto" else int(threads)
        self.n_cpus = n
        super().__init__(device, workers=workers, threads=threads, **config)
