"""In-RAM zlib store for the dense-target cache (same uint8 bytes as cache/*_dense_u8.npy / *_inst_i8.npy, ~46x smaller).
The shared machine's page cache was being evicted (swap full, memmap batch reads took 1-6 s), so the trainer reads
targets from this store instead of the memmap; decompression is exact (lossless), so training math is unchanged.

    python zstore.py --split train      # builds cache/train_{dense,inst}.z (one pass over the .npy files)
"""
import argparse, pickle, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "cache"
_POOL = ThreadPoolExecutor(8)


class ZStore:
    def __init__(self, path):
        d = pickle.load(open(path, "rb"))
        self.blobs, self.shape, self.dtype = d["blobs"], tuple(d["shape"]), np.dtype(d["dtype"])

    def __len__(self):
        return len(self.blobs)

    def _one(self, i):
        return np.frombuffer(zlib.decompress(self.blobs[i]), self.dtype).reshape(self.shape)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            z = ZStore.__new__(ZStore); z.blobs, z.shape, z.dtype = self.blobs[idx], self.shape, self.dtype
            return z
        if np.isscalar(idx):
            return self._one(int(idx))
        return np.stack([self._one(int(i)) for i in idx])   # serial: a thread pool was slower on the loaded machine


def build(split):
    for kind, fn in (("dense", f"{split}_dense_u8.npy"), ("inst", f"{split}_inst_i8.npy")):
        m = np.load(CACHE / fn, mmap_mode="r")
        def comp(i):
            return zlib.compress(np.ascontiguousarray(m[i]).tobytes(), 1)
        with ThreadPoolExecutor(8) as ex:
            blobs = list(ex.map(comp, range(len(m))))
        pickle.dump({"blobs": blobs, "shape": m.shape[1:], "dtype": str(m.dtype)}, open(CACHE / f"{split}_{kind}.z", "wb"))
        print(kind, len(blobs), sum(map(len, blobs)) / 1e9, "GB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train"); build(ap.parse_args().split)
