"""Per-channel mix of two caches: channels listed in --from-a come from cache A, all other geometry channels from B;
x and embeddings from A.   mix_channels.py OUT A B --from-a 0,9"""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--from-a", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ch = [int(v) for v in a.from_a.split(",")]
def one(n):
    if (out / n).is_file(): return
    A, B = torch.load(Path(a.a) / n), torch.load(Path(a.b) / n)
    raw = B["raw"].clone(); raw[10:] = A["raw"][10:]; raw[ch] = A["raw"][ch]
    tmp = out / (n + ".tmp"); torch.save({"x": A["x"], "raw": raw}, tmp); tmp.rename(out / n)
torch.set_num_threads(1)
names = sorted(p.name for p in Path(a.a).glob("*.pt"))
with ThreadPoolExecutor(6) as ex: list(ex.map(one, names))
print("mixed", len(names), ch, "->", out)
