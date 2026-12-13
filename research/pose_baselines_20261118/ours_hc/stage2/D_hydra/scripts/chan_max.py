"""Replace channels of BASE cache by the elementwise max over IN caches (e.g. the tip logit: union of members' peaks).
    chan_max.py OUT BASE IN1 IN2 [...] --ch 9"""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("base"); ap.add_argument("ins", nargs="+"); ap.add_argument("--ch", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ch = [int(v) for v in a.ch.split(",")]
def one(n):
    if (out / n).is_file(): return
    B = torch.load(Path(a.base) / n); raw = B["raw"].clone()
    d = [torch.load(Path(i) / n)["raw"] for i in a.ins]
    raw[ch] = torch.stack([x[ch] for x in d]).amax(0)
    tmp = out / (n + ".tmp"); torch.save({"x": B["x"], "raw": raw}, tmp); tmp.rename(out / n)
torch.set_num_threads(1)
names = sorted(p.name for p in Path(a.base).glob("*.pt"))
with ThreadPoolExecutor(6) as ex: list(ex.map(one, names))
print("chan_max", len(names), ch, "->", out)
