import sys; sys.path.insert(0,'.')
from sup import *
cache = hc.load_cache("val")
tot = {t:0 for t in (0.02,0.05,0.1,0.2)}; base=0
for u,c in cache.items():
    hf = host_fields(c["raw"])
    for t in tot: tot[t]+=len(local_maxima(hf[3],t))
    base += len(find_peaks(hf[3],0.2,4))
print(tot, base, len(cache))
