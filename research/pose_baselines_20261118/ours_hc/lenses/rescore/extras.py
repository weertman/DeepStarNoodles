"""Which loose-set arms add recall beyond the nodup set? (val, diagnosis only)"""
import numpy as np, collections
from common import *
N = {c["uid"]: c for c in load("val", "nodup")["crops"]}; Lo = load("val", "loose")["crops"]
cnt = collections.Counter(); ts = []
for c in Lo:
    n = N[c["uid"]]
    if not c["ngt"]: continue
    covered = set(np.nonzero((n["C"] <= 8).any(0))[0]) if len(n["arms"]) else set()
    for i, a in enumerate(c["arms"]):
        good = np.nonzero(c["C"][i] <= 8)[0]
        new = [j for j in good if j not in covered]
        key = (a["stop_reason"], "tip<0.2" if a["tip_score"] < 0.2 else "tip>=0.2")
        cnt[key + ("all",)] += 1
        if new: cnt[key + ("NEWGT",)] += 1; ts.append(a["tip_score"])
for k in sorted(cnt): print(k, cnt[k])
