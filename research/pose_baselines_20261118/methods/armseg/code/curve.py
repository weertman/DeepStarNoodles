#!/usr/bin/env python3
"""curve.py <exp> [n]: last n epochs of ultralytics val mask mAP50 / mAP50-95 for a run."""
import csv, sys
r = list(csv.DictReader(open(f"/workspace/pb/methods/armseg/runs/{sys.argv[1]}/results.csv")))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
k1 = [c for c in r[0] if "mAP50(M)" in c][0]; k2 = [c for c in r[0] if "mAP50-95(M)" in c][0]
print(" ".join("%s:%.3f/%.3f" % (x["epoch"].strip(), float(x[k1]), float(x[k2])) for x in r[-n:]))
