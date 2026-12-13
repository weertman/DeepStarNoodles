import json, numpy as np
B = "$CAMPAIGN/"
uids = [json.loads(l)["uid"] for l in open(B + "test_public/crops.jsonl")]
for f in ["test_preds.json", "test_preds_single.json"]:
    P = json.load(open(B + "methods/classical/final/" + f))
    n_arms = [len(P.get(u, [])) for u in uids]
    pts = [np.asarray(a) for u in uids for a in P.get(u, [])]
    allp = np.concatenate(pts)
    lens = [np.linalg.norm(np.diff(a, axis=0), axis=1).sum() for a in pts]
    print(f, "keys", len(P), "missing", len(set(uids) - set(P)), "extra", len(set(P) - set(uids)),
          "arms", sum(n_arms), "empty crops", sum(n == 0 for n in n_arms), "arms/crop med", np.median(n_arms), "max", max(n_arms),
          "xy min", allp.min(0).round(2), "max", allp.max(0).round(2), "nan", int(np.isnan(allp).sum()),
          "pts/arm min", min(len(a) for a in pts), "len px med", round(float(np.median(lens)), 1), "min", round(float(min(lens)), 1))
