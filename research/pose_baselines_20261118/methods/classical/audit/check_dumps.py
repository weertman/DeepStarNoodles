import pickle, json, sys
sys.path.insert(0, "final/code")
B = "$CAMPAIGN/"
tr = [json.loads(l) for l in open(B + "data/train.jsonl")]
va = [json.loads(l) for l in open(B + "data/val.jsonl")]
tu = {r["uid"] for r in tr}; vu = {r["uid"] for r in va}
tg = {r["split_group_id"] for r in tr}; vg = {r["split_group_id"] for r in va}
print("train", len(tu), "val", len(vu), "uid overlap", len(tu & vu), "group overlap", len(tg & vg))
for p in ["runs/ctx/ho_px29g3m24_tb.pkl", "runs/ctx/ho_px28g3m24_tb.pkl"]:
    D = pickle.load(open(p, "rb"))
    us = {d["uid"] for d in D}
    print(p, len(D), "in train", len(us & tu), "in val", len(us & vu), "other", len(us - tu - vu))
for p in ["final/weights/r6/trace_clf_tb_bag5.pkl", "final/weights/r6/trace_clf_tb_m0.pkl"]:
    d = pickle.load(open(p, "rb"))
    print(p, {k: type(v).__name__ for k, v in d.items()}, type(d["clf"]).__name__,
          [type(m).__name__ for m in getattr(d["clf"], "models", [d["clf"]])], "cfg keys", sorted((d.get("cfg") or {}).keys()))
    m = getattr(d["clf"], "models", [d["clf"]])
    print("  random_state", [x.random_state for x in m], "n_features", [x.n_features_in_ for x in m])
b = pickle.load(open("final/weights/r6/trace_clf_tb_bag5.pkl", "rb")); s = pickle.load(open("final/weights/r6/trace_clf_tb_m0.pkl", "rb"))
import numpy as np
X = np.random.default_rng(0).normal(size=(50, b["clf"].models[0].n_features_in_)).astype(np.float32)
print("m0 equals bag member0:", np.allclose(b["clf"].models[0].predict_proba(X), s["clf"].predict_proba(X)))
import glob
for p in sorted(glob.glob("final/weights/*/*.pkl")):
    d = pickle.load(open(p, "rb"))
    print(p, sorted(d.keys()), type(d["clf"]).__name__ if "clf" in d else "", {k: (str(v)[:120]) for k, v in d.get("args", {}).items() if k in ("stage1", "stage1_cfg", "only_first", "skip", "exclude_first", "n_images")})
