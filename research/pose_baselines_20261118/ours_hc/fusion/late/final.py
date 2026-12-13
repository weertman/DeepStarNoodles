"""Pass 3 (val maps): EndFix variants on the fused outputs, all tolerances, bootstrap, timing.
usage: final.py MODEL THR_OURS THR_YOLO DUP  (MODEL = key in exp1_models.pkl; per-source score thresholds)
EndFix modes: none | ours (arms with ours' geometry or ours as merge partner, using ours' tracer scalars) | all
(YOLO-geometry arms too, resampled to 4 px, tracer scalars missing -> EndFix defaults 0)."""
import sys, pickle, time, json
import numpy as np, torch
from threadpoolctl import threadpool_limits
import fl, ev, hc
from fl import HERE
from s1dec import endfix, rescore, feats

mname, TO, TY, DUP = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); THR = f"{TO}-{TY}"
MODES = [("score", DUP), ("ours", DUP), ("yolo", DUP), ("frac", DUP), ("snap", DUP)]
VA = fl.load("val"); va = fl.build_all(VA, "s1")
M = pickle.load(open(HERE / "exp1_models.pkl", "rb"))["models"][mname]
fl.apply_models(va, M); sel = fl.select_ps(va, TO, TY, DUP)
EF = endfix.EndFix.load(blend=20.0, limit_threads=False)
outs = {m: fl.outputs(va, sel, m, dm) for m, dm in MODES}
res = {}
fixed = {f"{m}|{e}": {} for m, _ in MODES for e in ("ours", "all")}
with threadpool_limits(1):
    for u in VA["uids"]:
        raw = torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"]
        A = VA["crops"][u]["arms_o"]
        for m, _ in MODES:
            o = outs[m][u]
            arms = []
            for p, kind, oi in o:
                if oi >= 0: d = dict(A[oi]); d["polyline"] = p.astype(np.float32)
                else: d = dict(polyline=fl.r4(p).astype(np.float32))
                arms.append(d)
            new = EF(raw, arms) if arms else []
            for e in ("ours", "all"):
                fixed[f"{m}|{e}"][u] = [np.asarray(n["polyline"], float) if (e == "all" or oi >= 0) else p
                                         for n, (p, kind, oi) in zip(new, o)]
for m, _ in MODES:
    res[f"{m}|none"] = fl.score_outputs(outs[m])
    for e in ("ours", "all"):
        res[f"{m}|{e}"] = ev.score_polys(fixed[f"{m}|{e}"], "val")
for k, v in res.items():
    print(k, ev.short(v), "f1_2", v["f1_2"], flush=True); fl.log(dict(exp=f"F_{mname}_{THR}_{DUP}_{k}", res=v))
pickle.dump(dict(outs={k: {u: [p for p, _, _ in v] for u, v in o.items()} for k, o in outs.items()}, fixed=fixed, res=res, sel=sel),
            open(HERE / f"final_{mname}_{THR}_{DUP}.pkl", "wb"))
