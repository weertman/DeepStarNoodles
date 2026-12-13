import sys, pickle, json, time; sys.path.insert(0, '.')
from sup import *
from deepstarnoodles.decode import _smooth_resample
SCR = "$SCRATCH"

def load(tag):
    d = pickle.load(open(f"{SCR}/super_{tag}.pkl", "rb"))
    for u, ws in d["W"].items():
        d.setdefault("IDX", {})[u] = {(int(w["seed"][0]), int(w["seed"][1]), int(w["seed"][3])): w for w in ws}
    return d

def select(d, u, tip_thr=0.2, nms=4, gated=False, max_tips=None, sep=None, extra=None):
    hf = d["HF"][u]
    heat = np.where(hf[0] > 0, hf[3], 0.0) if gated else hf[3]
    pk = find_peaks(heat, tip_thr, nms)
    if sep or max_tips:
        from deepstarnoodles.noodle_tracer import select_trace_seeds
        pk = select_trace_seeds(pk, max_tips=max_tips, min_separation=sep)
    idx = d["IDX"][u]; ws = []; miss = 0
    for x, y, s in pk:
        w = idx.get((int(x), int(y), 0))
        if w is None: miss += 1; continue
        ws.append(w)
    if extra is not None:
        ws += extra(d, u)
    return ws, miss

def decode(d, split="val", post=None, **kw):
    sel = {k: kw.pop(k) for k in ("tip_thr", "nms", "gated", "max_tips", "sep", "extra") if k in kw}
    preds, arms_all, miss = {}, {}, 0
    for u in d["W"]:
        ws, m = select(d, u, **sel); miss += m
        arms = arms_from_walkers(ws, d["HF"][u], **kw)
        if post: arms = post(arms, d["HF"][u])
        arms_all[u] = arms
        preds[u] = [a["polyline"] for a in arms]
    return preds, arms_all, miss

def log(name, idea, change, sc, ms=None, decision="", path="results.jsonl"):
    rec = dict(name=name, idea=idea, change=change, **sc, ms_per_crop=ms, decision=decision, time=time.strftime("%H:%M"))
    open(path, "a").write(json.dumps(rec) + "\n")
    return rec
