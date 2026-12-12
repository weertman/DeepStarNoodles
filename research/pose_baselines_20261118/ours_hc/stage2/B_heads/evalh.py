#!/usr/bin/env python3
"""Stage-1 chain on collected val candidates with parts swapped for learned heads.

    evalh.py --heads runs/NAME [--variants base,a_end,a_qual,a_both,b_stack] [--models ../runs/published_refit/models.pkl]

Chain = WIDE candidates (published tracer, identical to eval_tracer) -> arm score -> learned pair NMS (thr, dup)
-> end correction. Parts:
  stage-1 (base): HistGB arm score + HistGB pair + EndFix from runs/published_refit/models.pkl (fitted on train1000)
  a_end : EndFix -> EndHead offsets (move_end, blend 20)       a_qual: arm score -> QualHead (mean of sigmoids)
  a_both: both                                                 b_*   : HistGB arm clf / EndFix refitted on train1000
          with head outputs as extra features (heads must be trained WITHOUT train1000 crops: --exclude train1000).
Writes runs/NAME/eval_<variant>.json + val_preds_<variant>.json and appends to B_heads/results.jsonl.
"""
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; S2 = HERE.parent
for p in (S2.parent.parent / "core_snapshot", S2.parent, S2, HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from threadpoolctl import threadpool_limits  # noqa
from s1fit import feats, endfix, ev, rescore, fitting  # noqa
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa

TOLS = (2, 3, 4, 5, 6, 8)
sig = lambda z: 1 / (1 + np.exp(-z))


def per_crop(D, arr):
    out, o = [], 0
    for c in D["crops"]:
        out.append(arr[o:o + c["n"]]); o += c["n"]
    return out


def pair_mats(D, pair_clf):
    PI, PF = [], []
    for c in D["crops"]:
        if c["n"] > 1: ij, Fp = rescore.pair_features(c["arms"], c["P"])
        else: ij, Fp = np.zeros((0, 2), int), np.zeros((0, len(rescore.PAIR_NAMES)))
        PI.append(ij); PF.append(Fp)
    Fall = np.concatenate(PF); d = pair_clf.predict_proba(Fall)[:, 1] if len(Fall) else np.zeros(0)
    out, q = [], 0
    for c, ij in zip(D["crops"], PI):
        Dm = np.zeros((c["n"], c["n"])); k = len(ij)
        if k: Dm[ij[:, 0], ij[:, 1]] = d[q:q + k]; Dm[ij[:, 1], ij[:, 0]] = d[q:q + k]
        q += k; out.append(Dm)
    return out


def select(s, Dm, thr, dup):
    keep = np.zeros(len(s), bool)
    for i in np.argsort(-s):
        if s[i] < thr: break
        k = np.nonzero(keep)[0]
        if len(k) and Dm[i, k].max() > dup: continue
        keep[i] = True
    return keep


def Xcols(D):
    cols = [i for i, n in enumerate(feats.FAST_NAMES) if n not in fitting.GRU_COLS]
    return np.nan_to_num(np.concatenate([c["X"][:, cols] for c in D["crops"] if c["n"]]), nan=0, posinf=99, neginf=-99)


def endfix_X(D, keeps, e):
    """EndFix features of each crop's selected arms (assembled on the selected set, as in eval_tracer)."""
    out = []
    for c, k in zip(D["crops"], keeps):
        A = [a for a, kk in zip(c["arms"], k) if kk]
        out.append(endfix.features_from_samples(A, c["smp"][e][k], e) if A else np.zeros((0, 1362), np.float32))
    return out


def apply_offsets(D, keeps, off, blend=20.0):
    """off: {e: per-crop (n_sel, 2)} -> per-uid polylines."""
    preds = {}
    for ci, (c, k) in enumerate(zip(D["crops"], keeps)):
        A = [a for a, kk in zip(c["arms"], k) if kk]; res = []
        for j, a in enumerate(A):
            d = endfix.move_end(a["polyline"], off["base"][ci][j, 0], off["base"][ci][j, 1], blend)
            d = endfix.move_end(d[::-1], off["tip"][ci][j, 0], off["tip"][ci][j, 1], blend)[::-1]
            res.append(d)
        preds[c["uid"]] = res
    return preds


def run_chain(D, score, Dms, thr, dup, end_mode, M, P=None, ef_extra=None):
    """end_mode: 'endfix' (models M['endfix']), 'head' (P base/tip offsets), 'none', or ('stack', models)."""
    S = per_crop(D, score)
    keeps = [select(s, Dm, thr, dup) for s, Dm in zip(S, Dms)]
    if end_mode == "none":
        return {c["uid"]: [np.asarray(a["polyline"], float) for a, kk in zip(c["arms"], k) if kk] for c, k in zip(D["crops"], keeps)}, keeps
    off = {}
    for e in ("base", "tip"):
        if end_mode == "head":
            Pe = per_crop(D, P[e]); off[e] = [pe[k] for pe, k in zip(Pe, keeps)]
        elif end_mode == "avg":   # mean of EndFix and EndHead offsets
            Pe = per_crop(D, P[e]); Xs = endfix_X(D, keeps, e); Xa = np.concatenate(Xs)
            pr = np.stack([M["endfix"][(e, kk)].predict(Xa) for kk in (0, 1)], 1) if len(Xa) else np.zeros((0, 2))
            off[e], o = [], 0
            for x, pe, k in zip(Xs, Pe, keeps): off[e].append(0.5 * (pr[o:o + len(x)] + pe[k])); o += len(x)
        else:
            Xs = endfix_X(D, keeps, e)
            if isinstance(end_mode, tuple):
                Pe = per_crop(D, ef_extra[e]); Xs = [np.column_stack([x, pe[k]]) for x, pe, k in zip(Xs, Pe, keeps)]
                mods = end_mode[1]
            else: mods = M["endfix"]
            Xa = np.concatenate(Xs); pr = np.stack([mods[(e, kk)].predict(Xa) for kk in (0, 1)], 1) if len(Xa) else np.zeros((0, 2))
            off[e], o = [], 0
            for x in Xs: off[e].append(pr[o:o + len(x)]); o += len(x)
    return apply_offsets(D, keeps, off), keeps


def stage1_score(D, M, extra=None, arm=None):
    arm = arm or M["arm"]; X = Xcols(D)
    if extra is not None: X = np.column_stack([X, extra])
    s = arm["clf"].predict_proba(X)[:, 1]
    return (1 - arm["w2"]) * s + arm["w2"] * arm["clf2"].predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True); ap.add_argument("--variants", default="base,a_end,a_qual,a_both")
    ap.add_argument("--models", default=str(S2 / "runs/published_refit/models.pkl"))
    ap.add_argument("--qmode", default="2", help="2: mean(p8,p4); u: unique-match head; all: mean of three")
    ap.add_argument("--val-data", default="data/val.pkl"); ap.add_argument("--t1000-data", default="data/train1000.pkl")
    ap.add_argument("--models-end", default=None); ap.add_argument("--models-pair", default=None)
    ap.add_argument("--thr", type=float, default=0.65); ap.add_argument("--dup", type=float, default=0.4)
    ap.add_argument("--qthr", default="0.5,0.55,0.6,0.65,0.7,0.75"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    hd = HERE / a.heads if not a.heads.startswith("/") else Path(a.heads)
    t0 = time.time()
    D = pickle.load(open(HERE / a.val_data, "rb")); M = pickle.load(open(a.models, "rb"))
    if a.models_end: M["endfix"] = pickle.load(open(a.models_end, "rb"))["endfix"]
    if a.models_pair: M["pair"] = pickle.load(open(a.models_pair, "rb"))["pair"]
    hd.mkdir(parents=True, exist_ok=True)
    P = dict(np.load(hd / "pred_val.npz")) if (hd / "pred_val.npz").is_file() else None
    q = sig(P["q"][:, :2]).mean(1) if P is not None else None
    if P is not None and P["q"].shape[1] > 2 and a.qmode == "u": q = sig(P["q"][:, 2])
    if P is not None and P["q"].shape[1] > 2 and a.qmode == "all": q = sig(P["q"]).mean(1)
    rows = []
    with threadpool_limits(1):
        Dms = pair_mats(D, M["pair"]["pair_clf"])
        s1 = stage1_score(D, M)
        def report(name, preds, extra=None):
            r = dict(heads=str(hd), variant=name + a.tag, **ev.score_polys(preds, tols=TOLS), **(extra or {}))
            rows.append(r); print(f"{name+a.tag:28s} F1@8 {r['f1_8']:.4f} (P {r['p_8']:.4f} R {r['r_8']:.4f}) F1@4 {r['f1_4']:.4f} F1@2 {r['f1_2']:.4f} {extra or ''}", flush=True)
            json.dump({u: [np.round(p, 3).tolist() for p in v] for u, v in preds.items()}, open(hd / f"val_preds_{name}{a.tag}.json", "w"))
        V = a.variants.split(",")
        if "base" in V: report("base", run_chain(D, s1, Dms, a.thr, a.dup, "endfix", M)[0])
        if "base_grid" in V:
            for t in map(float, a.qthr.split(",")):
                for dp in (0.3, 0.4, 0.5): report(f"base_t{t}_d{dp}", run_chain(D, s1, Dms, t, dp, "endfix", M)[0], dict(thr=t, dup=dp))
        if "base_noend" in V: report("base_noend", run_chain(D, s1, Dms, a.thr, a.dup, "none", M)[0])
        if "a_end" in V: report("a_end", run_chain(D, s1, Dms, a.thr, a.dup, "head", M, P)[0])
        if "a_endavg" in V: report("a_endavg", run_chain(D, s1, Dms, a.thr, a.dup, "avg", M, P)[0])
        if "a_qual" in V or "a_both" in V:
            for t in map(float, a.qthr.split(",")):
                if "a_qual" in V: report(f"a_qual_t{t}", run_chain(D, q, Dms, t, a.dup, "endfix", M)[0], dict(thr=t))
                if "a_both" in V: report(f"a_both_t{t}", run_chain(D, q, Dms, t, a.dup, "head", M, P)[0], dict(thr=t))
        if "a_avg" in V:   # stage-1 score averaged with head score
            for t in map(float, a.qthr.split(",")):
                report(f"a_avg_t{t}", run_chain(D, 0.5 * (s1 + q), Dms, t, a.dup, "endfix", M)[0], dict(thr=t))
                report(f"a_avgA_t{t}", run_chain(D, 0.5 * (s1 + q), Dms, t, a.dup, "avg", M, P)[0], dict(thr=t))
        if any(v.startswith("b_") for v in V):
            Tr = pickle.load(open(HERE / a.t1000_data, "rb")); Pt = dict(np.load(hd / "pred_train1000.npz"))
            ex_t = np.column_stack([Pt["q"], Pt["base"], Pt["tip"]]); ex_v = np.column_stack([P["q"], P["base"], P["tip"]])
            Xt = np.column_stack([Xcols(Tr), ex_t]); mc = Tr["A"]["mc"]
            clf, clf2 = fitting.fit_all([(HistGradientBoostingClassifier(**fitting.ARM_HP), Xt, (mc <= 8).astype(int)),
                                         (HistGradientBoostingClassifier(**fitting.ARM_HP), Xt, (mc <= 4).astype(int))])
            arm = dict(clf=clf, clf2=clf2, w2=0.5)
            sb = stage1_score(D, M, ex_v, arm)
            # EndFix rows on train1000: WIDE candidates with min cost <= 8 (targets from collect), refit with/without heads
            m8 = mc <= 8; ok = {}
            def ef_rows(e, with_heads):
                Xs = []
                for c in Tr["crops"]:
                    if c["n"]: Xs.append(endfix.features_from_samples(c["arms"], c["smp"][e], e))
                Xe = np.concatenate(Xs)
                if with_heads: Xe = np.column_stack([Xe, Pt[e]])
                return Xe[m8], np.clip(Tr["A"]["tgt"][e][m8], -fitting.ENDFIX_CLIP, fitting.ENDFIX_CLIP)
            for wh in (False, True):
                jobs, keys = [], []
                for e in ("base", "tip"):
                    Xe, Y = ef_rows(e, wh)
                    for kk in (0, 1): jobs.append((HistGradientBoostingRegressor(**fitting.ENDFIX_HP), Xe, Y[:, kk])); keys.append((e, kk))
                ok[wh] = dict(zip(keys, fitting.fit_all(jobs)))
            if "b_score" in V:
                for t in map(float, a.qthr.split(",")):
                    report(f"b_score_t{t}", run_chain(D, sb, Dms, t, a.dup, "endfix", M)[0], dict(thr=t))
            if "b_end" in V:
                report("b_end_ctrl", run_chain(D, s1, Dms, a.thr, a.dup, ("stack", ok[False]), M, ef_extra={"base": np.zeros((len(q), 0)), "tip": np.zeros((len(q), 0))})[0])
                report("b_end", run_chain(D, s1, Dms, a.thr, a.dup, ("stack", ok[True]), M, ef_extra=P)[0])
            if "b_both" in V:
                for t in map(float, a.qthr.split(",")):
                    report(f"b_both_t{t}", run_chain(D, sb, Dms, t, a.dup, ("stack", ok[True]), M, ef_extra=P)[0], dict(thr=t))
    with open(HERE / "results.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
