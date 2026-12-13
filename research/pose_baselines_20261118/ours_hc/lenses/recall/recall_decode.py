"""Recall-lens decoder: published Hydra + published GRU tracer, re-decoded.

    import recall_decode as rd
    dec = rd.RecallDecoder()                       # loads the train1000-fitted scorers from this folder
    arms = dec.decode(cache_or_batches, tracer, params)   # {uid: [arm dicts]}  (same dict keys as the tracer + 'p8', 'p4')

Steps (all weights frozen; the only fitted parts are three small gradient-boosted models fitted on train1000):
 1. Seeds: every tip-map peak >= 0.05 with NMS radius 4 (published: 0.2 / 4).
 2. Roll out the published tracer from every seed; no invalid-seed rejection at step 0 (the step-0
    invalid probability becomes a feature instead); lost walks are kept as candidates.
 3. Score each candidate arm with two HistGradientBoosting classifiers fitted on train1000 candidates:
    p8 = P(arm within 8 px of a GT arm), p4 = P(within 4 px).  Features: tracer state probabilities, stop
    reason, length, field values sampled along the walk (support, centreline, progress, base, mouth,
    identity-embedding drift), local seed context.
 4. Keep p8 >= TAU (0.90).  Published identity-aware duplicate/fragment suppression, greedy in p4 order.
 5. Pair NMS: a learned duplicate-vs-neighbour classifier (fitted on train1000 pairs) drops an arm when
    it is judged a duplicate of an already kept, higher-p4 arm (prob > 0.4; only pairs with chamfer < 12 px).
"""
import sys, pickle, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sup import trace_superset, arms_from_walkers, dedup_ordered, host_fields, hc
from feats import arm_features_fast as arm_features, act_emb
from pairs import pair_feats, prep, onesided
from deepstarnoodles.decode import find_peaks
from fastgb import FastGB

TIP_THR, TIP_NMS, TAU, PAIR_TH, PAIR_R = 0.05, 4, 0.90, 0.4, 12.0


class RecallDecoder:
    def __init__(self, clf8=HERE / "clf_v1.pkl", clf4=HERE / "clf_v1_4px.pkl", pair=HERE / "pairclf_v1.pkl",
                 tau=TAU, pair_th=PAIR_TH, tip_thr=TIP_THR, tip_nms=TIP_NMS, hard_reject=None):
        self.c8, self.cols8, _ = pickle.load(open(clf8, "rb"))
        self.c4, self.cols4, _ = pickle.load(open(clf4, "rb"))
        self.pc = pickle.load(open(pair, "rb"))
        self.f8, self.f4, self.fp = FastGB(self.c8), FastGB(self.c4), FastGB(self.pc)
        self.tau, self.pair_th, self.tip_thr, self.tip_nms, self.hard_reject = tau, pair_th, tip_thr, tip_nms, hard_reject
        self.timing = {"trace": 0.0, "post": 0.0, "n": 0}

    def seed_fn(self, u, hf):
        s = find_peaks(hf[3], self.tip_thr, self.tip_nms)
        return np.concatenate([s, np.zeros((len(s), 1), np.float32)], 1)

    def post(self, walkers, hf, raw):
        arms = arms_from_walkers(walkers, hf, invalid_thr=None, emit_lost=True, dedup=False)
        if not arms:
            return []
        act, emb = act_emb(raw)
        F, _ = arm_features(arms, act, emb)
        p8 = self.c8.predict_proba(F[:, self.cols8])[:, 1]; p4 = self.c4.predict_proba(F[:, self.cols4])[:, 1]
        for a, x, y in zip(arms, p8, p4):
            a["p"], a["p4"] = float(x), float(y)
        sel = [a for a in arms if a["p"] >= self.tau]
        sel = dedup_ordered(sel, lambda a: a["p4"])
        prep(sel)
        kept = []
        for b in sorted(sel, key=lambda a: a["p4"], reverse=True):
            rows = [pair_feats(a, b) for a in kept if 0.5 * sum(onesided(b["_rs"], a["_rs"])[:2]) < PAIR_R]
            if rows and self.pc.predict_proba(np.array(rows, np.float32))[:, 1].max() > self.pair_th:
                continue
            kept.append(b)
        for a in kept:
            a["p8"] = a.pop("p"); a.pop("_rs", None); a.pop("_w", None)
        return kept

    def post_batch(self, items):
        """items: list of (walkers, (host_fields, raw_act, emb)). Batched model calls; same result as post() per crop."""
        cand, feats = [], []
        for walkers, (hf, act, emb) in items:
            arms = arms_from_walkers(walkers, hf, invalid_thr=None, emit_lost=True, dedup=False)
            cand.append(arms)
            if arms:
                feats.append(arm_features(arms, act, emb)[0])
        if not feats:
            return [[] for _ in items]
        F = np.concatenate(feats)
        p8 = self.f8.predict_proba1(F[:, self.cols8]); p4 = self.f4.predict_proba1(F[:, self.cols4])
        k = 0; sels, prow, pidx = [], [], []
        for ci, arms in enumerate(cand):
            for a in arms:
                a["p"], a["p4"] = float(p8[k]), float(p4[k]); k += 1
            sel = dedup_ordered([a for a in arms if a["p"] >= self.tau], lambda a: a["p4"])
            sel = sorted(sel, key=lambda a: a["p4"], reverse=True)
            prep(sel); sels.append(sel)
            for i in range(len(sel)):
                for j in range(i + 1, len(sel)):
                    if 0.5 * sum(onesided(sel[j]["_rs"], sel[i]["_rs"])[:2]) < PAIR_R:
                        prow.append(pair_feats(sel[i], sel[j])); pidx.append((ci, i, j))
        pp = self.fp.predict_proba1(np.array(prow, np.float32)) if prow else []
        dup = {}
        for (ci, i, j), q in zip(pidx, pp):
            dup[(ci, i, j)] = q > self.pair_th
        out = []
        for ci, sel in enumerate(sels):
            kept = []
            for j in range(len(sel)):
                if any(dup.get((ci, i, j), False) for i in kept):
                    continue
                kept.append(j)
            res = [sel[j] for j in kept]
            for a in res:
                a["p8"] = a.pop("p"); a.pop("_rs", None); a.pop("_w", None)
            out.append(res)
        return out

    def decode(self, cache, tracer, params, batch=16, device="cuda"):
        out = {}
        uids = list(cache)
        for i in range(0, len(uids), batch):
            sub = {u: cache[u] for u in uids[i:i + batch]}
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            H = {}
            W = trace_superset(sub, tracer, params, self.seed_fn, batch=batch, device=device, host_out=H, hard_reject=self.hard_reject)
            if device == "cuda": torch.cuda.synchronize()
            t1 = time.perf_counter()
            res = self.post_batch([(W[u], H[u]) for u in sub])
            for u, r in zip(sub, res):
                out[u] = r
            t2 = time.perf_counter()
            self.timing["trace"] += t1 - t0; self.timing["post"] += t2 - t1; self.timing["n"] += len(sub)
        return out
