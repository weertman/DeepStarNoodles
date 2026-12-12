"""Learned arm rescoring for the DeepStarNoodles GRU tracer (lens "rescore").

Pipeline (no retraining of Hydra or the tracer):
  1. trace with WIDE candidate generation (WIDE_PARAMS): suppress_duplicates=False, tip_threshold=0.1,
     invalid_seed_threshold=1.01 (accept every seed), with the STOCK published tracer
     (hc.trace / trace_arms_noodle_batch). my_tracer.py (records GRU state statistics) was tried; the final
     model does not use those features (ablation: dropping them was +0.002 F1@8).
  2. per-arm features (feats.arm_features_fast: tracer scalars + Hydra maps sampled along the
     polyline + crop context) -> arm score = mean of two HistGB classifiers fitted on train1000
     (labels: arm lies within 8 px resp. 4 px chamfer of some GT arm, non-unique).
  3. greedy NMS in arm-score order with a learned pair-duplicate classifier (fitted on train1000):
     keep an arm if score >= thr and its duplicate probability against every kept arm <= dup.

    import rescore
    R = rescore.Rescorer()            # thr=0.65, dup=0.4
    kept = R(arms_per_crop, raws)     # list (per crop) of arm-dict lists -> filtered lists (score in arm["rescore"])
"""
import pickle, numpy as np
from pathlib import Path
from . import feats

HERE = Path(__file__).resolve().parent
WIDE_PARAMS = dict(suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01)
PAIR_NAMES = ["ch", "ov", "fon_ij", "fon_ji", "idd", "sep", "lratio", "base_d", "tip_d", "tsc_min", "tsc_max", "hb_sum", "len_min"]

def pair_features(arms, P, cand_ch=25.0):
    n = len(arms)
    if n < 2: return np.zeros((0, 2), int), np.zeros((0, len(PAIR_NAMES)))
    I, J = np.nonzero(np.triu(P["ch"] < cand_ch, 1) | np.triu(P["ov"] > 0.2, 1))
    b = np.array([np.asarray(a["polyline"])[0] for a in arms]); t = np.array([np.asarray(a["polyline"])[-1] for a in arms])
    L = np.array([a["length_px"] for a in arms]); ts = np.array([a["tip_score"] for a in arms]); hb = np.array([a["base_score"] > 0 for a in arms], float)
    F = np.column_stack([P["ch"][I, J], P["ov"][I, J], P["fon"][I, J], P["fon"][J, I], P["idd"][I, J], P["sep"][I, J],
                         np.minimum(L[I], L[J]) / np.maximum(np.maximum(L[I], L[J]), 1e-3),
                         np.linalg.norm(b[I] - b[J], axis=1), np.linalg.norm(t[I] - t[J], axis=1),
                         np.minimum(ts[I], ts[J]), np.maximum(ts[I], ts[J]), hb[I] + hb[J], np.minimum(L[I], L[J])])
    return np.stack([I, J], 1), F

class Rescorer:
    def __init__(self, thr=0.65, dup=0.4, arm_model=HERE / "final_arm.pkl", pair_model=HERE / "final_pair.pkl"):
        M = pickle.load(open(arm_model, "rb"))
        self.clf, self.clf2, self.w2 = M["clf"], M.get("clf2"), M.get("w2", 0.5)
        self.cols = [feats.FAST_NAMES.index(c) for c in M["cols"]]
        self.pair = pickle.load(open(pair_model, "rb"))["pair_clf"]
        self.thr, self.dup = thr, dup

    @classmethod
    def from_models(cls, arm_model, pair_model, thr=0.65, dup=0.4):
        """stage2: build from in-memory model dicts (same layout as final_arm.pkl / final_pair.pkl)."""
        self = cls.__new__(cls)
        self.clf, self.clf2, self.w2 = arm_model["clf"], arm_model.get("clf2"), arm_model.get("w2", 0.5)
        self.cols = [feats.FAST_NAMES.index(c) for c in arm_model["cols"]]
        self.pair = pair_model["pair_clf"]; self.thr, self.dup = thr, dup
        return self

    def score_feats(self, arms_per_crop, XP):
        """stage2: score_batch from precomputed (X, P) = feats.arm_features_fast(arms, raw) per crop."""
        Xs, PF, PI = [], [], []
        for arms, (X, P) in zip(arms_per_crop, XP):
            Xs.append(X)
            ij, F = pair_features(arms, P) if len(arms) > 1 else (np.zeros((0, 2), int), np.zeros((0, len(PAIR_NAMES))))
            PI.append(ij); PF.append(F)
        Xall = np.nan_to_num(np.concatenate(Xs)[:, self.cols], nan=0, posinf=99, neginf=-99) if Xs else np.zeros((0, len(self.cols)))
        s = np.zeros(0)
        if len(Xall):
            s = self.clf.predict_proba(Xall)[:, 1]
            if self.clf2 is not None: s = (1 - self.w2) * s + self.w2 * self.clf2.predict_proba(Xall)[:, 1]
        Fall = np.concatenate(PF) if PF else np.zeros((0, len(PAIR_NAMES)))
        d = self.pair.predict_proba(Fall)[:, 1] if len(Fall) else np.zeros(0)
        scores, dups, o, q = [], [], 0, 0
        for arms, ij in zip(arms_per_crop, PI):
            n = len(arms); scores.append(s[o:o + n]); o += n
            Dm = np.zeros((n, n)); k = len(ij)
            if k: Dm[ij[:, 0], ij[:, 1]] = d[q:q + k]; Dm[ij[:, 1], ij[:, 0]] = d[q:q + k]
            q += k; dups.append(Dm)
        return scores, dups

    def score_batch(self, arms_per_crop, raws):
        """raws: per-crop (18,H,W) logits (numpy/torch CPU). Returns per-crop arm scores and dup matrices.
        All sklearn calls are batched over the crops."""
        Xs, Ps, PF, PI = [], [], [], []
        for arms, raw in zip(arms_per_crop, raws):
            X, P = feats.arm_features_fast(arms, raw); Xs.append(X); Ps.append(P)
            ij, F = pair_features(arms, P) if len(arms) > 1 else (np.zeros((0, 2), int), np.zeros((0, len(PAIR_NAMES))))
            PI.append(ij); PF.append(F)
        Xall = np.nan_to_num(np.concatenate(Xs)[:, self.cols], nan=0, posinf=99, neginf=-99) if Xs else np.zeros((0, len(self.cols)))
        s = np.zeros(0)
        if len(Xall):
            s = self.clf.predict_proba(Xall)[:, 1]
            if self.clf2 is not None: s = (1 - self.w2) * s + self.w2 * self.clf2.predict_proba(Xall)[:, 1]
        Fall = np.concatenate(PF) if PF else np.zeros((0, len(PAIR_NAMES)))
        d = self.pair.predict_proba(Fall)[:, 1] if len(Fall) else np.zeros(0)
        scores, dups, o, q = [], [], 0, 0
        for arms, ij in zip(arms_per_crop, PI):
            n = len(arms); scores.append(s[o:o + n]); o += n
            Dm = np.zeros((n, n)); k = len(ij)
            if k: Dm[ij[:, 0], ij[:, 1]] = d[q:q + k]; Dm[ij[:, 1], ij[:, 0]] = d[q:q + k]
            q += k; dups.append(Dm)
        return scores, dups

    def select(self, scores, Dm, thr=None, dup=None):
        thr = self.thr if thr is None else thr; dup = self.dup if dup is None else dup
        keep = np.zeros(len(scores), bool)
        for i in np.argsort(-scores):
            if scores[i] < thr: break
            k = np.nonzero(keep)[0]
            if len(k) and Dm[i, k].max() > dup: continue
            keep[i] = True
        return keep

    def __call__(self, arms_per_crop, raws):
        out = []
        for arms, s, Dm in zip(arms_per_crop, *self.score_batch(arms_per_crop, raws)):
            keep = self.select(s, Dm)
            for a, v in zip(arms, s): a["rescore"] = float(v)
            out.append([a for a, k in zip(arms, keep) if k])
        return out
