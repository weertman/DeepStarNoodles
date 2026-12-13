"""Classical baseline predictor: filter-bank pixel classifier (gradient-boosted trees) + skeleton decomposition.

config: {"model": "<path to model.pkl>", "threads": 16, ...decompose params (see decompose.DEFAULTS)}
"""
import os, sys, pickle
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import compute_features, context_features, geo_context, sibling_context, polar_context  # noqa: E402
from decompose import decompose, DEFAULTS  # noqa: E402
from track import track, TDEFAULTS  # noqa: E402


def _res(p):
    """Freeze: map a model path onto the frozen weights folder (env CLASSICAL_WEIGHTS, set by final/predictor.py).
    Relative paths are taken relative to it; absolute development paths (.../runs/<run>/<file>, as stored inside the
    pickles) become <weights>/<run>/<file>. Without the env variable paths are used as given."""
    w = os.environ.get("CLASSICAL_WEIGHTS")
    if not p or not w:
        return p
    q = Path(p)
    return str(Path(w) / q.parent.name / q.name) if q.is_absolute() else str(Path(w) / q)


class Predictor:
    def __init__(self, device="cpu", model=None, threads=16, stride=2, dist_model=None, dmax=12.0, comb="gmean",
                 sep_model=None, secondary=(), workers=1, tta=(), flip="", aux_models=None, stage1_extra=None, **cfg):
        # round 4: workers > 1 -> predict() maps the images of a batch over a pool of single-thread worker processes
        self.workers = int(workers)
        self._pool = None
        self._init_kw = dict(model=model, threads=1, stride=stride, dist_model=dist_model, dmax=dmax, comb=comb,
                             sep_model=sep_model, secondary=list(secondary), workers=1, tta=list(tta), flip=flip, aux_models=aux_models,
                             stage1_extra=stage1_extra, **cfg)
        # round 6: test-time flip augmentation of the whole map stack (top level only): tta = list of flips from
        # "h", "v", "hv"; the maps of every flipped copy are flipped back and averaged with the plain ones.
        # flip = one flip code: return only that flipped copy's maps (used to build TTA caches incrementally).
        self.tta = list(tta); self.flip = flip
        self.stride = int(stride)
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(threads)
        except ImportError:
            pass
        import cv2
        cv2.setNumThreads(threads)
        model, dist_model, sep_model = _res(model), _res(dist_model), _res(sep_model)
        aux_models = {k: _res(v) for k, v in (aux_models or {}).items()}
        if stage1_extra and stage1_extra.get("aux_models"):
            stage1_extra = dict(stage1_extra, aux_models={k: _res(v) for k, v in stage1_extra["aux_models"].items()})
        if cfg.get("trace_clf"):
            cfg["trace_clf"] = _res(cfg["trace_clf"])
        d = pickle.load(open(model, "rb"))
        self.clf = d["clf"]
        args = d.get("args", {})
        self.stage1 = None
        self.ctx4 = False
        if args.get("stage1_cfg"):  # round 4: stage 4 on top of the stage-3 multi-map predictor (+ sibling context)
            import json as _json
            self.stage1 = Predictor(device, threads=threads, stride=stride,
                                    **{**_json.load(open(_res(args["stage1_cfg"]))), **(stage1_extra or {})})
            self.ctx4 = True
        elif args.get("stage1"):
            s1 = _res(args["stage1"])
            if not os.path.exists(s1):
                s1 = str(Path(model).parent.parent / Path(s1).parent.name / Path(s1).name)
            self.stage1 = Predictor(device, model=s1, threads=threads, stride=stride)
        self.fkw = {k: tuple(args[k]) for k in ("sigmas", "orient_sigmas") if k in args}
        if args.get("extra"):
            self.fkw["extra"] = int(args["extra"])
        self.geo = int(args.get("geo", 0))
        self.polar = int(args.get("polar", 0))  # round 5
        self.target = d.get("target", "cls")
        # round 3: optional sibling regressor of the distance to the nearest arm centreline (same features);
        # the arm-centre map becomes sqrt(p_tube * (1 - d / dmax)) (comb "gmean")
        self.dreg = pickle.load(open(dist_model, "rb"))["clf"] if dist_model else None
        self.dmax, self.comb = float(dmax), comb
        # round 4: optional sibling regressor of an instance-separation score (comb "g3": cbrt(p_tube * r * s)) and
        # secondary arm-centre maps whose candidates join the pool (method "unionclf_multi"; features on the primary)
        self.sreg = pickle.load(open(sep_model, "rb"))["clf"] if sep_model else None
        # round 6: extra sibling regressors on the same features (px33 tip / base proximity), stored in self._maps
        self.aux = {k: pickle.load(open(v, "rb"))["clf"] for k, v in (aux_models or {}).items()}
        self.secondary = list(secondary)
        self._sec = []
        self.method = cfg.pop("method", "skel")
        self.cfg = dict(cfg)
        # freeze: fork the worker pool now, before this process has run any OpenMP region. A pool forked lazily
        # after a batch-1 predict() in the main process (the harness benchmark warms up at batch 1) hangs: the
        # forked children deadlock in libgomp (seen on the pod, workers asleep on a futex with 1 s of CPU).
        if self.workers > 1:
            self._start_pool()

    def _start_pool(self):
        import multiprocessing as mp
        import pworker  # importable worker module (the harness loads this file under another name)
        self._pool = mp.get_context("fork").Pool(self.workers, initializer=pworker.init, initargs=(self._init_kw,))

    @staticmethod
    def _flip(a, code):
        if "h" in code:
            a = a[:, ::-1]
        if "v" in code:
            a = a[::-1]
        return np.ascontiguousarray(a)

    def prob_maps(self, img):
        codes = [self.flip] if self.flip else [""] + self.tta
        if codes == [""]:
            return self._prob_maps1(img)
        acc_t = acc_d = None; acc_s = None; acc_m = None
        for code in codes:
            pt, pdd = self._prob_maps1(self._flip(img, code))
            pt, pdd = self._flip(pt, code), self._flip(pdd, code)
            sec = [self._flip(x, code) for x in self._sec]
            mp = {k: self._flip(v, code) for k, v in getattr(self, "_maps", {}).items()}
            if acc_t is None:
                acc_t, acc_d, acc_s, acc_m = pt, pdd, sec, mp
            else:
                acc_t = acc_t + pt; acc_d = acc_d + pdd; acc_s = [a + b for a, b in zip(acc_s, sec)]
                acc_m = {k: acc_m[k] + mp[k] for k in acc_m}
        n = float(len(codes))
        self._sec = [x / n for x in acc_s]; self._maps = {k: v / n for k, v in acc_m.items()}
        return acc_t / n, acc_d / n

    def _prob_maps1(self, img):
        import cv2
        F = compute_features(img, **self.fkw)
        if self.stage1 is not None:
            pt, pdd = self.stage1.prob_maps(img)
            F = np.concatenate([F, context_features(pt, pdd)] + ([geo_context(pt, pdd)] if self.geo else [])
                               + ([sibling_context(self.stage1._maps)] if self.ctx4 else [])
                               + ([polar_context(pt, pdd)] if self.polar else []), -1)
        H, W, C = F.shape
        s = self.stride
        Fs = F[s // 2::s, s // 2::s] if s > 1 else F
        h, w = Fs.shape[:2]
        if self.target == "dist":
            dm = self.clf.predict(Fs.reshape(-1, C)).reshape(h, w).astype(np.float32)
            if s > 1:
                dm = cv2.resize(dm, (W, H), interpolation=cv2.INTER_LINEAR)
            return dm, None
        pr = self.clf.predict_proba(Fs.reshape(-1, C)).reshape(h, w, -1).astype(np.float32)
        if s > 1:
            pr = cv2.resize(pr, (W, H), interpolation=cv2.INTER_LINEAR)
        if self.dreg is not None:
            dm = self.dreg.predict(Fs.reshape(-1, C)).reshape(h, w).astype(np.float32)
            if s > 1:
                dm = cv2.resize(dm, (W, H), interpolation=cv2.INTER_LINEAR)
            r = np.clip(1 - dm / self.dmax, 0, 1)
            t = np.clip(pr[..., 1], 0, 1)
            maps = {"tube": t, "reg": r, "gmean": np.sqrt(t * r)}
            if self.sreg is not None:
                sp = self.sreg.predict(Fs.reshape(-1, C)).reshape(h, w).astype(np.float32)
                if s > 1:
                    sp = cv2.resize(sp, (W, H), interpolation=cv2.INTER_LINEAR)
                sp = np.clip(sp, 0, 1)
                maps["g3"] = np.cbrt(t * r * sp); maps["sep"] = sp
            for k, rg in self.aux.items():
                am = rg.predict(Fs.reshape(-1, C)).reshape(h, w).astype(np.float32)
                if s > 1:
                    am = cv2.resize(am, (W, H), interpolation=cv2.INTER_LINEAR)
                maps[k] = am
            # round-trip through float16 like the caches the trace classifiers were trained on
            maps = {k: v.astype(np.float16).astype(np.float32) for k, v in maps.items()}
            self._sec = [maps[k] for k in self.secondary]; self._maps = maps
            return maps[self.comb], pr[..., 2].astype(np.float16).astype(np.float32)
        return pr[..., 1], pr[..., 2]

    def predict(self, images):
        if self.workers > 1 and len(images) > 1:
            if self._pool is None:
                self._start_pool()
            import pworker
            return self._pool.map(pworker.predict_one, [np.ascontiguousarray(im) for im in images], chunksize=1)
        out = []
        for img in images:
            pt, pd = self.prob_maps(np.ascontiguousarray(img))
            if self.method == "unionclf_multi":
                from trace_clf import union_clf_multi
                tbm = None
                if self.cfg.get("tb_feats"):  # round 6: tip / base maps of the stage-3 predictor
                    m3 = self.stage1._maps
                    tbm = (np.clip(m3["tip"], 0, 1), np.clip(m3["base"], 0, 1))
                out.append(union_clf_multi([pt] + self._sec, pd, tb_maps=tbm, **{k: v for k, v in self.cfg.items() if k != "tb_feats"}))
                continue
            if self.method == "unionclf":
                from trace_clf import union_clf as fn
            elif self.method == "trackclf":
                from trace_clf import track_clf as fn
            else:
                fn = track if self.method == "track" else decompose
            out.append(fn(pt, pd, **self.cfg))
        return out

