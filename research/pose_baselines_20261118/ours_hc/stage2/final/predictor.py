"""Stage-2 predictor of our pipeline in the common Predictor interface (harness/run_predictor.py).

Models (weights unchanged, no training in stage 2's final config):
  * Hydra maps = test-time ensemble: for each Hydra checkpoint in `hydras` and each of the 8 dihedral transforms
    (D4) at each scale in `scales`, the de-transformed geometry logits (channels 0-9; dx negated on x-flips, dy on
    y-flips, dx/dy swapped on transpose) are averaged with equal weight. Embedding channels (10-17) come from the
    identity pass of the FIRST Hydra (the published hydra.pt, whose embedding space the tracer was trained on).
    Same arithmetic as stage2/D_hydra/tta_cache.py + scripts/combine_caches.py (Hydra AMP on, as in those caches).
  * GRU tracer = published MODELS/tracer.pt, stage-1 WIDE overrides (suppress_duplicates=False, tip_threshold=0.1,
    invalid_seed_threshold=1.01).
  * Stage-1 chain parts (rescore HistGB x2, pair-duplicate HistGB, EndFix HistGB x4) REFIT on train1000 maps of the
    same ensemble (stage2/integ eval_i.py -> models.pkl); thr 0.65 / dup 0.4 (stage-1 values, not re-tuned).
  * Optional (`qual_heads`, list of B_heads heads.pt): arm score = 0.5 * (HistGB score + QualHead-ensemble
    probability) before the pair NMS (B_heads 'a_avg'); the walk is the instrumented copy of the same rollout
    (itrace.py, identical arms) so the heads get their GRU state-probability inputs.

config keys: hydras (list of checkpoint paths, first = embedding source), tracer, models (chain-parts pickle),
             core (core_snapshot), amp (True), scales ([1.0]), transforms ("d4" | "identity"), thr, dup,
             use_rescore, use_endfix, wide, qual_heads (list or null).
"""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BASE = Path("$CAMPAIGN")
D4 = [(), ("x",), ("y",), ("x", "y"), ("t",), ("t", "x"), ("t", "y"), ("t", "x", "y")]
WIDE = dict(suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01)


def _op(t, k, field):
    """Dihedral generator k in {'x','y','t'} on a (B,C,H,W) tensor (an involution); field=True fixes dx/dy."""
    if k == "x":
        t = t.flip(-1)
        if field: t = t.clone(); t[:, 2] = -t[:, 2]
    elif k == "y":
        t = t.flip(-2)
        if field: t = t.clone(); t[:, 3] = -t[:, 3]
    else:
        t = t.transpose(-1, -2)
        if field: t = t[:, [0, 1, 3, 2] + list(range(4, t.shape[1]))]
    return t.contiguous()


class Predictor:
    def __init__(self, device, hydras=None, tracer=str(HERE / "tracer.pt"), models=str(HERE / "models.pkl"),
                 core=str(BASE / "core_snapshot"), amp=True, scales=(1.0,), transforms="d4", thr=0.65, dup=0.4,
                 use_rescore=True, use_endfix=True, wide=True, qual_heads=None):
        for p in (Path(core).resolve(), HERE):
            if str(p) not in sys.path: sys.path.insert(0, str(p))
        import pickle
        from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
        from deepstarnoodles.noodle_tracer import (load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold,
                                                   trace_arms_noodle_batch)
        from s1fit import rescore, endfix, gather
        from threadpoolctl import threadpool_limits
        self._gather, self._tpl, self.trace = gather, threadpool_limits, trace_arms_noodle_batch
        hydras = hydras or [str(HERE / "hydras/seed0_published.pt")]
        self.hydras = [HydraPredictor(Path(h), HydraInferConfig(device=device, amp=amp)) for h in hydras]
        self.device = self.hydras[0].device
        self.amp = amp and self.device.type == "cuda"
        self.scales = [float(s) for s in scales]
        self.ops = D4 if transforms == "d4" else [()]
        self.tracer, params, _, _ = load_noodle_tracer_checkpoint(str(tracer), device=str(self.device))
        params = resolve_invalid_seed_threshold(params)
        self.params = replace(params, **WIDE) if wide else params
        M = pickle.load(open(models, "rb"))
        self.R = rescore.Rescorer.from_models(M["arm"], M["pair"], thr=thr, dup=dup) if use_rescore else None
        self.F = endfix.EndFix(M["endfix"], blend=20.0, limit_threads=False) if use_endfix else None
        self.Q = None
        if qual_heads:
            assert use_rescore
            import qual, itrace
            from s1fit import feats
            self.Q, self.trace, self._feats = qual.QualEnsemble(qual_heads, self.device), itrace.itrace_batch, feats

    @torch.no_grad()
    def _raw(self, h, x):
        with torch.autocast(device_type=self.device.type, enabled=self.amp):
            return h.model(x).float()

    @torch.no_grad()
    def maps(self, x):
        """x: (B,3,512,512) float in [0,1] on device -> (B,18,512,512) ensemble logits."""
        acc, n, emb = None, 0, None
        for hi, h in enumerate(self.hydras):
            for sc in self.scales:
                S = int(round(512 * sc / 32) * 32)
                xs = x if S == 512 else F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False, antialias=S < 512)
                for ops in self.ops:
                    xi = xs
                    for k in ops: xi = _op(xi, k, False)
                    raw = self._raw(h, xi)
                    if hi == 0 and emb is None and not ops and S == 512: emb = raw[:, 10:].clone()
                    g = raw[:, :10]
                    for k in reversed(ops): g = _op(g, k, True)
                    if S != 512: g = F.interpolate(g, size=(512, 512), mode="bilinear", align_corners=False, antialias=S > 512)
                    acc = g.clone() if acc is None else acc.add_(g); n += 1
        if emb is None: emb = self._raw(self.hydras[0], x)[:, 10:]
        return torch.cat([acc / n, emb], 1)

    @torch.no_grad()
    def predict(self, images):
        x = self.hydras[0].preprocess_batch(list(images)).to(self.device)
        raw = self.maps(x)
        arms = self.trace(raw, x, self.tracer, self.params)
        if self.Q is not None:
            arms = [[{k: (v.astype("float32") if hasattr(v, "astype") else v) for k, v in a.items()} for a in A] for A in arms]
            with self._tpl(1):
                maps = self._gather.sparse_maps_batch(raw, arms)
                XP = [self._feats.arm_features_fast(A, m) if A else (np.zeros((0, len(self._feats.FAST_NAMES))), None)
                      for A, m in zip(arms, maps)]
                S, D = self.R.score_feats(arms, XP)
            q = self.Q(raw, x, arms, [X for X, _ in XP])
            with self._tpl(1):
                arms = [[a for a, k in zip(A, self.R.select(0.5 * (s + qq), Dm)) if k] if A else []
                        for A, s, qq, Dm in zip(arms, S, q, D)]
                if self.F is not None:
                    arms = self.F.batch(raw, arms)
            return [[np.asarray(a["polyline"], float) for a in A] for A in arms]
        with self._tpl(1):
            if self.R is not None:
                arms = self.R(arms, self._gather.sparse_maps_batch(raw, arms))
            if self.F is not None:
                arms = self.F.batch(raw, arms)
        return [[np.asarray(a["polyline"], float) for a in A] for A in arms]
