"""ens_vote + byte_hyst: run the byte_hyst temporal filter on the fused candidate set instead of raw H9 proposals.

Adapter (run with --base h9 --internals): every frame's proposal set is replaced by the ens_vote union
[H9 candidates | admissible D4-only candidates] (cand.fused_candidates), with
  score'  = sigmoid(z_f + logit(0.31))      so byte_hyst's thresholds on H9's probability scale map to z_f:
                                            tau' = 0.31  <=>  z_f = 0,  tau' = sigmoid(theta + logit 0.31)  <=>  theta
  ctrl'   = the candidate's control points (H9 curve; D4 curve for D4-only)
  nms_m'  = the union's symmetric distance matrix (built-in nms_m within a model, 32-pt Chamfer across)
  keep'   = ens_vote's own single-frame output (used by byte_hyst only for its ICP frame-motion estimate)
byte_hyst's code is imported read-only from a frozen copy (byte_hyst_snapshot.py, sha in stack_run.json).
kwargs: ens = dict of cand.py kwargs, hyst = dict of byte_hyst kwargs.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cand  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('byte_hyst_snapshot', HERE / 'byte_hyst_snapshot.py')
BH = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(BH)
L31 = float(cand.logit(cand.TAU_H9))


def adapt(f, ens):
    k = {**cand.DEFAULTS, **ens}
    pre = cand.frame_pre(f, k['m'], k['cand_tau'])
    zf = cand.fuse(pre, k['w'], k['z_miss'], k['add_d4'])
    ok = np.where(np.isfinite(zf))[0]
    nh = len(pre['hi'])
    ctrl = np.stack([cand.cand_ctrl(pre, u, k['geom'], k['avg_gate']) for u in ok]) if len(ok) else np.zeros((0, 10, 2))
    sel = set(cand.select(pre, zf, k['theta'], k['final_nms']))
    g = dict(f)
    g['ctrl'] = ctrl.astype(np.float32)
    g['score'] = (1 / (1 + np.exp(-(zf[ok] + L31)))).astype(np.float32)
    g['nms_m'] = pre['U'][np.ix_(ok, ok)].astype(np.float32)
    g['keep'] = np.array([u in sel for u in ok], bool)
    g['keep_tau'] = g['score'] >= cand.TAU_H9
    return g


TAU_KEYS = ('tau_lo', 'tau_hi', 'tau_birth', 'tau_keep', 'tau_instant')


def shift_taus(hyst, theta):
    """byte_hyst thresholds (H9 probability scale) moved by theta on the logit scale, so that z_f = theta plays the role
    of H9's tau 0.31 (e.g. tau_lo 0.20 -> sigmoid(logit 0.20 + theta))."""
    p = {**BH.DEFAULTS, **hyst}
    for k in TAU_KEYS:
        p[k] = float(1 / (1 + np.exp(-(cand.logit(p[k]) + theta))))
    return {k: p[k] for k in hyst.keys() | set(TAU_KEYS)}


def process(frames, ctx, ens=None, hyst=None):
    ens = ens or {}; hyst = hyst or {}
    cand.attach_d4(frames, ctx, ens.get('pseudo_dir', 'pseudo'))
    hy = shift_taus(hyst, ens.get('theta', cand.DEFAULTS['theta']))
    return BH.process([adapt(f, ens) for f in frames], ctx, **hy)
