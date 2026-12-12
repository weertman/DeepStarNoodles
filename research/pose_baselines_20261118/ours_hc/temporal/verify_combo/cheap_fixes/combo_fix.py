"""COPY of combo/combo.py (verify_combo/cheap_fixes): imports byte_fix.py (byte_hyst + emit_hi option) instead of
cand_byte_hyst/cand.py; process() takes the byte_hyst overrides as flat kwargs (tau_lo, emit_hi, ...) and smooth_off.
Original docstring:
COMBINATION (one try): byte_hyst arm lifecycle (online) -> smooth_gap raw-ICP RTS geometry smoother (offline, W=6).

Why these two: they target different failures and both were verified as real.
  - byte_hyst (cand_byte_hyst, verified config 'chosen_online') decides WHICH arms exist each frame (count flicker,
    appear/vanish from score-threshold crossings). It never moves a curve.
  - smooth_rts_specICP (cand_smooth_gap, the verifier's safe-for-motion smoother: raw pairwise ICP, no smoothed
    increments, no gap filling) only moves curves (tip/base jitter). It never adds or removes an arm.
Neither component is re-tuned here; both configs are frozen copies of the verified ones.

Both modules are imported read-only. smooth_gap's prep cache is disabled (use_cache=False) so nothing is written into
the cand_smooth_gap folder. No ground truth is read.
"""
import importlib.util, sys
from pathlib import Path

T = Path('$CAMPAIGN/ours_hc/temporal')


def _mod(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m)
    return m


BYTE = _mod('fix_byte_hyst', Path(__file__).resolve().parent / 'byte_fix.py')
SMOOTH = _mod('fix_smooth_gap', T / 'cand_smooth_gap' / 'cand.py')

BYTE_CFG = dict(tau_lo=0.10, r=5.0, alpha=0.3, tau_hi=0.31, tau_keep=0.31, tau_instant=0.40, tau_birth=0.31,
                min_hits=1, max_age=2, gate=16.0)
SMOOTH_CFG = dict(mode='rts', xform='icp', lq_base=0, lq_L=0.5, lq_theta=0, gamma=0, W=6, G=0)
INT_KEYS = ('ctrl', 'score', 'keep_tau', 'keep', 'supp_by', 'rank', 'anc', 'hv', 'ptype', 'nms_m',
            'anchor_logit', 'tip_logit', 'support', 'centreline')


def process(frames, ctx, byte=None, smooth=None, smooth_off=False, **bkw):
    bo = BYTE.process(frames, ctx, **{**BYTE_CFG, **(byte or {}), **bkw})
    if smooth_off:
        return [{'arms': o['arms'], 'ids': o['ids']} for o in bo]
    # hand byte_hyst's emitted arms to the smoother as if they were the base model's kept arms
    fr2 = []
    for f, o in zip(frames, bo):
        g = {k: v for k, v in f.items() if k not in INT_KEYS}   # no internals: smoother then uses score 1.0 (gamma=0 anyway)
        g['polys'] = [p for p in o['arms']]
        fr2.append(g)
    cfg = {**SMOOTH.DEFAULT, **SMOOTH_CFG, **(smooth or {})}
    P = SMOOTH.prep(fr2, ctx, break_jump=cfg['break_jump'], K=cfg['K'], use_cache=False)
    out, _ = SMOOTH.smooth_unit(P, cfg)
    for o, b in zip(out, bo):
        assert len(o['arms']) == len(b['arms']), 'smoother changed the arm count'
    return [{'arms': o['arms'], 'ids': o['ids']} for o in out]
