#!/usr/bin/env python3
"""Collect the comparison-figure numbers for every candidate's final (frozen) configuration.

Most numbers are read from each candidate's harness metrics.json (unchanged harness evaluate.py output).
split+merge per 100 arm-frames has no combined CI in metrics.json, so it is recomputed here from the saved predictions
with the harness's own functions (evaluate.pseudo_units / clip_units, common.block_boot; same seed, same blocks).
Writes combo/figdata.json.
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
H = T / 'harness'
sys.path.insert(0, str(H))
import evaluate as EV  # noqa: E402
from common import block_boot, clip_cfg, CACHE  # noqa: E402

CLIPS = ['sleepy_t04A', 'flip_i2']
# label, online?, metrics json, pseudo preds, clip preds dir
METHODS = [
    ('byte_hyst', 'online', T / 'cand_byte_hyst/runs/chosen_online/harness_metrics.json',
     T / 'cand_byte_hyst/runs/chosen_online/preds_pseudo.json', T / 'cand_byte_hyst/runs/chosen_online/preds_clips'),
    ('learned_rescorer', 'online', T / 'harness/results/cand_learned_rescorer/metrics.json',
     T / 'harness/results/cand_learned_rescorer/preds_pseudo.json', T / 'harness/results/cand_learned_rescorer/preds_clips'),
    ('tube_hmm', 'offline', T / 'cand_tube_hmm/results/tube_hmm/metrics.json',
     T / 'cand_tube_hmm/results/tube_hmm/preds_pseudo.json', T / 'cand_tube_hmm/results/tube_hmm/preds_clips'),
    ('ens_vote (H9+D4)', 'online', T / 'cand_ens_vote/results/ens_vote/metrics.json',
     T / 'cand_ens_vote/results/ens_vote/preds_pseudo.json', T / 'cand_ens_vote/results/ens_vote/preds_clips'),
    ('ens_vote + byte_hyst', 'online', T / 'cand_ens_vote/results/ens_vote_byte_hyst_lo01/metrics.json',
     T / 'cand_ens_vote/results/ens_vote_byte_hyst_lo01/preds_pseudo.json',
     T / 'cand_ens_vote/results/ens_vote_byte_hyst_lo01/preds_clips'),
    ('warm_start', 'online', T / 'cand_warm_start/final/metrics.json',
     T / 'cand_warm_start/final/preds_pseudo.json', T / 'cand_warm_start/final/preds_clips'),
    ('smooth RTS, raw ICP', 'offline', T / 'cand_smooth_gap/results/smooth_rts_specICP/metrics.json',
     T / 'cand_smooth_gap/results/smooth_rts_specICP/preds_pseudo.json',
     T / 'cand_smooth_gap/results/smooth_rts_specICP/preds_clips'),
    ('smooth One Euro', 'online', T / 'cand_smooth_gap/results/smooth_oneeuro_causal/metrics.json',
     T / 'cand_smooth_gap/results/smooth_oneeuro_causal/preds_pseudo.json',
     T / 'cand_smooth_gap/results/smooth_oneeuro_causal/preds_clips'),
    ('smooth_gap (RTS+fill)', 'offline', T / 'cand_smooth_gap/results/smooth_gap_rts_W3_G2/metrics.json',
     T / 'cand_smooth_gap/results/smooth_gap_rts_W3_G2/preds_pseudo.json',
     T / 'cand_smooth_gap/results/smooth_gap_rts_W3_G2/preds_clips'),
    ('selftrain_tc', 'online', T / 'cand_selftrain_tc/results/x_sh05_s4500_tcm/metrics.json',
     T / 'cand_selftrain_tc/results/x_sh05_s4500_tcm/preds_pseudo.json',
     T / 'cand_selftrain_tc/results/x_sh05_s4500_tcm/preds_clips'),
    ('COMBO byte_hyst + RTS', 'offline', T / 'combo/results/combo_byte_smooth/metrics.json',
     T / 'combo/results/combo_byte_smooth/preds_pseudo.json', T / 'combo/results/combo_byte_smooth/preds_clips'),
]


def pick(d, k):
    return {'method': d[k]['method'], 'ref': d[k]['ref'], 'diff': d[k]['diff'], 'ci95': d[k]['ci95'], 'sig': d[k]['sig']}


def sm_pseudo(U, R, meta):
    grp = np.array([m['group'] for m in meta])
    f = lambda V, k: np.array([u.get(k, 0) for u in V], float)
    num = lambda V: 100 * (f(V, 'ev_split') + f(V, 'ev_merge'))
    return block_boot(num(U), f(U, 'armf'), num(R), f(R, 'armf'), grp)


def sm_clip(U, R, c):
    blk = U['trans'] // clip_cfg(c)['block']
    return block_boot(100 * (U['ev_split'] + U['ev_merge']), U['armf'], 100 * (R['ev_split'] + R['ev_merge']), R['armf'], blk)


def main():
    labels = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    R, meta = EV.pseudo_units(json.load(open(CACHE / 'h9' / 'pseudo_preds.json')), labels, 16)
    out = {}
    with Pool(16) as pool:
        RC = {c: EV.clip_units(json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json')), c, pool) for c in CLIPS}
        for name, mode, mj, pp, pc in METHODS:
            if not mj.exists():
                print('missing', name, mj); continue
            m = json.load(open(mj))
            U, _ = EV.pseudo_units(json.load(open(pp)), labels, 16)
            v = m['pseudo']['vs_ref']
            e = dict(mode=mode, verdict=m.get('summary_line', '').split('|')[-1].strip(),
                     pseudo={k: pick(v, k) for k in ('count_absdiff', 'events_per100', 'err_tip_jitter_mean', 'F1@8', 'F1@4',
                                                       'R@8', 'P@8', 'dup_blink_per100', 'split_per100', 'merge_per100',
                                                       'appear_per100', 'vanish_per100', 'jump_per100')},
                     pseudo_n=m['pseudo']['all'].get('fp_per_frame'), clips={})
            e['pseudo']['split_merge_per100'] = sm_pseudo(U, R, meta)
            for c in CLIPS:
                UC = EV.clip_units(json.load(open(pc / f'{c}.json')), c, pool)
                cv = m['clips'][c]['vs_ref']
                e['clips'][c] = {k: pick(cv, k) for k in ('count_absdiff', 'events_per100', 'tip_mean_srcpx', 'jump_per100',
                                                           'appear_per100', 'vanish_per100')}
                e['clips'][c]['split_merge_per100'] = sm_clip(UC, RC[c], c)
                e['clips'][c]['count_mean'] = m['clips'][c]['count_mean']
                e['clips'][c]['count_mean_h9'] = float(RC[c]['n'].mean())
            out[name] = e
            print(name, 'done', flush=True)
    json.dump(out, open(T / 'combo' / 'figdata.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
