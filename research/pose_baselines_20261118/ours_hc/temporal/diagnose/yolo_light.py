"""Light event anatomy for YOLO26s-pose from cache/yolo_<clip>.npz (see yolo_scores.py) -> results/anatomy_yolo.json.
Outputs = frozen post-processing of the cached raw detections (conf 0.4, Chamfer de-dup 7 px), linked with the
temporal_baseline linker. Per non-jump event: latent counterpart in the other frame among ALL raw detections
(sym Chamfer <= 8 crop px after the rigid transform; kept-and-linked excluded) -> below_conf / dedup_suppressed /
kept_unlinked / none; containment distance of the event arm to the nearest other kept arm of its frame; jumps: along-arm
test as classify.py. Score density near the threshold and matched-pair crossing rate as extra.py."""
import importlib.util, json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from link import frames, transitions, transition, stats, chamfer, one_sided, arc_length, resample, to_src, CLIPS
from sweep import boot

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc/temporal/diagnose'
spec = importlib.util.spec_from_file_location('yolo_pred', ROOT / 'methods/yolo_pose/final/predictor.py')
Y = importlib.util.module_from_spec(spec); spec.loader.exec_module(Y)


def post_idx(sc, kp, conf=0.4, dedup_px=7.0):
    """Y.postprocess, returning kept detection indices and, for de-dup losers, the index of the kept one."""
    order = np.argsort(-sc); kept, dense, supp = [], [], {}
    for i in order:
        if sc[i] < conf:
            break
        d = Y.resample(kp[i].astype(np.float64), 2.0)
        hit = [k for k, e in zip(kept, dense) if Y.chamfer(d, e) < dedup_px]
        if hit:
            supp[int(i)] = hit[0]; continue
        kept.append(int(i)); dense.append(d)
    return kept, supp


def main():
    res = {}
    with Pool(24) as pool:
        for clip in ['flip_i2', 'sleepy_t04A']:
            fr = frames(clip); trans = transitions(clip, fr)
            z = np.load(OUT / 'cache' / f'yolo_{clip}.npz', allow_pickle=True)
            S, KP = list(z['scores']), list(z['kpts'])
            PI = [post_idx(np.asarray(s, float), np.asarray(k, float)) for s, k in zip(S, KP)]
            srcs = [[resample(to_src(np.asarray(k, float), f['crop']), 2.0) for k in KP[n]] for n, f in enumerate(fr)]
            arms = [[srcs[n][i] for i in PI[n][0]] for n in range(len(fr))]
            recs = pool.map(transition, [(arms[t], arms[t + 1], fr[t]['crop']['side']) for t in trans], chunksize=4)
            st, kc = stats(arms, trans, recs)
            evs = []
            for r, t in zip(recs, trans):
                R, tt = r['R'], r['t']; sc_ = fr[t]['crop']['side'] / 512
                for e in r['events']:
                    k = e['kind']; d = {'kind': k}
                    if k == 'jump':
                        A = arms[t][e['a']] @ R.T + tt; B = arms[t + 1][e['b']]
                        la, lb = arc_length(A), arc_length(B); Sh, Lo = (A, B) if la < lb else (B, A)
                        d['along_arm'] = bool(one_sided(Sh, Lo) / sc_ <= 4 and abs(la - lb) / sc_ >= 8)
                        evs.append(d); continue
                    if k in ('appear', 'split'):
                        fe, fo, ie, Eo = t + 1, t, e['b'], (arms[t + 1][e['b']] - tt) @ R; excl = {i for i, _ in r['links']}
                    else:
                        fe, fo, ie, Eo = t, t + 1, e['a'], arms[t][e['a']] @ R.T + tt; excl = {j for _, j in r['links']}
                    ke = PI[fe][0][ie]; d['score_e'] = float(S[fe][ke])
                    others = [a for q, a in enumerate(arms[fe]) if q != ie]
                    E = arms[fe][ie]
                    d['contain_crop'] = float(min([min(one_sided(E, o), one_sided(o, E)) for o in others], default=1e9) / sc_)
                    keptk = PI[fo][0]; linked = {keptk[i] for i in excl}
                    cands = [q for q in range(len(S[fo])) if q not in linked]
                    if cands:
                        ch = np.array([chamfer(Eo, srcs[fo][q]) for q in cands]) / sc_
                        j = int(np.argmin(ch)); q = cands[j]
                        d['latent_score'] = float(S[fo][q]); d['latent_chamfer_crop'] = float(ch[j])
                        if ch[j] <= 8:
                            d['latent'] = 'kept_unlinked' if q in keptk else ('dedup_suppressed' if q in PI[fo][1] else 'below_conf')
                        else:
                            d['latent'] = 'none'
                    else:
                        d['latent'] = 'none'
                    evs.append(d)
            nj = [e for e in evs if e['kind'] != 'jump']
            conf = 0.4
            near = np.mean([((np.asarray(s) >= conf - 0.1) & (np.asarray(s) < conf + 0.1)).sum() for s in S])
            res[clip] = {'stats': st, 'event_counts': kc,
                         'latent_by_kind': {k: dict(Counter(e['latent'] for e in nj if e['kind'] == k)) for k in ('appear', 'vanish', 'split', 'merge')},
                         'hover_share_of_below_conf': round(float(np.mean([abs(e['score_e'] - conf) <= 0.1 and abs(e['latent_score'] - conf) <= 0.1
                                                                           for e in nj if e['latent'] == 'below_conf'])), 3) if any(e['latent'] == 'below_conf' for e in nj) else None,
                         'event_arm_score_median': round(float(np.median([e['score_e'] for e in nj])), 3) if nj else None,
                         'split_merge_contain_crop_median': round(float(np.median([e['contain_crop'] for e in nj if e['kind'] in ('split', 'merge')])), 2) if any(e['kind'] in ('split', 'merge') for e in nj) else None,
                         'jumps_along_arm': f"{sum(e['along_arm'] for e in evs if e['kind'] == 'jump')}/{sum(e['kind'] == 'jump' for e in evs)}",
                         'raw_detections_per_frame_within_0.1_of_conf': round(float(near), 3),
                         'kept_per_frame': round(float(np.mean([len(p[0]) for p in PI])), 3),
                         'dedup_suppressed_per_frame': round(float(np.mean([len(p[1]) for p in PI])), 3)}
            print(clip, json.dumps(res[clip]), flush=True)
    json.dump(res, open(OUT / 'results' / 'anatomy_yolo.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
