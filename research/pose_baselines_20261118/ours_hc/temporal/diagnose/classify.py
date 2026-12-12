"""Cause anatomy of every temporal event of a fused-family model (H9, D4) on both clips, from cached internals.

python classify.py --model h9   -> results/events_<model>_classified.json, results/anatomy_<model>.json (+ printed table)

For each linker event (appear / vanish / split / merge / jump; linker = temporal_baseline, reproduced exactly):
  Fe = the frame where the event arm E exists, Fo = the other frame (appear/split: Fe=t+1; vanish/merge: Fe=t).
  E is mapped into Fo with the linker's rigid transform; the LATENT COUNTERPART q is the Fo proposal (any of the 64, kept
  linked arms excluded) with the smallest symmetric Chamfer to the mapped E, accepted if <= 8 crop px.
Flags:
  crop_jump   crop box moved/rescaled by > 5% of its side between t and t+1                                    (f)
  border      E touches the crop border (<= 2 crop px) in Fe, or >= 10% of mapped E lies outside the Fo crop      (e)
  dup         E lies on another kept arm of Fe (containment = min one-sided mean distance <= 4 crop px; the
              built-in NMS uses the symmetric mean, which a partial copy exceeds)                                (b)
  latent      q status in Fo: below_tau / nms_suppressed / kept_unlinked / none
  seed_moved  no Fo seed of E's type (anchor peak or tip peak) within 8 crop px of E's mapped seed                 (c)
  along_arm   (jump only) the shorter of the two curves lies on the longer (one-sided <= 4 crop px) and the length
              changed >= 8 crop px: the tip end slid along the arm                                               (d)
  support_drop mean Hydra support along E falls below 0.5 in Fo and by > 0.25 vs Fe (dense evidence lost)
Primary class (first rule that fires): e border > b (dup, or q nms_suppressed) > a (q below_tau)
  > g_link (q kept but unlinked) > c (seed_moved) > d (along_arm) > g_curve (seed present, curve diverged) / g_motion
  (jump not along the arm).  Every flag is also reported on its own (multi-label table).
  (f) crop_jump is a FLAG, not a primary class: recrop.py / recrop_eval.py re-cut flip_i2 with temporally smoothed boxes
  and the event rate did not change (results/recrop_eval.json), so crop jumps co-occur with fast motion but do not cause
  the events. 'f_crop_jump' events are reported as the share of events that coincide with a > 5% box change.
Count flicker |dn| of a transition is shared among its events whose sign matches dn (appear/split +1, vanish/merge -1).
"""
import argparse, json
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import map_coordinates
from clipdata import Clip, OUT
from link import transition, stats, one_sided, chamfer, arc_length, KINDS

CROP_JUMP, BORDER_PX, OUT_FRAC, DUP_PX, LATENT_PX, SEED_PX, ALONG_PX, DLEN_PX = 0.05, 2.0, 0.10, 4.0, 8.0, 8.0, 4.0, 8.0
CLASSES = ['f_crop_jump', 'e_border', 'b_nms_duplicate', 'a_score_threshold', 'g_link', 'c_seed_peak', 'd_tip_along_arm',
           'g_curve', 'g_motion']


def to_crop(p, c):
    return (p - np.array([c['left'], c['top']])) * (512.0 / c['side'])


def sample_map(m, pc):
    """Bilinear sample of a stride-4 map at crop px points."""
    u = (pc + 0.5) / 4 - 0.5
    return map_coordinates(m.astype(np.float32), [u[:, 1], u[:, 0]], order=1, mode='nearest')


def analyse(C, recs, idx):
    fr, z, tau = C.fr, C.z, C.tau
    out = []
    for r, t in zip(recs, C.trans):
        R, tt = r['R'], r['t']
        c0, c1 = fr[t]['crop'], fr[t + 1]['crop']
        cj = max(abs(c0['left'] - c1['left']), abs(c0['top'] - c1['top']), abs(c0['side'] - c1['side'])) / c0['side']
        sc = c0['side'] / 512.0
        linkedA = {i for i, _ in r['links']}; linkedB = {j for _, j in r['links']}
        nA, nB = r['nA'], r['nB']; dn = nB - nA
        sgn = {'appear': 1, 'split': 1, 'vanish': -1, 'merge': -1, 'jump': 0}
        evs = r['events']; match = [e for e in evs if np.sign(sgn[e['kind']]) == np.sign(dn) and dn != 0]
        for e in evs:
            k = e['kind']
            d = dict(clip=C.clip, t=t, frame=fr[t]['frame'], kind=k, a=e['a'], b=e['b'], crop_jump=bool(cj > CROP_JUMP),
                     crop_change=round(cj, 4), dn=int(dn), flicker_share=float(abs(dn) / len(match)) if e in match else 0.0)
            if k == 'jump':
                ka, kb = int(idx[t][e['a']]), int(idx[t + 1][e['b']])
                A = C.src(t, ka) @ R.T + tt; B = C.src(t + 1, kb)
                la, lb = arc_length(A), arc_length(B)
                S, L = (A, B) if la < lb else (B, A)
                along = one_sided(S, L) / sc
                d.update(k_t=ka, k_t1=kb, score_t=float(z['score'][t, ka]), score_t1=float(z['score'][t + 1, kb]),
                         ptype_t=int(z['ptype'][t, ka]), ptype_t1=int(z['ptype'][t + 1, kb]), linked=e.get('linked'),
                         len_t_crop=la / sc, len_t1_crop=lb / sc, short_on_long_crop=along, chamfer_crop=chamfer(A, B) / sc,
                         tip_disp_crop=float(np.linalg.norm(A[-1] - B[-1]) / sc))
                d['along_arm'] = bool(along <= ALONG_PX and abs(la - lb) / sc >= DLEN_PX)
                sa = to_crop(C.src(t, ka)[:1], c0)[0]; sb_ = to_crop(C.src(t + 1, kb)[:1], c1)[0]
                # same seed? (seed of t mapped to t+1)
                seed_a = (z['anc'][t, ka] * sc + np.array([c0['left'], c0['top']])) @ R.T + tt
                seed_b = z['anc'][t + 1, kb] * (c1['side'] / 512) + np.array([c1['left'], c1['top']])
                d['same_seed'] = bool(np.linalg.norm(seed_a - seed_b) / sc <= SEED_PX)
                # did the other frame hold a non-kept proposal matching the arm (the other length)?
                alt = [chamfer(A, C.src(t + 1, q)) / sc for q in range(C.K) if q != kb]
                d['alt_t1_crop'] = float(min(alt))
                tipc = [to_crop(A[-1:] , c1)[0], to_crop(B[-1:], c1)[0]]
                d['border'] = bool(any(min(p[0], p[1], 511 - p[0], 511 - p[1]) <= BORDER_PX for p in tipc))
                d['dup'] = False; d['latent'] = None; d['seed_moved'] = None; d['support_drop'] = None
                if d['border']:
                    cls = 'e_border'
                elif d['along_arm']:
                    cls = 'd_tip_along_arm'
                else:
                    cls = 'g_motion'
                d['cls'] = cls; out.append(d); continue
            if k in ('appear', 'split'):
                fe, fo, ie = t + 1, t, e['b']
                mp = lambda p: (p - tt) @ R                       # t+1 -> t
                mseed = lambda s: (s - tt) @ R
                excl = linkedA; twin = e.get('pb')
            else:
                fe, fo, ie = t, t + 1, e['a']
                mp = lambda p: p @ R.T + tt
                mseed = mp
                excl = linkedB; twin = e.get('pa')
            ke = int(idx[fe][ie]); ce, co = fr[fe]['crop'], fr[fo]['crop']
            E = C.src(fe, ke); Eo = mp(E)
            Ecrop = to_crop(E, ce); Eoc = to_crop(Eo, co)
            touch = float(np.min(np.minimum.reduce([Ecrop[:, 0], Ecrop[:, 1], 511 - Ecrop[:, 0], 511 - Ecrop[:, 1]])))
            outf = float(np.mean((Eoc < 0).any(1) | (Eoc > 511).any(1)))
            d.update(k_e=ke, frame_e=fr[fe]['frame'], score_e=float(z['score'][fe, ke]), ptype_e=int(z['ptype'][fe, ke]),
                     len_e_crop=arc_length(E) / sc, border_dist_crop=touch, out_frac_o=outf)
            d['border'] = bool(touch <= BORDER_PX or outf >= OUT_FRAC)
            # duplicate in Fe: containment distance to every other kept arm of Fe (cached GPU one-sided distances, crop px)
            kept_e = [int(q) for q in idx[fe] if q != ke]
            if kept_e:
                m = z['nms_m'][fe]
                cont = [min(m[ke, q], m[q, ke]) for q in kept_e]
                j = int(np.argmin(cont)); qd = kept_e[j]
                d.update(dup_partner=qd, dup_contain_crop=float(cont[j]), dup_sym_crop=float(0.5 * (m[ke, qd] + m[qd, ke])),
                         dup_e_on_partner=float(m[ke, qd]), dup_partner_on_e=float(m[qd, ke]),
                         dup_partner_score=float(z['score'][fe, qd]), dup_partner_ptype=int(z['ptype'][fe, qd]),
                         dup_partner_len_crop=arc_length(C.src(fe, qd)) / sc)
                d['dup'] = bool(cont[j] <= DUP_PX)
            else:
                d['dup'] = False
            d['twin_linker'] = None if twin is None else int(idx[fe][twin])
            # latent counterpart in Fo
            linked_k = {int(idx[fo][i]) for i in excl}
            cands = [q for q in range(C.K) if q not in linked_k]
            ch = np.array([chamfer(Eo, C.src(fo, q)) for q in cands]) / sc
            j = int(np.argmin(ch)); q = cands[j]
            d.update(latent_k=q, latent_chamfer_crop=float(ch[j]), latent_score=float(z['score'][fo, q]),
                     latent_ptype=int(z['ptype'][fo, q]))
            if ch[j] <= LATENT_PX:
                if z['keep'][fo, q]:
                    d['latent'] = 'kept_unlinked'
                elif z['score'][fo, q] < tau:
                    d['latent'] = 'below_tau'
                else:
                    d['latent'] = 'nms_suppressed'
                    sb = int(z['supp_by'][fo, q]); mm = z['nms_m'][fo]
                    d.update(latent_suppressor=sb, latent_supp_sym_crop=float(0.5 * (mm[q, sb] + mm[sb, q])),
                             latent_supp_contain_crop=float(min(mm[q, sb], mm[sb, q])))
            else:
                d['latent'] = 'none'
            # seed persistence
            seed = mseed(z['anc'][fe, ke] * (ce['side'] / 512) + np.array([ce['left'], ce['top']]))
            sp = z['ptype'][fo] == z['ptype'][fe, ke]
            so = z['anc'][fo][sp] * (co['side'] / 512) + np.array([co['left'], co['top']])
            dseed = float(np.min(np.linalg.norm(so - seed, axis=1)) / sc)
            d['seed_dist_crop'] = dseed; d['seed_moved'] = bool(dseed > SEED_PX)
            # dense support along E in Fe and along mapped E in Fo
            se = float(sample_map(z['support'][fe], Ecrop).mean()); so_ = float(sample_map(z['support'][fo], np.clip(Eoc, 0, 511)).mean())
            ae = float(sample_map(z['anchor_logit'][fe], Ecrop).max()); ao = float(sample_map(z['anchor_logit'][fo], np.clip(Eoc, 0, 511)).max())
            d.update(support_e=se, support_o=so_, anchor_max_e=ae, anchor_max_o=ao)
            d['support_drop'] = bool(so_ < 0.5 and se - so_ > 0.25)
            if d['border']:
                cls = 'e_border'
            elif d['dup'] or d['latent'] == 'nms_suppressed':
                cls = 'b_nms_duplicate'
            elif d['latent'] == 'below_tau':
                cls = 'a_score_threshold'
            elif d['latent'] == 'kept_unlinked':
                cls = 'g_link'
            elif d['seed_moved']:
                cls = 'c_seed_peak'
            else:
                cls = 'g_curve'
            d['cls'] = cls
            if d['latent'] == 'below_tau':      # hovering: both sides within 0.1 of tau; else a large score swing
                d['a_sub'] = 'hover' if (abs(d['score_e'] - tau) <= 0.1 and abs(d['latent_score'] - tau) <= 0.1) else 'swing'
            out.append(d)
    return out


def stable_scores(C, recs, idx):
    """Scores of kept arms linked both from t-1 and to t+1 with no event touching them (stable), vs event arms."""
    F = C.F; tpos = {t: i for i, t in enumerate(C.trans)}
    inv = defaultdict(set)
    for i, r in enumerate(recs):
        t = C.trans[i]
        for e in r['events']:
            if e['a'] is not None:
                inv[t].add(e['a'])
            if e['b'] is not None:
                inv[t + 1].add(e['b'])
    st = []
    for f in range(1, F - 1):
        if f - 1 not in tpos or f not in tpos:
            continue
        rb, rf = recs[tpos[f - 1]], recs[tpos[f]]
        lb = {j for _, j in rb['links']}; lf = {i for i, _ in rf['links']}
        for a in range(len(idx[f])):
            if a in lb and a in lf and a not in inv[f]:
                st.append(float(C.z['score'][f, idx[f][a]]))
    return np.array(st)


def q(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return {'n': int(len(v)), 'p10': round(float(np.percentile(v, 10)), 3), 'median': round(float(np.median(v)), 3),
            'p90': round(float(np.percentile(v, 90)), 3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='h9'); a = ap.parse_args()
    allev, anat = [], {}
    for clip in ['flip_i2', 'sleepy_t04A']:
        C = Clip(a.model, clip)
        idx, arms = C.arms(C.z['keep'])
        with Pool(24) as p:
            recs = p.map(transition, [(arms[t], arms[t + 1], C.side(t)) for t in C.trans], chunksize=4)
        s, kc = stats(arms, C.trans, recs)
        ev = analyse(C, recs, idx)
        allev += ev
        tot_fl = float(sum(abs(r['nB'] - r['nA']) for r in recs))
        cls_n = Counter(e['cls'] for e in ev)
        cls_n['f_crop_jump'] = sum(e['crop_jump'] for e in ev)          # co-occurrence flag (overlaps the classes)
        cls_fl = defaultdict(float)
        for e in ev:
            cls_fl[e['cls']] += e['flicker_share']
            if e['crop_jump']:
                cls_fl['f_crop_jump'] += e['flicker_share']
        bykind = {k: dict(Counter(e['cls'] for e in ev if e['kind'] == k)) for k in KINDS}
        nonjump = [e for e in ev if e['kind'] != 'jump']
        flags = {'crop_jump': sum(e['crop_jump'] for e in ev), 'border': sum(e['border'] for e in ev),
                 'dup': sum(e['dup'] for e in nonjump), 'support_drop': sum(bool(e['support_drop']) for e in nonjump),
                 'seed_moved': sum(bool(e['seed_moved']) for e in nonjump),
                 'latent': dict(Counter(e['latent'] for e in nonjump)),
                 'latent_by_kind': {k: dict(Counter(e['latent'] for e in nonjump if e['kind'] == k)) for k in KINDS[:4]},
                 'dup_by_kind': {k: sum(e['dup'] for e in nonjump if e['kind'] == k) for k in KINDS[:4]},
                 'event_arm_is_tip_proposal': sum(e['ptype_e'] for e in nonjump),
                 'dup_and_latent': dict(Counter(e['latent'] for e in nonjump if e['dup'])),
                 'a_sub': dict(Counter(e.get('a_sub') for e in nonjump if e['cls'] == 'a_score_threshold')),
                 'a_sub_flicker': {h: round(sum(e['flicker_share'] for e in nonjump if e['cls'] == 'a_score_threshold' and e.get('a_sub') == h), 2) for h in ('hover', 'swing')},
                 'support_e_median': round(float(np.median([e['support_e'] for e in nonjump])), 3) if nonjump else None,
                 'along_arm_jumps': sum(bool(e.get('along_arm')) for e in ev if e['kind'] == 'jump'),
                 'jumps': sum(e['kind'] == 'jump' for e in ev),
                 'along_arm_same_seed': sum(bool(e.get('along_arm')) and e['same_seed'] for e in ev if e['kind'] == 'jump')}
        stab = stable_scores(C, recs, idx)
        blink = [e['score_e'] for e in nonjump]
        lat = [e['latent_score'] for e in nonjump if e['latent'] == 'below_tau']
        tau = C.tau
        score = {'tau': tau, 'stable_kept_arms': q(stab), 'event_arms_in_Fe': q(blink), 'latent_below_tau_in_Fo': q(lat),
                 'frac_within_0.1_of_tau': {'stable': round(float(np.mean(np.abs(stab - tau) <= 0.1)), 3),
                                            'event_arms': round(float(np.mean(np.abs(np.array(blink) - tau) <= 0.1)), 3) if blink else None,
                                            'latent_below_tau': round(float(np.mean(np.abs(np.array(lat) - tau) <= 0.1)), 3) if lat else None},
                 'hist_edges': [0, .1, .2, .25, .31, .35, .4, .5, .6, .8, 1.0001],
                 'hist_stable': np.histogram(stab, [0, .1, .2, .25, .31, .35, .4, .5, .6, .8, 1.0001])[0].tolist(),
                 'hist_event_arms': np.histogram(blink, [0, .1, .2, .25, .31, .35, .4, .5, .6, .8, 1.0001])[0].tolist(),
                 'hist_latent_below_tau': np.histogram(lat, [0, .1, .2, .25, .31, .35, .4, .5, .6, .8, 1.0001])[0].tolist()}
        # tip residual of all linked pairs: along-tangent vs normal component (endpoint sliding vs sideways motion)
        al, no = [], []
        for r, t in zip(recs, C.trans):
            for i, j in r['links']:
                A = arms[t][i] @ r['R'].T + r['t']; B = arms[t + 1][j]
                tg = B[-1] - B[max(0, len(B) - 4)]; tg = tg / (np.linalg.norm(tg) + 1e-9)
                dv = A[-1] - B[-1]; al.append(abs(dv @ tg)); no.append(abs(dv[0] * tg[1] - dv[1] * tg[0]))
        al, no = np.array(al), np.array(no)
        tipdec = {'n_links': int(len(al)), 'along_median_src': round(float(np.median(al)), 3), 'normal_median_src': round(float(np.median(no)), 3),
                  'along_mean_src': round(float(al.mean()), 3), 'normal_mean_src': round(float(no.mean()), 3),
                  'frac_sq_along': round(float((al ** 2).sum() / ((al ** 2).sum() + (no ** 2).sum())), 3)}
        anat[clip] = {'stats': s, 'event_counts': kc, 'n_events': len(ev), 'count_flicker_total': tot_fl,
                      'class_events': {c: int(cls_n.get(c, 0)) for c in CLASSES},
                      'class_event_share': {c: round(cls_n.get(c, 0) / max(len(ev), 1), 3) for c in CLASSES},
                      'class_flicker': {c: round(cls_fl.get(c, 0.0), 2) for c in CLASSES},
                      'class_flicker_share': {c: round(cls_fl.get(c, 0.0) / tot_fl, 3) if tot_fl else None for c in CLASSES},
                      'class_by_kind': bykind, 'flags': flags, 'scores': score, 'tip_residual_decomposition': tipdec}
        print(clip, json.dumps({'events': len(ev), 'cls': anat[clip]['class_event_share'], 'flick': anat[clip]['class_flicker_share']}))
    json.dump(allev, open(OUT / 'results' / f'events_{a.model}_classified.json', 'w'), indent=0, default=float)
    json.dump(anat, open(OUT / 'results' / f'anatomy_{a.model}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
