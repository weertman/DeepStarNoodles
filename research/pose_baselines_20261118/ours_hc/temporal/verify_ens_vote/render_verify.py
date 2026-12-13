"""Verifier render, APPROVED clips only (flip_i2, sleepy_t04A). Panels: H9 | D4 | ens_vote (chosen) | ens_vote+byte_hyst.
Green thick = arm present in this method but not in H9 (Chamfer > 8 crop px to every H9 arm); red thick on H9 panel = H9 arm
absent from ens_vote; yellow = shared. Picks stretches: (a) most ens-vs-H9 arm differences, (b) largest H9 arm-count rise
(an arm 'coming into view'), (c) highest motion (flip only)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
from common import APPROVED, CACHE, clip_frames, load_arms, chamfer, resample
V = T / 'verify_ens_vote'
S = 360
def P(path): return json.load(open(path))
def ch(a, b): return chamfer(resample(np.asarray(a, float), 2.0), resample(np.asarray(b, float), 2.0))
def unmatched(A, B, tol=8.0):
    return {i for i, a in enumerate(A) if not any(ch(a, b) <= tol for b in B)}
def panel(img, arms, hl, title, col_hl):
    im = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    for k, a in enumerate(arms):
        q = np.int32(np.round(np.asarray(a) * S / 512)); h = k in hl
        col = col_hl if h else (0, 230, 255)
        cv2.polylines(im, [q], False, col, 3 if h else 1, cv2.LINE_AA); cv2.circle(im, tuple(q[-1]), 3, col, -1)
    cv2.rectangle(im, (0, 0), (S, 20), (0, 0, 0), -1)
    cv2.putText(im, f'{title} n={len(arms)}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im
info = {}
for clip in APPROVED:
    assert clip in ('flip_i2', 'sleepy_t04A')
    fr = clip_frames(clip)
    M = {'H9': P(CACHE / 'h9' / 'clips' / f'{clip}.json'), 'D4': P(CACHE / 'd4' / 'clips' / f'{clip}.json'),
         'ens': P(V / 'results' / 'ens_vote' / 'preds_clips' / f'{clip}.json'),
         'stack': P(V / 'results' / 'ens_vote_byte_hyst_lo01' / 'preds_clips' / f'{clip}.json')}
    A = {k: [load_arms(m[f['uid']]) for f in fr] for k, m in M.items()}
    add = [unmatched(A['ens'][t], A['H9'][t]) for t in range(len(fr))]
    drop = [unmatched(A['H9'][t], A['ens'][t]) for t in range(len(fr))]
    nd = np.array([len(a) + len(d) for a, d in zip(add, drop)])
    nh = np.array([len(x) for x in A['H9']]); ne = np.array([len(x) for x in A['ens']])
    W = 8
    sa = int(np.argmax(np.convolve(nd, np.ones(W), 'valid')))
    rise = np.r_[0, np.diff(nh)]; sb = int(max(0, np.argmax(rise) - 3))
    picks = {'most_diff': sa, 'h9_count_rise': sb}
    if clip == 'flip_i2':
        # motion proxy: mean abs diff of consecutive images
        g = [cv2.cvtColor(cv2.resize(cv2.imread(f['image_abs']), (128, 128)), cv2.COLOR_BGR2GRAY).astype(float) for f in fr]
        mo = np.r_[0, [np.abs(g[t] - g[t - 1]).mean() for t in range(1, len(g))]]
        picks['high_motion'] = int(np.argmax(np.convolve(mo, np.ones(W), 'valid')))
    info[clip] = dict(picks=picks, frames_with_added=int(sum(len(a) > 0 for a in add)), frames_with_dropped=int(sum(len(d) > 0 for d in drop)),
                      added_total=int(sum(map(len, add))), dropped_total=int(sum(map(len, drop))), n_frames=len(fr),
                      mean_n=dict(H9=float(nh.mean()), ens=float(ne.mean())))
    for name, s in picks.items():
        rows = []
        for t in range(s, min(s + W, len(fr))):
            img = cv2.imread(fr[t]['image_abs'])
            dD = unmatched(A['D4'][t], A['H9'][t]); dS = unmatched(A['stack'][t], A['H9'][t])
            tiles = [panel(img, A['H9'][t], drop[t], f'H9 t={fr[t]["time_s"]:.1f}', (0, 0, 255)),
                     panel(img, A['D4'][t], dD, 'D4', (0, 200, 0)),
                     panel(img, A['ens'][t], add[t], 'ens_vote', (0, 200, 0)),
                     panel(img, A['stack'][t], dS, 'ens+byte_hyst', (0, 200, 0))]
            rows.append(np.concatenate(sum([[x, np.full((S, 4, 3), 255, np.uint8)] for x in tiles], [])[:-1], 1))
        sheet = np.concatenate(sum([[r, np.full((4, r.shape[1], 3), 255, np.uint8)] for r in rows], [])[:-1], 0)
        cv2.imwrite(str(V / 'viz' / f'{clip}_{name}_f{s:04d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump(info, open(V / 'viz' / 'render_info.json', 'w'), indent=1)
print(json.dumps(info))
