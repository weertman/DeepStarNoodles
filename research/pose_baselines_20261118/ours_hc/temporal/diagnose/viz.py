"""Illustrative event images from the cached internals -> figs/*.jpg (internal; approved clips only, no new clips).

Each figure: one row per event. Panels: frame t | frame t+1 (the model's output: kept arms white, the event arm magenta
with its score; in the frame lacking it, the latent counterpart proposal dashed magenta with its score; other
proposals within 0.1 below tau thin red) | anchor heat (sigmoid) of the event frame with every seed (green = kept,
red = not kept, magenta = event arm's seed) | the same two frames after a lever ('after' rows: kept arms cyan).
"""
import json, sys
import cv2, numpy as np
from clipdata import Clip, OUT, ROOT
from diag_predictor import nms_keep
from link import transition
from sweep import hysteresis

S = 384


def img(C, f):
    im = cv2.imread(str(ROOT / 'viz/clips' / C.clip / C.fr[f]['image']))
    return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)


def poly(im, p, col, w, dashed=False):
    q = np.int32(np.round(p * S / 512))
    if dashed:
        for a in range(0, len(q) - 1, 6):
            cv2.line(im, tuple(q[a]), tuple(q[min(a + 3, len(q) - 1)]), col, w, cv2.LINE_AA)
    else:
        cv2.polylines(im, [q], False, col, w, cv2.LINE_AA)
    cv2.circle(im, tuple(q[-1]), w + 1, col, -1)


def label(im, p, txt, col):
    q = np.int32(np.round(p[len(p) // 2] * S / 512)) + 4
    cv2.putText(im, txt, tuple(q), 0, 0.42, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, txt, tuple(q), 0, 0.42, col, 1, cv2.LINE_AA)


def panel(C, f, keep, hl=None, latent=None, near=True, kept_col=(235, 235, 235), title=''):
    im = img(C, f); sc = C.z['score'][f]
    if near:
        for k in np.flatnonzero((sc >= C.tau - 0.1) & (sc < C.tau)):
            if k != latent:
                poly(im, C.curves[f, k], (60, 60, 230), 1)
    for k in np.flatnonzero(keep[f]):
        if k != hl:
            poly(im, C.curves[f, k], kept_col, 1)
    if hl is not None:
        poly(im, C.curves[f, hl], (255, 0, 255), 3); label(im, C.curves[f, hl], f'{sc[hl]:.2f}', (255, 0, 255))
    if latent is not None:
        poly(im, C.curves[f, latent], (255, 0, 255), 2, dashed=True); label(im, C.curves[f, latent], f'{sc[latent]:.2f}', (255, 120, 255))
    cv2.putText(im, f"{title} f{C.fr[f]['frame']} n={int(keep[f].sum())}", (6, 20), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, f"{title} f{C.fr[f]['frame']} n={int(keep[f].sum())}", (6, 20), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def heat(C, f, keep, hl):
    g = cv2.cvtColor(cv2.cvtColor(img(C, f), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    h = 1 / (1 + np.exp(-C.z['anchor_logit'][f].astype(np.float32)))
    hc = cv2.applyColorMap(np.uint8(255 * np.clip(h / max(h.max(), 1e-3), 0, 1)), cv2.COLORMAP_INFERNO)
    im = cv2.addWeighted(g, 0.45, cv2.resize(hc, (S, S), interpolation=cv2.INTER_NEAREST), 0.55, 0)
    for k in range(C.K):
        p = tuple(np.int32(np.round(C.z['anc'][f, k] * S / 512)))
        col = (255, 0, 255) if k == hl else ((0, 220, 0) if keep[f, k] else (60, 60, 230))
        if C.z['ptype'][f, k] == 0:
            cv2.circle(im, p, 4 if k == hl else 3, col, -1 if k == hl else 1, cv2.LINE_AA)
        else:
            cv2.drawMarker(im, p, col, cv2.MARKER_TRIANGLE_UP, 7, 1)
    cv2.putText(im, 'anchor heat + seeds (o anchor, ^ tip)', (6, 20), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def row(C, ev, keep, after=None, after_name=''):
    t = ev['t']
    if ev['kind'] in ('appear', 'split'):
        a = panel(C, t, keep, latent=ev['latent_k'] if ev['latent_chamfer_crop'] <= 8 else None, title='t')
        b = panel(C, t + 1, keep, hl=ev['k_e'], title='t+1'); fe, he = t + 1, ev['k_e']
    elif ev['kind'] in ('vanish', 'merge'):
        a = panel(C, t, keep, hl=ev['k_e'], title='t')
        b = panel(C, t + 1, keep, latent=ev['latent_k'] if ev['latent_chamfer_crop'] <= 8 else None, title='t+1'); fe, he = t, ev['k_e']
    else:
        a = panel(C, t, keep, hl=ev['k_t'], title='t'); b = panel(C, t + 1, keep, hl=ev['k_t1'], title='t+1'); fe, he = t + 1, ev['k_t1']
    parts = [a, b, heat(C, fe, keep, he)]
    if after is not None:
        parts += [panel(C, t, after, near=False, kept_col=(255, 255, 0), title=after_name),
                  panel(C, t + 1, after, near=False, kept_col=(255, 255, 0), title=after_name)]
    r = np.hstack(parts)
    head = np.zeros((24, r.shape[1], 3), np.uint8)
    txt = (f"{C.model} {C.clip} f{C.fr[t]['frame']}->{C.fr[t + 1]['frame']} {ev['kind']} -> {ev['cls']}"
           + (f" ({ev.get('a_sub')})" if ev.get('a_sub') else '') + f"  latent {ev.get('latent')}"
           + (f"  twin contain {ev['dup_contain_crop']:.1f}px sym {ev['dup_sym_crop']:.1f}px" if ev.get('dup_contain_crop') is not None and ev['kind'] in ('split', 'merge') else '')
           + (f"  shorter-on-longer {ev['short_on_long_crop']:.1f}px len {ev['len_t_crop']:.0f}->{ev['len_t1_crop']:.0f}" if ev['kind'] == 'jump' else ''))
    cv2.putText(head, txt, (6, 17), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, r])


def main():
    E = json.load(open(OUT / 'results' / 'events_h9_classified.json'))
    picks = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
    lever = json.load(open(OUT / 'results' / 'viz_lever.json'))      # {'name', 'tau_lo', 'tau_hi'} chosen from the sweep
    for clip in ['sleepy_t04A', 'flip_i2']:
        C = Clip('h9', clip)
        idx, arms = C.arms(C.z['keep'])
        from multiprocessing import Pool
        with Pool(16) as p:
            recs = p.map(transition, [(arms[t], arms[t + 1], C.side(t)) for t in C.trans], chunksize=4)
        after = hysteresis(C, recs, lever['tau_lo'], lever['tau_hi'], C.nms, 'sym')
        ev = [e for e in E if e['clip'] == clip]
        sel = []
        for want in picks[clip]:
            cand = [e for e in ev if all(e.get(k) == v for k, v in want.items())]
            if cand:
                sel.append(cand[0])
        rows = [row(C, e, C.z['keep'], after, lever['name']) for e in sel]
        if rows:
            out = np.vstack(rows)
            cv2.imwrite(str(OUT / 'figs' / f'events_{clip}.jpg'), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(clip, len(rows), 'rows', out.shape)


if __name__ == '__main__':
    main()
