"""Diagnostic (uses pseudo labels, analysis only): error of the ICP frame-to-frame transform vs the true transform
(similarity part, bend excluded), in crop px at radius 150 px and in degrees, by regime; and composed over k steps."""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402
from runlib import HERE  # noqa: E402

idx = pickle.load(open(HERE / 'cache' / 'prep_index_bj1.pkl', 'rb'))
L = runlib.labels()


def S(c):
    s = c['side'] / 512.0
    return np.array([[s, 0, c['left']], [0, s, c['top']], [0, 0, 1]])


def A3(M):
    M = np.asarray(M); return np.vstack([M, [0, 0, 1]])


out = {'rest': {1: [], 3: [], 6: []}, 'move': {1: [], 3: [], 6: []}}
rot = {'rest': [], 'move': []}
for s, rows in L.items():
    P = runlib._load(idx[('pseudo', s)])
    rg = rows[0]['regime']
    Ttrue = [S(r['crop']) @ A3(r['M']) for r in rows]    # canonical -> source
    for k in (1, 3, 6):
        for t in range(len(rows) - k):
            Mt = Ttrue[t + k] @ np.linalg.inv(Ttrue[t])
            Me = P['G'][t + k] @ np.linalg.inv(P['G'][t])
            sc = rows[t + k]['crop']['side'] / 512.0
            # error at points on a 150-crop-px circle around the frame-t star centre (crop centre)
            c = np.array([rows[t]['crop']['left'] + 256 * sc, rows[t]['crop']['top'] + 256 * sc])
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            pts = c + 150 * sc * np.stack([np.cos(ang), np.sin(ang)], 1)
            e = np.linalg.norm((pts @ Mt[:2, :2].T + Mt[:2, 2]) - (pts @ Me[:2, :2].T + Me[:2, 2]), axis=1).mean() / sc
            out[rg][k].append(e)
            if k == 1:
                rot[rg].append(np.degrees(np.arctan2(Mt[1, 0], Mt[0, 0]) - np.arctan2(Me[1, 0], Me[0, 0])))
for rg in out:
    print(rg, ' '.join(f"k={k}: med {np.median(v):.2f} p90 {np.percentile(v, 90):.2f} crop px" for k, v in out[rg].items()),
          f"| rot err k=1 sd {np.std(rot[rg]):.3f} deg")
