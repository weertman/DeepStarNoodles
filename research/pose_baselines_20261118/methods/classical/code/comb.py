"""Round 3: combine the px15 class maps with the px24 distance-regression map into a new arm-centre map.
mode reg: 1 - d/dmax ; prod: p_tube * (1 - d/dmax) ; gmean: sqrt(p_tube * (1 - d/dmax)) ; pow<k>: (1 - d/dmax)^k
python comb.py --probs P.npz --dist D.npz --mode prod --out X.npz"""
import argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--probs"); ap.add_argument("--dist"); ap.add_argument("--mode", default="prod")
ap.add_argument("--dmax", type=float, default=12.0); ap.add_argument("--out")
ap.add_argument("--sep", default="", help="round 4: px28 separation-score cache")
a = ap.parse_args()
P = np.load(a.probs); D = np.load(a.dist)
assert (P["uids"] == D["uids"]).all()
r = np.clip(1 - D["dist"].astype(np.float32) / a.dmax, 0, 1)
t = P["tube"].astype(np.float32)
if a.mode == "reg":
    m = r
elif a.mode == "prod":
    m = t * r
elif a.mode == "gmean":
    m = np.sqrt(t * r)
elif a.mode.startswith("pow"):
    m = r ** float(a.mode[3:])
elif a.mode.startswith("mix"):
    w = float(a.mode[3:]); m = w * t + (1 - w) * r
if a.sep:
    S = np.load(a.sep); assert (P["uids"] == S["uids"]).all()
    sp = np.clip(S["dist"].astype(np.float32), 0, 1)
    if a.mode == "sep":
        m = sp
    elif a.mode == "gsep":       # sqrt(p_tube * s)
        m = np.sqrt(t * sp)
    elif a.mode == "g3":         # (p_tube * (1 - d/dmax) * s)^(1/3)
        m = np.cbrt(t * r * sp)
    elif a.mode.startswith("gm_sep"):  # gmean24 * s^k
        m = np.sqrt(t * r) * sp ** float(a.mode[6:] or 1)
    elif a.mode == "g24s":       # sqrt(gmean24 * s)
        m = np.sqrt(np.sqrt(t * r) * sp)
np.savez(a.out, uids=P["uids"], tube=m.astype(np.float16), disc=P["disc"])
print("ok", m.shape)
