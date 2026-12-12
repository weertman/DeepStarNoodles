"""Deterministic GPU-work proxy: walker-steps and recurrent iterations per 16-crop batch, from the superset replay."""
from emu import *
d = load("val_t02"); us = list(d["W"])
def steps(w, inv_gate):
    P = w["probs"]
    if inv_gate is not None and P[0, 0] >= inv_gate: return 1
    return len(P)
for name, thr, gate in (("published", 0.2, 0.6), ("recall", 0.05, None), ("recall_hard0.9", 0.05, 0.9), ("tip0.2_gate0.8", 0.2, 0.8), ("tip0.2_gate0.7", 0.2, 0.7), ("tip0.2_gateNone", 0.2, None)):
    tot = it = nw = 0
    for i in range(0, len(us), 16):
        mx = 0
        for u in us[i:i + 16]:
            ws, _ = select(d, u, tip_thr=thr, nms=4)
            for w in ws:
                s = steps(w, gate); tot += s; mx = max(mx, s); nw += 1
        it += mx
    print(f"{name}: walkers {nw}, walker-steps {tot} ({tot/len(us):.1f}/crop), loop iterations {it}")
