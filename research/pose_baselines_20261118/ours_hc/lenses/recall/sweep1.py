from emu import *
d = load("val_t02")
def run(**kw):
    p, a, m = decode(d, **kw); s = hc.score(p); n = sum(len(v) for v in p.values())
    print(kw, "miss", m, "n", n, {k: float(v) for k, v in s.items()}, flush=True); return s
run()
for it in (0.5, 0.55, 0.65, 0.7, 0.8, 0.9, None): run(invalid_thr=it)
for tt in (0.1, 0.15, 0.25, 0.3): run(tip_thr=tt)
for r in (2, 3, 5, 6): run(nms=r)
run(gated=True)
for lt in (0.3, 0.4, 0.5): run(lost_thr=lt)
run(emit_lost=True)
