from run import *
arms = load_arms()
run("E00 baseline (published polyline)", lambda a, m: a["polyline"], arms)
for meth, kw in [("cl_peak", dict(thr=0.3)), ("cl_peak", dict(thr=0.1)), ("cl_cent", dict()), ("sup_mid", dict(thr=0.5)),
                 ("sup_mid", dict(thr=0.5, R=8.0))]:
    for osig in (3.0, 8.0):
        kw2 = dict(kw, osig=osig)
        run(f"E01 {meth} {kw2}", lambda a, m, meth=meth, kw2=kw2: RF.refine_polyline(a["polyline"], m, meth, **kw2), arms)
