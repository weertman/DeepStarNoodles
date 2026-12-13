from run import *
arms = load_arms()
for dead in (1.0, 1.5, 2.0):
    for osig in (3.0,):
        kw = dict(method="cl_peak", thr=0.3, osig=osig, dead=dead, R=8.0, clip=8.0)
        run(f"E08 cl_peak dead-zone {kw}", lambda a, m, kw=kw: RF.refine_polyline(a["polyline"], m, **kw), arms)
kw = dict(method="cl_peak", thr=0.3, osig=3.0, dead=1.5, R=8.0, clip=8.0, taper=10.0)
run(f"E08 cl_peak dead-zone {kw}", lambda a, m, kw=kw: RF.refine_polyline(a["polyline"], m, **kw), arms)
