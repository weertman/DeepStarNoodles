from run import *
arms = load_arms()
for sig in (4.0, 8.0, 12.0, 16.0):
    for lam in (0.5, 1.0, 2.0):
        run(f"E02 unsharp sig={sig} lam={lam}", lambda a, m, sig=sig, lam=lam: RF.unsharp(a["polyline"], sig, lam), arms)
