exec(open("exp_scripts/s3.py").read().split("run2(0.9")[0])
from deepstarnoodles.dataset import _resample_polyline
def onesided(a, b):
    A = _resample_polyline(np.asarray(a, float), spacing=2.0); Bp = _resample_polyline(np.asarray(b, float), spacing=2.0)
    D = np.sqrt(((A[:, None] - Bp[None]) ** 2).sum(-1)); return D.min(1).mean(), D.min(0).mean()
def nms_tip(arms, okey, r=8, T=10, sub=None):
    order = sorted(arms, key=okey, reverse=True); kept = []
    for a in order:
        ok = True
        for b in kept:
            ab, ba = onesided(a["polyline"], b["polyline"]); c = 0.5 * (ab + ba)
            td = np.linalg.norm(a["polyline"][-1] - b["polyline"][-1])
            if (c < r and td < T) or (sub is not None and ab < sub):
                ok = False; break
        if ok: kept.append(a)
    return kept
for T in (8, 12, 16):
    run2(0.9, lambda a: a["p4"], f"tipnms8,T{T}", lambda k, o: nms_tip(k, o, 8, T))
for sub in (2.5, 3.5):
    run2(0.9, lambda a: a["p4"], f"tipnms8,T12,sub{sub}", lambda k, o: nms_tip(k, o, 8, 12, sub))
run2(0.9, lambda a: a["p4"], f"tipnms10,T12", lambda k, o: nms_tip(k, o, 10, 12))
