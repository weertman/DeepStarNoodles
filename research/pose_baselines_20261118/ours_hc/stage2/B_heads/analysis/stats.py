import pickle, sys, numpy as np
for p in sys.argv[1:]:
    D = pickle.load(open(p, "rb")); A = D["A"]; m8 = A["mc"] <= 8
    ngt = sum(c["ngt"] for c in D["crops"]); cov = sum((c["C"].min(0) <= 8).sum() for c in D["crops"] if c["C"].size)
    cov4 = sum((c["C"].min(0) <= 4).sum() for c in D["crops"] if c["C"].size)
    print(f"{p.split('/')[-1]:40s} cands/gt {len(m8)/ngt:.2f} cov@8 {cov/ngt:.3f} cov@4 {cov4/ngt:.3f} cand<=8 {m8.mean():.3f} "
          f"base_err {np.linalg.norm(A['tgt']['base'][m8],axis=1).mean():.2f} tip_err {np.linalg.norm(A['tgt']['tip'][m8],axis=1).mean():.2f} "
          f"mc_med {np.median(A['mc'][m8]):.2f}", flush=True)
