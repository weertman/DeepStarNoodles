import json, numpy as np, sys
P=json.load(open(sys.argv[1])); mode=sys.argv[2]; T=float(sys.argv[3]); tip=int(sys.argv[4])
out={}
for u,arms in P.items():
    A=[np.asarray(a,float) for a in arms]
    if len(A)<3: out[u]=arms; continue
    c=np.median([a[0] for a in A],0)
    Ls=np.median([np.linalg.norm(np.diff(a,axis=0),axis=1).sum() for a in A])
    keep=[]
    for a,raw in zip(A,arms):
        db=np.linalg.norm(a[0]-c); dt=np.linalg.norm(a[-1]-c)
        thr=T if mode=="abs" else T*Ls
        if db>thr: continue
        if tip and dt<db: continue
        keep.append(raw)
    out[u]=keep
json.dump(out,open(sys.argv[5],"w"))
