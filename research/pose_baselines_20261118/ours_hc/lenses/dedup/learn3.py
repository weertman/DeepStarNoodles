import sys, pickle, numpy as np
sys.path.insert(0,".")
import fasteval as F, armfeats as AF, learn2 as L2
S=F.Split("val"); A=pickle.load(open("raw/val_nosup_armfeats.pkl","rb")); qm=pickle.load(open("models_learn1.pkl","rb"))["logit_tp"]
pm=pickle.load(open("models_pair.pkl","rb"))["logit"]
q={u:qm.predict_proba(np.array([[f[k] for k in AF.NUM] for f in A[u]]))[:,1] if A[u] else [] for u in A}
Xv,yv,kv=L2.build("val"); p=pm.predict_proba(Xv)[:,1]; P={}
for (u,i,k),v,x in zip(kv,p,Xv): P.setdefault(u,{})[(i,k)]=(v,x[0],x[1])
def run(drop, qthr=-1):
    keep={}
    for u,arms in S.raw.items():
        o=sorted(range(len(arms)),key=lambda i:q[u][i],reverse=True); kept=[]
        for i in o:
            if q[u][i]<qthr: continue
            if not any((t:=P.get(u,{}).get((min(i,j),max(i,j)))) is not None and drop(*t) for j in kept): kept.append(i)
        keep[u]=kept
    return S.score_subset(keep)
for qt in [0,0.1,0.15,0.2,0.25,0.3]:
    print("q>=",qt, run(lambda v,c,o: v>0.3, qt), flush=True)
for th in [0.2,0.3]:
    for c in [4,5,6]:
        print("p>",th,"or ch<",c, run(lambda v,ch,o,th=th,c=c: v>th or ch<c), flush=True)
