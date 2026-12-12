"""Merged-arm test: max turning over a 12 px window; drop or truncate arms with a sharp turn (on top of learned dedup)."""
import sys, pickle, numpy as np
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, fasteval as F
S=F.Split("val"); Q,PP=pickle.load(open("raw/val_nosup_qp.pkl","rb"))
def maxturn(p, k=3):
    p=np.asarray(p,float)
    if len(p)<2*k+1: return 0.0, 0
    a=p[k:-k]-p[:-2*k]; b=p[2*k:]-p[k:-k]
    c=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)
    ang=np.degrees(np.arccos(np.clip(c,-1,1))); j=int(ang.argmax()); return float(ang[j]), j+k
T={u:[maxturn(a["polyline"]) for a in arms] for u,arms in S.raw.items()}
L=S.L
tps=[T[u][i][0] for u in T for i,l in enumerate(L[u]["lab"]) if l=="TP"]; fps=[T[u][i][0] for u in T for i,l in enumerate(L[u]["lab"]) if l!="TP"]
print("turn pct TP", np.percentile(tps,[50,90,95,99]).round(0), "nonTP", np.percentile(fps,[50,90,95,99]).round(0))
for th in [999,60,75,90,110]:
    keep={}
    for u,arms in S.raw.items():
        kept=[]
        for i in np.argsort(-Q[u],kind="stable"):
            if Q[u][i]<0.2 or T[u][i][0]>th: continue
            if any(PP[u].get((min(i,j),max(i,j)),0)>0.3 for j in kept): continue
            kept.append(int(i))
        keep[u]=kept
    print("drop turn>",th,S.score_subset(keep))
