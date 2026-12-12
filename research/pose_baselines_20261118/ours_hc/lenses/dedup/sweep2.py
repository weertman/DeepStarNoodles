import sys, pickle, json, numpy as np
sys.path.insert(0,".")
import fasteval as F
split=sys.argv[1] if len(sys.argv)>1 else "val"
S=F.Split(split); PF=pickle.load(open(f"raw/{split}_nosup_pairfeats.pkl","rb"))
def pf(u,i,k): return PF[u].get((min(i,k),max(i,k)))
cdist=lambda a: float(np.linalg.norm(np.asarray(a["polyline"][0])-256))
ORD={
 "default": lambda a:(a["base_score"]>0,a["length_px"],a["tip_score"]),
 "basecentre": lambda a:(-cdist(a),),
 "tip": lambda a:(a["tip_score"],),
 "tip-0.01bc": lambda a:(a["tip_score"]-0.01*cdist(a),),
 "tip-0.005bc": lambda a:(a["tip_score"]-0.005*cdist(a),),
 "statec": lambda a:(a["state_confidence"],),
 "steps": lambda a:(a["steps"],),
}
def run(rule, order="default"):
    keep={}
    for u,arms in S.raw.items():
        o=sorted(range(len(arms)),key=lambda i:ORD[order](arms[i]),reverse=True); kept=[]
        for i in o:
            if not any((f:=pf(u,i,j)) is not None and rule(f,arms[i],arms[j]) for j in kept): kept.append(i)
        keep[u]=kept
    return S.score_subset(keep)
for c in [5,7]:
  for o in ORD: print(c,o, run(lambda f,a,b,c=c: f["chamfer"]<c, o))
for o in ["default","tip"]:
  for ov in [0.3,0.4,0.5]:
    for c in [6,8,10,12]:
      print("ovshort",ov,"or ch<",c,o, run(lambda f,a,b,c=c,ov=ov: f["chamfer"]<c or f["ov_short"]>=ov, o))
# ORACLE keep-choice: order by min GT chamfer (cheating, for ceiling only)
if len(sys.argv)>2:
    for c in [5,7]:
        keep={}
        for u,arms in S.raw.items():
            C=S.L[u]["C"]; o=sorted(range(len(arms)),key=lambda i:(C[i].min() if C.shape[1] else 99)); kept=[]
            for i in o:
                if not any((f:=pf(u,i,j)) is not None and f["chamfer"]<c for j in kept): kept.append(i)
            keep[u]=kept
        print("ORACLE order ch<",c,S.score_subset(keep))
