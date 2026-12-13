"""Learned arm-quality order (fit on train1000) for greedy pair NMS."""
import sys, pickle, json, numpy as np
sys.path.insert(0,".")
import fasteval as F, armfeats as AF
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def load(split):
    A=pickle.load(open(f"raw/{split}_nosup_armfeats.pkl","rb")); L=pickle.load(open(f"raw/{split}_nosup_labels.pkl","rb"))
    X=[];y=[];c=[];idx=[]
    for u in A:
        C=L[u]["C"]
        for i,f in enumerate(A[u]):
            X.append([f[k] for k in AF.NUM]); y.append(L[u]["lab"][i]=="TP"); c.append(min(C[i].min(),20) if C.shape[1] else 20); idx.append((u,i))
    return np.array(X,float),np.array(y),np.array(c),idx
Xt,yt,ct,_=load("train1000"); Xv,yv,cv,iv=load("val")
models={
 "logit_tp": make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000)).fit(Xt,yt),
 "gbm_tp": HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(Xt,yt),
 "gbm_chamf": HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(Xt,-ct),
}
pickle.dump(models,open("models_learn1.pkl","wb"))
S=F.Split("val"); PF=pickle.load(open("raw/val_nosup_pairfeats.pkl","rb"))
from sklearn.metrics import roc_auc_score
q={}
for name,m in models.items():
    s=m.predict_proba(Xv)[:,1] if hasattr(m,"predict_proba") else m.predict(Xv)
    print(name,"val AUC TP", round(roc_auc_score(yv,s),3))
    q[name]={}
    for (u,i),v in zip(iv,s): q[name].setdefault(u,{})[i]=v
q["tip"]={u:{i:a["tip_score"] for i,a in enumerate(arms)} for u,arms in S.raw.items()}
def run(rule,qn,thr=-1e9):
    keep={}
    for u,arms in S.raw.items():
        o=sorted(range(len(arms)),key=lambda i:q[qn][u][i],reverse=True); kept=[]
        for i in o:
            if q[qn][u][i]<thr: continue
            if not any((f:=PF[u].get((min(i,j),max(i,j)))) is not None and rule(f) for j in kept): kept.append(i)
        keep[u]=kept
    return S.score_subset(keep)
for qn in q:
    for c,ov in [(6,0.5),(7,0.4),(8,0.4)]:
        print(qn,c,ov,run(lambda f,c=c,ov=ov: f["chamfer"]<c or f["ov_short"]>=ov, qn))
