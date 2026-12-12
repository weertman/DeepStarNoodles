"""Pairwise preference: which of two duplicate traces is nearer GT (fit train1000). Used to swap the kept arm in NMS."""
import sys, pickle, numpy as np
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, fasteval as F, dedup, armfeats as AF
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
def data(split):
    A=pickle.load(open(f"raw/{split}_nosup_armfeats.pkl","rb")); L=pickle.load(open(f"raw/{split}_nosup_labels.pkl","rb")); PFs=pickle.load(open(f"raw/{split}_nosup_pairfeats.pkl","rb"))
    X=[];y=[];w=[]
    for u,d in PFs.items():
        C=L[u]["C"]
        if not C.shape[1]: continue
        for (i,k),f in d.items():
            if f["chamfer"]>=8: continue
            gi,gk=C[i].argmin(),C[k].argmin()
            if gi!=gk or max(C[i,gi],C[k,gk])>10: continue
            fi=np.array([A[u][i][n] for n in AF.NUM]); fk=np.array([A[u][k][n] for n in AF.NUM])
            for s,(a,b,ca,cb) in enumerate([(fi,fk,C[i,gi],C[k,gk]),(fk,fi,C[k,gk],C[i,gi])]):
                X.append(np.r_[a-b]); y.append(ca<cb); w.append(abs(ca-cb))
    return np.array(X),np.array(y),np.array(w)
Xt,yt,wt=data("train1000"); Xv,yv,wv=data("val")
for C_ in [0.1,1.0]:
    m=make_pipeline(StandardScaler(),LogisticRegression(C=C_,max_iter=3000)).fit(Xt,yt,logisticregression__sample_weight=wt)
    print("C",C_,"val AUC pref",round(roc_auc_score(yv,m.predict_proba(Xv)[:,1]),3),"weighted",round(roc_auc_score(yv,m.predict_proba(Xv)[:,1],sample_weight=wv),3))
print("tip_score diff AUC", round(roc_auc_score(yv,Xv[:,0]),3), "q-diff AUC n/a")
pickle.dump(m,open("models_pref.pkl","wb"))
coef=m.named_steps["logisticregression"].coef_[0]; print(sorted(zip(np.round(coef,2),AF.NUM),key=lambda t:-abs(t[0]))[:8])
# NMS with swap
S=F.Split("val"); Q,PP=pickle.load(open("raw/val_nosup_qp.pkl","rb")); A=pickle.load(open("raw/val_nosup_armfeats.pkl","rb"))
FA={u:np.array([[f[n] for n in AF.NUM] for f in A[u]]) for u in A}
for margin in [None,0.5,0.6,0.7]:
    keep={}
    for u,arms in S.raw.items():
        kept=[]
        for i in np.argsort(-Q[u],kind="stable"):
            if Q[u][i]<0.2: continue
            hits=[j for j in kept if PP[u].get((min(i,j),max(i,j)),0)>0.3]
            if not hits: kept.append(int(i)); continue
            if margin is not None and len(hits)==1:
                j=hits[0]
                if m.predict_proba((FA[u][i]-FA[u][j])[None])[0,1]>margin:
                    # swap only if i does not collide with any other kept arm
                    kept[kept.index(j)]=int(i)
        keep[u]=kept
    print("swap margin",margin,S.score_subset(keep))
