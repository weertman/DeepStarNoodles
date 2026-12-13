"""Learned pairwise duplicate classifier, fitted on train1000; greedy NMS on val."""
import sys, pickle, numpy as np
sys.path.insert(0,".")
import fasteval as F, armfeats as AF, pairfeat2 as PF2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
CAND=lambda f: f["chamfer"]<12 or f["ov_short"]>=0.25
def build(split, name="nosup"):
    raw=pickle.load(open(f"raw/{split}_{name}.pkl","rb")); L=pickle.load(open(f"raw/{split}_{name}_labels.pkl","rb")); PFs=pickle.load(open(f"raw/{split}_{name}_pairfeats.pkl","rb"))
    X=[];y=[];keys=[]
    for u,d in PFs.items():
        C=L[u]["C"]
        for (i,k),f in d.items():
            if not CAND(f): continue
            x=PF2.feats(raw[u][i],raw[u][k])
            lab=-1
            if C.shape[1]:
                gi,gk=C[i].argmin(),C[k].argmin()
                if C[i,gi]<=8 and C[k,gk]<=8: lab=int(gi==gk)
            X.append(x);y.append(lab);keys.append((u,i,k))
    return np.array(X,float),np.array(y),keys
if __name__=="__main__":
    Xt,yt,_=build("train1000"); m=yt>=0
    print("train pairs",len(yt),"labelled",m.sum(),"dup frac",yt[m].mean())
    models={"gbm":HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=0).fit(Xt[m],yt[m]),
            "logit":make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)).fit(Xt[m],yt[m])}
    pickle.dump(models,open("models_pair.pkl","wb"))
    Xv,yv,kv=build("val"); mv=yv>=0
    for n,mod in models.items(): print(n,"val AUC dup", round(roc_auc_score(yv[mv],mod.predict_proba(Xv[mv])[:,1]),3))
    print("chamfer-only AUC", round(roc_auc_score(yv[mv],-Xv[mv,0]),3))
    S=F.Split("val")
    A=pickle.load(open("raw/val_nosup_armfeats.pkl","rb")); qm=pickle.load(open("models_learn1.pkl","rb"))["logit_tp"]
    q={u:qm.predict_proba(np.array([[f[k] for k in AF.NUM] for f in A[u]]))[:,1] if A[u] else [] for u in A}
    for n,mod in models.items():
        p=mod.predict_proba(Xv)[:,1]; P={}
        for (u,i,k),v in zip(kv,p): P.setdefault(u,{})[(i,k)]=v
        for order in ["q","tip"]:
            for th in [0.3,0.4,0.5,0.6,0.7]:
                keep={}
                for u,arms in S.raw.items():
                    key=(lambda i:q[u][i]) if order=="q" else (lambda i:arms[i]["tip_score"])
                    o=sorted(range(len(arms)),key=key,reverse=True); kept=[]
                    for i in o:
                        if not any(P.get(u,{}).get((min(i,j),max(i,j)),0)>th for j in kept): kept.append(i)
                    keep[u]=kept
                print(n,order,th,S.score_subset(keep),flush=True)
