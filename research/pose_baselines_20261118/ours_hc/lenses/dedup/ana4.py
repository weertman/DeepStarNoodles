import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,".")
raw = pickle.load(open("raw/val_nosup.pkl","rb")); L = pickle.load(open("raw/val_nosup_labels.pkl","rb"))
df=pd.DataFrame(pickle.load(open("raw/val_pairs.pkl","rb")))
d=df[df.t=="DUPpair"].copy()
lab=lambda r,i: L[r.u]["lab"][i]
d["tp_is_i"]=[lab(r,r.i)=="TP" for r in d.itertuples()]
def g(r,key,tp): 
    a=raw[r.u][r.i if (r.tp_is_i==tp) else r.k]; return a[key]
for key in ["length_px","tip_score","base_score","state_confidence","steps"]:
    tp=np.array([g(r,key,True) for r in d.itertuples()]); du=np.array([g(r,key,False) for r in d.itertuples()])
    print(key, "TP>DUP frac %.2f"%(tp>du).mean(), "TP==DUP %.2f"%(tp==du).mean(), "medTP %.3f medDUP %.3f"%(np.median(tp),np.median(du)))
# chamfer to GT of TP vs DUP
ctp=[];cdu=[]
for r in d.itertuples():
    C=L[r.u]["C"]; a,b=(r.i,r.k) if r.tp_is_i else (r.k,r.i); ctp.append(C[a].min()); cdu.append(C[b].min())
print("gt chamfer TP %.2f DUP %.2f"%(np.median(ctp),np.median(cdu)))
# tip of DUP relative to TP: is the dup's tip proximal (shorter, on the arm) or distal/off?
