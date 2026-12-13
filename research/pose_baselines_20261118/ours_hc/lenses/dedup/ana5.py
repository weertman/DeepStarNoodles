import sys, pickle, numpy as np
sys.path.insert(0,".")
import armfeats as AF
for split in ["val","train1000"]:
    AFt=pickle.load(open(f"raw/{split}_nosup_armfeats.pkl","rb")); L=pickle.load(open(f"raw/{split}_nosup_labels.pkl","rb")); PF=pickle.load(open(f"raw/{split}_nosup_pairfeats.pkl","rb"))
    win={k:[] for k in AF.NUM}; n=0
    for u,d in PF.items():
        C=L[u]["C"]
        if not C.shape[1]: continue
        for (i,k),f in d.items():
            if f["chamfer"]>=7: continue
            gi,gk=C[i].argmin(),C[k].argmin()
            if gi!=gk or min(C[i,gi],C[k,gk])>8: continue
            better,worse=(i,k) if C[i,gi]<C[k,gk] else (k,i)
            if abs(C[i,gi]-C[k,gk])<0.3: continue
            n+=1
            for key in AF.NUM:
                a,b=AFt[u][better][key],AFt[u][worse][key]
                win[key].append(0.5 if a==b else float(a>b))
    print(split,n," ".join(f"{k}:{np.mean(v):.2f}" for k,v in win.items()))
