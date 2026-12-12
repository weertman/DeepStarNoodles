#!/usr/bin/env python3
"""FN/FP breakdown of a val prediction file: err_breakdown.py preds.json (run on the pod with the venv python)"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms, chamfer, _resample_polyline
B="/workspace/pb/"
rows=[json.loads(l) for l in open(B+"data/val.jsonl")]
pred=json.load(open(sys.argv[1]))
def L(p): return float(np.sum(np.linalg.norm(np.diff(p,axis=0),axis=1)))
fn_cat={"nopred<16":0,"near8-16":0,"near_but_used":0,"far>16":0}
fnlen=[];tplen=[];fp_cat={"dup_of_matched":0,"near_gt(8-16)":0,"far":0}
fp_partial=0; fp_ratio=[]
for r in rows:
    gt=[np.asarray(g,np.float32) for g in r["arms_gt"]]
    dec=[np.asarray(d,np.float32).reshape(-1,2) for d in pred[r["uid"]] if len(d)>=2]
    m=match_arms(dec,gt,8.0)
    md={i for i,_,_ in m["matches"]}; mg={j for _,j,_ in m["matches"]}
    C=np.array([[chamfer(_resample_polyline(d,2.0),g) for g in gt] for d in dec]) if dec else np.zeros((0,len(gt)))
    for j,g in enumerate(gt):
        if j in mg: tplen.append(L(g)); continue
        fnlen.append(L(g))
        c=C[:,j] if len(dec) else np.array([1e9])
        i=int(np.argmin(c)) if len(dec) else -1
        if c.min()>16: fn_cat["far>16"]+=1
        elif i in md: fn_cat["near_but_used"]+=1
        else: fn_cat["near8-16"]+=1
    for i,d in enumerate(dec):
        if i in md: continue
        c=C[i]; j=int(np.argmin(c)) if len(gt) else -1
        if len(gt) and c[j]<=16:
            if j in mg: fp_cat["dup_of_matched"]+=1
            else: fp_cat["near_gt(8-16)"]+=1; fp_ratio.append(L(d)/max(L(gt[j]),1))
        else: fp_cat["far"]+=1
print("FN",sum(fn_cat.values()),fn_cat); print("FP",sum(fp_cat.values()),fp_cat)
print("gt len median TP %.0f FN %.0f"%(np.median(tplen),np.median(fnlen)))
fp_ratio=np.array(fp_ratio); print("near-miss len ratio pred/gt quantiles",np.round(np.quantile(fp_ratio,[.1,.25,.5,.75,.9]),2))
