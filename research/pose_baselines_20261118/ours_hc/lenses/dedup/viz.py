import sys, pickle, numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,".")
B="$CAMPAIGN"
raw = pickle.load(open("raw/val_nosup.pkl","rb")); L = pickle.load(open("raw/val_nosup_labels.pkl","rb"))
import json; R={json.loads(l)["uid"]:json.loads(l) for l in open(B+"/data/val.jsonl")}
df=pd.DataFrame(pickle.load(open("raw/val_pairs.pkl","rb")))
d=df[df.t=="DUPpair"].sample(12, random_state=int(sys.argv[1]) if len(sys.argv)>1 else 0)
fig,axs=plt.subplots(3,4,figsize=(20,15))
for ax,r in zip(axs.flat,d.itertuples()):
    c=torch.load(f"{B}/ours_hc/cache_val/{r.u}.pt"); tip=torch.sigmoid(c["raw"][9]).numpy(); sup=torch.sigmoid(c["raw"][0]).numpy()
    img=c["x"].float().permute(1,2,0).numpy(); img=(img-img.min())/(img.max()-img.min())
    a,b=raw[r.u][r.i],raw[r.u][r.k]; P=np.concatenate([a["polyline"],b["polyline"]]); cx,cy=P.mean(0)
    ax.imshow(img); ax.imshow(tip,alpha=0.45,cmap="magma")
    for g in R[r.u]["arms_gt"]: g=np.array(g); ax.plot(g[:,0],g[:,1],"w-",lw=1)
    for j,arm in enumerate(raw[r.u]):
        p=arm["polyline"]; col={"TP":"lime","DUP":"red","FP":"cyan"}[L[r.u]["lab"][j]]
        lw=2.5 if j in (r.i,r.k) else 0.8
        ax.plot(p[:,0],p[:,1],"-",color=col,lw=lw); ax.plot(p[-1,0],p[-1,1],"o",color=col,ms=4)
    ax.set_xlim(cx-70,cx+70); ax.set_ylim(cy+70,cy-70)
    ax.set_title(f"{r.u[-14:]} ch{r.chamfer:.1f} idd{r.idd:.2f} ov{r.ov_short:.2f} tip{r.tipdist:.0f}\nlen {r.len_i:.0f}/{r.len_k:.0f} ts {r.ts_i:.2f}/{r.ts_k:.2f}",fontsize=9)
plt.tight_layout(); plt.savefig(f"figs/dup_pairs_{sys.argv[1] if len(sys.argv)>1 else 0}.png",dpi=60)
