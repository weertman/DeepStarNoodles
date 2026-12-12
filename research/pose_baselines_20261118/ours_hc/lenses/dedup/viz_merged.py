import sys, pickle, json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B="$CAMPAIGN"
raw=pickle.load(open("raw/val_nosup.pkl","rb")); L=pickle.load(open("raw/val_nosup_labels.pkl","rb"))
R={json.loads(l)["uid"]:json.loads(l) for l in open(B+"/data/val.jsonl")}
cases=[('task_2262324_frame_000028', 12), ('task_2262333_frame_000000', 5), ('task_2262339_frame_000042', 3), ('task_2262339_frame_000048', 6), ('task_2262375_frame_000024', 5), ('task_2262375_frame_000025', 1)]
fig,axs=plt.subplots(2,3,figsize=(18,12))
for ax,(u,i) in zip(axs.flat,cases):
    c=torch.load(f"{B}/ours_hc/cache_val/{u}.pt"); img=c["x"].float().permute(1,2,0).numpy(); img=(img-img.min())/(img.max()-img.min())
    ax.imshow(img); ax.imshow(torch.sigmoid(c["raw"][8]).numpy(),alpha=0.35,cmap="viridis")
    for g in R[u]["arms_gt"]: g=np.array(g); ax.plot(g[:,0],g[:,1],"w-",lw=1)
    for j,a in enumerate(raw[u]):
        p=a["polyline"]; ax.plot(p[:,0],p[:,1],"-",color="red" if j==i else "lime",lw=2.5 if j==i else 0.8); ax.plot(p[-1,0],p[-1,1],"o",color="red" if j==i else "lime",ms=4)
    p=raw[u][i]["polyline"]; cx,cy=p.mean(0); ax.set_xlim(cx-90,cx+90); ax.set_ylim(cy+90,cy-90); ax.set_title(f"{u[-20:]} arm {i} stop {raw[u][i]['stop_reason']} base {raw[u][i]['base_score']:.2f}")
plt.tight_layout(); plt.savefig("figs/merged.png",dpi=55)
