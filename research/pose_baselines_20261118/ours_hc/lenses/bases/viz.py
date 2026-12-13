import lib, numpy as np, torch, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
import hc
name=sys.argv[1]; uids=sys.argv[2].split(',')
A=lib.load_trace('val',name); R=lib.rows_by_uid('val')
for u in uids:
    r=R[u]; raw=torch.load(hc.SPLITS['val'][1]/f'{u}.pt')['raw']
    img=np.asarray(Image.open(hc.B/'data'/r['image']).convert('RGB'))
    bh=torch.sigmoid(raw[8]).numpy(); sup=torch.sigmoid(raw[0]).numpy(); cl=torch.sigmoid(raw[1]).numpy()
    fig,ax=plt.subplots(1,2,figsize=(16,8))
    ax[0].imshow(img); ax[1].imshow(np.dstack([bh*2,cl,sup*0.4]).clip(0,1))
    for a in ax:
        for g in r['arms_gt']:
            g=np.asarray(g); a.plot(g[:,0],g[:,1],'-',c='lime',lw=1); a.plot(*g[0],'o',c='lime',ms=4)
        for p in A[u]:
            p=np.asarray(p['polyline']); a.plot(p[:,0],p[:,1],'-',c='red',lw=1); a.plot(*p[0],'x',c='red',ms=6)
        for k,v in r['landmarks'].items():
            for q in v: a.plot(q[0],q[1],'*',c='yellow',ms=10)
        a.set_axis_off()
    plt.tight_layout(); plt.savefig(f'figs/{name}_{u}.png',dpi=70); plt.close()
