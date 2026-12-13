import lib, numpy as np, torch, hc, json
A=lib.load_trace('val','raw'); cache=hc.load_cache('val')
def refine(h, x, y):
    xi, yi = int(round(x)), int(round(y))
    if not (1 <= xi < h.shape[1]-1 and 1 <= yi < h.shape[0]-1): return x, y
    c=h[yi,xi]; l,r=h[yi,xi-1],h[yi,xi+1]; u,d=h[yi-1,xi],h[yi+1,xi]
    dx=0.5*(l-r)/(l-2*c+r) if (l-2*c+r)<0 else 0; dy=0.5*(u-d)/(u-2*c+d) if (u-2*c+d)<0 else 0
    return x+np.clip(dx,-.5,.5), y+np.clip(dy,-.5,.5)
P={}
for u,arms in A.items():
    h=torch.sigmoid(cache[u]['raw'][9]).numpy(); out=[]
    for a in arms:
        d=np.asarray(a['polyline'],float).copy(); d[-1]=refine(h,*d[-1]); out.append(d)
    P[u]=out
r=lib.summarize(P); r['exp']='tip_subpixel'; lib.log_result(r); print(json.dumps({k:r[k] for k in ['p_8','r_8','f1_8','f1_2','f1_4']}))
