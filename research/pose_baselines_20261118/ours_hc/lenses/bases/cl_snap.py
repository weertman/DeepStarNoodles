"""Out-of-lens check: shift each polyline point along its normal toward the centreline-map ridge."""
import lib, numpy as np, torch, hc, json, sys
from scipy.ndimage import map_coordinates
A=lib.load_trace('val','raw'); cache=hc.load_cache('val')
OFF=np.arange(-4,4.01,0.5)
def snap(d, cl, alpha, power, sm):
    d=np.asarray(d,float)
    if len(d)<3: return d
    tg=np.gradient(d,axis=0); tg/=np.linalg.norm(tg,axis=1,keepdims=True)+1e-9; n=np.stack([-tg[:,1],tg[:,0]],1)
    pts=d[:,None,:]+OFF[None,:,None]*n[:,None,:]
    v=map_coordinates(cl,[pts[...,1].ravel(),pts[...,0].ravel()],order=1,mode='nearest').reshape(len(d),-1)
    w=np.clip(v,0,None)**power; sh=(w*OFF).sum(1)/(w.sum(1)+1e-9)
    if sm>1: sh=np.convolve(np.pad(sh,sm//2,mode='edge'),np.ones(sm)/sm,'valid')
    return d+alpha*sh[:,None]*n
cls={u:torch.sigmoid(cache[u]['raw'][1]).numpy() for u in A}
for alpha,power,sm in [(1,2,1),(1,4,1),(1,4,3),(0.5,4,3),(1,8,3)]:
    P={u:[snap(a['polyline'],cls[u],alpha,power,sm) for a in v] for u,v in A.items()}
    r=lib.summarize(P); r['exp']=f'clsnap_a{alpha}_p{power}_s{sm}'; lib.log_result(r); print(r['exp'],json.dumps({k:r[k] for k in ['p_8','r_8','f1_8','f1_2','f1_4']}),flush=True)
