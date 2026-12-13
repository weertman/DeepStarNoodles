import lib, numpy as np, torch, hc, sys
from scipy.ndimage import map_coordinates
split=sys.argv[1] if len(sys.argv)>1 else 'val'
A=lib.load_trace(split,'base'); R=lib.rows_by_uid(split); cache=hc.load_cache(split)
S=np.arange(-20,21,1.0)
rec=[]
def samp(f,pts): return map_coordinates(f,[pts[:,1],pts[:,0]],order=1,mode='nearest')
for u,r in R.items():
    raw=cache[u]['raw']; act=torch.sigmoid(raw[[0,1,4,8]]).numpy(); dx=torch.tanh(raw[2]).numpy(); dy=torch.tanh(raw[3]).numpy()
    gt=[np.asarray(g,float) for g in r['arms_gt']]; arms=A[u]; dec=[np.asarray(a['polyline'],float) for a in arms]
    for i,j,c in lib.match_pairs(dec,gt):
        d=dec[i]; g=gt[j]
        cum=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(d,axis=0),axis=1))]); L=cum[-1]
        k=min(np.searchsorted(cum,8.0),len(d)-1); t=d[k]-d[0]; t/=np.linalg.norm(t)+1e-9
        # profile: negative s along -t from d[0]; positive s along the trace itself
        pts=[]
        for s in S:
            if s<=0: pts.append(d[0]+t*s)
            else:
                q=np.interp(min(s,L),cum,d[:,0]),np.interp(min(s,L),cum,d[:,1]); pts.append(np.array(q))
        pts=np.array(pts)
        prof=np.stack([samp(f,pts) for f in act]+[samp(dx,pts)*t[0]+samp(dy,pts)*t[1]])
        # GT base position along the same axis: signed projection
        gb=g[0]; v=gb-d[0]
        sg=float(np.dot(v,t)); lat=float(abs(v[0]*t[1]-v[1]*t[0]))
        # progress along the trace
        pr=samp(act[2],d)
        rec.append(dict(uid=u,s_gt=sg,lat=lat,prof=prof,L=L,gtL=lib.arclen(g),cost=c,pr=pr,cum=cum,tip_score=arms[i]['tip_score'],
                        base_score=arms[i]['base_score'],state_conf=arms[i]['state_confidence'],steps=arms[i]['steps']))
import pickle; pickle.dump((S,rec),open(f'traces/profiles_{split}.pkl','wb'))
sg=np.array([x['s_gt'] for x in rec]); print('n',len(rec),'s_gt (along axis, + = distal) q',np.percentile(sg,[10,25,50,75,90]).round(1),'mean',sg.mean().round(2))
P=np.array([x['prof'] for x in rec])
names=['support','centre','progress','basemap','dir.t']
for k,nm in enumerate(names): print(nm, ' '.join(f'{v:.2f}' for v in P[:,k,::4].mean(0)), ' (s=',S[::4],')')
