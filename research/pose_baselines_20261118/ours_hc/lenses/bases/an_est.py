import numpy as np, pickle
S,rec=pickle.load(open('traces/profiles_val.pkl','rb'))
sg=np.array([x['s_gt'] for x in rec]); P=np.array([x['prof'] for x in rec]); L=np.array([x['L'] for x in rec])
def rep(nm,sh): e=np.abs(sh-sg); print(f'{nm:40s} mean|err| {e.mean():.2f} med {np.median(e):.2f} bias {np.mean(sh-sg):+.2f}')
rep('zero',np.zeros_like(sg))
for c in [-1,-2,-3,-4]: rep(f'const {c}',np.full_like(sg,c))
bm=P[:,3]
for lo,hi in [(-6,4),(-8,4),(-10,4),(-12,4),(-8,2),(-8,0),(-10,0)]:
    m=(S>=lo)&(S<=hi); idx=np.argmax(bm[:,m],1); rep(f'basemap argmax [{lo},{hi}]',S[m][idx])
    w=np.clip(bm[:,m],0,None)**2; rep(f'basemap centroid^2 [{lo},{hi}]',(w*S[m]).sum(1)/(w.sum(1)+1e-9))
# support threshold crossing going proximal
sup=P[:,0]
for thr in [0.5,0.7,0.9]:
    sh=[]
    for p in sup:
        s=0.0
        for k in range(20,-1,-1):  # S index 20 is s=0, go down
            if p[k]<thr: break
            s=S[k]
        sh.append(s)
    rep(f'support>{thr} extent',np.array(sh))
