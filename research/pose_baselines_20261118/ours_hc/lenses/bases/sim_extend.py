import lib, numpy as np, hc, json
if __name__=="__main__": A=lib.load_trace('val','base')
def ext(p,k):
    p=np.asarray(p,float)
    if k==0 or len(p)<2: return p
    if k<0:  # trim
        cum=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))])
        if cum[-1]<=-k+4: return p
        s=-k; j=np.searchsorted(cum,s); t=(s-cum[j-1])/(cum[j]-cum[j-1]+1e-9); q=p[j-1]+t*(p[j]-p[j-1])
        return np.vstack([q,p[j:]])
    # tangent from the first ~8 px
    cum=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))])
    j=min(np.searchsorted(cum,8.0),len(p)-1)
    t=p[0]-p[j]; t/=np.linalg.norm(t)+1e-9
    return np.vstack([p[0]+t*k,p])
if __name__=="__main__":
  for k in [-4,-2,0,2,3,4,6,8]:
      P={u:[ext(a['polyline'],k) for a in v] for u,v in A.items()}
      s=lib.summarize(P); print(k, json.dumps({x:s[x] for x in ['f1_2','f1_4','f1_8','p_8','r_8','base_off','base_dist','base_reach5','len_ratio']}))
