import lib, numpy as np, json, sys
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.decode import _smooth_resample
A=lib.load_trace('val','raw')
# NB: dedup was applied on smoothed polylines inside the tracer; the kept set stays the same here.
for w in [1,3,5]:
    for sp in [4.0,2.0]:
        P={u:[_smooth_resample(a['raw_path'],w,sp) for a in v] for u,v in A.items()}
        r=lib.summarize(P); r['exp']=f'resmooth_w{w}_sp{sp}'; lib.log_result(r)
        print(r['exp'], json.dumps({k:r[k] for k in ['p_8','r_8','f1_8','f1_2','f1_4','base_dist','len_ratio']}),flush=True)
