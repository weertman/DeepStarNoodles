"""Single-process cost per frame (machine shared with other jobs at the time; load average logged)."""
import os, sys, time, json
sys.path.insert(0, '$CAMPAIGN/ours_hc/temporal/cand_smooth_gap')
import runlib, cand
from runlib import api
cfg = dict(mode='rts', xform='smooth_inc', lq_inc=0, lq_base=0, lq_L=0, lq_theta=0, gamma=1, W=3, G=2)
out = {'loadavg': os.getloadavg()}
for name, ctx, frames in api.iter_units('h9', ('clips',), internals=True, clips=['sleepy_t04A', 'flip_i2']):
    t0 = time.process_time(); s0 = time.time()
    sc = [cand.arm_scores(f) for f in frames]; t1 = time.process_time()
    P = cand.prep(frames, ctx, use_cache=False); t2 = time.process_time()
    o, _ = cand.smooth_unit(P, cfg); t3 = time.process_time()
    o2, _ = cand.smooth_unit(P, dict(mode='oneeuro', xform='filter_inc', lq_inc=0, mincutoff=0.6, beta=0.0)); t4 = time.process_time()
    n = len(frames)
    out[name] = dict(frames=n, score_lookup_ms=1000 * (t1 - t0) / n, prep_link_ms=1000 * (t2 - t1 - (t1 - t0)) / n,
                     rts_smooth_ms=1000 * (t3 - t2) / n, oneeuro_ms=1000 * (t4 - t3) / n, cpu_total_ms_rts=1000 * (t3 - t0 - (t1 - t0)) / n)
print(json.dumps(out, indent=1))
json.dump(out, open('$CAMPAIGN/ours_hc/temporal/cand_smooth_gap/logs/timing.json', 'w'), indent=1)
