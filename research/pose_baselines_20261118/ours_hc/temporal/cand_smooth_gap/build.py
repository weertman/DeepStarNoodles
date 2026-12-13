"""Build the cached prep (orientation, ICP links, transforms, bridges, encodings) for every unit."""
import json, sys, time
sys.path.insert(0, '$CAMPAIGN/ours_hc/temporal/cand_smooth_gap')
import runlib
bj = int(sys.argv[1]) if len(sys.argv) > 1 else 1
t0 = time.time()
idx, logs = runlib.build_all(nproc=24, bj=bool(bj))
tot = {}
for k, l in logs.items():
    kind = k.split(':')[0]
    for a, v in l.items():
        tot.setdefault(kind, {}).setdefault(a, 0); tot[kind][a] += v
for k, l in logs.items():
    if k.startswith('clip'):
        tot[k] = l
json.dump(tot, open(f'$CAMPAIGN/ours_hc/temporal/cand_smooth_gap/logs/prep_log_bj{bj}.json', 'w'), indent=1)
print(json.dumps(tot)[:1500]); print('s', round(time.time() - t0))
