#!/usr/bin/env python3
"""Online latency per frame (batch 1, one stream, eager bf16): raw H9 (dense + head + NMS, i.e. the plain pass) vs
warm start with one config (adds ICP on CPU, the joint head pass and NMS over K' = 64 + |Q|). flip_i2 + sleepy_t04A
first 150 frames each, 10 warm-up frames. python bench.py '{"motion":"icp","fusion":"fresh_plain","delta":0.08}'"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ws_predictor import WSPredictor, Cfg, read_rgb, HARN  # noqa: E402
sys.path.insert(0, str(HARN))
import api  # noqa: E402

cfg = Cfg(**json.loads(sys.argv[1]))
P = WSPredictor('cuda:0')
res = {}
for name, ctx, frames in api.iter_units('h9', ('clips',), clips=['flip_i2', 'sleepy_t04A']):
    frames = frames[:150]; ims = [read_rgb(f['image']) for f in frames]
    for mode in ('plain', 'warm'):
        cf = [Cfg(motion='off')] if mode == 'plain' else [cfg]
        ts = []
        st = None
        # run_group on a 1-sequence group frame by frame is the online loop; time each frame by splitting the sequence
        import types
        out = {cf[0].name: {}}; state = {cf[0].name: [None]}; nid = {cf[0].name: [0]}; prevf = [None]
        for t, (f, im) in enumerate(zip(frames, ims)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            d = P.dense([im])
            c0, p0, v0 = P.head(d, d['anc'], d['hv'], d['pt']); k0, s0, m0 = P.nms_gpu(c0, p0, v0)
            if mode == 'warm':
                from ws_predictor import resample, to_src
                k0n = k0.cpu().numpy(); c0n = c0.double().cpu().numpy()
                pts = np.einsum('pm,kmc->kpc', P.Bout_np, c0n[0][k0n[0]])
                plain_src = [[resample(to_src(a, f['crop']), 2.0) for a in pts]]
                cont = [prevf[0] is not None and abs(f['time_s'] - prevf[0]['time_s'] - ctx['dt']) < 1e-6]
                P._step_cfg(cf[0], d, [0], [f], cont, prevf, state[cf[0].name], nid[cf[0].name], out[cf[0].name],
                            (c0, p0, v0, k0, s0, m0), plain_src, False)
            else:
                pts, keep = torch.einsum('pm,nkmc->nkpc', P.Bout, c0), k0
                _ = pts[keep].cpu().numpy()
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            prevf[0] = f
        res[f'{name}_{mode}_ms'] = round(1000 * float(np.median(ts[10:])), 1)
        res[f'{name}_{mode}_ms_mean'] = round(1000 * float(np.mean(ts[10:])), 1)
res['max_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
res['cfg'] = cfg.name
print(json.dumps(res))
json.dump(res, open(HERE / f'bench_{cfg.name}.json', 'w'), indent=1)
