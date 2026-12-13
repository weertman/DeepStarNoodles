"""plain decode of val on flipped maps (unflipped back), with and without negating dx: equivariance check."""
import sys, torch, numpy as np
from dataclasses import replace
sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("er", "$CAMPAIGN/ours_hc/stage2/A_regime/eval_regime.py")
er = importlib.util.module_from_spec(spec); spec.loader.exec_module(er)
tr, params, _, _ = er.load_noodle_tracer_checkpoint("$DSN_REPO/MODELS/tracer.pt", device="cuda")
p = er.resolve_invalid_seed_threshold(params)
uids = [r["uid"] for r in er.hc.rows("val")]
res = {k: {} for k in ("id", "x", "x_nosign")}
for b, raw, x in er.iter_batches(er.OURS / "cache_val", uids, 16):
    rd, xd = raw.cuda(), x.cuda().float()
    with torch.no_grad():
        A = er.f32(er.trace_arms_noodle_batch(rd, xd, tr, p))
        r2, x2 = er._flip(rd, xd, "x"); B = [er._unflip(a, "x") for a in er.f32(er.trace_arms_noodle_batch(r2, x2, tr, p))]
        r3 = rd.flip(-1); C = [er._unflip(a, "x") for a in er.f32(er.trace_arms_noodle_batch(r3, xd.flip(-1), tr, p))]
    for k, u in enumerate(b):
        res["id"][u] = [a["polyline"] for a in A[k]]; res["x"][u] = [a["polyline"] for a in B[k]]; res["x_nosign"][u] = [a["polyline"] for a in C[k]]
for k, v in res.items(): print(k, er.ev.short(er.ev.score_polys(v)))
