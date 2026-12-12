# baseline-equivalent: p_inv<0.6, not lost, tip>=0.2 (subset of nms4 peaks), orig dedup, then geo nms
for a_ in [a for v in CAND.values() for a in v]:
    a_["base_ok"] = (a_["p_invalid"] < 0.6) and a_["stop_reason"] != "lost" and a_["tip_score"] >= 0.2
def run_base(nms_r, okey):
    preds = {}
    for u, arms in CAND.items():
        sel = [a for a in arms if a["base_ok"]]
        kept = _suppress_duplicates_and_fragments(sel, EP) if len(sel) > 1 else sel
        if nms_r: kept = geo_nms(kept, okey, nms_r)
        preds[u] = [a["polyline"] for a in kept]
    s = hc.score(preds); print("BASE", nms_r, sum(len(v) for v in preds.values()), {k: float(v) for k, v in s.items()}, flush=True)
run_base(0, None)
run_base(8, lambda a: a["length_px"])
run_base(8, lambda a: a["p"])
for tau in (0.6, 0.7, 0.8):
    run(tau, "p", 8)
