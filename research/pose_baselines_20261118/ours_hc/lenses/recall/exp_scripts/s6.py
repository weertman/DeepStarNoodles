exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
allc = [a for v in CAND.values() for a in v]
sel = [a for a in allc if a["p"] >= 0.85]
pi = np.array([a["p_invalid"] for a in sel]); ts = np.array([a["tip_score"] for a in sel])
print("n cand", len(allc), "sel", len(sel), "p_inv>0.9", (pi > 0.9).mean(), ">0.95", (pi > 0.95).mean(), "tip<0.2", (ts < 0.2).mean(), "lost", np.mean([a["stop_reason"]=="lost" for a in sel]))
pia = np.array([a["p_invalid"] for a in allc]); print("all cand p_inv>0.9", (pia>0.9).mean(), ">0.95", (pia>0.95).mean(), ">0.98", (pia>0.98).mean())
full = CAND
for h in (0.9, 0.95):
    CAND = {u: [a for a in v if a["p_invalid"] < h] for u, v in full.items()}
    run2(0.85, lambda a: a["p4"], f"hard_reject{h}", lambda k, o: nms_pair(k, o, 0.5))
CAND = {u: [a for a in v if a["tip_score"] >= 0.2] for u, v in full.items()}
run2(0.85, lambda a: a["p4"], f"tip>=0.2 subset", lambda k, o: nms_pair(k, o, 0.5))
