"""Per-channel affine that maps TTA logits back to the plain-Hydra logit distribution, fitted on TRAIN1000 only:
raw' = m_plain + (raw - m_tta) * s_plain / s_tta for geometry channels 0-9 (embeddings untouched).
    affine_stats.py TTA_TRAIN1000_DIR OUT.json [--n 200]"""
import json, sys, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
tta, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rows = hc.rows("train1000")[:n]; A, B = [], []
for r in rows:
    u = r["uid"]
    A.append(torch.load(hc.SPLITS["train1000"][1] / f"{u}.pt")["raw"][:10].reshape(10, -1)[:, ::8])
    B.append(torch.load(f"{tta}/{u}.pt")["raw"][:10].reshape(10, -1)[:, ::8])
A, B = torch.cat(A, 1).double(), torch.cat(B, 1).double()
res = dict(source=tta, n=n, m_plain=A.mean(1).tolist(), s_plain=A.std(1).tolist(), m_tta=B.mean(1).tolist(), s_tta=B.std(1).tolist())
json.dump(res, open(out, "w"), indent=1); print({k: [round(v, 3) for v in res[k]] for k in ("s_plain", "s_tta")})
