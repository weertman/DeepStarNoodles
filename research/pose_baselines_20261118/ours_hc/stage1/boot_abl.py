"""Paired group bootstrap of each component's contribution inside the chain (cache replay, val)."""
import pickle, json, numpy as np
import lib, ev, hc, sel, stageb, endfix
fix = endfix.EndFix.load(); rows = hc.rows("val"); G = ev.gt("val")
W = lib.load_dump("val", "wide"); Pw = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
N = lib.load_dump("val", "nodup"); Pn = pickle.load(open(lib.ST/'dumps/pre_val_nodup.pkl','rb'))
def pick(arms, pre):
    S = sel.run(pre, lambda r: r['s_res'], lambda r: r['D_res'], 0.65, 0.4)
    return {u: [a for a, k in zip(arms[u], S[u]) if k] for u in arms}
ef = lambda s: stageb.apply_chain("val", s, fix=fix, shape=False)[0]
full_sel = pick(W, Pw)
sets = {"full": ef(full_sel), "no_endfix": full_sel, "no_wide": ef(pick(N, Pn)),
        "no_rescore": ef(lib.load_dump("val", "base"))}
tols = (2, 4, 8)
cnt = {k: np.array([ev.match_counts(ev.cost([a["polyline"] for a in s[r["uid"]]], G[r["uid"]]), tols) for r in rows]) for k, s in sets.items()}
groups = np.array([r["split_group_id"] for r in rows]); ug = np.unique(groups); gi = [np.nonzero(groups == g)[0] for g in ug]
f1 = lambda c: 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
rng = np.random.default_rng(20261120); draws = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
out = {}
for k in ("no_endfix", "no_wide", "no_rescore"):
    d0 = f1(cnt["full"].sum(0)) - f1(cnt[k].sum(0)); ds = np.array([f1(cnt["full"][ix].sum(0)) - f1(cnt[k][ix].sum(0)) for ix in draws])
    out[f"full - {k}"] = {str(t): dict(delta=round(float(d0[i]), 4), lo=round(float(np.percentile(ds[:, i], 2.5)), 4), hi=round(float(np.percentile(ds[:, i], 97.5)), 4)) for i, t in enumerate(tols)}
print(json.dumps(out, indent=1)); json.dump(out, open(lib.ST / "bootstrap_ablation_val.json", "w"), indent=1)
