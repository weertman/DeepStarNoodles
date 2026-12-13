"""Candidate-arm features for the recall lens's learned arm scorer (fitted on train1000 only)."""
from emu import *
from deepstarnoodles.decode import activate_logits
from scipy.ndimage import map_coordinates

STOPS = ["base", "lost", "bounds", "max_length", "loop", "max_steps"]
FEATS = None

def samp(m, pts):
    return map_coordinates(m, [pts[:, 1], pts[:, 0]], order=1, mode="nearest")

def sig(v):
    return 1.0 / (1.0 + np.exp(-v))

def act_emb(raw):
    """Raw logits (10,H,W) and embedding; features apply the sigmoid after sampling (cheap)."""
    raw = raw.float().numpy()
    return raw[:10], raw[10:18]

def candidates(d, u, tip_thr=0.05, nms=4, max_steps=128, extra=None, gate=None):
    ws, _ = select(d, u, tip_thr=tip_thr, nms=nms, extra=extra)
    return arms_from_walkers(ws, d["HF"][u], invalid_thr=gate, emit_lost=True, max_steps=max_steps, dedup=False), ws

def arm_features(arms, act, emb, walkers_by_seed=None):
    if not arms:
        return np.zeros((0, 0), np.float32), []
    seeds = np.array([a["seed"][:3] for a in arms])
    rows = []
    for k, a in enumerate(arms):
        w = a["_w"]; P = w["probs"]
        t2b = a["raw_path"][::-1]           # tip -> base
        n = len(t2b); ns = min(len(P), n)  # steps actually taken
        Pp = P[:max(ns, 1)]
        sup = sig(samp(act[0], t2b)); cl = sig(samp(act[1], t2b)); pr = sig(samp(act[4], t2b))
        L = a["length_px"]; tip = t2b[0]; end = t2b[-1]
        e_path = np.stack([samp(emb[c], t2b) for c in range(8)], 1)
        idd = np.linalg.norm(e_path - a["identity"][None], axis=1)
        dseed = np.linalg.norm(seeds[:, :2] - seeds[k, :2], axis=1)
        higher = int(np.sum((dseed <= 10) & (seeds[:, 2] > seeds[k, 2])))
        bh = act[8]; y0, x0 = int(round(end[1])), int(round(end[0]))
        bwin = bh[max(0, y0 - 6):y0 + 7, max(0, x0 - 6):x0 + 7]
        mouth = act[5]
        prog_corr = np.corrcoef(np.arange(n), pr)[0, 1] if n > 2 and pr.std() > 1e-6 else 0.0
        f = dict(tip_score=a["tip_score"], p_inv=P[0, 0], p0_cont=P[0, 1], p0_base=P[0, 2], p0_lost=P[0, 3],
                 last_base=Pp[-1, 2], last_lost=Pp[-1, 3], last_inv=Pp[-1, 0],
                 mean_cont=float(Pp[:, 1].mean()), min_cont=float(Pp[:, 1].min()), max_lost=float(Pp[:, 3].max()),
                 length=L, steps=n - 1, step_len=L / max(n - 1, 1),
                 sup_mean=float(sup.mean()), sup_min=float(sup.min()), sup_frac=float((sup > 0.5).mean()),
                 cl_mean=float(cl.mean()), cl_min=float(cl.min()),
                 prog_tip=float(pr[0]), prog_end=float(pr[-1]), prog_corr=float(prog_corr),
                 base_score=a["base_score"], base_win=float(sig(bwin.max())) if bwin.size else 0.0,
                 mouth_end=float(sig(samp(mouth, end[None])[0])), mouth_max=float(sig(mouth.max())),
                 straight=float(np.linalg.norm(tip - end) / max(L, 1e-3)),
                 r_tip=float(np.linalg.norm(tip - 255.5)), r_end=float(np.linalg.norm(end - 255.5)),
                 id_mean=float(idd.mean()), id_max=float(idd.max()), id_end=float(idd[-1]),
                 higher_near=higher, n_cand=len(arms), n_good=int(sum(x["_w"]["probs"][0, 0] < 0.6 for x in arms)),
                 src=a["src"])
        for s in STOPS:
            f["stop_" + s] = float(a["stop_reason"] == s)
        rows.append(f)
    names = list(rows[0])
    return np.array([[r[k] for k in names] for r in rows], np.float32), names


def arm_features_fast(arms, act, emb):
    """Same features as arm_features, sampling every channel once per crop (all arm paths concatenated)."""
    if not arms:
        return np.zeros((0, 0), np.float32), []
    paths = [a["raw_path"][::-1] for a in arms]
    lens = np.array([len(p) for p in paths]); offs = np.concatenate([[0], np.cumsum(lens)])
    P = np.concatenate(paths)
    coords = [P[:, 1], P[:, 0]]
    S = {c: map_coordinates(act[c], coords, order=1, mode="nearest") for c in (0, 1, 4, 5)}
    E = np.stack([map_coordinates(emb[c], coords, order=1, mode="nearest") for c in range(8)], 1)
    sup_all, cl_all, pr_all, mo_all = sig(S[0]), sig(S[1]), sig(S[4]), sig(S[5])
    seeds = np.array([a["seed"][:3] for a in arms])
    mouth_max = float(sig(act[5].max()))
    n_good = int(sum(x["_w"]["probs"][0, 0] < 0.6 for x in arms))
    rows = []
    for k, a in enumerate(arms):
        s0, s1 = offs[k], offs[k + 1]
        w = a["_w"]; Pr = w["probs"]; t2b = paths[k]; n = len(t2b); ns = min(len(Pr), n); Pp = Pr[:max(ns, 1)]
        sup, cl, pr = sup_all[s0:s1], cl_all[s0:s1], pr_all[s0:s1]
        L = a["length_px"]; tip = t2b[0]; end = t2b[-1]
        idd = np.linalg.norm(E[s0:s1] - a["identity"][None], axis=1)
        dseed = np.linalg.norm(seeds[:, :2] - seeds[k, :2], axis=1)
        higher = int(np.sum((dseed <= 10) & (seeds[:, 2] > seeds[k, 2])))
        y0, x0 = int(round(end[1])), int(round(end[0]))
        bwin = act[8][max(0, y0 - 6):y0 + 7, max(0, x0 - 6):x0 + 7]
        prog_corr = np.corrcoef(np.arange(n), pr)[0, 1] if n > 2 and pr.std() > 1e-6 else 0.0
        r = [a["tip_score"], Pr[0, 0], Pr[0, 1], Pr[0, 2], Pr[0, 3], Pp[-1, 2], Pp[-1, 3], Pp[-1, 0],
             float(Pp[:, 1].mean()), float(Pp[:, 1].min()), float(Pp[:, 3].max()), L, n - 1, L / max(n - 1, 1),
             float(sup.mean()), float(sup.min()), float((sup > 0.5).mean()), float(cl.mean()), float(cl.min()),
             float(pr[0]), float(pr[-1]), float(prog_corr), a["base_score"], float(sig(bwin.max())) if bwin.size else 0.0,
             float(mo_all[s1 - 1]), mouth_max, float(np.linalg.norm(tip - end) / max(L, 1e-3)),
             float(np.linalg.norm(tip - 255.5)), float(np.linalg.norm(end - 255.5)),
             float(idd.mean()), float(idd.max()), float(idd[-1]), higher, len(arms), n_good, a["src"]]
        r += [float(a["stop_reason"] == s) for s in STOPS]
        rows.append(r)
    return np.array(rows, np.float32), None


def context_features(arms):
    """Per-arm context relative to the other candidates in the crop (v5 features)."""
    from scipy.spatial.distance import cdist
    n = len(arms)
    if n == 0:
        return np.zeros((0, 4), np.float32)
    paths = [a["raw_path"] for a in arms]          # base -> tip
    out = np.zeros((n, 4), np.float32)
    for i in range(n):
        tip = paths[i][-1:]; end = paths[i][:1]
        s2o, e2e, ov, ovl = 99.0, 99.0, 0.0, 0.0
        for j in range(n):
            if j == i: continue
            s2o = min(s2o, float(cdist(tip, paths[j]).min()))
            e2e = min(e2e, float(np.linalg.norm(end[0] - paths[j][0])))
            f = float((cdist(paths[i], paths[j]).min(1) <= 3.0).mean())
            ov = max(ov, f)
            if arms[j]["length_px"] > arms[i]["length_px"]: ovl = max(ovl, f)
        out[i] = [min(s2o, 99), min(e2e, 99), ov, ovl]
    return out
CTX_NAMES = ["seed_to_other", "end_to_other_end", "overlap_other", "overlap_longer"]
