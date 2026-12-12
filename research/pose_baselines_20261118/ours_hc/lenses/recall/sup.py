"""Instrumented 'superset' tracer for the recall lens.

One GPU rollout over a superset of seeds (all 3x3 local maxima of the tip map above a low
threshold, plus optional extra seeds), never rejecting at step 0 and never stopping
early except where the published argmax rule stops.  Per walker we keep the full path and
the per-step state probabilities, so any setting that only (a) selects a subset of seeds,
(b) changes the invalid-seed threshold, (c) forces earlier lost/base termination, or
(d) changes emit_lost / dedup can be emulated exactly offline.

Walker dynamics are independent of the other walkers in the batch (eval mode), so the
published tracer's output for a seed subset equals the emulation.
"""
import sys
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import maximum_filter
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "ours_hc")); sys.path.insert(0, str(B / "core_snapshot"))
import hc
from deepstarnoodles.noodle_tracer import _sample_live_patches, _seed_embedding, TraceState
from deepstarnoodles.decode import _smooth_resample, find_peaks
from deepstarnoodles.decode_embed import EmbedDecodeParams, _suppress_duplicates_and_fragments


def local_maxima(heat, thr):
    pooled = maximum_filter(heat, size=3, mode="constant", cval=-np.inf)
    ys, xs = np.nonzero((heat >= pooled - 1e-6) & (heat >= thr))
    return np.stack([xs, ys, heat[ys, xs]], 1).astype(np.float32) if len(xs) else np.zeros((0, 3), np.float32)


def host_fields(raw):
    raw = raw.float()
    return torch.cat((raw[0:1], torch.sigmoid(raw[0:1]), torch.sigmoid(raw[8:10]), raw[10:18]), 0).numpy()


@torch.no_grad()
def trace_superset(cache, tracer, params, seed_fn, batch=16, device="cuda", max_steps=None, host_out=None, hard_reject=None):
    """seed_fn(uid, hf) -> (N,4) array x, y, score, source_code.  Returns {uid: list of walker dicts}."""
    max_steps = max_steps or params.max_steps
    out, uids = {}, list(cache)
    for i0 in range(0, len(uids), batch):
        b = uids[i0:i0 + batch]
        raw_t = torch.stack([cache[u]["raw"] for u in b]).to(device).float()[:, :tracer.dense_channels]
        img = torch.stack([cache[u]["x"].float() for u in b]).to(device)
        seeds_l, emb_l, idx_l = [], [], []
        if host_out is not None:   # GPU-side activation + one transfer, as the published decoder does
            hfb = torch.cat((raw_t[:, 0:1], torch.sigmoid(raw_t[:, 0:1]), torch.sigmoid(raw_t[:, 8:10]), raw_t[:, 10:18]), 1).cpu().numpy()
            xb = raw_t[:, [0, 1, 4, 5, 8]].cpu().numpy()
        for k, u in enumerate(b):
            if host_out is not None:
                hf = hfb[k]
                act = np.zeros((10,) + hf.shape[1:], np.float32); act[[0, 1, 4, 5, 8]] = xb[k]
                host_out[u] = (hf, act, hf[4:])
            else:
                hf = host_fields(cache[u]["raw"])
            s = seed_fn(u, hf)
            out[u] = []
            if not len(s):
                continue
            support = hf[1] > 0.2
            emb_l.append(np.stack([_seed_embedding(hf[4:], t[:2], params, support) for t in s]))
            seeds_l.append(s); idx_l.append(np.full(len(s), k))
        if not seeds_l:
            continue
        S = np.concatenate(seeds_l); n = len(S)
        pos = torch.as_tensor(S[:, :2], dtype=torch.float32, device=device)
        ii = torch.as_tensor(np.concatenate(idx_l), dtype=torch.long, device=device)
        seeds = torch.as_tensor(np.concatenate(emb_l), dtype=torch.float32, device=device)
        hidden = tracer.initial_state(n, device=device)
        prev = torch.zeros((n, 2), device=device)
        active = torch.ones(n, dtype=torch.bool, device=device)
        hist = torch.zeros((n, max_steps + 1, 2), device=device); hist[:, 0] = pos
        probs = torch.full((n, max_steps, 4), float("nan"), device=device)
        cnt = torch.ones(n, dtype=torch.long, device=device)
        plen = torch.zeros(n, device=device)
        stop = torch.full((n,), 7, dtype=torch.int8, device=device)  # 4 bounds 5 maxlen 6 loop 7 maxsteps
        pyr = tracer.encode_rgb(img)
        H, W = raw_t.shape[-2:]
        for st in range(max_steps):
            live = torch.nonzero(active).flatten()
            if live.numel() == 0:
                break
            d, f, c = _sample_live_patches(tracer, raw_t, pyr, pos[live], ii[live])
            disp, logits, nh = tracer.forward_step(d, f, c, prev[live], seeds[live], hidden[live], identity_scale=params.identity_scale)
            p = torch.softmax(logits, 1)
            probs[live, st] = p
            dec = p.argmax(1)
            if st == 0:  # never reject: invalid argmax -> best alternative
                alt = p.clone(); alt[:, 0] = -1
                dec = torch.where(dec == 0, alt.argmax(1), dec)
                if hard_reject is not None:   # optional cheap gate: stop clearly invalid seeds at step 0
                    dec = torch.where(p[:, 0] >= hard_reject, dec.new_zeros(()), dec)
            hidden[live] = nh
            term = dec != 1
            tg = live[term]
            if tg.numel():
                td = dec[term].to(torch.int8)
                td = torch.where(td == 0, td.new_full((), 3), td)  # invalid after acceptance = lost
                stop[tg] = td; active[tg] = False
            cl = torch.nonzero(~term).flatten()
            if cl.numel() == 0:
                continue
            cg = live[cl]
            cand = pos[cg] + disp[cl]
            inb = (cand[:, 0] >= 0) & (cand[:, 0] <= W - 1) & (cand[:, 1] >= 0) & (cand[:, 1] <= H - 1)
            og = cg[~inb]
            if og.numel():
                active[og] = False; stop[og] = 4
            vg = cg[inb]
            if vg.numel() == 0:
                continue
            vc = cand[inb]; vd = disp[cl][inb]
            pos[vg] = vc; prev[vg] = vd
            ws = cnt[vg]; hist[vg, ws] = vc; cnt[vg] = ws + 1
            plen[vg] += torch.linalg.vector_norm(vd, dim=1)
            ml = plen[vg] >= params.max_path_px
            if ml.any():
                active[vg[ml]] = False; stop[vg[ml]] = 5
            lg = vg[~ml]
            hs = st + 2 - params.loop_history
            if lg.numel() and hs > 0:
                dist = torch.linalg.vector_norm(hist[lg, :hs] - pos[lg, None], dim=2)
                lp = dist.amin(1) <= params.loop_radius
                if lp.any():
                    active[lg[lp]] = False; stop[lg[lp]] = 6
        hist = hist.cpu().numpy(); probs = probs.cpu().numpy(); cnt = cnt.cpu().numpy(); stop = stop.cpu().numpy()
        seeds_np = seeds.cpu().numpy(); ii_np = ii.cpu().numpy()
        for w in range(n):
            u = b[ii_np[w]]
            c_ = int(cnt[w]); ns = int(np.sum(~np.isnan(probs[w, :, 0])))
            out[u].append(dict(seed=S[w], path=hist[w, :c_].copy(), probs=probs[w, :ns].copy(),
                               stop=int(stop[w]), identity=seeds_np[w].copy()))
    return out


STOP_NAMES = {2: "base", 3: "lost", 4: "bounds", 5: "max_length", 6: "loop", 7: "max_steps"}


def emulate_walker(w, invalid_thr=0.6, lost_thr=None, base_thr=None, max_steps=128, min_path_px=8.0):
    """Return (tip_to_base path, stop_reason, state_conf) under a setting, or None if no arm."""
    P = w["probs"]
    if not len(P):
        return None
    if invalid_thr is not None and P[0, 0] >= invalid_thr:
        return None
    # first forced-termination step
    ns = len(P)
    stop_step, reason = None, None
    for s in range(min(ns, max_steps)):
        p = P[s]
        d = int(np.argmax(p))
        if s == 0 and d == 0:
            a = p.copy(); a[0] = -1; d = int(np.argmax(a))
        if lost_thr is not None and p[3] >= lost_thr:
            d = 3
        if base_thr is not None and p[2] >= base_thr:
            d = 2
        if d != 1:
            stop_step, reason = s, ("lost" if d in (0, 3) else "base")
            if s == 0:
                return None  # not accepted
            break
    if stop_step is None:
        if ns > max_steps:
            reason, path = "max_steps", w["path"][:max_steps + 1]
        else:
            reason, path = STOP_NAMES[w["stop"]], w["path"]
    else:
        path = w["path"][:stop_step + 1]
    return path, reason


def arms_from_walkers(walkers, hf, invalid_thr=0.6, lost_thr=None, base_thr=None, emit_lost=False,
                      max_steps=128, params=None, base_threshold=0.25, base_hit_radius=6.0, dedup=True,
                      smooth_window=5, spacing=4.0, min_path_px=8.0):
    base_peaks = find_peaks(hf[2], base_threshold, 3)
    arms = []
    for w in walkers:
        r = emulate_walker(w, invalid_thr, lost_thr, base_thr, max_steps)
        if r is None:
            continue
        path, reason = r
        if len(path) < 2 or (reason == "lost" and not emit_lost):
            continue
        L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if L < min_path_px:
            continue
        b2t = path[::-1].copy()
        bs = 0.0
        if len(base_peaks):
            dd = np.linalg.norm(base_peaks[:, :2] - b2t[0], axis=1); j = int(np.argmin(dd))
            if dd[j] <= base_hit_radius:
                bs = float(base_peaks[j, 2])
        arms.append(dict(polyline=_smooth_resample(b2t, smooth_window, spacing), tip_score=float(w["seed"][2]),
                         base_score=bs, length_px=L, identity=w["identity"], stop_reason=reason,
                         src=int(w["seed"][3]) if len(w["seed"]) > 3 else 0, p_invalid=float(w["probs"][0, 0]),
                         seed=w["seed"], raw_path=b2t, _w=w))
    if dedup and len(arms) > 1:
        arms = _suppress_duplicates_and_fragments(arms, EmbedDecodeParams())
    return arms


from deepstarnoodles.decode_embed import _arm_min_distance


def dedup_ordered(arms, order_key, params=EmbedDecodeParams()):
    """The published identity-aware duplicate/fragment rule, with a caller-chosen greedy order."""
    if len(arms) <= 1:
        return list(arms)
    order = sorted(range(len(arms)), key=lambda i: order_key(arms[i]), reverse=True)
    kept = []
    for i in order:
        a = arms[i]; drop = False
        for j in kept:
            b = arms[j]
            idd = float(np.linalg.norm(a['identity'] - b['identity']))
            if idd > params.dup_identity_dist:
                continue
            overlap, sep = _arm_min_distance(a['polyline'], b['polyline'])
            if overlap >= params.dup_overlap:
                drop = True; break
            if (idd <= params.fragment_identity_dist and a['length_px'] <= params.fragment_len_ratio * b['length_px']
                    and sep <= params.fragment_gap_px):
                drop = True; break
        if not drop:
            kept.append(i)
    return [arms[i] for i in kept]


def chamfer(a, b):
    """Symmetric mean nearest-point distance (the scorer's pair cost, both resampled at 2 px)."""
    from deepstarnoodles.dataset import _resample_polyline
    A = _resample_polyline(np.asarray(a, float), spacing=2.0); Bp = _resample_polyline(np.asarray(b, float), spacing=2.0)
    D = np.sqrt(((A[:, None] - Bp[None]) ** 2).sum(-1))
    return 0.5 * (D.min(1).mean() + D.min(0).mean())


def geo_nms(arms, order_key, radius):
    """Greedy: drop an arm whose symmetric chamfer to an already kept (better) arm is below radius."""
    order = sorted(arms, key=order_key, reverse=True); kept = []
    for a in order:
        if all(chamfer(a["polyline"], b["polyline"]) >= radius for b in kept):
            kept.append(a)
    return kept
