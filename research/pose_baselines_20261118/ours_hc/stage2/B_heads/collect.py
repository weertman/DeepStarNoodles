#!/usr/bin/env python3
"""Collect WIDE-trace candidates with GRU-state records, local end patches, stage-1 features and GT labels.

    collect.py --source val|train1000|g0031 [--tracer MODELS/tracer.pt] --out FILE.pkl

Sources: val / train1000 = published-Hydra caches (ours_hc/cache_*); g0031 = the refreshed train generation
(stage2/refresh_study, pixel augmentation + Hydra rerun on all 4,062 TRAIN crops; GT arms in augmented coords).
Output: dict(crops=[per-crop dict], A=arm-level arrays) where
  crops[k] = uid, n (arms), C (n, ngt scorer cost), ngt, X/P (feats.arm_features_fast), arms (light dicts),
             smp {base, tip} (n,10,135) EndFix grid samples, gt_ends
  A = crop (N,), hid (N, 3, 128) f16 [h_first, h_last, h_mean], pst (N, 11), patch {base,tip} (N, 21, 24, 24) f16
      (18 Hydra logits + RGB in the end's local frame: rows s = -23..23 px along t (into the arm), cols n = -23..23),
      tgt {base,tip} (N, 2) (GT end - end in local frame of the min-cost GT arm), mc (N,) min cost, gi (N,) argmin GT
"""
import argparse, json, pickle, queue, sys, threading, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent; S2 = HERE.parent; OURS = S2.parent
B = OURS.parent
for p in (B / "core_snapshot", OURS, S2, HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import hc  # noqa
from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold  # noqa
from s1fit import feats, ev, endfix  # noqa
from itrace import itrace_batch  # noqa

WIDE = dict(suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01)
import os
NG = int(os.environ.get("HB_GRID", "24"))   # patch cells per side (2 px); 40 = 80-px window for perturbed-end training
OFF = np.arange(-(NG - 1), NG, 2.0)
GSs, GNn = [g.ravel() for g in np.meshgrid(OFF, OFF, indexing="ij")]
LIGHT = ("polyline", "tip_score", "base_score", "length_px", "identity", "state_confidence", "stop_reason", "steps")


def loader(source, batch, limit=None):
    q = queue.Queue(maxsize=4)
    if source in ("val", "train1000"):
        rows = hc.rows(source); cdir = Path(os.environ.get("HB_CACHE_DIR", hc.SPLITS[source][1]))   # e.g. D_hydra TTA caches (read only)
        items = [(r["uid"], [np.asarray(g, float) for g in r["arms_gt"]]) for r in rows]
        def get(it):
            d = torch.load(cdir / f"{it[0]}.pt"); return d["raw"].float(), d["x"].float()
    else:
        root = S2 / "refresh_study/cache"
        if not (root / f"generations/{source}/manifest.json").is_file(): root = HERE / "study/cache"   # private generations
        if os.environ.get("HB_GEN_ROOT"): root = Path(os.environ["HB_GEN_ROOT"])                      # e.g. D_hydra/refresh_tta/cache
        man = json.load(open(root / f"generations/{source}/manifest.json"))["records"]
        items = [(Path(r["shapes_path"]).stem, root / r["cache_file"]) for r in man]
        def get(it):
            z = np.load(it[1]); return (torch.from_numpy(z["raw"].astype(np.float32)),
                                        torch.from_numpy(z["image"]).permute(2, 0, 1).float() / 255.0, z)
    if limit: items = items[:limit]
    def work():
        for i in range(0, len(items), batch):
            b = items[i:i + batch]; out = []
            for it in b:
                g = get(it)
                if source in ("val", "train1000"): out.append((it[0], it[1], g[0], g[1]))
                else:
                    z = g[2]; o = z["arm_offsets"]; P = z["arm_points"]
                    gt = [P[o[k]:o[k + 1]].astype(float) for k in range(len(o) - 1)]
                    out.append((it[0], [a for a in gt if len(a) >= 2], g[0], g[1]))
            q.put(out)
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    n = len(items)
    return n, iter(q.get, None)


def end_frames(arms, end):
    polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
    fr = [endfix._frame(d) for d in polys]
    return polys, fr


def sample_patches(raw, x, arms_list, end):
    """(B,18,H,W) raw, (B,3,H,W) x -> per crop (A,21,24,24) local-frame samples (bilinear, border)."""
    Bn = len(arms_list); H, W = raw.shape[-2:]
    pts = []
    for arms in arms_list:
        polys, fr = end_frames(arms, end)
        pts.append(np.stack([d[0] + GSs[:, None] * t + GNn[:, None] * n for d, (t, n, _) in zip(polys, fr)]).reshape(-1, 2)
                   if arms else np.zeros((0, 2)))
    nmax = max([len(p) for p in pts] + [1])
    g = np.zeros((Bn, nmax, 1, 2), np.float32)
    for b, p in enumerate(pts):
        g[b, :len(p), 0, 0] = 2 * p[:, 0] / (W - 1) - 1; g[b, :len(p), 0, 1] = 2 * p[:, 1] / (H - 1) - 1
    src = torch.cat([raw, x], 1)
    S = F.grid_sample(src, torch.as_tensor(g, device=raw.device), mode="bilinear", padding_mode="border",
                      align_corners=True)[..., 0]                                  # (B,21,nmax)
    out = []
    for b, arms in enumerate(arms_list):
        A = len(arms)
        out.append(S[b, :, :A * len(GSs)].reshape(21, A, NG, NG).permute(1, 0, 2, 3).half().cpu().numpy() if A else None)
    return out


def targets(arms, gts, C, end):
    polys, fr = end_frames(arms, end)
    T = np.zeros((len(arms), 2), np.float32)
    if not len(gts): return T
    gi = C.argmin(1)
    for i, (d, (t, n, _)) in enumerate(zip(polys, fr)):
        g = gts[gi[i]] if end == "base" else gts[gi[i]][::-1]
        v = np.asarray(g[0], float) - d[0]; T[i] = (v @ t, v @ n)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tracer", default="$DSN_REPO/MODELS/tracer.pt")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--limit", type=int)
    ap.add_argument("--override", default="{}"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = "cuda"
    tracer, params, _, _ = load_noodle_tracer_checkpoint(a.tracer, device=dev)
    pw = replace(resolve_invalid_seed_threshold(params), **{**WIDE, **json.loads(a.override)})
    if a.source.startswith("aug:"):
        import augsrc; n, it = augsrc.loader(a.source[4:], a.batch, a.limit, a.seed)
    else:
        n, it = loader(a.source, a.batch, a.limit)
    crops, Acrop, Ahid, Apst, Apatch, Atgt, Amc, Agi = [], [], [], {"base": [], "tip": []}, {"base": [], "tip": []}, \
        {"base": [], "tip": []}, [], []
    Ahid = []; Apst = []
    t0 = time.time()
    for b in it:
        uids = [e[0] for e in b]; G = [e[1] for e in b]
        raw = torch.stack([e[2] for e in b]).to(dev); x = torch.stack([e[3] for e in b]).to(dev)
        arms_b = itrace_batch(raw, x, tracer, pw)
        smp = {e: endfix.grid_samples_batch(raw, arms_b, e) for e in ("base", "tip")}
        pat = {e: sample_patches(raw, x, arms_b, e) for e in ("base", "tip")}
        raw_np = raw.cpu().numpy()
        for k, u in enumerate(uids):
            arms = arms_b[k]
            for aa in arms:
                for kk in ("polyline", "identity"): aa[kk] = np.asarray(aa[kk], np.float32)
            X, P = feats.arm_features_fast(arms, raw_np[k])
            C = ev.cost([a_["polyline"] for a_ in arms], G[k])
            ci = len(crops)
            crops.append(dict(uid=u, n=len(arms), C=C, ngt=len(G[k]), X=X, P=P,
                              arms=[{kk: a_[kk] for kk in LIGHT} for a_ in arms],
                              smp={e: smp[e][k] for e in ("base", "tip")},
                              gt_ends=np.array([[g[0], g[-1]] for g in G[k]]) if G[k] else np.zeros((0, 2, 2)),
                              gt=[g.astype(np.float32) for g in G[k]] if a.source.startswith("g") else None))
            if not arms: continue
            Acrop.append(np.full(len(arms), ci))
            Ahid.append(np.stack([np.stack([a_["h_first"], a_["h_last"], a_["h_mean"]]) for a_ in arms]).astype(np.float16))
            Apst.append(np.stack([np.r_[a_["p_first"], a_["p_last"], a_["pb_max"], a_["pl_max"], a_["pc_min"]] for a_ in arms]).astype(np.float32))
            for e in ("base", "tip"):
                Apatch[e].append(pat[e][k]); Atgt[e].append(targets(arms, G[k], C, e))
            Amc.append(C.min(1) if C.size else np.full(len(arms), 99.)); Agi.append(C.argmin(1) if C.size else np.full(len(arms), -1))
        if len(crops) % (a.batch * 20) == 0:
            print(f"[{a.source}] {len(crops)}/{n} {time.time() - t0:.0f}s", flush=True)
    A = dict(crop=np.concatenate(Acrop), hid=np.concatenate(Ahid), pst=np.concatenate(Apst),
             patch={e: np.concatenate(Apatch[e]) for e in Apatch}, tgt={e: np.concatenate(Atgt[e]) for e in Atgt},
             mc=np.concatenate(Amc), gi=np.concatenate(Agi))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(crops=crops, A=A, source=a.source, tracer=a.tracer, params=str(pw)), open(a.out, "wb"), protocol=4)
    print(f"[{a.source}] done {len(crops)} crops, {len(A['crop'])} arms, {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
