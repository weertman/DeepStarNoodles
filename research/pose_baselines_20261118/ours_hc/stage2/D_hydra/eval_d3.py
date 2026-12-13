#!/usr/bin/env python3
"""D_hydra eval_d3 = eval_d.py + --members (H27: per-candidate ensemble-disagreement rescoring features).
Stage-2 evaluator: score a (Hydra, tracer) pair with the full stage-1 decoding chain, refitted for that tracer.

    CUDA_VISIBLE_DEVICES=1 taskset -c 36-47 $PY eval_tracer.py --tracer path/to/tracer.pt [--hydra path/to/hydra.pt] \
        [--name myrun] [--override '{"smooth_window": 3}'] [--wide-override '{}'] [--no-refit]

Steps
  (a) Hydra outputs: the cached published-Hydra outputs (ours_hc/cache_val, cache_train1000) when --hydra is the
      published hydra.pt (default); otherwise they are recomputed once into stage2/caches/<hydra_sha8>/{val,train1000}/
      with the stage-1 cache code (HydraPredictor, amp off; <uid>.pt = {"x": f16 [3,512,512], "raw": f32 [18,512,512]}).
  (b) Two traces of val and train1000 with the given tracer: PLAIN = the checkpoint's own params (invalid-seed
      threshold resolved to 0.6 if unset) + --override; WIDE = PLAIN + suppress_duplicates=False, tip_threshold=0.1,
      invalid_seed_threshold=1.01 + --wide-override.
  (c) Refit on train1000 (s1fit/fitting.py, lens logic unchanged): rescore arm classifiers (8 px + 4 px) and the
      pair-duplicate classifier on the WIDE train1000 candidates; EndFix's four regressors on the 8-px matches of the
      PLAIN train1000 trace. --no-refit uses the stage-1 pickles (stage1/s1dec) instead.
  (d) Val: WIDE candidates -> rescore + learned pair NMS (thr 0.65, dup 0.4) -> EndFix; P/R/F1 at 2,3,4,5,6,8 px
      (paper matcher, == hc.score). Also the PLAIN decode (published-style) at the same tolerances.
  (e) Writes runs/<name>/result.json, val_preds.json (final chain), val_preds_plain.json, models.pkl (refitted
      parts), val_cands.pkl (WIDE candidates with rescore score, dup matrix and keep mask), and appends to
      stage2/results.jsonl.
Only train1000 is used for fitting; val only for scoring. The test split is never read.
"""
import argparse, hashlib, json, pickle, queue, sys, threading, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent   # D_hydra: runs/, results.jsonl, caches/
S2DIR = HERE.parent
B = Path("$CAMPAIGN")
OURS = B / "ours_hc"
for p in (B / "core_snapshot", OURS, S2DIR):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import hc  # noqa: E402  (rows / split files only)
from deepstarnoodles.noodle_tracer import (load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold,  # noqa: E402
                                           trace_arms_noodle_batch)
from threadpoolctl import threadpool_limits  # noqa: E402
from s1fit import feats, rescore, endfix, ev, fitting  # noqa: E402
from s1fit.ref import basefix  # noqa: E402  (bases lens reference features, used by fit_basefix.py)

MODELS = Path("$DSN_REPO/MODELS")
PUBLISHED_HYDRA_SHA = "aa056f933c1a0994fb299203aa20423c5208637d2eb4ede7e942abcc3aa91d7c"
WIDE = dict(suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01)
TOLS = (2, 3, 4, 5, 6, 8)
S1 = OURS / "stage1/s1dec"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ (a) Hydra caches
def build_cache(hydra_path, split, out, device="cuda", batch=8):
    """stage-1 cache_fields.py logic for another Hydra checkpoint."""
    from PIL import Image
    from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
    rows = hc.rows(split); root = hc.SPLITS[split][0].parent
    todo = [r for r in rows if not (out / f"{r['uid']}.pt").is_file()]
    if not todo: return
    out.mkdir(parents=True, exist_ok=True)
    hydra = HydraPredictor(Path(hydra_path), HydraInferConfig(device=device))
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), batch):
            b = todo[i:i + batch]
            x = hydra.preprocess_batch([np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]).to(hydra.device)
            raw, _ = hydra.predict_tensor_batch(x)
            for k, r in enumerate(b):
                tmp = out / f"{r['uid']}.pt.tmp"
                torch.save({"x": x[k].half().cpu(), "raw": raw[k].float().cpu()}, tmp); tmp.rename(out / f"{r['uid']}.pt")
    print(f"[cache] {split}: {len(todo)} crops with {hydra_path} in {time.time() - t:.0f}s", flush=True)
    del hydra; torch.cuda.empty_cache()


FROZEN_TRAIN_INDEX_SHA = "cd8c6f9e5f57fef43cd85c1ab380739d4baa64c4d2567e1c8883d048cce4243c"   # noodles_final_20261026 train


def check_hydra_split(hydra_path):
    """Refuse a Hydra whose stored training config is not the frozen train split (MODELS/hydra/epoch_060.pt was
    trained on an older July split, and val crops were probably among its training images: val F1@8 0.862)."""
    cfg = torch.load(hydra_path, map_location="cpu", weights_only=False).get("config", {})
    sha = cfg.get("train_index_sha256")
    if sha != FROZEN_TRAIN_INDEX_SHA:
        raise SystemExit(f"{hydra_path}: config train_index_sha256={sha!r} is not the frozen train split; "
                         "pass --allow-foreign-hydra only for code-path tests (results are not valid on val)")


def cache_dirs(hydra_path, device, allow_foreign=False):
    sha = sha256(hydra_path)
    if not allow_foreign: check_hydra_split(hydra_path)
    if sha == PUBLISHED_HYDRA_SHA:
        return sha, {"val": OURS / "cache_val", "train1000": OURS / "cache_train1000"}
    d = HERE / "caches" / sha[:8]
    dirs = {"val": d / "val", "train1000": d / "train1000"}
    for s, p in dirs.items(): build_cache(hydra_path, s, p, device=device)
    (d / "hydra.json").write_text(json.dumps({"hydra": str(Path(hydra_path).resolve()), "sha256": sha}) + "\n")
    return sha, dirs


AFFINE = None   # D_hydra: (m_tta, scale, m_plain) tensors [10,1,1] from --raw-affine (fitted on train1000)


def iter_batches(cache_dir, uids, batch):
    """Background-thread loader of {x, raw} batches (disk reads overlap the GPU trace)."""
    q = queue.Queue(maxsize=3)
    def work():
        for i in range(0, len(uids), batch):
            b = uids[i:i + batch]; d = [torch.load(cache_dir / f"{u}.pt") for u in b]
            raw = torch.stack([e["raw"] for e in d])
            if AFFINE is not None:
                raw[:, :10] = AFFINE[2] + (raw[:, :10] - AFFINE[0]) * AFFINE[1]
            mem = None
            if MEMBERS:
                mem = np.stack([np.stack([torch.load(Path(t.format(split=SPLIT[0])) / f"{u}.pt")["raw"][MCH].numpy().astype(np.float16)
                                          for t in MEMBERS]) for u in b])   # (B, M, 6, H, W)
            q.put((b, raw, torch.stack([e["x"] for e in d]), mem))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None: yield item


def f32(arms):
    return [[{k: (v.astype("float32") if hasattr(v, "astype") else v) for k, v in a.items()} for a in A] for A in arms]


def greedy_pairs(C, tol=8.0):
    """lib.match_pairs / paper matcher: greedy closest-first one-to-one, returns [(i, j, cost)]."""
    if C.size == 0: return []
    order = np.argsort(C, axis=None, kind="stable"); out, ud, ug = [], set(), set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j); out.append((i, j, float(C[i, j])))
    return out


# ------------------------------------------------------------------------------------------------ H27 member features
MEMBERS, SPLIT, DUMP = [], [None], None
MCH = [0, 1, 2, 3, 8, 9]   # support, centreline, dx, dy, arm base, tip
MEMBER_NAMES = ["m_sup_std", "m_cen_std", "m_sup_minmean", "m_cen_minmean", "m_align_min", "m_align_std",
                "m_tip_min", "m_tip_std", "m_base_min", "m_base_std", "m_tippk_off", "m_tippk_spread",
                "m_basepk_off", "m_basepk_spread", "m_lat_off", "m_lat_spread", "m_lat_offmax", "m_cen_minp10"]
_sg = lambda v: 1.0 / (1.0 + np.exp(-v))


def member_feats(arms, Mr):
    """Mr: (M, 6, H, W) member logits. Per candidate: disagreement of the ensemble members along the polyline."""
    n = len(arms)
    if n == 0: return np.zeros((0, len(MEMBER_NAMES)), np.float32)
    M, _, H, W = Mr.shape
    polys = [np.asarray(a["polyline"], np.float64).reshape(-1, 2) for a in arms]
    cnt = np.array([len(p) for p in polys]); st = np.r_[0, np.cumsum(cnt)[:-1]]; en = st + cnt - 1
    P = np.concatenate(polys)
    xi = np.clip(np.rint(P[:, 0]).astype(np.intp), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(np.intp), 0, H - 1)
    V = Mr[:, :, yi, xi].astype(np.float32)                     # (M, 6, N)
    sup, cen = _sg(V[:, 0]), _sg(V[:, 1])
    mean = lambda v: np.add.reduceat(v, st, axis=-1) / cnt
    nxt = np.minimum(np.arange(len(P)) + 1, np.repeat(en, cnt)); prv = np.maximum(np.arange(len(P)) - 1, np.repeat(st, cnt))
    tang = P[nxt] - P[prv]; tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    d = np.tanh(V[:, 2:4]); d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    al = mean((d * tang.T[None]).sum(1))                         # (M, n)
    # lateral ridge offset per member: centreline-weighted centroid along the normal, +-5 px
    o = np.arange(-5, 6, dtype=np.float64)
    Q = P[None, :, :] + o[:, None, None] * nrm[None]              # (11, N, 2)
    qx = np.clip(np.rint(Q[..., 0]).astype(np.intp), 0, W - 1); qy = np.clip(np.rint(Q[..., 1]).astype(np.intp), 0, H - 1)
    w = _sg(Mr[:, 1][:, qy, qx].astype(np.float32))               # (M, 11, N)
    w = np.clip(w - w.min(1, keepdims=True), 0, None) + 1e-6
    c = (w * o[None, :, None]).sum(1) / w.sum(1)                  # (M, N)
    cm, cs = c.mean(0), c.std(0)
    # end windows and peak positions
    def endf(ch, idx, r=4):
        oo = np.arange(-r, r + 1)
        yy = np.clip(yi[idx][:, None, None] + oo[None, :, None], 0, H - 1); xx = np.clip(xi[idx][:, None, None] + oo[None, None, :], 0, W - 1)
        Wn = Mr[:, ch][:, yy, xx].astype(np.float32).reshape(M, len(idx), -1)   # (M, n, (2r+1)^2)
        k = Wn.argmax(-1); dy, dx = oo[k // (2 * r + 1)], oo[k % (2 * r + 1)]
        off = np.stack([dx, dy], -1).astype(float)                # (M, n, 2)
        mo = off.mean(0)
        win = _sg(Wn.reshape(M, len(idx), 2 * r + 1, 2 * r + 1)[:, :, r - 2:r + 3, r - 2:r + 3].reshape(M, len(idx), -1).max(-1))
        return win.min(0), win.std(0), np.linalg.norm(mo, axis=1), np.sqrt(((off - mo[None]) ** 2).sum(-1).mean(0))
    tmin, tstd, toff, tspr = endf(5, en); bmin, bstd, boff, bspr = endf(4, st)
    p10 = np.array([np.percentile(cen[:, s:s + k].mean(0), 10) for s, k in zip(st, cnt)])
    F = np.column_stack([mean(sup.std(0)), mean(cen.std(0)), mean(sup).min(0), mean(cen).min(0), al.min(0), al.std(0),
                         tmin, tstd, bmin, bstd, toff, tspr, boff, bspr,
                         mean(np.abs(cm)), mean(cs), np.maximum.reduceat(np.abs(cm), st), p10])
    return F.astype(np.float32)


# ------------------------------------------------------------------------------------------------ (b) trace + features
def process_split(split, cache_dir, tracer, p_plain, p_wide, batch, device, fit_rows):
    rows = {r["uid"]: r for r in hc.rows(split)}; uids = list(rows)
    G = {u: [np.asarray(g, float) for g in r["arms_gt"]] for u, r in rows.items()}
    rec = {}; t_trace = t_cpu = 0.0
    SPLIT[0] = split
    for b, raw, x, mem in iter_batches(cache_dir, uids, batch):
        t0 = time.time()
        rd, xd = raw.to(device), x.to(device).float()
        with torch.no_grad():
            plain = f32(trace_arms_noodle_batch(rd, xd, tracer, p_plain))
            wide = f32(trace_arms_noodle_batch(rd, xd, tracer, p_wide))
        if device.startswith("cuda"): torch.cuda.synchronize()
        t1 = time.time(); t_trace += t1 - t0
        raw_np = raw.numpy()
        if not fit_rows:   # val: grid samples of every WIDE candidate, assembled after selection
            smp = {e: endfix.grid_samples_batch(rd, wide, e) for e in ("base", "tip")}
        for k, u in enumerate(b):
            Xw, Pw = feats.arm_features_fast(wide[k], raw_np[k])
            if MEMBERS: Xw = np.concatenate([Xw, member_feats(wide[k], mem[k])], 1).astype(np.float32)
            if DUMP is not None: DUMP.setdefault(split, {})[u] = dict(X=Xw, mc=(ev.cost([a["polyline"] for a in wide[k]], G[u]).min(1) if G[u] and wide[k] else np.full(len(wide[k]), 99.)))
            r = dict(arms=wide[k], X=Xw, P=Pw, C=ev.cost([a["polyline"] for a in wide[k]], G[u]), ngt=len(G[u]),
                     plain=[a["polyline"] for a in plain[k]])
            if fit_rows:   # EndFix training rows from the PLAIN trace: fit_basefix.build with the reference features
                pp = [np.asarray(a["polyline"], float) for a in plain[k]]
                m = greedy_pairs(ev.cost(pp, G[u]), 8.0) if pp and G[u] else []
                r["endfix_rows"] = {}
                for e in ("base", "tip"):
                    Xe, Fe = basefix.arm_features(raw_np[k][:10], plain[k], e) if pp else (np.zeros((0, 1362), np.float32), [])
                    tg = fitting.endfix_targets(pp, G[u], m, {e: Fe})[e] if m else []
                    r["endfix_rows"][e] = (Xe[[i for i, _, _ in tg]] if tg else np.zeros((0, 1362), np.float32),
                                           np.array([(s, n) for _, s, n in tg], float).reshape(-1, 2))
            else:
                r["smp"] = {e: smp[e][k] for e in ("base", "tip")}
            rec[u] = r
        t_cpu += time.time() - t1
        if len(rec) % (batch * 16) == 0:
            print(f"[{split}] {len(rec)}/{len(uids)} crops, trace {t_trace:.0f}s, cpu {t_cpu:.0f}s", flush=True)
    return rec, dict(trace_s=round(t_trace, 1), cpu_s=round(t_cpu, 1), crops=len(uids))


# ------------------------------------------------------------------------------------------------ (d) apply on val
def apply_chain(V, R, fix, SD=None):
    uids = list(V)
    S, D = SD if SD is not None else R.score_feats([V[u]["arms"] for u in uids], [(V[u]["X"], V[u]["P"]) for u in uids])
    sel, keep = [], {}
    for u, s, Dm in zip(uids, S, D):
        k = R.select(s, Dm); keep[u] = (s, Dm, k)
        sel.append([a for a, kk in zip(V[u]["arms"], k) if kk])
    fx = {e: [endfix.features_from_samples(A, V[u]["smp"][e][keep[u][2]], e) if A else None for u, A in zip(uids, sel)]
          for e in ("base", "tip")}
    out = fix.apply_feats(sel, fx) if fix is not None else sel
    return {u: [np.asarray(a["polyline"], float) for a in A] for u, A in zip(uids, out)}, \
           {u: [np.asarray(a["polyline"], float) for a in A] for u, A in zip(uids, sel)}, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracer", required=True, type=Path)
    ap.add_argument("--hydra", type=Path, default=MODELS / "hydra.pt")
    ap.add_argument("--name", help="run folder name under stage2/runs (default: tracer parent + stem + time)")
    ap.add_argument("--override", default="{}", help="JSON NoodleTraceParams overrides for both traces")
    ap.add_argument("--wide-override", default="{}", help="JSON overrides for the WIDE (chain) trace only")
    ap.add_argument("--thr", type=float, default=0.65); ap.add_argument("--dup", type=float, default=0.4)
    ap.add_argument("--no-refit", action="store_true", help="use the stage-1 pickles instead of refitting")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--grid", action="store_true", help="also report the chain at thr 0.55-0.75 x dup 0.3-0.5 (val)")
    ap.add_argument("--allow-foreign-hydra", action="store_true",
                    help="skip the frozen-train-split check of --hydra (code-path tests only)")
    ap.add_argument("--cache-val"); ap.add_argument("--cache-train1000"); ap.add_argument("--cache-tag", default="explicit")
    ap.add_argument("--raw-affine", help="D_hydra: affine_stats.py json applied to geometry logits of both splits")
    ap.add_argument("--fit-rows", help="D_hydra: rows.jsonl of a train fit set (e.g. gen_to_fitset.py of a refreshed "
                    "generation); replaces train1000's rows, with --cache-train1000 its cache")
    ap.add_argument("--members", default="", help="H27: comma list of member cache templates with {split}")
    ap.add_argument("--member-cols", default="", help="H27: comma subset of MEMBER_NAMES to use (default all)")
    ap.add_argument("--dump", action="store_true", help="H27: save per-candidate X + min cost of both splits")
    a = ap.parse_args()
    global DUMP
    MEMBERS[:] = [t for t in a.members.split(",") if t]
    if a.dump: DUMP = {}
    if MEMBERS:
        feats.FAST_NAMES = feats.FAST_NAMES + MEMBER_NAMES
        if a.member_cols:
            drop = [c for c in MEMBER_NAMES if c not in a.member_cols.split(",")]
            fitting.GRU_COLS = fitting.GRU_COLS + drop
    T0 = time.time(); torch.set_num_threads(a.threads)
    name = a.name or f"{a.tracer.parent.name}_{a.tracer.stem}_{time.strftime('%m%d_%H%M%S')}"
    out = HERE / "runs" / name; out.mkdir(parents=True, exist_ok=True)
    if a.raw_affine:
        global AFFINE
        st = json.load(open(a.raw_affine)); t = lambda v: torch.tensor(v, dtype=torch.float32).view(10, 1, 1)
        AFFINE = (t(st["m_tta"]), t(st["s_plain"]) / t(st["s_tta"]), t(st["m_plain"]))
    if a.fit_rows:   # D_hydra: fit the chain on another train-only fit set (never val)
        hc.SPLITS["train1000"] = (Path(a.fit_rows), Path(a.cache_train1000))
        assert all("val" not in str(r.get("split_group_id", "")) for r in hc.rows("train1000"))
        vu = {r["uid"] for r in hc.rows("val")}; assert not vu & {r["uid"] for r in hc.rows("train1000")}
    if a.cache_val:   # D_hydra: explicit caches (e.g. TTA of a frozen-split Hydra); --hydra names their source
        check_hydra_split(a.hydra)
        hydra_sha = sha256(a.hydra) + "+" + a.cache_tag
        dirs = {"val": Path(a.cache_val), "train1000": Path(a.cache_train1000)}
    else:
        hydra_sha, dirs = cache_dirs(a.hydra, a.device, a.allow_foreign_hydra)
    t_cache = time.time() - T0
    tracer, params, meta, _ = load_noodle_tracer_checkpoint(str(a.tracer), device=a.device)
    p_plain = replace(resolve_invalid_seed_threshold(params), **json.loads(a.override))
    p_wide = replace(p_plain, **{**WIDE, **json.loads(a.wide_override)})
    timings = {"cache_s": round(t_cache, 1)}
    t = time.time()
    V, tv = process_split("val", dirs["val"], tracer, p_plain, p_wide, a.batch, a.device, fit_rows=False)
    timings["val"] = tv; timings["val_total_s"] = round(time.time() - t, 1)
    print(f"[val] {timings['val_total_s']}s {tv}", flush=True)
    with threadpool_limits(1):   # sklearn: single-threaded predicts (fits run in parallel processes)
        if a.no_refit:
            arm_m, pair_m = pickle.load(open(S1 / "final_arm.pkl", "rb")), pickle.load(open(S1 / "final_pair.pkl", "rb"))
            ef_m = pickle.load(open(S1 / "endfix_models.pkl", "rb")); info = {"refit": False}
        else:
            t = time.time()
            Tr, tt = process_split("train1000", dirs["train1000"], tracer, p_plain, p_wide, a.batch, a.device, fit_rows=True)
            timings["train1000"] = tt; timings["train1000_total_s"] = round(time.time() - t, 1)
            print(f"[train1000] {timings['train1000_total_s']}s {tt}", flush=True)
            t = time.time()
            arm_m, pair_m, info = fitting.fit_rescore([Tr[u] for u in Tr])
            timings["fit_rescore_s"] = round(time.time() - t, 1); t = time.time()
            print(f"[fit] rescore {timings['fit_rescore_s']}s {info}", flush=True)
            rows = {e: (np.concatenate([Tr[u]["endfix_rows"][e][0] for u in Tr]), np.concatenate([Tr[u]["endfix_rows"][e][1] for u in Tr]))
                    for e in ("base", "tip")}
            ef_m = fitting.fit_endfix(rows)
            timings["fit_endfix_s"] = round(time.time() - t, 1)
            print(f"[fit] endfix {timings['fit_endfix_s']}s rows {len(rows['base'][0])}", flush=True)
            info.update(refit=True, endfix_rows=int(len(rows["base"][0])),
                        train1000_wide_cands=int(sum(len(Tr[u]["arms"]) for u in Tr)),
                        train1000_plain_arms=int(sum(len(Tr[u]["plain"]) for u in Tr)))
            pickle.dump(dict(arm=arm_m, pair=pair_m, endfix=ef_m), open(out / "models.pkl", "wb"))
            del Tr
        t = time.time()
        R = rescore.Rescorer.from_models(arm_m, pair_m, thr=a.thr, dup=a.dup)
        fix = endfix.EndFix(ef_m, blend=20.0, limit_threads=False)
        final, selected, keep = apply_chain(V, R, fix)
        timings["apply_s"] = round(time.time() - t, 1)
        grid = []
        if a.grid:   # selection-threshold surface for this tracer (val; reported, not used for the headline)
            uids = list(V); SD = R.score_feats([V[u]["arms"] for u in uids], [(V[u]["X"], V[u]["P"]) for u in uids])
            for thr in (0.55, 0.6, 0.65, 0.7, 0.75):
                for dup in (0.3, 0.4, 0.5):
                    R.thr, R.dup = thr, dup
                    g = ev.score_polys(apply_chain(V, R, fix, SD)[0], tols=(4, 8)); grid.append(dict(thr=thr, dup=dup, **g))
            R.thr, R.dup = a.thr, a.dup
            timings["grid_s"] = round(time.time() - t - timings["apply_s"], 1)
    plain = {u: V[u]["plain"] for u in V}
    if DUMP is not None: pickle.dump(dict(names=feats.FAST_NAMES, d=DUMP), open(out / "dump.pkl", "wb"))
    res = dict(members=a.members, member_cols=a.member_cols, raw_affine=a.raw_affine, fit_rows=a.fit_rows, cache_dirs={k: str(v) for k, v in dirs.items()}, name=name, tracer=str(a.tracer.resolve()), tracer_sha256=sha256(a.tracer), hydra=str(a.hydra.resolve()),
               hydra_sha256=hydra_sha, plain_params=asdict(p_plain), wide_params=asdict(p_wide), thr=a.thr, dup=a.dup,
               chain=ev.score_polys(final, tols=TOLS), chain_no_endfix=ev.score_polys(selected, tols=TOLS),
               plain=ev.score_polys(plain, tols=TOLS), fit=info, val_wide_cands=int(sum(len(V[u]["arms"]) for u in V)),
               val_selected=int(sum(len(v) for v in final.values())), timings=timings, grid=grid,
               tracer_metadata_epoch=meta.get("epoch"), total_s=round(time.time() - T0, 1))
    js = lambda d: {u: [np.round(p, 3).tolist() for p in v] for u, v in d.items()}
    json.dump(js(final), open(out / "val_preds.json", "w")); json.dump(js(plain), open(out / "val_preds_plain.json", "w"))
    pickle.dump({u: dict(arms=V[u]["arms"], score=keep[u][0], dup=keep[u][1], keep=keep[u][2]) for u in V}, open(out / "val_cands.pkl", "wb"))
    json.dump(res, open(out / "result.json", "w"), indent=1)
    with open(HERE / "results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
    c, p = res["chain"], res["plain"]
    print(f"[{name}] CHAIN P8 {c['p_8']:.4f} R8 {c['r_8']:.4f} F1@8 {c['f1_8']:.4f} | F1@4 {c['f1_4']:.4f} (P4 {c['p_4']:.4f} R4 {c['r_4']:.4f})"
          f" | F1@2 {c['f1_2']:.4f} @3 {c['f1_3']:.4f} @5 {c['f1_5']:.4f} @6 {c['f1_6']:.4f}"
          f" || PLAIN F1@8 {p['f1_8']:.4f} F1@4 {p['f1_4']:.4f} || {res['total_s']:.0f}s -> {out}", flush=True)
    if grid:
        b8 = max(grid, key=lambda r: r["f1_8"]); b4 = max(grid, key=lambda r: r["f1_4"])
        print(f"  grid best F1@8 {b8['f1_8']:.4f} (thr {b8['thr']} dup {b8['dup']}, F1@4 {b8['f1_4']:.4f}); "
              f"best F1@4 {b4['f1_4']:.4f} (thr {b4['thr']} dup {b4['dup']}, F1@8 {b4['f1_8']:.4f})", flush=True)


if __name__ == "__main__":
    main()
