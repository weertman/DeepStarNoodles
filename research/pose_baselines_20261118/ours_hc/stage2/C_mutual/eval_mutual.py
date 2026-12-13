#!/usr/bin/env python3
"""Stage-2 evaluator: score a (Hydra, tracer) pair with the full stage-1 decoding chain, refitted for that tracer.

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

HERE = Path(__file__).resolve().parent.parent   # stage2 (caches, s1fit)
CM = Path(__file__).resolve().parent             # C_mutual (runs, results.jsonl)
B = Path("$CAMPAIGN")
OURS = B / "ours_hc"
for p in (B / "core_snapshot", OURS, HERE, CM):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import hc  # noqa: E402  (rows / split files only)
from deepstarnoodles.noodle_tracer import (load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold,  # noqa: E402
                                           trace_arms_noodle_batch)
from threadpoolctl import threadpool_limits  # noqa: E402
import mutual  # noqa: E402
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


def iter_batches(cache_dir, uids, batch):
    """Background-thread loader of {x, raw} batches (disk reads overlap the GPU trace)."""
    q = queue.Queue(maxsize=3)
    def work():
        for i in range(0, len(uids), batch):
            b = uids[i:i + batch]; d = [torch.load(cache_dir / f"{u}.pt") for u in b]
            q.put((b, torch.stack([e["raw"] for e in d]), torch.stack([e["x"] for e in d])))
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


# ------------------------------------------------------------------------------------------------ (b) trace + features
def make_mask_fn(sel_per_image, radius, width_px, H=512, W=512):
    """pass-2 masks: walker in image b sees the pass-1 selected arms of b whose seed is > radius px from its seed."""
    def fn(tips_by_image, image_indices, device):
        count = sum(len(t) for t in tips_by_image)
        out = torch.zeros((count, H, W), dtype=torch.float16, device=device); o = 0
        for b, tips in enumerate(tips_by_image):
            n = len(tips)
            if n == 0: continue
            polys, seeds = sel_per_image[b]
            if len(polys):
                M = mutual.rasterize_arms(polys, H, W, device, width_px=width_px)
                d = np.linalg.norm(np.asarray(tips)[:, None, :2] - np.asarray(seeds)[None], axis=2)
                out[o:o + n] = mutual.walker_masks(M, torch.as_tensor(d > radius, device=device))
            o += n
        return out
    return fn


def pass1_select(arms_list, raw_np, R1):
    """stage-1 selection (rescore + pair NMS, no EndFix) of pass-1 WIDE candidates -> [(polys, seeds)] per image."""
    XP = [feats.arm_features_fast(A, r) for A, r in zip(arms_list, raw_np)]
    S, D = R1.score_feats(arms_list, XP)
    out = []
    for A, s, Dm in zip(arms_list, S, D):
        k = R1.select(s, Dm) if len(A) else np.zeros(0, bool)
        sel = [a for a, kk in zip(A, k) if kk]
        out.append(([np.asarray(a["polyline"], np.float32) for a in sel],
                    np.array([a["seed_xy"] for a in sel], np.float32).reshape(-1, 2)))
    return out


def oracle_select(uids, G):
    """diagnostic: GT arms as the pass-1 selection (seed = GT tip)."""
    return [([np.asarray(g, np.float32) for g in G[u]], np.array([g[-1] for g in G[u]], np.float32).reshape(-1, 2))
            for u in uids]


def process_split(split, cache_dir, tracer, p_plain, p_wide, batch, device, fit_rows, MA=None):
    rows = {r["uid"]: r for r in hc.rows(split)}; uids = list(rows)
    G = {u: [np.asarray(g, float) for g in r["arms_gt"]] for u, r in rows.items()}
    rec = {}; t_trace = t_cpu = 0.0
    for b, raw, x in iter_batches(cache_dir, uids, batch):
        t0 = time.time()
        rd, xd = raw.to(device), x.to(device).float()
        with torch.no_grad():
            if MA["pass2"]:
                if MA["oracle"]:
                    sel1 = oracle_select(b, G)
                else:
                    wide1 = f32(mutual.trace_batch(rd, xd, MA["tracer1"], p_wide, None))
                    sel1 = pass1_select(wide1, raw.numpy(), MA["R1"])
                for u, s in zip(b, sel1): MA["sel1"][u] = [p.tolist() for p in s[0]]
                mfn = make_mask_fn(sel1, MA["radius"], MA["width"])
            else:
                mfn = None
            plain = f32(mutual.trace_batch(rd, xd, MA["tracer1"] if MA["union"] else tracer, p_plain,
                                           None if MA["union"] else mfn))
            wide = f32(mutual.trace_batch(rd, xd, tracer, p_wide, mfn))
            if MA["union"]:
                # pass-1 candidates + pass-2 retraces of NON-selected seeds that moved (> 3 px chamfer from pass 1)
                for k in range(len(b)):
                    s1 = sel1[k][1]
                    by_seed = {tuple(np.round(a["seed_xy"], 3)): a for a in wide1[k]}
                    extra = []
                    for a in wide[k]:
                        if len(s1) and float(np.min(np.linalg.norm(s1 - a["seed_xy"][None], axis=1))) < 1e-3: continue
                        a0 = by_seed.get(tuple(np.round(a["seed_xy"], 3)))
                        if a0 is not None and ev.cost([a["polyline"]], [np.asarray(a0["polyline"], float)])[0, 0] <= 3.0: continue
                        extra.append(a)
                    MA["n_extra"] += len(extra)
                    wide[k] = list(wide1[k]) + extra
            if MA["pass2"] and MA["keep_selected"] and not MA["oracle"]:
                # walkers whose pass-1 arm was selected keep it; only the other walkers are retraced with the mask
                for k in range(len(b)):
                    s1 = sel1[k][1]
                    is_sel = lambda a: len(s1) and float(np.min(np.linalg.norm(s1 - a["seed_xy"][None], axis=1))) < 1e-3
                    kept = [a for a in wide1[k] if is_sel(a)]
                    wide[k] = kept + [a for a in wide[k] if not is_sel(a)]
        if device.startswith("cuda"): torch.cuda.synchronize()
        t1 = time.time(); t_trace += t1 - t0
        raw_np = raw.numpy()
        if not fit_rows:   # val: grid samples of every WIDE candidate, assembled after selection
            smp = {e: endfix.grid_samples_batch(rd, wide, e) for e in ("base", "tip")}
        for k, u in enumerate(b):
            Xw, Pw = feats.arm_features_fast(wide[k], raw_np[k])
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
    ap.add_argument("--no-pass2", action="store_true", help="single pass with empty masks")
    ap.add_argument("--pass1", default="self", help="pass-1 tracer: 'self' (this model, empty mask) or a checkpoint path")
    ap.add_argument("--radius", type=float, default=8.0, help="own-arm exclusion radius between seeds (px)")
    ap.add_argument("--width", type=int, default=5, help="mask band width (px)")
    ap.add_argument("--oracle", action="store_true", help="DIAGNOSTIC: GT arms as the pass-1 selection")
    ap.add_argument("--union", action="store_true", help="WIDE = pass-1 candidates + moved pass-2 retraces of non-selected seeds; PLAIN from pass-1 tracer")
    ap.add_argument("--keep-selected", action="store_true", help="WIDE pass 2: keep the pass-1 selected arms, retrace the rest")
    ap.add_argument("--allow-foreign-hydra", action="store_true",
                    help="skip the frozen-train-split check of --hydra (code-path tests only)")
    a = ap.parse_args()
    T0 = time.time(); torch.set_num_threads(a.threads)
    name = a.name or f"{a.tracer.parent.name}_{a.tracer.stem}_{time.strftime('%m%d_%H%M%S')}"
    out = CM / "runs" / name; out.mkdir(parents=True, exist_ok=True)
    hydra_sha, dirs = cache_dirs(a.hydra, a.device, a.allow_foreign_hydra)
    t_cache = time.time() - T0
    tracer, params, meta, _ = mutual.load_checkpoint(str(a.tracer), device=a.device)
    tracer1 = tracer if a.pass1 == "self" else mutual.load_checkpoint(a.pass1, device=a.device)[0]
    R1 = rescore.Rescorer.from_models(pickle.load(open(S1 / "final_arm.pkl", "rb")), pickle.load(open(S1 / "final_pair.pkl", "rb")),
                                      thr=a.thr, dup=a.dup)
    MA = dict(pass2=not a.no_pass2, oracle=a.oracle, tracer1=tracer1, R1=R1, radius=a.radius, width=a.width, sel1={}, keep_selected=a.keep_selected, union=a.union, n_extra=0)
    p_plain = replace(resolve_invalid_seed_threshold(params), **json.loads(a.override))
    p_wide = replace(p_plain, **{**WIDE, **json.loads(a.wide_override)})
    timings = {"cache_s": round(t_cache, 1)}
    t = time.time()
    V, tv = process_split("val", dirs["val"], tracer, p_plain, p_wide, a.batch, a.device, fit_rows=False, MA=MA)
    timings["val"] = tv; timings["val_total_s"] = round(time.time() - t, 1)
    print(f"[val] {timings['val_total_s']}s {tv}", flush=True)
    with threadpool_limits(1):   # sklearn: single-threaded predicts (fits run in parallel processes)
        if a.no_refit:
            arm_m, pair_m = pickle.load(open(S1 / "final_arm.pkl", "rb")), pickle.load(open(S1 / "final_pair.pkl", "rb"))
            ef_m = pickle.load(open(S1 / "endfix_models.pkl", "rb")); info = {"refit": False}
        else:
            t = time.time()
            Tr, tt = process_split("train1000", dirs["train1000"], tracer, p_plain, p_wide, a.batch, a.device, fit_rows=True, MA=MA)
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
    res = dict(name=name, tracer=str(a.tracer.resolve()), tracer_sha256=sha256(a.tracer), hydra=str(a.hydra.resolve()),
               hydra_sha256=hydra_sha, plain_params=asdict(p_plain), wide_params=asdict(p_wide), thr=a.thr, dup=a.dup,
               chain=ev.score_polys(final, tols=TOLS), chain_no_endfix=ev.score_polys(selected, tols=TOLS),
               plain=ev.score_polys(plain, tols=TOLS), fit=info, val_wide_cands=int(sum(len(V[u]["arms"]) for u in V)),
               val_selected=int(sum(len(v) for v in final.values())), timings=timings, grid=grid,
               tracer_metadata_epoch=meta.get("epoch"), total_s=round(time.time() - T0, 1))
    js = lambda d: {u: [np.round(p, 3).tolist() for p in v] for u, v in d.items()}
    json.dump(js(final), open(out / "val_preds.json", "w")); json.dump(js(plain), open(out / "val_preds_plain.json", "w"))
    pickle.dump({u: dict(arms=V[u]["arms"], score=keep[u][0], dup=keep[u][1], keep=keep[u][2]) for u in V}, open(out / "val_cands.pkl", "wb"))
    json.dump(res, open(out / "result.json", "w"), indent=1)
    res["mutual"] = dict(pass2=not a.no_pass2, pass1=a.pass1, radius=a.radius, width=a.width, oracle=a.oracle, keep_selected=a.keep_selected, union=a.union, n_extra=MA["n_extra"])
    if MA["sel1"]:
        res["val_pass1_selected"] = ev.score_polys({u: MA["sel1"][u] for u in V}, tols=(4, 8))
    with open(CM / "results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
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
