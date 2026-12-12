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

HERE = Path(__file__).resolve().parent.parent   # A_regime copy: stage2 dir (s1fit, runs, results.jsonl)
AREG = Path(__file__).resolve().parent
B = Path("$CAMPAIGN")
OURS = B / "ours_hc"
for p in (B / "core_snapshot", OURS, HERE):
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


FIT_GEN = {}   # A_regime: uid -> (npz path); when set, the train1000 fitting split reads refreshed-generation crops


def load_fit_gen(gen_dir, max_n=None):
    """uids of train_sub1000 (or all train if gen_dir ends with :all) -> npz of a refreshed generation + its GT arms."""
    from deepstarnoodles.noodle_tracer_cache import unpack_polylines
    gen_dir, _, which = str(gen_dir).partition(":")
    m = json.load(open(Path(gen_dir) / "manifest.json"))
    want = {r["uid"] for r in hc.rows("train1000")}
    out = {}
    for r in m["records"]:
        u = Path(r["shapes_path"]).stem
        if which == "all" or u in want:
            out[f"{u}__d{r.get('draw', 0)}"] = Path(gen_dir).parent.parent / r["cache_file"]
    return out


def fit_gt(u):
    from deepstarnoodles.noodle_tracer_cache import unpack_polylines
    z = np.load(FIT_GEN[u], allow_pickle=False)
    return [np.asarray(a, float) for a in unpack_polylines(z["arm_points"], z["arm_offsets"]) if len(a) >= 2]


def iter_batches(cache_dir, uids, batch):
    if cache_dir == "FITGEN":
        return iter_gen_batches(uids, batch)
    return _iter_cache_batches(cache_dir, uids, batch)


def iter_gen_batches(uids, batch):
    q = queue.Queue(maxsize=3)
    def work():
        for i in range(0, len(uids), batch):
            b = uids[i:i + batch]; d = [np.load(FIT_GEN[u]) for u in b]
            q.put((b, torch.stack([torch.from_numpy(e["raw"].astype(np.float32)) for e in d]),
                   torch.stack([torch.from_numpy(e["image"]).permute(2, 0, 1).float().div(255.0).half() for e in d])))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None: yield item


def _iter_cache_batches(cache_dir, uids, batch):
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


# ------------------------------------------------------------------------------------------------ A_regime: ensembles
ENS = dict(members=[], tta=[], tip_r=2.0, agree=6.0, how="mean")   # members: extra tracers; tta: flip names


def _flip(raw, x, kind):
    """flip maps+image; direction channels (2=dx, 3=dy) change sign along the flipped axis."""
    raw = raw.clone(); x = x.clone()
    if "x" in kind: raw = raw.flip(-1); x = x.flip(-1); raw[:, 2] = -raw[:, 2]
    if "y" in kind: raw = raw.flip(-2); x = x.flip(-2); raw[:, 3] = -raw[:, 3]
    return raw, x


def _unflip(arms, kind, W=512, H=512):
    for a in arms:
        p = np.asarray(a["polyline"], np.float32).copy()
        if "x" in kind: p[:, 0] = W - 1 - p[:, 0]
        if "y" in kind: p[:, 1] = H - 1 - p[:, 1]
        a["polyline"] = p
    return arms


def _resample_n(p, n):
    p = np.asarray(p, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if L[-1] < 1e-6: return np.repeat(p[:1], n, 0)
    t = np.linspace(0, L[-1], n)
    return np.stack([np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])], 1)


def _merge(primary, variants):
    """average each primary arm with the variant arms grown from the same seed (tip within tip_r px) whose mean
    point distance to it is < agree px; base->tip point-wise after arc-length resampling to the primary's count."""
    out = []
    for a in primary:
        p = np.asarray(a["polyline"], float)
        if len(p) < 2: out.append(a); continue
        n = len(p); P = [p]
        for V in variants:
            if not V: continue
            tips = np.array([np.asarray(v["polyline"])[-1] for v in V]); d = np.linalg.norm(tips - p[-1], axis=1)
            k = int(d.argmin())
            if d[k] > ENS["tip_r"]: continue
            q = _resample_n(V[k]["polyline"], n); pr = _resample_n(p, n)
            if np.linalg.norm(q - pr, axis=1).mean() < ENS["agree"]: P.append(q)
        if len(P) > 1:
            pr = [_resample_n(P[0], n)] + P[1:]
            m = np.median(pr, axis=0) if ENS["how"] == "median" else np.mean(pr, axis=0)
            a = dict(a); a["polyline"] = m.astype(np.float32); a["ens_n"] = len(P)
        out.append(a)
    return out


def ens_trace(rd, xd, tracer, params):
    base = f32(trace_arms_noodle_batch(rd, xd, tracer, params))
    if not ENS["members"] and not ENS["tta"]: return base
    var = []   # list over variants of per-image arm lists
    for t in [tracer] + ENS["members"]:
        for kind in (["id"] if t is not tracer else []) + ENS["tta"]:
            if kind == "id": var.append(f32(trace_arms_noodle_batch(rd, xd, t, params))); continue
            r2, x2 = _flip(rd, xd, kind)
            var.append([_unflip(A, kind, rd.shape[-1], rd.shape[-2]) for A in f32(trace_arms_noodle_batch(r2, x2, t, params))])
    return [_merge(base[k], [v[k] for v in var]) for k in range(len(base))]


# ------------------------------------------------------------------------------------------------ (b) trace + features
def process_split(split, cache_dir, tracer, p_plain, p_wide, batch, device, fit_rows):
    if cache_dir == "FITGEN":
        uids = sorted(FIT_GEN); G = {u: fit_gt(u) for u in uids}
    else:
        rows = {r["uid"]: r for r in hc.rows(split)}; uids = list(rows)
        G = {u: [np.asarray(g, float) for g in r["arms_gt"]] for u, r in rows.items()}
    rec = {}; t_trace = t_cpu = 0.0
    for b, raw, x in iter_batches(cache_dir, uids, batch):
        t0 = time.time()
        rd, xd = raw.to(device), x.to(device).float()
        with torch.no_grad():
            plain = ens_trace(rd, xd, tracer, p_plain)
            wide = ens_trace(rd, xd, tracer, p_wide)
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
    ap.add_argument("--allow-foreign-hydra", action="store_true",
                    help="skip the frozen-train-split check of --hydra (code-path tests only)")
    ap.add_argument("--fit-gen", help="A_regime: fit the stage-1 parts on this refreshed generation dir (train_sub1000 "
                    "crops; append :all for all 4,062 train crops) instead of cache_train1000")
    ap.add_argument("--fit-both", action="store_true", help="A_regime: fit on cache_train1000 AND --fit-gen pooled")
    ap.add_argument("--ens-members", default="", help="A_regime: extra tracer checkpoints whose walks (same seeds) are averaged in")
    ap.add_argument("--tta", default="", help="A_regime: flips to average in, e.g. x,y,xy")
    ap.add_argument("--ens-agree", type=float, default=6.0); ap.add_argument("--ens-how", default="mean")
    a = ap.parse_args()
    if a.ens_members:
        ENS["members"] = [load_noodle_tracer_checkpoint(m, device=a.device)[0] for m in a.ens_members.split(",")]
    ENS["tta"] = [k for k in a.tta.split(",") if k]; ENS["agree"] = a.ens_agree; ENS["how"] = a.ens_how
    if a.fit_gen: FIT_GEN.update(load_fit_gen(a.fit_gen)); print(f"[fit-gen] {len(FIT_GEN)} crops from {a.fit_gen}", flush=True)
    T0 = time.time(); torch.set_num_threads(a.threads)
    name = a.name or f"{a.tracer.parent.name}_{a.tracer.stem}_{time.strftime('%m%d_%H%M%S')}"
    out = AREG / "runs" / name; out.mkdir(parents=True, exist_ok=True)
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
            if a.fit_gen:
                Tr, tt = process_split("train1000", "FITGEN", tracer, p_plain, p_wide, a.batch, a.device, fit_rows=True)
                if a.fit_both:
                    Tr0, _ = process_split("train1000", dirs["train1000"], tracer, p_plain, p_wide, a.batch, a.device, fit_rows=True)
                    Tr.update(Tr0)
            else:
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
    res = dict(name=name, tracer=str(a.tracer.resolve()), tracer_sha256=sha256(a.tracer), hydra=str(a.hydra.resolve()),
               hydra_sha256=hydra_sha, plain_params=asdict(p_plain), wide_params=asdict(p_wide), thr=a.thr, dup=a.dup,
               chain=ev.score_polys(final, tols=TOLS), chain_no_endfix=ev.score_polys(selected, tols=TOLS),
               plain=ev.score_polys(plain, tols=TOLS), fit=info, fit_gen=a.fit_gen, fit_both=a.fit_both, ens_members=a.ens_members, tta=a.tta, ens_agree=a.ens_agree, ens_how=a.ens_how, val_wide_cands=int(sum(len(V[u]["arms"]) for u in V)),
               val_selected=int(sum(len(v) for v in final.values())), timings=timings, grid=grid,
               tracer_metadata_epoch=meta.get("epoch"), total_s=round(time.time() - T0, 1))
    js = lambda d: {u: [np.round(p, 3).tolist() for p in v] for u, v in d.items()}
    json.dump(js(final), open(out / "val_preds.json", "w")); json.dump(js(plain), open(out / "val_preds_plain.json", "w"))
    pickle.dump({u: dict(arms=V[u]["arms"], score=keep[u][0], dup=keep[u][1], keep=keep[u][2]) for u in V}, open(out / "val_cands.pkl", "wb"))
    json.dump(res, open(out / "result.json", "w"), indent=1)
    with open(AREG / "results.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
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
