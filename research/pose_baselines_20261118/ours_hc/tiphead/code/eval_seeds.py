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

CODE = Path(__file__).resolve().parent   # tiphead/code (copied s1fit lives here)
HERE = CODE.parent                        # tiphead: runs_arm/, results.jsonl
S2DIR = CODE
B = Path("$CAMPAIGN")
OURS = B / "ours_hc"
for p in (B / "core_snapshot", OURS, S2DIR):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import hc  # noqa: E402  (rows / split files only)
from deepstarnoodles.noodle_tracer import (load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold,  # noqa: E402
                                           trace_arms_noodle_batch)
import deepstarnoodles.noodle_tracer as _NT  # noqa: E402

# ---- tiphead: external tip seeds. select_trace_seeds is called once per image (tip path only), in batch order;
# SEEDQ holds that batch's seed arrays (n,3) for the current trace call; mode replace|union.
_ORIG_SELECT = _NT.select_trace_seeds
SEEDQ, SEEDCFG = [], {}


def _select_with_external(peaks, **kw):
    if not SEEDQ: return _ORIG_SELECT(peaks, **kw)
    ext = SEEDQ.pop(0)
    if SEEDCFG["mode"] == "replace":
        P = ext
    else:   # union: published peaks first, then external seeds farther than union_r from every published peak
        pub = np.asarray(peaks, np.float32).reshape(-1, 3)
        if len(pub) and len(ext):
            d = np.sqrt(((ext[:, None, :2] - pub[None, :, :2]) ** 2).sum(2)).min(1)
            ext = ext[d > SEEDCFG["union_r"]]
        P = np.concatenate([pub, ext]) if len(ext) else pub
    return _ORIG_SELECT(np.asarray(P, np.float32).reshape(-1, 3), **kw)


_NT.select_trace_seeds = _select_with_external
SEEDS = {}   # split -> {uid: (n,3) x, y, score}
TIPLOG = {}  # split -> dict(index={uid: i}, logits=f16 [N,512,512]); val_dir


def trace_with_seeds(split, b, rd, xd, tracer, p, which):
    if split in SEEDS:
        thr = SEEDCFG["thr_" + which]
        SEEDQ[:] = [SEEDS[split][u][SEEDS[split][u][:, 2] >= thr].astype(np.float32) for u in b]
    out = trace_arms_noodle_batch(rd, xd, tracer, p)
    assert not SEEDQ or split not in SEEDS, "seed queue not consumed"
    SEEDQ.clear()
    return out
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
            if TIPLOG:   # tiphead: replace the tip channel (9) by a head's 512-px tip logits
                sp = "val" if cache_dir == TIPLOG["val_dir"] else "train1000"
                ix = TIPLOG[sp]["index"]
                raw[:, 9] = torch.from_numpy(TIPLOG[sp]["logits"][[ix[u] for u in b]].astype(np.float32))
            if AFFINE is not None:
                raw[:, :10] = AFFINE[2] + (raw[:, :10] - AFFINE[0]) * AFFINE[1]
            q.put((b, raw, torch.stack([e["x"] for e in d])))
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
def process_split(split, cache_dir, tracer, p_plain, p_wide, batch, device, fit_rows):
    rows = {r["uid"]: r for r in hc.rows(split)}; uids = list(rows)
    G = {u: [np.asarray(g, float) for g in r["arms_gt"]] for u, r in rows.items()}
    rec = {}; t_trace = t_cpu = 0.0
    for b, raw, x in iter_batches(cache_dir, uids, batch):
        t0 = time.time()
        rd, xd = raw.to(device), x.to(device).float()
        with torch.no_grad():
            plain = f32(trace_with_seeds(split, b, rd, xd, tracer, p_plain, "plain"))
            wide = f32(trace_with_seeds(split, b, rd, xd, tracer, p_wide, "wide"))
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
    ap.add_argument("--cache-val"); ap.add_argument("--cache-train1000"); ap.add_argument("--cache-tag", default="explicit")
    ap.add_argument("--seeds", help="tiphead: dir with val.pkl / train1000.pkl {uid: (n,3) x,y,score} tip seeds")
    ap.add_argument("--seed-mode", default="replace", choices=["replace", "union"])
    ap.add_argument("--seed-thr-plain", type=float, default=0.2); ap.add_argument("--seed-thr-wide", type=float, default=0.1)
    ap.add_argument("--union-r", type=float, default=4.0)
    ap.add_argument("--tip-logits", help="tiphead: dir with val.npz / train1000.npz (uids, logits f16 [N,512,512]) replacing channel 9")
    ap.add_argument("--raw-affine", help="D_hydra: affine_stats.py json applied to geometry logits of both splits")
    ap.add_argument("--fit-rows", help="D_hydra: rows.jsonl of a train fit set (e.g. gen_to_fitset.py of a refreshed "
                    "generation); replaces train1000's rows, with --cache-train1000 its cache")
    a = ap.parse_args()
    T0 = time.time(); torch.set_num_threads(a.threads)
    if a.seeds:
        for sp in ("val", "train1000"): SEEDS[sp] = pickle.load(open(Path(a.seeds) / f"{sp}.pkl", "rb"))
        SEEDCFG.update(mode=a.seed_mode, thr_plain=a.seed_thr_plain, thr_wide=a.seed_thr_wide, union_r=a.union_r)
    name = a.name or f"{a.tracer.parent.name}_{a.tracer.stem}_{time.strftime('%m%d_%H%M%S')}"
    if a.tip_logits:
        for sp in ("val", "train1000"):
            z = np.load(Path(a.tip_logits) / f"{sp}.npz")
            TIPLOG[sp] = dict(index={u: i for i, u in enumerate(z["uids"])}, logits=z["logits"])
    out = HERE / "runs_arm" / name; out.mkdir(parents=True, exist_ok=True)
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
    if TIPLOG: TIPLOG["val_dir"] = dirs["val"]; hydra_sha = hydra_sha + "+tip:" + str(a.tip_logits)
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
    res = dict(tip_logits=a.tip_logits, seeds=a.seeds, seed_cfg=dict(SEEDCFG), raw_affine=a.raw_affine, fit_rows=a.fit_rows, cache_dirs={k: str(v) for k, v in dirs.items()}, name=name, tracer=str(a.tracer.resolve()), tracer_sha256=sha256(a.tracer), hydra=str(a.hydra.resolve()),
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
