#!/usr/bin/env python3
"""Evaluate a fine-tuned score branch (or H9's own, --h9) through the cached score-branch inputs: val F1, pseudo-video +
all 6 clips with harness/evaluate.py (--ref h9), collapse checks, and harness-format internals for post-processors.

python eval_ckpt.py --label NAME (--h9 | --ckpt runs/X/step01000.pt [--which ema|student]) [--tau 0.31] [--no_eval]
-> results/NAME/{preds_pseudo.json, preds_clips/, metrics.json, collapse.json, val.json, internals/}
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import load_h9, ScoreBranch, nms_keep, polylines, val_f1, basis_t, TAU, NMS  # noqa: E402
HARN = HERE.parent / "harness"
sys.path.insert(0, str(HARN))
from common import available_clips, dump_preds  # noqa: E402
FE = HERE / "feats"
ROOT = Path("$CAMPAIGN")
PY = "$PY"
KEYS = ("f", "ctrl", "anc", "hv", "pt")


def load_branch(dev, ckpt=None, which="ema"):
    net, _ = load_h9("cpu")
    br = ScoreBranch(net.arm)
    if ckpt:
        br.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)[which])
    return br.to(dev).eval()


@torch.no_grad()
def run_set(br, name, dev, tau, bs=16, want_int=False):
    M = {k: np.load(FE / name / f"{k}.npy", mmap_mode="r") for k in KEYS}
    uids = json.loads((FE / name / "uids.json").read_text())
    preds, P, KP, KT, SB, RK, NM = {}, [], [], [], [], [], []
    for b in range(0, len(uids), bs):
        x = {k: torch.from_numpy(np.ascontiguousarray(M[k][b:b + bs])) for k in KEYS}
        x["f"] = x["f"].view(torch.int16).view(torch.bfloat16)
        x = {k: v.to(dev) for k, v in x.items()}
        p = torch.sigmoid(br.logits(*(x[k] for k in KEYS)))
        keep = nms_keep(x["ctrl"], p, tau)
        for u, pl in zip(uids[b:b + bs], polylines(x["ctrl"], keep)):
            preds[u] = pl
        P.append(p.cpu().numpy()); KP.append(keep.cpu().numpy()); KT.append((p >= tau).cpu().numpy())
        if want_int:
            N, K = p.shape
            p32 = torch.einsum("pm,nkmc->nkpc", basis_t(32, dev), x["ctrl"])
            D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
            NM.append(D.min(4).values.mean(2).cpu().numpy())
            RK.append(torch.argsort(torch.argsort(p.masked_fill(p < tau, -1), 1, descending=True), 1).cpu().numpy())
    out = dict(uids=uids, preds=preds, score=np.concatenate(P), keep=np.concatenate(KP), keep_tau=np.concatenate(KT))
    if want_int:
        out["nms_m"] = np.concatenate(NM); out["rank"] = np.concatenate(RK)
    return out


def write_internals(res, name, out_dir):
    """Harness-format internals npz: ctrl/anc/hv/ptype from the cache (frozen geometry), the dense maps copied from
    harness cache/h9 (frozen dense heads => identical), score / keep_tau / keep / rank / nms_m recomputed."""
    hn = HARN / "cache" / "h9" / (f"clips/{name[5:]}_internals.npz" if name.startswith("clip_") else f"{name}_internals.npz")
    z = np.load(hn)
    assert [str(u) for u in z["uid"]] == res["uids"], name
    arr = {k: z[k] for k in z.files if k not in ("score", "keep_tau", "keep", "rank", "supp_by")}
    from diag_predictor_snapshot import nms_keep as nk
    sb = np.full(res["score"].shape, -1, np.int16)
    for i in range(len(sb)):
        kk, s = nk(res["score"][i].astype(np.float64), arr["nms_m"][i].astype(np.float64), TAU_USED, NMS)
        sb[i] = s
    arr.update(score=res["score"].astype(np.float32), keep_tau=res["keep_tau"], keep=res["keep"], rank=res["rank"].astype(np.int16), supp_by=sb)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / (f"clips/{name[5:]}_internals.npz" if name.startswith("clip_") else f"{name}_internals.npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **arr)


def collapse(res_by_clip, ref_by_clip):
    out = {}
    for c, r in res_by_clip.items():
        n = np.array([len(r["preds"][u]) for u in r["uids"]]); nr = np.array([len(ref_by_clip[c][u]) for u in r["uids"]])
        vals, cnt = np.unique(n, return_counts=True)
        s = r["score"].ravel()
        out[c] = dict(arms_mean=round(float(n.mean()), 3), arms_mean_h9=round(float(nr.mean()), 3),
                      d_arms_vs_h9=round(float((n - nr).mean()), 3), frac_fewer_than_h9=round(float((n < nr).mean()), 3),
                      frac_more_than_h9=round(float((n > nr).mean()), 3), frac_at_mode=round(float(cnt.max() / len(n)), 3),
                      frac_same_count_as_prev=round(float((n[1:] == n[:-1]).mean()), 3),
                      frac_same_count_as_prev_h9=round(float((nr[1:] == nr[:-1]).mean()), 3),
                      score_hist=np.histogram(s, bins=[0, .05, .1, .2, .25, .3, .31, .35, .4, .5, .7, 1.0])[0].tolist(),
                      near_tau_per_frame=round(float(((s > TAU_USED - 0.1) & (s < TAU_USED + 0.1)).sum() / len(n)), 3))
    return out


TAU_USED = TAU


def main():
    global TAU_USED
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--ckpt"); ap.add_argument("--which", default="ema")
    ap.add_argument("--h9", action="store_true"); ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--internals", action="store_true")
    a = ap.parse_args()
    TAU_USED = a.tau
    dev = torch.device(a.device); torch.cuda.set_device(dev)
    br = load_branch(dev, None if a.h9 else a.ckpt, a.which)
    out = HERE / "results" / a.label; out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / "data" / "val.jsonl")]
    rv = run_set(br, "val", dev, a.tau)
    v = val_f1([rv["preds"][r["uid"]] for r in rows], rows)
    v["arms_per_crop"] = round(float(np.mean([len(rv["preds"][r["uid"]]) for r in rows])), 3)
    (out / "val.json").write_text(json.dumps(v, indent=1)); print("val", json.dumps(v), flush=True)
    rp = run_set(br, "pseudo", dev, a.tau, want_int=a.internals)
    dump_preds(rp["preds"], out / "preds_pseudo.json")
    if a.internals:
        write_internals(rp, "pseudo", out / "internals")
    res = {}
    for c in available_clips():
        rc = run_set(br, f"clip_{c}", dev, a.tau, want_int=a.internals)
        dump_preds(rc["preds"], out / "preds_clips" / f"{c}.json"); res[c] = rc
        if a.internals:
            write_internals(rc, f"clip_{c}", out / "internals")
    ref = {c: json.load(open(HARN / "cache" / "h9" / "clips" / f"{c}.json")) for c in res}
    col = collapse(res, ref)
    rp_n = np.array([len(rp["preds"][u]) for u in rp["uids"]])
    col["pseudo"] = dict(arms_mean=round(float(rp_n.mean()), 3),
                         score_hist=np.histogram(rp["score"].ravel(), bins=[0, .05, .1, .2, .25, .3, .31, .35, .4, .5, .7, 1.0])[0].tolist())
    (out / "collapse.json").write_text(json.dumps(col, indent=1))
    print("collapse", json.dumps({c: {k: col[c][k] for k in ("arms_mean", "arms_mean_h9", "frac_at_mode", "frac_same_count_as_prev")} for c in res}), flush=True)
    if not a.no_eval:
        cmd = [PY, str(HARN / "evaluate.py"), "--method", a.label, "--preds_pseudo", str(out / "preds_pseudo.json"),
               "--preds_clips", str(out / "preds_clips"), "--ref", "h9", "--out", str(out / "metrics.json"), "--nproc", "12"]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
