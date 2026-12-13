#!/usr/bin/env python3
"""Run the byte_hyst post-processor (imported read-only from ../cand_byte_hyst/cand.py) on top of a model's internals:
either H9's harness cache (--base h9) or this candidate's fine-tuned internals (--internals results/X/internals).
Mirrors harness/api.py unit construction and run_postproc.py; outputs stay in this folder.

python run_byte.py --name NAME (--base h9 | --internals DIR) [--kw '{...}'] [--ref h9]
"""
import argparse, importlib.util, json, os, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
HARN = HERE.parent / "harness"
sys.path.insert(0, str(HARN))
import api  # noqa: E402
from common import dump_preds, available_clips, clip_frames, clip_cfg, load_arms, CACHE  # noqa: E402
PY = "$PY"
_FN = None; _KW = None


def _init(kw):
    global _FN, _KW
    s = importlib.util.spec_from_file_location("byte_cand", HERE.parent / "cand_byte_hyst" / "cand.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    _FN, _KW = m.process, kw


def _run(job):
    name, ctx, frames = job
    out = _FN(frames, ctx, **_KW)
    return name, {f["uid"]: (o if not isinstance(o, dict) else {k: v for k, v in o.items() if not k.startswith("_")}) for f, o in zip(frames, out)}


def units(int_dir):
    """api.iter_units with internals read from int_dir (same files / keys as harness cache/<m>/)."""
    ints = api._internals(int_dir / "pseudo_internals.npz")
    pdir = HARN / "pseudo"
    rows = [json.loads(l) for l in open(pdir / "labels.jsonl")]
    seqs = {}
    for r in rows:
        seqs.setdefault(r["seq"], []).append(dict(uid=r["uid"], t=r["t"], time_s=r["time_s"], image=str(pdir / r["image"]), crop=r["crop"], _rg=r["regime"]))
    for s in sorted(seqs):
        fr = sorted(seqs[s], key=lambda f: f["t"]); dt = api.PSEUDO_DT[fr[0]["_rg"]]
        for f in fr:
            f.pop("_rg")
        yield "pseudo", s, dict(kind="pseudo", name=s, dt=dt, base="mine", n_frames=len(fr)), _att(fr, ints)
    for c in available_clips():
        ic = api._internals(int_dir / "clips" / f"{c}_internals.npz")
        fr = [dict(uid=f["uid"], t=k, time_s=f["time_s"], image=f["image_abs"], crop=f["crop"]) for k, f in enumerate(clip_frames(c))]
        yield "clip", c, dict(kind="clip", name=c, dt=clip_cfg(c)["dt"], base="mine", n_frames=len(fr)), _att(fr, ic)


def _att(frames, ints):
    idx, arr = ints
    for f in frames:
        k = idx[f["uid"]]
        for key, v in arr.items():
            f[key] = v[k]
        f["polys"] = [np.einsum("pm,mc->pc", api.basis(100), f["ctrl"][j].astype(np.float64)) for j in np.nonzero(f["keep"])[0]]
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--base"); ap.add_argument("--internals")
    ap.add_argument("--kw", default="{}"); ap.add_argument("--ref", default="h9"); ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    kw = json.loads(a.kw)
    int_dir = CACHE / "h9" if a.base == "h9" else Path(a.internals)
    if a.base == "h9":
        int_dir = None
    out = HERE / "results" / a.name; out.mkdir(parents=True, exist_ok=True)
    if int_dir is None:
        U = [("pseudo", n, c, f) for n, c, f in api.iter_units("h9", ("pseudo",), True)] + [("clip", n, c, f) for n, c, f in api.iter_units("h9", ("clips",), True)]
    else:
        U = list(units(int_dir))
    with Pool(a.nproc, initializer=_init, initargs=(kw,)) as pool:
        res = pool.map(_run, [(n, c, f) for _, n, c, f in U], chunksize=1)
    pp = {}
    for (kind, n, _, _), (_, p) in zip(U, res):
        if kind == "pseudo":
            pp.update(p)
        else:
            dump_preds(p, out / "preds_clips" / f"{n}.json")
    dump_preds(pp, out / "preds_pseudo.json")
    (out / "run.json").write_text(json.dumps(dict(vars(a), byte_hyst="../cand_byte_hyst/cand.py (read-only import)"), indent=1))
    subprocess.run([PY, str(HARN / "evaluate.py"), "--method", a.name, "--preds_pseudo", str(out / "preds_pseudo.json"),
                    "--preds_clips", str(out / "preds_clips"), "--ref", a.ref, "--out", str(out / "metrics.json"), "--nproc", "12"], check=True)


if __name__ == "__main__":
    main()
