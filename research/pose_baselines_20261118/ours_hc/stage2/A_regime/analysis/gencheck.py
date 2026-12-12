"""plain-decode P/R/F1 of the published tracer on a generation's crops (GT = the npz arms). usage: gencheck.py GEN_DIR [N]"""
import sys, json, numpy as np, torch
from pathlib import Path
import importlib.util
spec = importlib.util.spec_from_file_location("er", str(Path(__file__).resolve().parent.parent / "eval_regime.py"))
er = importlib.util.module_from_spec(spec); sys_argv = sys.argv; sys.argv = sys.argv[:1]; spec.loader.exec_module(er); sys.argv = sys_argv
from deepstarnoodles.noodle_tracer_cache import unpack_polylines
gen = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
tracer_path = sys.argv[3] if len(sys.argv) > 3 else "$DSN_REPO/MODELS/tracer.pt"
m = json.load(open(gen / "manifest.json")); recs = sorted(m["records"], key=lambda r: r["row_index"])[:N]
root = gen.parent.parent if gen.parent.name in ("generations", "pilots") else gen
files = [gen.parent.parent / r["cache_file"] for r in recs]
tr, params, _, _ = er.load_noodle_tracer_checkpoint(tracer_path, device="cuda")
p = er.resolve_invalid_seed_threshold(params)
tot = np.zeros((len(er.TOLS), 3))
for i in range(0, len(files), 16):
    zs = [np.load(f) for f in files[i:i + 16]]
    raw = torch.stack([torch.from_numpy(z["raw"].astype(np.float32)) for z in zs]).cuda()
    x = torch.stack([torch.from_numpy(z["image"]).permute(2, 0, 1).float().div(255) for z in zs]).cuda()
    with torch.no_grad(): A = er.trace_arms_noodle_batch(raw, x, tr, p)
    for z, arms in zip(zs, A):
        G = [np.asarray(a, float) for a in unpack_polylines(z["arm_points"], z["arm_offsets"]) if len(a) >= 2]
        ps = [np.asarray(a["polyline"], float) for a in arms]
        tot += er.ev.match_counts(er.ev.cost(ps, G), er.TOLS)
print(gen.name, N, er.ev.short(er.ev.summarize(tot)))
