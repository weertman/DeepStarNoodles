#!/usr/bin/env python3
"""Deployable checkpoint: H9's full state dict with the fine-tuned score branch written in, a harness-style
model/ folder (config.json + predictor.py wrapping fused/ssl/code/predictor.py, unchanged), and an end-to-end check
through the real Predictor (CUDA graphs on, as best/config.json) on the 478 val crops.

python export.py --ckpt runs/X/stepN.pt --tau T [--which ema]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import load_h9, ScoreBranch, merged_state, val_f1, H9_CKPT  # noqa: E402
ROOT = Path("$CAMPAIGN")
WRAP = '''"""selftrain_tc fine-tuned H9 (score branch only) in the harness Predictor interface; thin wrapper around
ours_hc/fused/ssl/code/predictor.py (unchanged), same config keys as fused/ssl/best/config.json."""
import importlib.util
_p = "$CAMPAIGN/ours_hc/fused/ssl/code/predictor.py"
_spec = importlib.util.spec_from_file_location("ssl_fused_predictor", _p)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
Predictor = _mod.Predictor
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tau", type=float, required=True); ap.add_argument("--which", default="ema")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.cuda.set_device(torch.device(a.device))
    net, sd = load_h9("cpu")
    br = ScoreBranch(net.arm); br.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)[a.which])
    md = HERE / "model"; md.mkdir(exist_ok=True)
    out = md / "h9_selftrain_tc.pt"
    torch.save({"model": merged_state(sd, br), "epoch": sd.get("epoch"), "args": sd["args"],
                "selftrain_tc": dict(source=str(a.ckpt), which=a.which, parent=str(H9_CKPT), tau=a.tau)}, out)
    cfg = json.loads((H9_CKPT.parent / "config.json").read_text()); cfg.update(ckpt=str(out), tau=a.tau)
    (md / "config.json").write_text(json.dumps(cfg, indent=1)); (md / "predictor.py").write_text(WRAP)
    # end-to-end on val with the real Predictor
    import importlib.util
    spec = importlib.util.spec_from_file_location("sel_pred", md / "predictor.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    P = mod.Predictor(a.device, **cfg)
    rows = [json.loads(l) for l in open(ROOT / "data" / "val.jsonl")]
    preds = []
    for b in range(0, len(rows), 4):
        ims = [np.asarray(Image.open(ROOT / "data" / r["image"]).convert("RGB")) for r in rows[b:b + 4]]
        preds += P.predict(ims)
    v = val_f1(preds, rows)
    cached = json.loads((HERE / "results" / "chosen_val_cached.json").read_text()) if (HERE / "results" / "chosen_val_cached.json").exists() else None
    res = dict(end_to_end_val=v, arms_per_crop=float(np.mean([len(p) for p in preds])), cached_path_val=cached, config=cfg)
    (md / "export_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str)[:600])


if __name__ == "__main__":
    main()
