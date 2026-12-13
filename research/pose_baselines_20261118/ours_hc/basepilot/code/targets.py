#!/usr/bin/env python3
"""Precompute Hydra's dense targets (unaugmented) for the train split with Hydra's own rasterizer.

Shapes are rebuilt from data/train.jsonl (arms_raw base->tip polylines + landmarks) in 512-px crop coordinates and
rasterized by deepstarnoodles.dataset.rasterize_targets with the published Hydra's settings (support width 8,
centreline radius 1.5, base sigma 1.5, tip sigma 2, point sigma 4). The GPU augmenter warps these maps per batch.

Stored as uint8 (N,10,512,512): support*255, centreline*255, (dx+1)*127.5, (dy+1)*127.5, progress*255, five heatmaps
*255; arm instance int8 (N,512,512) (0 bg, k = arm k, -1 overlap).

    taskset -c 48-63 python targets.py --split train
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot"))
import os
OUT = Path(os.environ.get("BP_CACHE", str(Path(__file__).resolve().parents[1] / "cache_control")))
LABELS = os.environ.get("BP_LABELS", "")   # refined train jsonl: its arms_raw replace the arm polylines of the exact shapes
ROOT = Path("$DSN_REPO")
import csv
SHAPES = {}
for _split in ("train_index.csv", "validation_index.csv"):
    for _r in csv.DictReader(open(ROOT / "DATA/noodles_final_20261026/splits" / _split)):
        SHAPES[_r["uid"]] = str(ROOT / _r["shapes_path"])


def shapes_of(r):
    sh = [{"label": "arm", "type": "polyline", "points": [float(v) for p in arm for v in p]} for arm in r["arms_raw"]]
    for name, pts in r.get("landmarks", {}).items():
        if pts:
            sh.append({"label": name, "type": "points", "points": [float(v) for p in pts for v in p]})
    return sh


def shapes_exact(r):
    """The split's own shapes JSON (what HydraDenseDataset reads); falls back to the jsonl arms if missing."""
    p = SHAPES.get(r["uid"])
    if p is None:
        return shapes_of(r)
    sh = json.loads(Path(p).read_text())
    W, H = r["orig_size"]
    if (W, H) != (512, 512):
        from deepstarnoodles.dataset import _scale_shapes
        sh = _scale_shapes(sh, 512 / W, 512 / H)
    sh = [s for s in sh if s.get("label") != "star_ignore"]
    if LABELS:   # basepilot: swap in the refined arm polylines (same order as the export: non-outside arm polylines)
        arms = [s for s in sh if s.get("label") == "arm" and s.get("type") == "polyline" and not s.get("outside")]
        assert len(arms) == len(r["arms_raw"]), r["uid"]
        for s, a in zip(arms, r["arms_raw"]):
            s["points"] = [float(v) for p in a for v in p]
    return sh


def work(r):
    from deepstarnoodles.dataset import rasterize_targets
    t, inst = rasterize_targets((512, 512), shapes_exact(r), support_arm_width=8.0, centerline_radius=1.5, arm_base_sigma=1.5,
                                arm_tip_sigma=2.0, point_sigma=4.0, return_arm_instance=True)
    t = t.numpy()
    u = np.empty((10, 512, 512), np.uint8)
    u[0] = np.round(t[0] * 255); u[1] = np.round(t[1] * 255)
    u[2] = np.round((t[2] + 1) * 127.5); u[3] = np.round((t[3] + 1) * 127.5)
    u[4:] = np.round(np.clip(t[4:], 0, 1) * 255)
    return u, inst.numpy().astype(np.int8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train"); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(LABELS if (LABELS and a.split == "train") else B / "data" / f"{a.split}.jsonl")]
    assert not (LABELS and a.split != "train"), "refined labels are train-only"
    OUT.mkdir(exist_ok=True)
    # check the shape format on one row: points flat list is what _shape_points expects
    from deepstarnoodles.dataset import _shape_points
    assert _shape_points(shapes_of(rows[0])[0]).shape[1] == 2
    dense = np.lib.format.open_memmap(OUT / f"{a.split}_dense_u8.npy", mode="w+", dtype=np.uint8, shape=(len(rows), 10, 512, 512))
    inst = np.lib.format.open_memmap(OUT / f"{a.split}_inst_i8.npy", mode="w+", dtype=np.int8, shape=(len(rows), 512, 512))
    t0 = time.time()
    with Pool(a.procs) as p:
        for i, (u, k) in enumerate(p.imap(work, rows, chunksize=8)):
            dense[i] = u; inst[i] = k
            if i % 500 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)
    dense.flush(); inst.flush()
    print("done", len(rows), f"{time.time() - t0:.0f}s")
