#!/usr/bin/env python3
"""Export the frozen arm dataset as the exact 512x512 crops and ground truth the paper scores.

Images: PIL bilinear resize of each dataset image to 512x512 (as HydraPredictor), saved as PNG.
Per crop (labels/<split>.jsonl):
  arms_gt    scoring ground truth: arm polylines scaled to 512, Chaikin x2, resampled every 1 px
             (deepstarnoodles.noodle_tracer_cache.prepared_arms_from_row), base -> tip
  arms_raw   the annotated vertices scaled to 512, base -> tip (for training labels)
  landmarks  mouth / madreporite / butthole points scaled to 512
  ignore     star_ignore polygons scaled to 512 (unannotated neighbouring stars)
The test split goes to a separate folder that hill-climbing must never read.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path("$DSN_REPO")
sys.path.insert(0, str(REPO / "CORE"))
from deepstarnoodles.noodle_tracer_cache import prepared_arms_from_row  # noqa: E402
from deepstarnoodles.dataset import _shape_points  # noqa: E402
from deepstarnoodles.paths import resolve_repo_path  # noqa: E402

SIZE = 512
OUT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train_index.csv", "val": "validation_index.csv", "test": "test_index.csv"}

def scaled(points, sx, sy):
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    p[:, 0] *= sx; p[:, 1] *= sy
    return np.round(p, 3).tolist()

for split, name in SPLITS.items():
    root = OUT / ("test_locked" if split == "test" else "data")
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(REPO / "DATA/noodles_final_20261026/splits" / name)))
    with open(root / f"{split}.jsonl", "w") as out:
        for row in rows:
            sx, sy = SIZE / float(row["width"]), SIZE / float(row["height"])
            png = root / "images" / split / f"{row['uid']}.png"
            if not png.exists():
                img = Image.open(resolve_repo_path(row["image_path"])).convert("RGB")
                img.resize((SIZE, SIZE), Image.Resampling.BILINEAR).save(png)
            shapes = json.loads(resolve_repo_path(row["shapes_path"]).read_text())
            raw, marks = [], {"mouth": [], "madreporite": [], "butthole": []}
            for s in shapes:
                if s.get("outside"):
                    continue
                if s.get("label") == "arm" and s.get("type") == "polyline":
                    pts = _shape_points(s)
                    if len(pts) >= 2:
                        raw.append(scaled(pts, sx, sy))
                elif s.get("label") in marks:
                    marks[s["label"]] += scaled(_shape_points(s), sx, sy)
            ignore = []
            if row.get("ignore_shapes_path"):
                for s in json.loads(resolve_repo_path(row["ignore_shapes_path"]).read_text()):
                    ignore.append(scaled(_shape_points(s), sx, sy))
            gt = [np.round(a, 3).tolist() for a in prepared_arms_from_row(row, SIZE)]
            out.write(json.dumps({"uid": row["uid"], "image": f"images/{split}/{row['uid']}.png",
                                  "orig_size": [int(row["width"]), int(row["height"])],
                                  "split_group_id": row["split_group_id"], "source_family": row["source_family"],
                                  "arms_gt": gt, "arms_raw": raw, "landmarks": marks, "ignore": ignore}) + "\n")
    print(split, len(rows))
