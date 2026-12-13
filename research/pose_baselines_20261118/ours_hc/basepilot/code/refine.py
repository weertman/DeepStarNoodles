#!/usr/bin/env python3
"""Write a refined TRAIN label file (val and test are never touched).

    python refine.py --method ring  --out ../labels/train_ring.jsonl
    python refine.py --method hydra --out ../labels/train_hydra.jsonl   (needs ../hydra_train/base_u8.npy)

ring  : per crop, fit a smooth closed base curve r(theta) (robust Fourier fit, order 0/1/2 for <4 / 4-7 / >=8 arms)
        to the human bases around the arm-axis centre; move every base along its own arm (straight inward extension
        along the base tangent, or trimming along the polyline) to where the arm crosses the curve. Keeps each
        animal's mean base radius, removes arm-to-arm scatter along the arm.
hydra : the ring's shape, but its radius offset per crop taken from the published Hydra's base heatmap on the image
        (see hydra_offset in this file); i.e. the per-animal base-ring radius follows an image-based estimate.
Crops whose base cloud is not ring-like (geom.ring_ok: angular gap > 150 deg, minor/major axis < 0.5, odd
fitted shape; edge-on and partial views) keep all human bases (--guard 1, default). Arms whose crossing is not found within +-12 px, and crops with < 4 arms, keep their human base.
arms_gt is regenerated exactly as the export does (Chaikin x2, resample every 1 px, rounded to 3 decimals).
"""
import argparse, json, sys
import numpy as np
from geom import B, crop_geometry, refine_arm, apply_shift, curve_r, ring_ok

sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.dataset import _chaikin_smooth, _resample_polyline  # noqa: E402


def gt_of(raw):
    return np.round(_resample_polyline(_chaikin_smooth(np.asarray(raw, np.float64), iterations=2), spacing=1.0), 3).tolist()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", default="ring"); ap.add_argument("--out", required=True)
    ap.add_argument("--max_move", type=float, default=12.0); ap.add_argument("--offsets", default=""); ap.add_argument("--guard", type=int, default=1)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(B / "data/train.jsonl")]
    offs = json.load(open(a.offsets)) if a.offsets else {}
    stats = dict(crops=0, arms=0, moved=0, kept_few_arms=0, kept_no_cross=0, shifts=[])
    with open(a.out, "w") as f:
        for r in rows:
            r2 = dict(r); stats["crops"] += 1; stats["arms"] += len(r["arms_raw"])
            if len(r["arms_raw"]) < 4:
                stats["kept_few_arms"] += len(r["arms_raw"]); f.write(json.dumps(r2) + "\n"); continue
            g = crop_geometry(r)
            ok, why = ring_ok(g)
            if a.guard and not ok:
                stats["skip_" + why] = stats.get("skip_" + why, 0) + 1; stats["kept_not_ring"] = stats.get("kept_not_ring", 0) + len(r["arms_raw"])
                f.write(json.dumps(r2) + "\n"); continue
            coef = g["coef"].copy()
            if a.method == "hydra":
                coef[0] += offs.get(r["uid"], 0.0)
            raw, gt = [], []
            for arm, gt0 in zip(g["arms"], r["arms_gt"]):
                s = refine_arm(arm, g["c"], coef, max_move=a.max_move)
                if s is None or abs(s) < 0.05:
                    if s is None: stats["kept_no_cross"] += 1
                    raw.append(arm.round(3).tolist()); gt.append(gt0); continue
                new = apply_shift(arm, s); stats["moved"] += 1; stats["shifts"].append(round(s, 3))
                raw.append(np.round(new, 3).tolist()); gt.append(gt_of(new))
            r2["arms_raw"] = raw; r2["arms_gt"] = gt
            f.write(json.dumps(r2) + "\n")
    sh = np.array(stats.pop("shifts"))
    stats.update(abs_shift_pct_50_75_90_95_99=np.percentile(np.abs(sh), [50, 75, 90, 95, 99]).round(2).tolist(),
                 mean_shift=round(float(sh.mean()), 3), frac_inward=round(float((sh < 0).mean()), 3))
    print(json.dumps(stats))
    json.dump(stats, open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
