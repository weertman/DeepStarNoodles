#!/usr/bin/env python3
"""Convert the campaign's arm annotations into an Ultralytics pose dataset.

Each annotated arm becomes one object of class 0 ("arm"): a box around the arm (padded) and K keypoints
evenly spaced by arc length from base to tip, all visible.

    python convert.py --data /workspace/pb/data --out /workspace/pb/methods/yolo_pose/datasets/k12 --k 12 \
        [--pad 6] [--min-side 12] [--grey-ignore] [--transpose] [--src gt|raw] [--box-from 0.4]

--grey-ignore fills the `ignore` polygons (neighbouring, unannotated stars) with grey 114 in TRAIN images only.
--transpose adds an x<->y transposed copy of every train image, so that with flipud+fliplr the
            training set covers all 8 rotations/reflections of the square with exact (tight) boxes.
--rotate-copy adds, per train image (and per transposed copy), one copy rotated about the centre by a random angle
            in [15, 75] deg (seeded per uid; corners filled grey 114). Arms are rotated and cut at the frame edge
            (the inside run containing the base, else the longest inside run); boxes are recomputed from the rotated
            arm, so they stay tight (Ultralytics' own `degrees` rotates box corners and loosens boxes).
Val images are copied unchanged (used only for Ultralytics' own validation during training).
"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

S = 512.0


def resample(poly, k):
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(p) == 1:
        return np.repeat(p, k, 0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.repeat(p[:1], k, 0)
    t = np.linspace(0, s[-1], k)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def label_lines(arms, k, pad, min_side, box_from=0.0):
    lines = []
    for arm in arms:
        kp = np.clip(resample(arm, k), 0, S - 1e-3)
        dense = np.clip(resample(arm, max(k, 64)), 0, S)
        if box_from > 0:  # box around the distal part only (arc-length fraction box_from..1): less overlap between arms of one disc
            dense = dense[int(round(box_from * (len(dense) - 1))):]
        x0, y0 = dense.min(0) - pad
        x1, y1 = dense.max(0) + pad
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = max(x1 - x0, min_side), max(y1 - y0, min_side)
        x0, x1 = max(cx - w / 2, 0), min(cx + w / 2, S)
        y0, y1 = max(cy - h / 2, 0), min(cy + h / 2, S)
        cx, cy, w, h = (x0 + x1) / 2 / S, (y0 + y1) / 2 / S, (x1 - x0) / S, (y1 - y0) / S
        vals = [0, cx, cy, w, h]
        for x, y in kp:
            vals += [x / S, y / S, 2]
        lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals))
    return lines


def rotate_arms(arms, ang_deg):
    """Rotate arms (image coords) about the crop centre by ang_deg (PIL's counter-clockwise convention on screen)
    and cut each at the frame edge."""
    t = np.deg2rad(ang_deg); c, s_ = np.cos(t), np.sin(t); ctr = S / 2
    out = []
    for arm in arms:
        n = max(int(np.sum(np.linalg.norm(np.diff(arm, axis=0), axis=1))), 2)
        d = resample(arm, n) - ctr
        # PIL rotate(angle) turns the image counter-clockwise on screen; with y pointing down that maps
        # (x, y) -> (x cos + y sin, -x sin + y cos) relative to the centre
        r = np.stack([d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c], 1) + ctr
        ins = np.all((r >= 0) & (r <= S - 1e-3), 1)
        if not ins.any():
            continue
        runs, i = [], 0
        while i < len(ins):
            if ins[i]:
                j = i
                while j + 1 < len(ins) and ins[j + 1]:
                    j += 1
                runs.append((i, j)); i = j + 1
            else:
                i += 1
        a0, a1 = runs[0] if runs[0][0] == 0 else max(runs, key=lambda x: x[1] - x[0])
        seg = r[a0:a1 + 1]
        if len(seg) >= 2 and np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)) >= 4:
            out.append(seg)
    return out


def save(im, link, d, name):
    if link is not None:
        if not (d / name).exists():
            (d / name).symlink_to(link / name)
    else:
        im.save(d / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=12); ap.add_argument("--pad", type=float, default=6.0)
    ap.add_argument("--min-side", type=float, default=12.0)
    ap.add_argument("--grey-ignore", action="store_true"); ap.add_argument("--transpose", action="store_true")
    ap.add_argument("--src", default="gt", choices=["gt", "raw"])
    ap.add_argument("--box-from", type=float, default=0.0, help="box covers the arm from this arc-length fraction to the tip")
    ap.add_argument("--rotate-copy", action="store_true")
    ap.add_argument("--link-images", default=None, help="existing converted dataset whose images to symlink (same grey/transpose flags)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    key = "arms_gt" if a.src == "gt" else "arms_raw"
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for line in open(data / f"{split}.jsonl"):
            r = json.loads(line)
            link = Path(a.link_images).resolve() / "images" / split if a.link_images else None
            im = None if link else Image.open(data / r["image"]).convert("RGB")
            if im is not None and split == "train" and a.grey_ignore and r["ignore"]:
                d = ImageDraw.Draw(im)
                for poly in r["ignore"]:
                    if len(poly) >= 3:
                        d.polygon([tuple(map(float, p)) for p in poly], fill=(114, 114, 114))
            arms = [np.asarray(x, float).reshape(-1, 2) for x in r[key]]
            save(im, link, out / "images" / split, f"{r['uid']}.png")
            (out / "labels" / split / f"{r['uid']}.txt").write_text("\n".join(label_lines(arms, a.k, a.pad, a.min_side, a.box_from)) + "\n")
            n += 1
            if split == "train" and a.transpose:
                save(im.transpose(Image.Transpose.TRANSPOSE) if im is not None else None, link, out / "images" / split, f"{r['uid']}_T.png")
                tarms = [x[:, ::-1] for x in arms]
                (out / "labels" / split / f"{r['uid']}_T.txt").write_text("\n".join(label_lines(tarms, a.k, a.pad, a.min_side, a.box_from)) + "\n")
                n += 1
            if split == "train" and a.rotate_copy:
                rng = np.random.default_rng(int.from_bytes(r["uid"].encode()[-8:].ljust(8, b"0"), "little") % (2**32))
                variants = [("", im, arms)]
                if a.transpose:
                    variants.append(("_T", im.transpose(Image.Transpose.TRANSPOSE) if im is not None else None, [x[:, ::-1] for x in arms]))
                for suf, vim, varms in variants:
                    ang = float(rng.uniform(15, 75))
                    rim = vim.rotate(ang, resample=Image.BILINEAR, fillcolor=(114, 114, 114)) if vim is not None else None
                    rarms = rotate_arms(varms, ang)
                    save(rim, link, out / "images" / split, f"{r['uid']}{suf}_R.png")
                    (out / "labels" / split / f"{r['uid']}{suf}_R.txt").write_text("\n".join(label_lines(rarms, a.k, a.pad, a.min_side, a.box_from)) + "\n")
                    n += 1
        print(split, n)
    yaml = (f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: arm\n"
            f"kpt_shape: [{a.k}, 3]\nflip_idx: {list(range(a.k))}\n")
    (out / "data.yaml").write_text(yaml)
    (out / "convert_args.json").write_text(json.dumps(vars(a)))


if __name__ == "__main__":
    main()
