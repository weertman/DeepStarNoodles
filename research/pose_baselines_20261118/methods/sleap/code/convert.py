#!/usr/bin/env python3
"""Convert the campaign jsonl labels into SLEAP labels files.

Every annotated arm becomes one untracked instance of a K-node chain skeleton n0 (base) -> n{K-1} (tip);
nodes are placed at equal arc length along arms_raw (base -> tip). Images stay as PNG files referenced by an
ImageVideo (one video per split).

    python convert.py --data /workspace/pb/data --split train --k 8 --out /workspace/pb/methods/sleap/data/train_k8.slp
"""
import argparse, json
from pathlib import Path
import numpy as np
import sleap_io as sio


def resample(arm, k):
    a = np.asarray(arm, float)
    seg = np.linalg.norm(np.diff(a, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    a = a[keep]
    if len(a) < 2:
        return np.repeat(a[:1], k, axis=0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    t = np.linspace(0, s[-1], k)
    return np.stack([np.interp(t, s, a[:, 0]), np.interp(t, s, a[:, 1])], 1)


def skeleton(k):
    names = [f"n{i}" for i in range(k)]
    return sio.Skeleton(nodes=names, edges=[(names[i], names[i + 1]) for i in range(k - 1)], name=f"arm{k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/pb/data")
    ap.add_argument("--split", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data)
    rows = [json.loads(l) for l in open(data / f"{a.split}.jsonl")]
    if a.limit:
        rows = rows[: a.limit]
    skel = skeleton(a.k)
    video = sio.Video.from_filename([str(data / r["image"]) for r in rows])
    lfs = []
    for i, r in enumerate(rows):
        insts = [sio.Instance.from_numpy(resample(arm, a.k), skeleton=skel) for arm in r["arms_raw"]]
        lfs.append(sio.LabeledFrame(video=video, frame_idx=i, instances=insts))
    labels = sio.Labels(labeled_frames=lfs, videos=[video], skeletons=[skel])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    labels.save(a.out)
    (Path(a.out).with_suffix(".uids.json")).write_text(json.dumps([r["uid"] for r in rows]))
    print(a.out, len(lfs), "frames", sum(len(l.instances) for l in lfs), "instances")


if __name__ == "__main__":
    main()
