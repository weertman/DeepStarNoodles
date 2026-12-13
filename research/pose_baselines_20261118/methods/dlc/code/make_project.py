#!/usr/bin/env python3
"""Build a DeepLabCut 3 multi-animal project from train.jsonl/val.jsonl.

Each arm = one individual (arm00..armNN), K bodyparts p0 (base) .. p{K-1} (tip), sampled at equal arc length
along arms_raw. Identity off. labeled-data/train and labeled-data/val hold symlinks to the crops.
Shuffle trainIndices = train crops, testIndices = val crops (DLC's own eval only; our scorer is the metric).

    python make_project.py --proj /workspace/pb/methods/dlc/runs/projK8 --K 8 --net resnet_50 --shuffle 1
    (re-run with --skip-project to add another shuffle to an existing project)
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("/workspace/pb/data")
SCORER = "pb"


def resample(poly, K, f0=0.0):
    """K points at equal arc length from fraction f0 of the arm (0 = base) to the tip."""
    p = np.asarray(poly, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] <= 0:
        return np.repeat(p[:1], K, 0)
    t = np.linspace(f0 * d[-1], d[-1], K)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", required=True); ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--n-ind", type=int, default=28)
    ap.add_argument("--net", default="resnet_50"); ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--graph", default="chain", help="chain | chain2 (chain + skip-1 edges) | full")
    ap.add_argument("--skip-project", action="store_true")
    ap.add_argument("--detector", default=None)
    ap.add_argument("--f0", type=float, default=0.0, help="arc fraction of the first bodypart (0 = arm base)")
    ap.add_argument("--ctd-shuffle", type=int, default=None, help="CTD net: BU shuffle giving the conditions")
    ap.add_argument("--ctd-snapshot", default=None, help="CTD net: BU snapshot file name (e.g. snapshot-030.pt)")
    a = ap.parse_args()
    proj = Path(a.proj); K = a.K
    bps = [f"p{i}" for i in range(K)]
    inds = [f"arm{i:02d}" for i in range(a.n_ind)]
    if not a.skip_project:
        from deeplabcut.core.config.project_config import ProjectConfig
        from deeplabcut.utils import auxiliaryfunctions as aux
        proj.mkdir(parents=True, exist_ok=True)
        cfg = ProjectConfig(multianimalproject=True, bodyparts="MULTI!").to_dict()
        cfg.update(Task="arms", scorer=SCORER, date="Nov18", project_path=str(proj), engine="pytorch",
                   video_sets={str(proj / "videos" / f"{s}.mp4"): {"crop": "0, 512, 0, 512"} for s in ("train", "val")},
                   individuals=inds, uniquebodyparts=[], multianimalbodyparts=bps, identity=False,
                   skeleton=[[bps[i], bps[i + 1]] for i in range(K - 1)], TrainingFraction=[0.89],
                   iteration=0, default_net_type=a.net, numframes2pick=1, pcutoff=0.3)
        aux.write_config(str(proj / "config.yaml"), cfg)
        for split in ("train", "val"):
            rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl")]
            d = proj / "labeled-data" / split; d.mkdir(parents=True, exist_ok=True)
            cols = pd.MultiIndex.from_product([[SCORER], inds, bps, ["x", "y"]],
                                              names=["scorer", "individuals", "bodyparts", "coords"])
            arr = np.full((len(rows), len(cols)), np.nan)
            idx = []
            nmax = 0
            for i, r in enumerate(rows):
                link = d / f"{r['uid']}.png"
                if not link.exists():
                    os.symlink(DATA / r["image"], link)
                idx.append(("labeled-data", split, f"{r['uid']}.png"))
                arms = r["arms_raw"][: a.n_ind]
                nmax = max(nmax, len(r["arms_raw"]))
                for j, arm in enumerate(arms):
                    pts = np.clip(resample(arm, K, a.f0), 0, 511.5)
                    arr[i, j * K * 2:(j + 1) * K * 2] = pts.reshape(-1)
            df = pd.DataFrame(arr, index=pd.MultiIndex.from_tuples(idx), columns=cols)
            df.to_hdf(d / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
            df.to_csv(d / f"CollectedData_{SCORER}.csv")
            print(split, len(rows), "max arms", nmax)
    import deeplabcut
    from deeplabcut.generate_training_dataset.trainingsetmanipulation import merge_annotateddatasets
    from deeplabcut.utils import auxiliaryfunctions as aux
    cfg = aux.read_config(str(proj / "config.yaml"))
    tmp = proj / "_merge_tmp"; tmp.mkdir(exist_ok=True)
    data = merge_annotateddatasets(cfg, tmp)
    names = [ix[1] for ix in data.index]
    train_idx = [i for i, n in enumerate(names) if n == "train"]
    test_idx = [i for i, n in enumerate(names) if n == "val"]
    if a.graph == "chain":
        graph = [[i, i + 1] for i in range(K - 1)]
    elif a.graph == "chain2":
        graph = [[i, i + 1] for i in range(K - 1)] + [[i, i + 2] for i in range(K - 2)]
    else:
        graph = None
    deeplabcut.create_multianimaltraining_dataset(
        str(proj / "config.yaml"), Shuffles=[a.shuffle], net_type=a.net, trainIndices=[train_idx],
        testIndices=[test_idx], paf_graph=graph, userfeedback=False, engine=deeplabcut.Engine.PYTORCH,
        detector_type=a.detector,
        **({"ctd_conditions": (a.ctd_shuffle, a.ctd_snapshot)} if a.ctd_shuffle is not None else {}))
    print("train", len(train_idx), "test", len(test_idx))


if __name__ == "__main__":
    main()
