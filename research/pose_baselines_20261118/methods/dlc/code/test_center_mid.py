"""Check the DLC_CENTER=mid patch on real training samples: the centre keypoint equals the mean of p3/p4."""
import os, sys, numpy as np
os.environ["DLC_CENTER"] = "mid"
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
import fast_targets  # noqa: F401
from deeplabcut.pose_estimation_pytorch.data import DLCLoader
from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms
from deeplabcut.pose_estimation_pytorch.task import Task
proj, shuf = sys.argv[1], int(sys.argv[2])
loader = DLCLoader(f"{proj}/config.yaml", shuffle=shuf, trainset_index=0)
ds = loader.create_dataset(transform=build_transforms(loader.model_cfg["data"]["train"]), mode="train", task=Task.BOTTOM_UP)
dmax = 0; n = 0; offm = []
for i in range(0, 400, 40):
    kp = ds[i]["annotations"]["keypoints"]          # (A, K+1, 3)
    ok = (kp[:, 3, 2] > 0) & (kp[:, 4, 2] > 0)
    d = np.abs(kp[ok, -1, :2] - kp[ok][:, [3, 4], :2].mean(1)).max() if ok.any() else 0
    dmax = max(dmax, d); n += ok.sum()
    offm += list(np.linalg.norm(kp[ok, -1, :2] - kp[ok, :-1, :2].mean(1), axis=1))
print("arms", n, "max |centre - mean(p3,p4)|", dmax, "median |centre - mean(all)|", np.median(offm), "shape", kp.shape)
