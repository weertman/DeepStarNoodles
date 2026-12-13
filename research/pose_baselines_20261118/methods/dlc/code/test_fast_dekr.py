"""Compare the fast DEKR targets to DLC's original on real training batches (shuffle with a DEKR head)."""
import sys, time, torch
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
import fast_targets as ft
from deeplabcut.pose_estimation_pytorch.data import DLCLoader
from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms
from deeplabcut.pose_estimation_pytorch.task import Task
from deeplabcut.pose_estimation_pytorch.models import PoseModel
proj, shuf = sys.argv[1], int(sys.argv[2])
loader = DLCLoader(f"{proj}/config.yaml", shuffle=shuf, trainset_index=0)
cfg = loader.model_cfg
ds = loader.create_dataset(transform=build_transforms(cfg["data"]["train"]), mode="train", task=Task.BOTTOM_UP)
dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=4)
m = PoseModel.build(cfg["model"]).eval()
g = m.heads["bodypart"].target_generator
for i, batch in enumerate(dl):
    if i == 4: break
    with torch.no_grad():
        outs = m(batch["image"])["bodypart"]
    ann = batch["annotations"]
    print("vis values", torch.unique(ann["keypoints"][..., 2]).tolist(), "kp shape", tuple(ann["keypoints"].shape))
    stride = m.get_stride("bodypart")
    t = time.time(); r = ft._orig_dekr_forward(g, stride, outs, ann); t1 = time.time() - t
    t = time.time(); f = ft._fast_dekr_forward(g, stride, outs, ann); t2 = time.time() - t
    for k in r:
        for kk in r[k]:
            d = (r[k][kk].float() - f[k][kk].float()).abs()
            print(k, kk, "maxdiff", float(d.max()), "frac>1e-4", float((d > 1e-4).float().mean()), "orig", round(t1, 3), "fast", round(t2, 3))
