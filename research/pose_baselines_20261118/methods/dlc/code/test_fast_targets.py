"""Compare fast targets to DLC's originals on real training batches, and time both."""
import sys, glob, time, torch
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
m = PoseModel.build(cfg["model"]).cuda().eval()
gens = m.heads["bodypart"].target_generator.generators
for i, batch in enumerate(dl):
    if i == 3: break
    with torch.no_grad():
        outs = m(batch["image"].cuda())["bodypart"]
    ann = batch["annotations"]
    print("vis values", torch.unique(ann["keypoints"][..., 2]).tolist(), "kp shape", tuple(ann["keypoints"].shape))
    stride = m.get_stride("bodypart")
    for g, fast, orig in ((gens[0], ft._fast_hm_forward, ft._orig_hm_forward), (gens[1], ft._fast_forward, ft._orig_forward)):
        t = time.time(); r = orig(g, stride, outs, ann); t1 = time.time() - t
        t = time.time(); f = fast(g, stride, outs, ann); torch.cuda.synchronize(); t2 = time.time() - t
        for k in r:
            for kk in r[k]:
                d = (r[k][kk].float() - f[k][kk].float()).abs()
                print(type(g).__name__, k, kk, "maxdiff", round(d.max().item(), 6), "frac>1e-4", round((d > 1e-4).float().mean().item(), 7), "orig", round(t1, 3), "fast", round(t2, 3))
