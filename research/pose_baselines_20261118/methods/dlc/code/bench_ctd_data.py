"""Time CTD training-sample generation (dataset __getitem__) for a shuffle."""
import sys, time, cProfile, pstats, faulthandler
faulthandler.dump_traceback_later(1200, repeat=True)
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
from deeplabcut.pose_estimation_pytorch.data import DLCLoader
from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms
T0 = time.time(); print("import done", flush=True)
loader = DLCLoader("/workspace/pb/methods/dlc/runs/projK8/config.yaml", shuffle=int(sys.argv[1]))
print("loader", time.time() - T0, flush=True)
tf = build_transforms(loader.model_cfg["data"]["train"])
ds = loader.create_dataset(transform=tf, mode="train", task=loader.pose_task)
print(type(ds), len(ds), "dataset", time.time() - T0, flush=True)
t = time.time()
for i in range(5):
    ds[i * 997 % len(ds)]
print("first 5 s/item", (time.time() - t) / 5)
pr = cProfile.Profile(); pr.enable()
for i in range(20):
    ds[i * 1231 % len(ds)]
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
