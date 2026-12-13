"""Compare fast_condenc.encode_gpu with DLC's StackedKeypointEncoder on random / edge keypoints; time both."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deeplabcut.pose_estimation_pytorch.models.modules.kpt_encoders import StackedKeypointEncoder
import fast_condenc
enc = StackedKeypointEncoder(num_joints=8, kernel_size=(15, 15), img_size=(256, 256))
rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
for trial in range(4):
    k = np.zeros((32, 8, 3))
    k[..., :2] = rng.uniform(-5, 262, (32, 8, 2)); k[..., 2] = rng.choice([0, 2, 0.4], (32, 8))
    k[0, :, :2] = [[0, 0], [1, 1], [255, 255], [256, 10], [3, 250], [128, 128], [129, 128], [2, 2]]; k[0, :, 2] = 2
    k[1, :, 2] = 0
    t = time.time(); a = enc(k.copy(), (256, 256)); ta = time.time() - t
    t = time.time(); b = fast_condenc.encode_gpu(enc, k.copy(), (256, 256), dev); torch.cuda.synchronize() if dev == "cuda" else None; tb = time.time() - t
    b = b.permute(0, 2, 3, 1).cpu().numpy()
    print("max abs diff", float(np.abs(a - b).max()), "orig s", round(ta, 3), "fast s", round(tb, 3))
