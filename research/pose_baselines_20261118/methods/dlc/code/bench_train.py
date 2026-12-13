"""Time model fwd/bwd, target generation, and data loading for a shuffle's config."""
import sys, time, glob, torch
from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
from deeplabcut.pose_estimation_pytorch.models import PoseModel
pc = glob.glob(f"{sys.argv[1]}/dlc-models-pytorch/iteration-0/*shuffle{sys.argv[2]}/train/pytorch_config.yaml")[0]
cfg = read_config_as_dict(pc)
m = PoseModel.build(cfg["model"]).cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-4)
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
x = torch.randn(bs, 3, 512, 512, device="cuda")
for amp in (False, True):
    for i in range(6):
        if i == 2: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", enabled=amp):
            out = m(x)
            loss = sum(v.float().mean() for h in out.values() for v in h.values())
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); print("amp", amp, "fwd+bwd s/iter", round((time.time() - t) / 4, 3), "stride", m.get_stride("bodypart") if hasattr(m, "get_stride") else "?", {k: tuple(v.shape) for k, v in out["bodypart"].items()})
print("max mem GB", torch.cuda.max_memory_allocated() / 1e9)
