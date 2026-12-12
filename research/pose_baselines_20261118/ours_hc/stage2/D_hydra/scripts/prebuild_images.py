"""Fill the Hydra trainer's resized-image cache (images512) for the frozen train + val indexes (no test)."""
import sys, time
from pathlib import Path
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
import torch
from torch.utils.data import DataLoader
from deepstarnoodles.dataset import HydraDenseDataset
S2 = Path("$CAMPAIGN/ours_hc/stage2")
cache = Path(sys.argv[1])
for split in ("train", "validation"):
    ds = HydraDenseDataset(S2 / "splits" / f"{split}_index.csv", image_size=(512, 512), augment=False, image_cache_dir=cache,
                           ignore_shapes_dir=Path("$DSN_REPO/DATA/noodles_final_20261026/ignore_masks"))
    t = time.time(); n = 0
    for b in DataLoader(ds, batch_size=1, num_workers=10, collate_fn=lambda x: len(x)):
        n += 1
        if n % 500 == 0: print(split, n, f"{time.time()-t:.0f}s", flush=True)
    print("done", split, n, f"{time.time()-t:.0f}s", flush=True)
