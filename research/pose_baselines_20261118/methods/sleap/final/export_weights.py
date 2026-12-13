"""Copy the four frozen sleap-nn models into final/weights/ as inference-only checkpoints.

Keeps the Lightning keys inference needs (state_dict, epoch, global_step, version) and drops the optimizer,
scheduler, loop and callback state (1.05 GB -> ~0.35 GB per model). training_config.yaml is copied with the
training-time weight-initialisation pointers set to null: pretrained_backbone_weights / pretrained_head_weights
(paths into snap/) and convnext.pre_trained_weights (an ImageNet download from torchvision). sleap-nn inference
already ignores the first two and the third is overwritten by the strict state_dict load, so nothing about the
network changes; it only removes the dependency on snap/ and on the internet.

    python final/export_weights.py   (venv python on the pod)
"""
import hashlib, re, shutil
from pathlib import Path
import torch

M = Path("/workspace/pb/methods/sleap")
SRC = {"n4_centroid": "r3_c075_final", "n4_ci": "r4_cicnxft6", "n5_centroid": "r6_cen5_final", "n5_ci": "r6_ci5_final"}
for name, snap in SRC.items():
    src, dst = M / "snap" / snap, M / "final" / "weights" / name
    dst.mkdir(parents=True, exist_ok=True)
    c = torch.load(src / "best.ckpt", map_location="cpu", weights_only=False)
    keep = {k: c[k] for k in ("epoch", "global_step", "pytorch-lightning_version", "state_dict") if k in c}
    torch.save(keep, dst / "best.ckpt")
    y = (src / "training_config.yaml").read_text()
    y = re.sub(r"(?m)^(\s*pretrained_backbone_weights:).*$", r"\1 null", y)
    y = re.sub(r"(?m)^(\s*pretrained_head_weights:).*$", r"\1 null", y)
    y = re.sub(r"(?m)^(\s*pre_trained_weights:).*$", r"\1 null", y)
    (dst / "training_config.yaml").write_text(y)
    h = hashlib.sha256((dst / "best.ckpt").read_bytes()).hexdigest()[:16]
    print(name, "<-", snap, "epoch", c.get("epoch"), "step", c.get("global_step"),
          f"{(dst / 'best.ckpt').stat().st_size / 1e6:.0f} MB sha256[:16] {h}")
