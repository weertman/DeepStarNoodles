"""Dump the fused network's (E22, config_r3_e22.json) dense keypoint logits on val: channels 5..9 of raw18
(mouth, madreporite, anus, arm base, arm tip) at stride 4 (128x128), float16. Output: ../cache/fused_val_kp.npz"""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "ours_hc/fused/stage1/code"))
from net import FusedNet, net_kwargs
cfg = json.load(open(B / "ours_hc/fused/stage1/best/config_r3_e22.json"))
sd = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.cuda().eval()
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
out, uids = [], []
with torch.no_grad():
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        x = torch.from_numpy(np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in b])).cuda().permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, raw18, _ = net.dense(x)
        out.append(raw18[:, 5:10].float().cpu().numpy().astype(np.float16)); uids += [r["uid"] for r in b]
np.savez_compressed(B / "ours_hc/keypoints/cache/fused_val_kp.npz", logits=np.concatenate(out), uids=np.array(uids))
print("ok", np.concatenate(out).shape)
