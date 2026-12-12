"""Count heatmap peaks per bodypart (score >= thr) vs annotated arms, on the first N val crops."""
import json, sys, numpy as np, torch
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
from PIL import Image
from predictor import Predictor
cfg = json.load(open(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
for k, v in json.loads(sys.argv[3] if len(sys.argv) > 3 else "{}").items():
    cfg.setdefault("predictor", {})[k] = v
cfg.setdefault("predictor", {})["return_preds"] = True
P = Predictor("cuda", **cfg)
head = P.runner.model.heads["bodypart"].predictor
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")][:N]
ratios = {t: [] for t in (0.1, 0.25, 0.5)}
model = P.runner.model.eval()
for r in rows:
    im = np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")).astype(np.float32) / 255
    x = torch.tensor((im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], dtype=torch.float32).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        out = model(x)["bodypart"]
        hm = torch.sigmoid(out["heatmap"])
        K = hm.shape[1]
        kern = head.make_2d_gaussian_kernel(sigma=head.sigma, size=head.nms_radius * 2 + 1)[None, None].repeat(K, 1, 1, 1).cuda()
        hm = torch.nn.functional.conv2d(hm, kern, padding="same", groups=K)
        pk = head.find_local_peak_indices_maxpool_nms(hm, head.nms_radius, 0.01)
        vals = hm[pk[:, 0], pk[:, 1], pk[:, 2], pk[:, 3]].cpu().numpy(); parts = pk[:, 1].cpu().numpy()
    n = len(r["arms_gt"])
    for t in ratios:
        ratios[t].append([((parts == k) & (vals >= t)).sum() / n for k in range(K)])
for t, v in ratios.items():
    print("thr", t, "peaks/arms per bodypart (mean over crops)", np.mean(v, 0).round(2).tolist())
