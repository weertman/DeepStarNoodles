#!/usr/bin/env python
"""Train torchvision Keypoint R-CNN (COCO-pretrained R50-FPN) with every arm as one K-keypoint instance.

    python train.py --exp e01 --K 12 --epochs 24 ...
Writes runs/<exp>/{config.json, last.pt, log.txt, val_raw_eNN.pt, val_metrics_eNN.json}.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import set_kp_box_expand, ArmDataset, build_model, collate, load_rows, raw_detections, postprocess, install_kp_decoder, load_resume  # noqa: E402
install_kp_decoder(M=6, beta=0.0)   # vectorised argmax decode (eval only; torchvision's per-ROI loop is slow)

PB = Path("/workspace/pb")
ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--K", type=int, default=12)
ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--min_size", type=int, default=512)
ap.add_argument("--anchor_sizes", default="16,32,64,128,256")
ap.add_argument("--aspect_ratios", default="0.25,0.5,1,2,4")
ap.add_argument("--pad", type=float, default=8.0)
ap.add_argument("--rot_p", type=float, default=0.7)
ap.add_argument("--scale_jit", type=float, default=0.15)
ap.add_argument("--mask_ignore", type=int, default=0)
ap.add_argument("--photo", type=int, default=1, help="2 = add contrast/gamma/grey/blur/noise augmentation")
ap.add_argument("--zoom_p", type=float, default=0.0, help="round 7: prob. of zoom-out (scale zoom_lo..0.85, random shift)")
ap.add_argument("--zoom_lo", type=float, default=0.4)
ap.add_argument("--kp_res", type=int, default=56)
ap.add_argument("--box_batch", type=int, default=512)
ap.add_argument("--rpn_post_train", type=int, default=2000)
ap.add_argument("--backbone", default="resnet50", help="round 5: resnet101 = ImageNet ResNet-101 body + COCO FPN/heads")
ap.add_argument("--kp_roi", type=int, default=14, help="keypoint RoIAlign output size (torchvision default 14)")
ap.add_argument("--seed", type=int, default=0, help="round 9: RNG seed (0 = all earlier runs)")
ap.add_argument("--resume", default="", help="init weights from a checkpoint (fine-tune)")
ap.add_argument("--start_epoch", type=int, default=0, help="with --resume: continue this run's LR schedule after this epoch (optimizer momentum is not restored)")
ap.add_argument("--kp_expand", default="", help="a,r: enlarge keypoint RoIs (side pad a + r*max(w,h)) in training and eval")
ap.add_argument("--eval_bs", type=int, default=16, help="val batch in the in-training eval (lower under a small --mem_frac)")
ap.add_argument("--eval_every", type=int, default=4)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--limit", type=int, default=0, help="debug: use first N train crops")
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--mem_frac", type=float, default=0.42, help="cap on this process (pose-a is shared: < 11 GB)")
a = ap.parse_args()

out = PB / "methods/keypoint_rcnn/runs" / a.exp; out.mkdir(parents=True, exist_ok=True)
cfg = dict(K=a.K, min_size=a.min_size, anchor_sizes=[int(x) for x in a.anchor_sizes.split(",")],
           aspect_ratios=[float(x) for x in a.aspect_ratios.split(",")], kp_res=a.kp_res, box_batch=a.box_batch,
           rpn_post_train=a.rpn_post_train, kp_roi=a.kp_roi, kp_expand=a.kp_expand, backbone=a.backbone, det_per_img=100, box_nms=0.9, score_thresh=0.05)
(out / "config.json").write_text(json.dumps({"model": cfg, "train": vars(a)}, indent=1))
log = open(out / "log.txt", "a")
def P(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(a.mem_frac)
train_rows = load_rows(PB / "data", "train"); val_rows = load_rows(PB / "data", "val")
if a.limit:
    train_rows = train_rows[:a.limit]
ds = ArmDataset(PB / "data", train_rows, a.K, True, pad=a.pad, rot_p=a.rot_p, mask_ignore=bool(a.mask_ignore),
                scale_jit=a.scale_jit, photo=a.photo, zoom_p=a.zoom_p, zoom_lo=a.zoom_lo)
dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                                 drop_last=True, persistent_workers=True,
                                 worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**32))
import cv2  # noqa: E402
val_imgs = [cv2.cvtColor(cv2.imread(str(PB / "data" / r["image"])), cv2.COLOR_BGR2RGB) for r in val_rows]

model = build_model(**cfg).to(dev)
if a.kp_expand:
    set_kp_box_expand(model, *[float(v) for v in a.kp_expand.split(",")], train=True)
if a.resume:
    load_resume(model, a.resume, a.K, P)   # round 8: interpolates the keypoint predictor when K differs
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=a.wd)
total = a.epochs * len(dl)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * it / total)))
scaler = torch.amp.GradScaler(enabled=bool(a.amp))
it0 = a.start_epoch * len(dl)
for _ in range(it0):
    sched.step()


def evaluate(ep):
    model.eval(); raw = []
    sth = model.roi_heads.score_thresh; model.roi_heads.score_thresh = 0.3
    for i in range(0, len(val_imgs), a.eval_bs):
        raw += raw_detections(model, val_imgs[i:i + a.eval_bs], dev)
    model.roi_heads.score_thresh = sth
    torch.save(raw, out / f"val_raw_e{ep:03d}.pt")
    best = None
    for thr in (0.3, 0.5, 0.7):
        preds = {r["uid"]: [p.tolist() for p in postprocess(d, score_thr=thr, box_nms=0.7, poly_nms=6.0)]
                 for r, d in zip(val_rows, raw)}
        pf = out / f"val_pred_e{ep:03d}_t{thr}.json"; pf.write_text(json.dumps(preds))
        res = subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(pf), "--split", "val"],
                             capture_output=True, text=True, cwd=PB)
        m = json.loads(res.stdout); pf.unlink()
        P(f"  eval e{ep} thr{thr}: P {m['precision']} R {m['recall']} F1 {m['f1']} gF1 {m['group_macro_f1']} "
          f"chamfer {m['chamfer_median_px']}")
        if best is None or m["f1"] > best["f1"]:
            best = dict(m, thr=thr)
    (out / f"val_metrics_e{ep:03d}.json").write_text(json.dumps(best, indent=1))
    model.train()


P(f"start {time.ctime()} {vars(a)} iters/epoch {len(dl)}")
it = it0; t0 = time.time()
model.train()
for ep in range(a.start_epoch + 1, a.epochs + 1):
    agg = {}
    for imgs, tgts in dl:
        imgs = [x.to(dev, non_blocking=True) for x in imgs]
        tgts = [{k: v.to(dev) for k, v in t.items()} for t in tgts]
        with torch.autocast("cuda", enabled=bool(a.amp)):
            ld = model(imgs, tgts)
        loss = sum(ld.values())
        if not torch.isfinite(loss):
            P("non-finite loss, skipping", {k: float(v) for k, v in ld.items()}); opt.zero_grad(); it += 1; sched.step(); continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(opt); scaler.update(); sched.step(); it += 1
        for k, v in ld.items():
            agg[k] = agg.get(k, 0) + float(v)
        if it % 100 == 0:
            P(f"it {it}/{total} ep {ep} lr {opt.param_groups[0]['lr']:.4g} " +
              " ".join(f"{k[5:]} {v / 100:.3f}" for k, v in agg.items()) +
              f" {(time.time() - t0) / (it - it0):.3f}s/it mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            agg = {}
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, out / "last.pt")
    if ep % a.eval_every == 0 or ep == a.epochs:
        evaluate(ep)
P(f"done {time.ctime()} gpu_hours {(time.time() - t0) / 3600:.3f}")
