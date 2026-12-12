#!/usr/bin/env python3
"""Six-panel comparison video: full frame + published, stage 1, H9, fast fused D4 and YOLO26s-pose arms on the same crop.

Copy of viz/readout/make_compare.py with a 2x3 layout (frame + 5 methods), two-line panel titles and VALIDATION F1
(paper scorer, 8 px) in the labels. Test numbers are not used.

    python make_compare.py --clip flip_i2 --fps 6
Predictions: viz/clips/<clip>/preds_base/<method>.json  ({uid: [polyline, ...]}, 512-px crop coordinates).
"""
import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
VIZ = HERE.parent
B = VIZ.parent
LABELS = {"ours": "Published Hydra + tracer", "stage1": "Stage 1 (learned decoding)", "h9": "H9",
          "d4": "Fast fused (D4)", "yolo_pose": "YOLO26s-pose"}
ORDER = ["ours", "stage1", "h9", "d4", "yolo_pose"]
# VALIDATION F1 at 8 px (harness/score.py); stored values: anchor/ours_val_metrics.json 0.8013,
# ours_hc/readout/val_score_stage1.json 0.8201, H9 0.8218, D4 0.8121 (val reproductions 2026-11-26),
# methods/yolo_pose/final/val_metrics_base.json 0.7993
VAL_F1 = {"ours": 0.801, "stage1": 0.820, "h9": 0.822, "d4": 0.812, "yolo_pose": 0.799}
COLS, ROWS = 3, 2
ARM = (51, 204, 255); TIP = (255, 255, 255); BG = (24, 24, 23); INK = (240, 240, 236); MUTED = (170, 169, 160)
P, T = 384, 66                      # panel size and title height (two lines)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
FONTB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)

def val_f1(m):
    return VAL_F1.get(m)

ap = argparse.ArgumentParser()
ap.add_argument("--clip", required=True); ap.add_argument("--fps", type=float, default=6)
ap.add_argument("--methods", default=",".join(ORDER)); ap.add_argument("--start", type=int); ap.add_argument("--stop", type=int)
ap.add_argument("--out"); ap.add_argument("--source"); ap.add_argument("--crf", default="20"); ap.add_argument("--preds-dir", default="preds_base")
a = ap.parse_args()
cd = VIZ / "clips" / a.clip
frames = [json.loads(l) for l in open(cd / "frames.jsonl")]
frames = [f for f in frames if (a.start is None or f["frame"] >= a.start) and (a.stop is None or f["frame"] < a.stop)]
methods = a.methods.split(",")
preds = {m: (json.loads((cd / a.preds_dir / f"{m}.json").read_text()) if (cd / a.preds_dir / f"{m}.json").exists() else None) for m in methods}
f1 = {m: val_f1(m) for m in methods}
src = a.source or json.loads((cd / "source.json").read_text())["video"]
cap = cv2.VideoCapture(src)
W, H = COLS * P, ROWS * (P + T)
tmp = Path(tempfile.mkdtemp(prefix=f"vid_{a.clip}_", dir=str(HERE)))
for i, fr in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame"]); ok, full = cap.read()
    canvas = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(canvas)
    # panel 0: full frame with crop box
    if ok:
        full = cv2.cvtColor(full, cv2.COLOR_BGR2RGB); h, w = full.shape[:2]; s = min(P / w, P / h)
        im = Image.fromarray(full).resize((int(w * s), int(h * s)), Image.Resampling.BILINEAR)
        ox, oy = (P - im.width) // 2, T + (P - im.height) // 2; canvas.paste(im, (ox, oy))
        if fr.get("crop"):
            c = fr["crop"]; x0, y0 = ox + c["left"] * s, oy + c["top"] * s
            d.rectangle([x0, y0, x0 + c["side"] * s, y0 + c["side"] * s], outline=ARM, width=2)
    d.text((10, 10), "Frame", font=FONTB, fill=INK); d.text((10, 36), f"t = {fr['time_s']:.1f} s", font=FONT, fill=MUTED)
    crop = Image.open(cd / fr["image"]).convert("RGB").resize((P, P), Image.Resampling.BILINEAR) if fr["detected"] else None
    k = P / 512.0
    for j, m in enumerate(methods[:COLS * ROWS - 1]):
        x, y = ((j + 1) % COLS) * P, ((j + 1) // COLS) * (P + T)
        if crop is not None:
            canvas.paste(crop, (x, y + T))
        arms = (preds[m] or {}).get(fr["uid"]) if preds[m] is not None else None
        for arm in arms or []:
            pts = [(x + px * k, y + T + py * k) for px, py in arm]
            if len(pts) >= 2:
                d.line(pts, fill=ARM, width=3, joint="curve")
        title = LABELS.get(m, m)
        d.text((x + 10, y + 10), title, font=FONTB, fill=INK)
        info = "pending" if preds[m] is None else ("no star" if crop is None else f"{len(arms or [])} arms")
        if f1[m] is not None and preds[m] is not None:
            info = f"val F1 {f1[m]:.3f}    " + info
        d.text((x + 10, y + 36), info, font=FONT, fill=MUTED)
        if crop is None:
            d.text((x + P / 2 - 60, y + T + P / 2), "no star detected", font=FONT, fill=MUTED)
    canvas.save(tmp / f"{i:05d}.png")
out = Path(a.out or (HERE / f"compare_{a.clip}.mp4"))
Image.open(tmp / f"{min(len(frames) - 1, len(frames) // 2):05d}.png").save(HERE / f"_check_compare_{a.clip}.png")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", a.crf, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)], check=True)
for p in tmp.glob("*.png"): p.unlink()
tmp.rmdir(); print(out, len(frames), "frames")
