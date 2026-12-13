#!/usr/bin/env python3
"""Side-by-side comparison video: full frame + every method's arm traces on the same detector crop.

    python make_video.py --clip flip_i2 --fps 6 [--methods ours,keypoint_rcnn,...] [--start F --stop F]
Predictions: clips/<clip>/preds/<method>.json  ({uid: [polyline, ...]}, 512-px crop coordinates).
A method without a predictions file is shown as "pending".
"""
import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
B = HERE.parent
LABELS = {"ours": "Ours", "keypoint_rcnn": "Keypoint R-CNN", "yolo_pose": "YOLO26 pose",
          "armseg": "Arm instance seg.", "sleap": "SLEAP", "dlc": "DeepLabCut 3", "classical": "Classical (no NN)"}
ORDER = ["ours", "keypoint_rcnn", "yolo_pose", "armseg", "sleap", "dlc", "classical"]
ARM = (51, 204, 255); TIP = (255, 255, 255); BG = (24, 24, 23); INK = (240, 240, 236); MUTED = (170, 169, 160)
P, T = 472, 44                      # panel size and title height
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
FONTB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)

def val_f1(m):
    try:                                   # base versions: test F1 of the comparison
        if m == "ours":
            return json.loads((B / "anchor/ours_test_metrics.json").read_text())["f1"]
        return json.loads((B / "methods" / m / "final/TEST_metrics_base.json").read_text())["f1"]
    except Exception:
        return None

ap = argparse.ArgumentParser()
ap.add_argument("--clip", required=True); ap.add_argument("--fps", type=float, default=6)
ap.add_argument("--methods", default=",".join(ORDER)); ap.add_argument("--start", type=int); ap.add_argument("--stop", type=int)
ap.add_argument("--out"); ap.add_argument("--source"); ap.add_argument("--crf", default="20"); ap.add_argument("--preds-dir", default="preds")
a = ap.parse_args()
cd = HERE / "clips" / a.clip
frames = [json.loads(l) for l in open(cd / "frames.jsonl")]
frames = [f for f in frames if (a.start is None or f["frame"] >= a.start) and (a.stop is None or f["frame"] < a.stop)]
methods = a.methods.split(",")
preds = {m: (json.loads((cd / a.preds_dir / f"{m}.json").read_text()) if (cd / a.preds_dir / f"{m}.json").exists() else None) for m in methods}
f1 = {m: val_f1(m) for m in methods}
src = a.source or json.loads((cd / "source.json").read_text())["video"]
cap = cv2.VideoCapture(src)
W, H = 4 * P, 2 * (P + T)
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
    d.text((10, 11), f"Frame, t = {fr['time_s']:.1f} s", font=FONTB, fill=INK)
    crop = Image.open(cd / fr["image"]).convert("RGB").resize((P, P), Image.Resampling.BILINEAR) if fr["detected"] else None
    k = P / 512.0
    for j, m in enumerate(methods[:7]):
        col, row = (j + 1) % 4, (j + 1) // 4
        x, y = col * P, row * (P + T)
        if crop is not None:
            canvas.paste(crop, (x, y + T))
        arms = (preds[m] or {}).get(fr["uid"]) if preds[m] is not None else None
        for arm in arms or []:
            pts = [(x + px * k, y + T + py * k) for px, py in arm]
            if len(pts) >= 2:
                d.line(pts, fill=ARM, width=3, joint="curve")
        title = LABELS.get(m, m)
        d.text((x + 10, y + 11), title, font=FONTB if m == "ours" else FONT, fill=INK)
        info = "pending" if preds[m] is None else ("no star" if crop is None else f"{len(arms or [])} arms")
        if f1[m] is not None and preds[m] is not None:
            info = f"test F1 {f1[m]:.3f} · " + info
        tw = d.textlength(info, font=FONT); d.text((x + P - tw - 10, y + 11), info, font=FONT, fill=MUTED)
        if crop is None:
            d.text((x + P / 2 - 60, y + T + P / 2), "no star detected", font=FONT, fill=MUTED)
    canvas.save(tmp / f"{i:05d}.png")
out = Path(a.out or (HERE / f"compare_{a.clip}.mp4"))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", a.crf, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)], check=True)
for p in tmp.glob("*.png"): p.unlink()
tmp.rmdir(); print(out, len(frames), "frames")
