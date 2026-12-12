#!/usr/bin/env python3
"""Cut the 512-px crop of the star in each frame with the published detector (same crop for every method)."""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, "$DSN_REPO/CORE")
from deepstarnoodles.crop import StarCropper, CropConfig

torch.set_num_threads(16)
CLIPS = {
    "flip_i2": ("$HOME/Documents/DeepNoodleTracker/demos/starFlipping/R2_W1_12C/i2/0-12_04_23-14_02_09-i2.mp4", 680, 840),
    "sleepy_t04A": ("$MEDIA/FastStorage/sleepy_stars/Basler Loop Recordings/A/recording_start-20260626T151742643/trial_04__camera-A_start-20260628T034958199_duration-600.000s_fps-1_frames-600_size-2600x2128/trial_04__camera-A_start-20260628T034958199_duration-600.000s_fps-1_frames-600_size-2600x2128.mp4", 0, 600),
}
OUT = Path(__file__).resolve().parent / "clips"
cropper = StarCropper("$DSN_REPO/MODELS/starseg_binary.pt", CropConfig(device="cpu"))
for name, (path, start, stop) in CLIPS.items():
    d = OUT / name; (d / "images").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows = []
    for f in range(start, stop):
        ok, frame = cap.read()
        if not ok: break
        crop = cropper.crop(frame)
        row = {"uid": f"{name}_{f:05d}", "frame": f, "time_s": round(f / fps, 2), "detected": crop is not None}
        if crop is not None:
            img = Image.fromarray(crop.crop_rgb).resize((512, 512), Image.Resampling.BILINEAR)
            row["image"] = f"images/{f:05d}.png"; img.save(d / row["image"])
            row["crop"] = {"left": crop.crop_left, "top": crop.crop_top, "side": crop.crop_side, "conf": crop.confidence}
        rows.append(row)
    (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "crops.jsonl").write_text("".join(json.dumps({"uid": r["uid"], "image": r["image"]}) + "\n" for r in rows if r["detected"]))
    print(name, len(rows), "frames,", sum(r["detected"] for r in rows), "detected", flush=True)
