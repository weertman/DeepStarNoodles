#!/usr/bin/env python3
"""Extra unlabelled evaluation clips, INTERNAL USE ONLY (health of these animals not confirmed; never show them).

Same procedure as viz/extract_clip_crops.py (published StarSeg binary detector on CPU, StarCropper defaults,
PIL bilinear resize of the square crop to 512): one crop per frame, same frames.jsonl / crops.jsonl layout.
Sources are the two approved families only: Sleepy Stars trial footage (other camera/tank, other trial) and
other righting juveniles from the cold-box flipping sessions. No C0380 / C0392 footage.

python extract_clips.py   -> clips/<name>/{frames.jsonl, crops.jsonl, images/, source.json}
"""
import json, sys
from pathlib import Path
import cv2, torch
from PIL import Image
sys.path.insert(0, "$DSN_REPO/CORE")
from deepstarnoodles.crop import StarCropper, CropConfig

torch.set_num_threads(16)
SS = "$MEDIA/FastStorage/sleepy_stars/Basler Loop Recordings"
FL = "$HOME/Documents/DeepNoodleTracker/demos/starFlipping"
CLIPS = {
    "flip_i3_R1W1": (f"{FL}/R1_W1_12C/i3/0-11_12_23-14_10_13-i3.mp4", 400, 560,
                     "righting juvenile i3, session R1_W1_12C (frames 400-559: upside down -> righting -> hand flip)"),
    "flip_i9_R3W1": (f"{FL}/R3_W1_12C/i9/0-12_14_23-14_13_30-i9.mp4", 340, 500,
                     "righting juvenile i9, session R3_W1_12C (frames 340-499)"),
    "sleepy_t04B": (f"{SS}/B/recording_start-20260626T151742643/trial_04__camera-B_start-20260628T034005418_duration-600.975s_fps-1_frames-601_size-2600x2128/"
                    "trial_04__camera-B_start-20260628T034005418_duration-600.975s_fps-1_frames-601_size-2600x2128.mp4", 0, 600,
                    "Sleepy Stars trial 04 camera/tank B, night segment 2026-06-28 03:40 (same night as sleepy_t04A)"),
    "sleepy_t06C": (f"{SS}/C/recording_start-20260630T132104370/trial_06__camera-C_start-20260701T030158000_duration-601.002s_fps-1_frames-601_size-1920x1200/"
                    "trial_06__camera-C_start-20260701T030158000_duration-601.002s_fps-1_frames-601_size-1920x1200.mp4", 0, 600,
                    "Sleepy Stars trial 06 camera/tank C, night segment 2026-07-01 03:01"),
}
OUT = Path(__file__).resolve().parent / "clips"
only = sys.argv[1:]
cropper = StarCropper("$DSN_REPO/MODELS/starseg_binary.pt", CropConfig(device="cpu"))
for name, (path, start, stop, animal) in CLIPS.items():
    if only and name not in only:
        continue
    assert "C0380" not in path and "C0392" not in path
    d = OUT / name; (d / "images").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows = []
    for f in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        crop = cropper.crop(frame)
        row = {"uid": f"{name}_{f:05d}", "frame": f, "time_s": round(f / fps, 2), "detected": crop is not None}
        if crop is not None:
            img = Image.fromarray(crop.crop_rgb).resize((512, 512), Image.Resampling.BILINEAR)
            row["image"] = f"images/{f:05d}.png"; img.save(d / row["image"])
            row["crop"] = {"left": crop.crop_left, "top": crop.crop_top, "side": crop.crop_side, "conf": crop.confidence}
        rows.append(row)
    (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "crops.jsonl").write_text("".join(json.dumps({"uid": r["uid"], "image": r["image"]}) + "\n" for r in rows if r["detected"]))
    (d / "source.json").write_text(json.dumps({"video": path, "frames": [start, stop], "fps": fps, "animal": animal,
                                               "health": "NOT confirmed - internal evaluation only, never show",
                                               "made_by": "ours_hc/temporal/harness/extract_clips.py (2026-11-26)"}, indent=1))
    print(name, len(rows), "frames,", sum(r["detected"] for r in rows), "detected", flush=True)
