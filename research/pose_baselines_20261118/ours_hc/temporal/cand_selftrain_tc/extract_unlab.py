#!/usr/bin/env python3
"""Unlabelled consecutive-frame runs for self-training (INTERNAL ONLY: training input, never rendered or shown).

Sources: the two approved families only.
  * Sleepy Stars trial footage (trial_01..09, cameras A/B/C, 1 fps), EXCLUDING every trial-camera that
    (a) holds an evaluation clip (A/04 sleepy_t04A, B/04 sleepy_t04B, C/06 sleepy_t06C) or
    (b) holds labelled VAL or TEST crops according to DATA/noodles_final_20261026/splits/*_index.csv
        (trial_id / camera_id / session_key of the sleepy_stars rows; only the provenance columns are read).
  * Righting juveniles from the cold-box flipping sessions (2 fps -> consecutive frames 0.5 s apart),
    EXCLUDING every video of the evaluation-clip animals i2, i3, i9 (all sessions, stricter than "same video").
    The labelled data carries no link to these videos (no session / file-name match), so the check that no
    val/test crop comes from them is by absence of provenance; logged in sources.json.
  * C0380 / C0392 never used (asserted).
Crop pipeline = harness/extract_clips.py: published StarSeg binary detector on CPU, StarCropper defaults
(reset per run), PIL bilinear resize of the square crop to 512.

python extract_unlab.py [--runs_sleepy 40 --runs_flip 40 --len 40 --workers 6]
-> unlab/<run>/{frames.jsonl, images/*.png}, sources.json
"""
import argparse, csv, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SS = Path("$MEDIA/FastStorage/sleepy_stars/Basler Loop Recordings")
FL = Path("$HOME/Documents/DeepNoodleTracker/demos/starFlipping")
SPLITS = Path("$DSN_REPO/DATA/noodles_final_20261026/splits")
SEED = 20261126
DEVICE = "cuda:0"   # first runs were made on CPU (as extract_clips.py); switched to GPU for CPU load (see unlab/*/meta.json)
EVAL_SLEEPY = {("A", 4), ("B", 4), ("C", 6)}
EVAL_FLIP_ANIMALS = {"i2", "i3", "i9"}


def labelled_sleepy():
    """(camera, trial) -> set of splits holding labelled sleepy_stars crops (provenance columns only)."""
    out = {}
    for fn, sp in (("train_index.csv", "train"), ("validation_index.csv", "val"), ("test_index.csv", "test")):
        for r in csv.DictReader(open(SPLITS / fn)):
            if r["source_family"] != "sleepy_stars":
                continue
            m = re.match(r"camera:(\w):trial:(\d+)", r["session_key"])
            if m:
                out.setdefault((m.group(1), int(m.group(2))), set()).add(sp)
    return out


def plan(a):
    rng = np.random.default_rng(SEED)
    lab = labelled_sleepy()
    vids = {}
    for p in sorted(SS.glob("*/*/trial_*__camera-*/*.mp4")):
        m = re.match(r"trial_(\d+)__camera-(\w)_start-(\w+)_duration-([\d.]+)s_fps-1_frames-(\d+)_", p.name)
        if not m:
            continue
        cam, tr, nf = m.group(2), int(m.group(1)), int(m.group(5))
        vids.setdefault((cam, tr), []).append((str(p), nf))
    excl, allowed = {}, []
    for k in sorted(vids):
        why = []
        if k in EVAL_SLEEPY:
            why.append("evaluation clip trial-camera")
        if lab.get(k, set()) & {"val", "test"}:
            why.append("holds labelled " + "/".join(sorted(lab[k] & {"val", "test"})) + " crops")
        if why:
            excl[f"{k[0]}/{k[1]:02d}"] = why
        else:
            allowed.append(k)
    runs = []
    per = np.full(len(allowed), a.runs_sleepy // len(allowed)); per[rng.permutation(len(allowed))[:a.runs_sleepy - per.sum()]] += 1
    for k, n in zip(allowed, per):
        vs = vids[k]
        for vi in rng.choice(len(vs), n, replace=False):
            path, nf = vs[vi]
            s = int(rng.integers(0, max(1, nf - a.len)))
            runs.append(dict(family="sleepy", camera=k[0], trial=k[1], video=path, start=s, stop=s + a.len, dt=1.0,
                             train_labels="train" in lab.get(k, set())))
    fv = []
    for p in sorted(FL.glob("R*/*/*.mp4")):
        animal = p.parent.name
        if animal in EVAL_FLIP_ANIMALS:
            continue
        fv.append((str(p), p.parent.parent.name, animal))
    nrun = np.full(len(fv), a.runs_flip // len(fv)); nrun[rng.permutation(len(fv))[:a.runs_flip - nrun.sum()]] += 1
    import cv2
    for (path, sess, animal), n in zip(fv, nrun):
        cap = cv2.VideoCapture(path); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        starts = sorted(rng.choice(np.arange(0, max(1, nf - a.len), a.len), n, replace=False)) if n else []
        for s in starts:
            runs.append(dict(family="flip", session=sess, animal=animal, video=path, start=int(s), stop=int(s) + a.len,
                             dt=round(1.0 / fps, 3), fps=fps))
    for i, r in enumerate(runs):
        assert "C0380" not in r["video"] and "C0392" not in r["video"]
        r["name"] = f"{r['family']}_{i:03d}"
    return runs, excl, sorted(f"{k[0]}/{k[1]:02d}" for k in allowed)


def work(r):
    import cv2, torch
    from PIL import Image
    torch.set_num_threads(4); cv2.setNumThreads(2)
    sys.path.insert(0, "$DSN_REPO/CORE")
    from deepstarnoodles.crop import StarCropper, CropConfig
    cropper = StarCropper("$DSN_REPO/MODELS/starseg_binary.pt", CropConfig(device=DEVICE))
    d = HERE / "unlab" / r["name"]; (d / "images").mkdir(parents=True, exist_ok=True)
    if (d / "frames.jsonl").exists():
        return r["name"], sum(json.loads(l)["detected"] for l in open(d / "frames.jsonl"))
    cap = cv2.VideoCapture(r["video"]); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, r["start"])
    rows = []
    for f in range(r["start"], r["stop"]):
        ok, frame = cap.read()
        if not ok:
            break
        crop = cropper.crop(frame)
        row = {"uid": f"{r['name']}_{f:05d}", "frame": f, "time_s": round(f / fps, 2), "detected": crop is not None}
        if crop is not None:
            img = Image.fromarray(crop.crop_rgb).resize((512, 512), Image.Resampling.BILINEAR)
            row["image"] = f"images/{f:05d}.png"; img.save(d / row["image"])
            row["crop"] = {"left": crop.crop_left, "top": crop.crop_top, "side": crop.crop_side, "conf": crop.confidence}
        rows.append(row)
    (d / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (d / "meta.json").write_text(json.dumps({"detector_device": DEVICE}))
    return r["name"], sum(x["detected"] for x in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_sleepy", type=int, default=40); ap.add_argument("--runs_flip", type=int, default=40)
    ap.add_argument("--len", type=int, default=40); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    runs, excl, allowed = plan(a)
    (HERE / "sources.json").write_text(json.dumps(dict(
        note="INTERNAL ONLY: unlabelled self-training input; never render or show. Health of these animals is not confirmed.",
        seed=SEED, run_len=a.len, sleepy_allowed_trial_cameras=allowed, sleepy_excluded_trial_cameras=excl,
        flip_excluded_animals=sorted(EVAL_FLIP_ANIMALS),
        flip_label_provenance="no labelled crop (train/val/test index) references the cold-box flipping videos (no session or file-name match); check is by absence",
        banned=["C0380", "C0392"], crop_pipeline="harness/extract_clips.py (StarSeg binary, CPU, StarCropper defaults, reset per run, bilinear 512)",
        runs=runs), indent=1))
    print(len(runs), "runs planned;", len(allowed), "sleepy trial-cameras allowed;", len(excl), "excluded", flush=True)
    with Pool(a.workers) as p:
        for name, n in p.imap_unordered(work, runs):
            print(name, n, flush=True)
    print("done", flush=True)
