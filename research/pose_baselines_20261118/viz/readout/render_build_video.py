#!/usr/bin/env python3
"""Video: the fused network's steps building up on one frame of the flip clip, then the whole clip.

    python render_build_video.py [--uid flip_i2_00683] [--out fused_build_flip_i2.mp4]

Everything shown is a real network output read from the E22 internals (ours_hc/readout/internals/flip_i2):
all 18 dense maps, the anchor heat map, the 64 seeds (48 anchor-heat peaks + 16 tip-heat peaks), the initial
curves, both refiner steps (shapes interpolated between the dumped stages for the motion), the final score,
the tau cut, the Chamfer NMS and the output arms. Colour of curves and seeds = score (viridis, 0-0.8);
before the score step the seed heat is used, as the network has no other score for initial curves.
1920x1080, 30 fps, labels only.
"""
import argparse, json, subprocess
from pathlib import Path
import cv2, numpy as np
import matplotlib
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
INT = B / "ours_hc/readout/internals/flip_i2"
CLIP = B / "viz/clips/flip_i2"
FPS, W, H = 30, 1920, 1080
BG, INK, MUTED = (24, 24, 23), (236, 236, 230), (160, 160, 152)
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
FL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
VIR = (matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
DIV = (matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
SMAX, TAU = 0.8, 0.25
LABELS = ["support", "centreline", "dx", "dy", "progress", "mouth", "madreporite", "anus", "arm base", "arm tip"] + \
         [f"emb {i}" for i in range(8)] + ["anchor heat"]

ap = argparse.ArgumentParser()
ap.add_argument("--uid", default="flip_i2_00683"); ap.add_argument("--out", default=str(HERE / "fused_build_flip_i2.mp4"))
a = ap.parse_args()

# layout: main panel left, 19 output tiles right (5 x 4 grid), score bar bottom right
MX, MY, MS = 40, 60, 960
k = MS / 512.0
TS, GX, GY, TX0, TY0 = 158, 14, 34, 1040, 60


def tile_xy(i):
    return TX0 + (i % 5) * (TS + GX), TY0 + (i // 5) * (TS + GY)


def load(uid):
    z = np.load(INT / f"{uid}.npz")
    img = np.asarray(Image.open(str(z["image_path"])).convert("RGB"))
    return z, img


def map_rgb(z, i):
    """RGB rendering of output i (0-17 dense maps, 18 anchor heat) at its native 160x160."""
    m = z["anchor_heat"] if i == 18 else z["dense_act"][i]
    m = m.astype(np.float32)
    if i in (2, 3):                                   # dx, dy in [-1, 1]
        return DIV[np.clip(((m + 1) / 2 * 255), 0, 255).astype(np.uint8)]
    if 10 <= i <= 17:                                 # raw embedding, symmetric per-channel scale
        s = max(float(np.abs(m).max()), 1e-6)
        return DIV[np.clip(((m / s + 1) / 2 * 255), 0, 255).astype(np.uint8)]
    g = (np.sqrt(np.clip(m, 0, 1)) * 255).astype(np.uint8)   # sigmoid maps, sqrt scale
    return np.repeat(g[..., None], 3, 2)


def col(v):
    return tuple(int(c) for c in VIR[int(np.clip(v / SMAX, 0, 1) * 255)])


def dim(img, f=0.45):
    g = img.mean(2, keepdims=True)
    return np.repeat(g, 3, 2) * f


def draw_curves(canvas, cs, vals, alphas, lw=2, upto=1.0):
    """cs (n,100,2) crop px; draws on the main panel with per-curve alpha, high scores on top."""
    for i in np.argsort(vals):
        if alphas[i] <= 0.01:
            continue
        c = cs[i][: max(2, int(round(upto * len(cs[i]))))]
        pts = np.round(np.c_[MX + c[:, 0] * k, MY + c[:, 1] * k] * 4).astype(np.int32)
        if alphas[i] >= 0.99:
            cv2.polylines(canvas, [pts], False, col(vals[i]), lw, cv2.LINE_AA, shift=2)
        else:
            x0, y0 = pts.min(0) // 4 - lw - 2; x1, y1 = pts.max(0) // 4 + lw + 3
            x0, y0 = max(x0, 0), max(y0, 0)
            sub = canvas[y0:y1, x0:x1].copy()
            cv2.polylines(sub, [pts - np.array([x0, y0]) * 4], False, col(vals[i]), lw, cv2.LINE_AA, shift=2)
            canvas[y0:y1, x0:x1] = (canvas[y0:y1, x0:x1] * (1 - alphas[i]) + sub * alphas[i]).astype(np.uint8)


def draw_seeds(canvas, z, n_show, alpha=1.0):
    xy, pt, ph = z["prop_xy"], z["prop_type"], z["prop_heat"]
    lay = canvas.copy()
    for i in range(min(n_show, len(xy))):
        x, y = int(MX + xy[i, 0] * k), int(MY + xy[i, 1] * k)
        if pt[i] == 0:
            cv2.circle(lay, (x, y), 8, col(ph[i]), -1, cv2.LINE_AA); cv2.circle(lay, (x, y), 8, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            tri = np.array([[x, y - 10], [x - 9, y + 7], [x + 9, y + 7]], np.int32)
            cv2.fillPoly(lay, [tri], col(ph[i]), cv2.LINE_AA); cv2.polylines(lay, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[:] = (canvas * (1 - alpha) + lay * alpha).astype(np.uint8)


def main_bg(img, mode="crop", f=1.0, over=None, over_a=0.0):
    base = img.astype(np.float32) if mode == "crop" else dim(img.astype(np.float32), 0.5)
    if over is not None:
        base = base * (1 - over_a) + over.astype(np.float32) * over_a
    if f != 1.0:
        base = base * f
    return cv2.resize(np.clip(base, 0, 255).astype(np.uint8), (MS, MS), interpolation=cv2.INTER_LINEAR)


def score_bar(canvas):
    x0, y0, w, h = TX0, 900, 5 * (TS + GX) - GX, 22
    bar = np.repeat(VIR[None, np.linspace(0, 255, w).astype(int)], h, 0)
    canvas[y0:y0 + h, x0:x0 + w] = bar
    tx = x0 + int(TAU / SMAX * w)
    cv2.line(canvas, (tx, y0 - 6), (tx, y0 + h + 6), (255, 255, 255), 2)
    return x0, y0, w, h, tx


def compose(main, tiles, label, extra_text=(), seeds_legend=False):
    canvas = np.full((H, W, 3), BG, np.uint8)
    canvas[MY:MY + MS, MX:MX + MS] = main
    for i, t in tiles.items():
        x, y = tile_xy(i)
        canvas[y:y + TS, x:x + TS] = cv2.resize(t, (TS, TS), interpolation=cv2.INTER_LINEAR)
    x0, y0, w, h, tx = score_bar(canvas)
    return canvas, (x0, y0, w, h, tx), label, extra_text, seeds_legend, tiles


def finish(state, main_overlay_fn=None):
    canvas, (x0, y0, w, h, tx), label, extra_text, seeds_legend, tiles = state
    if main_overlay_fn:
        main_overlay_fn(canvas)
    im = Image.fromarray(canvas); d = ImageDraw.Draw(im)
    for i in tiles:
        x, y = tile_xy(i)
        d.text((x, y + TS + 5), LABELS[i], font=F, fill=INK if i in tiles else MUTED)
    if label:
        d.text((MX, 14), label, font=FL, fill=INK)
    for (tx_, ty_, s) in extra_text:
        d.text((tx_, ty_), s, font=F, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((x0, y0 + h + 10), "0", font=F, fill=MUTED); d.text((tx - 5, y0 + h + 10), "τ", font=F, fill=INK)
    d.text((x0 + w - 28, y0 + h + 10), f"{SMAX:.1f}", font=F, fill=MUTED)
    d.text((x0, y0 - 30), "score", font=F, fill=INK)
    if seeds_legend:
        lx = x0 + 200
        d.ellipse([lx, y0 - 26, lx + 14, y0 - 12], outline=(255, 255, 255)); d.text((lx + 22, y0 - 30), "anchor seed", font=F, fill=INK)
        d.polygon([(lx + 170, y0 - 12), (lx + 184, y0 - 12), (lx + 177, y0 - 27)], outline=(255, 255, 255))
        d.text((lx + 192, y0 - 30), "tip seed", font=F, fill=INK)
    return np.asarray(im)


def ease(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


z, img = load(a.uid)
maps = {i: map_rgb(z, i) for i in range(19)}
C, ph, sc, above, keep = z["curves"], z["prop_heat"], z["score"], z["above_tau"], z["keep"]
nms_removed = above & ~keep
frames = []
T = lambda s: int(round(s * FPS))

# S0 crop (1.0 s)
for f in range(T(1.0)):
    frames.append(finish(compose(main_bg(img), {}, "crop")))
# S1 18 dense maps one by one (3.0 s): main panel shows the newest map large
per = T(3.0) / 18
for f in range(T(3.0)):
    n = min(18, int(f / per) + 1); cur = n - 1
    big = cv2.resize(maps[cur], (512, 512), interpolation=cv2.INTER_LINEAR)
    a_ = ease((f - cur * per) / max(per * 0.5, 1))
    frames.append(finish(compose(main_bg(img, over=big, over_a=a_), {i: maps[i] for i in range(n)}, LABELS[cur])))
tiles18 = {i: maps[i] for i in range(18)}
# S2 anchor heat (0.6 s) then seeds pop in (1.0 s)
bigA = cv2.resize(maps[18], (512, 512), interpolation=cv2.INTER_LINEAR)
for f in range(T(0.6)):
    frames.append(finish(compose(main_bg(img, over=bigA, over_a=ease(f / T(0.4))), {**tiles18, 18: maps[18]}, "anchor heat")))
tiles = {**tiles18, 18: maps[18]}
for f in range(T(1.2)):
    n = int(64 * ease(f / T(0.9)))
    st = compose(main_bg(img, over=bigA, over_a=1.0), tiles, "64 seeds", seeds_legend=True)
    frames.append(finish(st, lambda c, n=n: draw_seeds(c, z, n)))
# S3 initial curves grow from the seeds (1.3 s), colour = seed heat
for f in range(T(1.3)):
    u = ease(f / T(1.0)); fade = 1 - ease(f / T(1.0))
    st = compose(main_bg(img, mode="dim", over=bigA, over_a=fade * 0.8), tiles, "initial curves", seeds_legend=True)
    frames.append(finish(st, lambda c, u=u, fade=fade: (draw_curves(c, C[0], ph, np.ones(64), 2, upto=max(u, 0.03)),
                                                        draw_seeds(c, z, 64, alpha=fade))))
# S4 refiner 1 and 2 (shapes interpolated between dumped stages), 1.0 s each + hold
for s, lab in ((1, "refiner 1"), (2, "refiner 2")):
    for f in range(T(1.1)):
        u = ease(f / T(0.9)); cs = C[s - 1] * (1 - u) + C[s] * u
        frames.append(finish(compose(main_bg(img, mode="dim"), tiles, lab), lambda c, cs=cs: draw_curves(c, cs, ph, np.ones(64), 2)))
# S5 colour -> final score (0.8 s)
for f in range(T(0.9)):
    u = ease(f / T(0.6)); v = ph * (1 - u) + sc * u
    frames.append(finish(compose(main_bg(img, mode="dim"), tiles, "score"), lambda c, v=v: draw_curves(c, C[2], v, np.ones(64), 2)))
# S6 tau cut (0.9 s)
for f in range(T(0.9)):
    al = np.where(above, 1.0, 1 - ease(f / T(0.6)))
    frames.append(finish(compose(main_bg(img, mode="dim"), tiles, "score ≥ τ", extra_text=[(MX + 16, MY + MS - 40, f"{int(above.sum())} / 64")]),
                         lambda c, al=al: draw_curves(c, C[2], sc, al, 2)))
# S7 NMS (1.1 s): suppressed duplicates blink, then fade
for f in range(T(1.1)):
    blink = 1.0 if (f // 4) % 2 == 0 else 0.25
    al = np.where(keep, 1.0, np.where(nms_removed, blink * (1 - ease((f - T(0.6)) / T(0.4))) if f > T(0.6) else blink, 0.0))
    frames.append(finish(compose(main_bg(img, mode="dim"), tiles, "NMS", extra_text=[(MX + 16, MY + MS - 40, f"{int(above.sum())} → {int(keep.sum())}")]),
                         lambda c, al=al: draw_curves(c, C[2], sc, al, 2)))
# S8 output arms on the crop (0.9 s)
def arms_overlay(c, zz):
    kk = zz["keep"]; cs = zz["curves"][2][kk]; ss = zz["score"][kk]
    draw_curves(c, cs, ss, np.ones(len(cs)), 4)
    for p in cs:
        cv2.circle(c, (int(MX + p[-1, 0] * k), int(MY + p[-1, 1] * k)), 6, (255, 255, 255), -1, cv2.LINE_AA)
for f in range(T(0.9)):
    frames.append(finish(compose(main_bg(img, mode="dim", over=img.astype(np.float32), over_a=ease(f / T(0.5)) * 0.6), tiles, "arms"),
                         lambda c: arms_overlay(c, z)))
build_n = len(frames)
# S9 whole clip: every frame's 19 outputs and output arms (1 video frame per clip frame)
rows = [json.loads(l) for l in open(CLIP / "frames.jsonl")]
for r in rows:
    if not r["detected"]:                 # one frame (745) has no detection: hold the previous frame
        frames.append(frames[-1]); continue
    zz, im2 = load(r["uid"])
    tl = {i: map_rgb(zz, i) for i in range(19)}
    frames.append(finish(compose(main_bg(im2, mode="dim", over=im2.astype(np.float32), over_a=0.6), tl, None,
                                 extra_text=[(MX + 16, MY + MS - 40, f"t = {r['time_s']:.1f} s")]), lambda c, zz=zz: arms_overlay(c, zz)))
# hold last frame 0.5 s
frames += [frames[-1]] * T(0.5)

proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", a.out], stdin=subprocess.PIPE)
for fr in frames:
    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
proc.stdin.close(); proc.wait()
print(json.dumps({"out": a.out, "frames": len(frames), "seconds": round(len(frames) / FPS, 2), "build_frames": build_n,
                  "uid": a.uid, "above_tau": int(above.sum()), "kept": int(keep.sum())}))
# stills for checking
for name, i in (("maps", T(3.9)), ("seeds", T(5.6)), ("refine", T(8.5)), ("nms", build_n - T(1.2)), ("play", build_n + 60)):
    Image.fromarray(frames[min(i, len(frames) - 1)]).save(HERE / f"_check_build_{name}.png")
