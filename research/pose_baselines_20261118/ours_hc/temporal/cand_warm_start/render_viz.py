#!/usr/bin/env python3
"""Side-by-side raw H9 vs warm start on the 30 worst H9 seconds (most linker events, events_h9_all.json) of the two
APPROVED clips only (flip_i2, sleepy_t04A). INTERNAL USE. Arms: H9 in one ink colour; warm start coloured by origin
(fresh proposal vs prior-derived), the only colour-coded quantity. Arm count printed per panel.

python render_viz.py runs/<cfg>  -> viz/<clip>_<cfg>.mp4, viz/<clip>_<cfg>_sheet.jpg
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).resolve().parent
ROOT = Path('$CAMPAIGN')
HARN = ROOT / 'ours_hc/temporal/harness'
EVENTS = ROOT / 'ours_hc/temporal_baseline/results/events_h9_all.json'
CLIPS = {'flip_i2': 0.5, 'sleepy_t04A': 1.0}       # approved clips only
INK = (235, 235, 235); FRESH = (60, 200, 255); PRIOR = (255, 120, 60)   # BGR: fresh = amber, prior = blue


def window(clip, dt, ev):
    fr = [json.loads(l) for l in open(ROOT / 'viz/clips' / clip / 'frames.jsonl')]
    fr = [f for f in fr if f['detected']]
    t = np.array([f['time_s'] for f in fr])
    et = np.array([e['time_s'] for e in ev if e['clip'] == clip])
    best, b0 = -1, 0
    for i in range(len(fr)):
        j = np.searchsorted(t, t[i] + 30.0)
        n = int(((et >= t[i]) & (et < t[i] + 30.0)).sum())
        if j <= len(fr) and n > best:
            best, b0 = n, i
    j = np.searchsorted(t, t[b0] + 30.0)
    return fr[b0:j], best


def draw(img, arms, cols, label):
    im = img.copy()
    for a, c in zip(arms, cols):
        p = np.round(np.asarray(a)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(im, [p], False, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.polylines(im, [p], False, c, 2, cv2.LINE_AA)
        cv2.circle(im, tuple(p[-1, 0]), 3, c, -1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (511, 30), (0, 0, 0), -1)
    cv2.putText(im, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    rd = Path(sys.argv[1]); name = rd.name
    ev = json.load(open(EVENTS)); out = HERE / 'viz'; out.mkdir(exist_ok=True)
    meta = json.load(open(rd / 'meta.json'))
    for clip, dt in CLIPS.items():
        frames, nev = window(clip, dt, ev)
        h9 = json.load(open(HARN / 'cache/h9/clips' / f'{clip}.json'))
        ws = json.load(open(rd / 'preds_clips' / f'{clip}.json'))
        tiles = []
        for f in frames:
            img = cv2.imread(str(ROOT / 'viz/clips' / clip / f['image']))
            a = h9[f['uid']]; b = ws[f['uid']]['arms']; src = meta[f['uid']]['src']
            L = draw(img, a, [INK] * len(a), f"raw H9  n={len(a)}  t={f['time_s']:.1f}s")
            R = draw(img, b, [PRIOR if s else FRESH for s in src], f"warm start  n={len(b)}  prior={sum(src)}")
            tiles.append(np.concatenate([L, np.zeros((512, 8, 3), np.uint8), R], 1))
        vp = out / f'{clip}_{name}.mp4'
        fps = 4 if dt == 0.5 else 3
        h, w = tiles[0].shape[:2]
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps),
                              '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(vp)], stdin=subprocess.PIPE)
        for t in tiles:
            p.stdin.write(t.tobytes())
        p.stdin.close(); p.wait()
        # contact sheet: 12 frames evenly spread over the window, 3 per row, downscaled
        idx = np.linspace(0, len(tiles) - 1, 12).round().astype(int)
        sm = [cv2.resize(tiles[i], (w // 2, h // 2), interpolation=cv2.INTER_AREA) for i in idx]
        rows = [np.concatenate(sm[r * 3:(r + 1) * 3], 1) for r in range(4)]
        sheet = np.concatenate(rows, 0)
        hdr = np.zeros((40, sheet.shape[1], 3), np.uint8)
        cv2.putText(hdr, f"{clip}: worst 30 s of raw H9 ({nev} H9 events), t {frames[0]['time_s']:.0f}-{frames[-1]['time_s']:.0f} s | "
                         f"left raw H9, right warm start {name} (amber fresh, blue prior-derived)", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f'{clip}_{name}_sheet.jpg'), np.concatenate([hdr, sheet], 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(clip, len(frames), 'frames', nev, 'H9 events in window ->', vp.name)


if __name__ == '__main__':
    main()
