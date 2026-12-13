"""Side-by-side raw H9 vs smooth_gap on the 30 worst H9 seconds of the two APPROVED clips (flip_i2, sleepy_t04A).
INTERNAL USE. Window = the contiguous 30-s stretch with the most H9 link events (harness linker).
Arms are coloured by track id (raw H9: the same ICP linker with no smoothing and no bridges); gap-filled arms are thin.
python render.py RESULTS_NAME   (reads results/RESULTS_NAME/preds_clips/<clip>.json and its filled flags)"""
import json, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402
from runlib import HERE, CACHE, clip_frames, clip_cfg, E  # noqa: E402
import pickle  # noqa: E402
import cand  # noqa: E402

APPROVED = ('flip_i2', 'sleepy_t04A')


def colour(i):
    rng = np.random.default_rng(int(i) * 7919 + 13)
    h = rng.integers(0, 180)
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def draw(img, arms, ids, filled, label):
    im = img.copy()
    for p, i, fl in zip(arms, ids, filled):
        q = np.round(np.asarray(p)).astype(np.int32)
        cv2.polylines(im, [q], False, colour(i), 1 if fl else 2, cv2.LINE_AA)
        cv2.circle(im, tuple(q[-1]), 3, colour(i), -1, cv2.LINE_AA)
    cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    name = sys.argv[1]
    out = HERE / 'viz'; out.mkdir(exist_ok=True)
    idx = pickle.load(open(HERE / 'cache' / 'prep_index_bj1.pkl', 'rb'))
    full = json.load(open(HERE / 'results' / name / 'preds_full.json'))     # with filled flags
    with Pool(16) as pool:
        for clip in APPROVED:
            fr = clip_frames(clip); cfg = clip_cfg(clip)
            R = E.clip_units(json.load(open(CACHE / 'h9' / 'clips' / f'{clip}.json')), clip, pool)
            ev = np.zeros(len(fr)); ev[R['trans']] = R['ev_all']
            wl = int(round(30 / cfg['dt']))
            sums = np.convolve(ev, np.ones(wl), 'valid')
            s0 = int(np.argmax(sums)); win = list(range(s0, min(len(fr), s0 + wl + 1)))
            P = runlib._load(idx[('clip', clip)])
            raw, _ = cand.smooth_unit(P, dict(mode='none', recon='delta', G=0))
            meth = full[clip]
            frames_out = []
            for t in win:
                f = fr[t]; img = cv2.imread(f['image_abs'])
                a = raw[t]; m = meth[f['uid']]
                L = draw(img, a['arms'], a['ids'], [False] * len(a['arms']), f"H9 raw  n={len(a['arms'])}")
                Rr = draw(img, m['arms'], m['ids'], m['filled'], f"smooth_gap  n={len(m['arms'])}")
                pan = np.concatenate([L, np.full((512, 6, 3), 255, np.uint8), Rr], 1)
                cv2.putText(pan, f"{clip} t={f['time_s']:.1f}s  H9 events {int(ev[t]) if t < len(ev) else 0}", (8, 504),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                frames_out.append(pan)
            d = out / f'{clip}_frames'; d.mkdir(exist_ok=True)
            for k, pan in enumerate(frames_out):
                cv2.imwrite(str(d / f'{k:04d}.png'), pan)
            fps = 4 if cfg['dt'] == 1.0 else 6
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(d / '%04d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out / f'{clip}_worst30s.mp4')], check=True)
            pick = np.linspace(0, len(frames_out) - 1, 12).round().astype(int)
            small = [cv2.resize(frames_out[k], (515, 256), interpolation=cv2.INTER_AREA) for k in pick]
            rows = [np.concatenate(small[r * 3:(r + 1) * 3], 1) for r in range(4)]
            cv2.imwrite(str(out / f'{clip}_worst30s_contact.jpg'), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
            for p in d.glob('*.png'):
                p.unlink()
            d.rmdir()
            print(clip, 'window frames', win[0], win[-1], 'time', fr[win[0]]['time_s'], fr[win[-1]]['time_s'], 'H9 events', int(sums[s0]))


if __name__ == '__main__':
    main()
