#!/usr/bin/env python3
"""Pseudo-video accuracy guardrail: labelled VAL crops animated into short sequences with known motion.

python build_pseudo.py [--nseq 160] [--T 32] [--strength 1.0] [--out pseudo] [--only_regime rest|move] [--nproc 12]

Scene model (canonical frame = the 512-px val crop coordinates in which arms_gt is given):
  frame u = crop_t( A_t( p + D_t(p) ) )
  D_t   slow per-arm bend: each GT arm k is curled about its base by psi = phi_k(t) * s / L_k (s = arc length of the
        nearest centreline point, L_k = arm length); off-centreline pixels move with their nearest centreline point,
        weight exp(-r^2 / 2 w_k^2), w_k = max(6, 0.12 L_k) px, normalised over arms. D is evaluated on a 4-px grid and
        bilinearly interpolated for BOTH the image warp (fixed-point inverse) and the GT, so they are consistent.
  A_t   animal similarity transform about the star centre c0 (mean GT arm base): rotation theta_t, scale s_t,
        in-frame drift d_t (smooth random walks, tanh-bounded).
  crop_t synthetic detector crop box in the same virtual "source" frame as A_t: centred on the tracked star centre
        plus per-frame detector jitter, side 512 * s_t * (1 + side jitter). Exposed to candidates as
        frame['crop'] = {left, top, side} with the same meaning as on real clips (frame px * side/512 + left/top =
        virtual source px). theta_t, d_t, bend are NOT exposed.
Rendering: the dataset image is the full square source image (orig_size; no context beyond it exists), so each frame
is re-sampled from the full-resolution original (PIL bilinear to 1024 once, cv2.remap at 1024, INTER_AREA to 512);
regions outside the original are filled with the median colour of its outer ring, feathered over 6 px.
Temporal nuisances (strength k multiplies all photometric terms): smooth gain / bias / gamma drift, per-frame
flicker, a slowly moving illumination blob, Gaussian blur (walk + speed-dependent in 'move'), signal-dependent
sensor noise, per-frame JPEG re-encode (stored bytes = the frame), and in ~35% of sequences a soft occluder blob
crossing near the star for 4-16 frames (GT unchanged: occluded arms still count).
Regimes (alternating within strata): 'rest' (sleepy-like, dt 1 s: ~static geometry, tiny bend, nuisances only)
and 'move' (flip-like, dt 0.5 s: ~1 deg/frame median rotation (walk step SD 1.8 deg), 1% crop jitter with heavy tail, bend up to 0.12 rad).
Sequences: stratified by source_family x arm-count stratum (3-7 / 8-12 / 13+), one sequence per val crop,
seed 20261126. Frame 0 has identity geometry (A_0 = I, no bend, crop = original) but nuisances on.

Outputs (in --out): images/<seq>/<t>.jpg, labels.jsonl (one row per frame, GT in frame px), sequences.json.
"""
import argparse, csv, io, json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT, resample, arc_length, apply_affine  # noqa: E402
sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.paths import resolve_repo_path  # noqa: E402

SEED = 20261126
REPO = Path('$DSN_REPO')
HI = 1024                       # render resolution
GSTEP, GLO, GHI = 4.0, -96.0, 608.0   # bend grid (canonical px)

REGIMES = {
    'rest': dict(dt=1.0, rot_step=0.10, rot_bound=3.0, lsc_step=0.0005, lsc_bound=0.01, drift_step=0.1, drift_bound=3.0,
                 jit=0.001, side_jit=0.0015, side_tail=0.0, bend_step=0.002, bend_bound=0.02, blur_speed=0.0),
    'move': dict(dt=0.5, rot_step=1.8, rot_bound=25.0, lsc_step=0.003, lsc_bound=0.05, drift_step=1.0, drift_bound=15.0,
                 jit=0.008, side_jit=0.010, side_tail=0.05, bend_step=0.02, bend_bound=0.12, blur_speed=0.12),
}


def walk(rng, T, step, bound, smooth=2.0):
    """Smooth random walk starting at 0: white noise Gaussian-smoothed (sigma `smooth` frames) and rescaled by its
    theoretical SD so the per-frame increment SD is `step`; soft-bounded by bound*tanh(x/bound)."""
    inc = gaussian_filter1d(rng.normal(0, 1, T + 40), smooth)[20:20 + T] * np.sqrt(2 * np.sqrt(np.pi) * smooth) * step
    inc[0] = 0.0
    x = np.cumsum(inc)
    return bound * np.tanh(x / bound) if bound > 0 else x


def strata(rows):
    def ac(n):
        return '3-7' if n <= 7 else '8-12' if n <= 12 else '13+'
    return [f"{r['source_family']}|{ac(len(r['arms_gt']))}" for r in rows]


def choose(rows, nseq, rng):
    st = strata(rows)
    by = defaultdict(list)
    for i, s in enumerate(st):
        by[s].append(i)
    N = len(rows)
    alloc = {s: max(1, int(round(nseq * len(v) / N))) for s, v in by.items()}
    while sum(alloc.values()) > nseq:            # trim largest
        s = max(alloc, key=lambda k: alloc[k] - nseq * len(by[k]) / N); alloc[s] -= 1
    while sum(alloc.values()) < nseq:
        s = max(alloc, key=lambda k: nseq * len(by[k]) / N - alloc[k]); alloc[s] += 1
    chosen = []
    for s in sorted(by):
        idx = list(rng.permutation(by[s]))[:min(alloc[s], len(by[s]))]
        off = int(rng.integers(0, 2))
        for k, i in enumerate(idx):
            chosen.append((int(i), s, 'rest' if (k + off) % 2 == 0 else 'move'))
    return chosen


class Bend:
    """Per-arm bend field on the canonical grid; D(p, phi) bilinear-interpolated."""
    def __init__(self, arms):
        self.gx = np.arange(GLO, GHI + 1e-6, GSTEP)
        G = np.stack(np.meshgrid(self.gx, self.gx), -1).reshape(-1, 2)     # (y-major rows) x then y
        self.n = len(self.gx)
        self.W, self.S, self.V = [], [], []
        for a in arms:
            a = resample(a, 1.0); L = max(arc_length(a), 1.0)
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))])
            d, j = cKDTree(a).query(G)
            w = np.exp(-0.5 * (d / max(6.0, 0.12 * L)) ** 2)
            self.W.append(w); self.S.append(cum[j] / L); self.V.append(a[j] - a[0])
        self.W = np.array(self.W); self.S = np.array(self.S); self.V = np.array(self.V)
        self.Wn = self.W / np.maximum(1.0, self.W.sum(0, keepdims=True))

    def field(self, phi):
        """phi (K,) -> displacement grid (n, n, 2)."""
        if len(phi) == 0 or np.all(np.abs(phi) < 1e-12):
            return np.zeros((self.n, self.n, 2), np.float32)
        psi = phi[:, None] * self.S                                          # (K, G)
        c, s = np.cos(psi) - 1.0, np.sin(psi)
        vx, vy = self.V[..., 0], self.V[..., 1]
        dx = (c * vx - s * vy) * self.Wn; dy = (s * vx + c * vy) * self.Wn
        return np.stack([dx.sum(0), dy.sum(0)], -1).reshape(self.n, self.n, 2).astype(np.float32)

    def interp(self, F, p):
        """Bilinear sample of grid field F at canonical points p (M,2)."""
        u = (p[:, 0] - GLO) / GSTEP; v = (p[:, 1] - GLO) / GSTEP
        return np.stack([map_coordinates(F[..., c], [v, u], order=1, mode='constant', cval=0.0) for c in (0, 1)], 1)


def seq_params(rng, regime, T, k, n_arms):
    R = REGIMES[regime]
    th = np.radians(walk(rng, T, R['rot_step'], R['rot_bound'], 2.5)) * rng.choice([-1, 1])
    lsc = walk(rng, T, R['lsc_step'], R['lsc_bound'], 3.0)
    dr = np.stack([walk(rng, T, R['drift_step'], R['drift_bound'], 3.0) for _ in range(2)], 1)
    jit = rng.normal(0, R['jit'], (T, 2)); jit[0] = 0
    sj = rng.normal(0, R['side_jit'], T)
    tail = rng.random(T) < R['side_tail']; sj[tail] += rng.choice([-1, 1], tail.sum()) * 0.04
    sj[0] = 0
    phi = np.stack([walk(rng, T, R['bend_step'], R['bend_bound'], 2.0) for _ in range(n_arms)], 1) if n_arms else np.zeros((T, 0))
    P = dict(theta=th, lscale=lsc, drift=dr, crop_jit=jit, side_jit=sj, phi=phi)
    # photometric
    P['gain'] = walk(rng, T, 0.004 * k, 0.06 * k + 1e-9, 3.0)
    P['bias'] = walk(rng, T, 0.3 * k, 6 * k + 1e-9, 3.0)
    P['gamma'] = walk(rng, T, 0.005 * k, 0.08 * k + 1e-9, 3.0)
    P['flicker'] = rng.normal(0, 0.006 * k, T)
    P['blob_xy'] = np.stack([256 + walk(rng, T, 6, 200, 3.0) + rng.uniform(-150, 150), 256 + walk(rng, T, 6, 200, 3.0) + rng.uniform(-150, 150)], 1)
    P['blob_amp'] = 0.05 * k * np.tanh(walk(rng, T, 0.3, 2.0, 3.0) + rng.normal(0, 0.5))
    P['blob_r'] = rng.uniform(120, 260)
    base_blur = 0.6 * k / (1 + np.exp(-(walk(rng, T, 0.4, 4.0, 3.0) + rng.normal(-1, 1))))
    speed = np.abs(np.diff(np.concatenate([[th[0]], th]))) * 150          # tip speed of a 150-px arm (crop jitter is not motion)
    P['blur'] = base_blur + R['blur_speed'] * speed * min(k, 1.5)
    P['noise'] = rng.uniform(1.0, 3.0) * k
    P['jpeg'] = np.clip(rng.uniform(90 - 18 * min(k, 2), 95 - 5 * min(k, 2)) + rng.normal(0, 3, T), 30, 97).astype(int)
    P['occ'] = None
    if rng.random() < 0.35 * min(k, 1.5):
        dur = int(rng.integers(4, 17)); t0 = int(rng.integers(1, max(2, T - dur)))
        ang = rng.uniform(0, 2 * np.pi); off = rng.uniform(-120, 120, 2)
        a, b = 256 + off - 300 * np.array([np.cos(ang), np.sin(ang)]), 256 + off + 300 * np.array([np.cos(ang), np.sin(ang)])
        P['occ'] = dict(t0=t0, dur=dur, a=a.tolist(), b=b.tolist(), rx=float(rng.uniform(8, 25)), ry=float(rng.uniform(8, 25)),
                        dark=bool(rng.random() < 0.6), alpha=float(rng.uniform(0.6, 0.95)))
    return P


def frame_geometry(P, t, c0):
    """Animal affine (canonical -> virtual source) and crop box at frame t."""
    th, s = P['theta'][t], np.exp(P['lscale'][t])
    R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    tr = c0 + P['drift'][t] - R @ c0
    A = np.concatenate([R, tr[:, None]], 1)
    side = 512.0 * s * np.exp(P['side_jit'][t])
    cen = np.array([256.0, 256.0]) + P['crop_jit'][t] * 512.0      # detector tracks the star (drift not tracked)
    crop = dict(left=float(cen[0] - side / 2), top=float(cen[1] - side / 2), side=float(side))
    C = np.array([[512.0 / side, 0, -crop['left'] * 512.0 / side], [0, 512.0 / side, -crop['top'] * 512.0 / side]])
    M = np.concatenate([C[:, :2] @ A[:, :2], (C[:, :2] @ A[:, 2] + C[:, 2])[:, None]], 1)   # canonical -> frame
    return A, crop, M


def render_seq(job):
    cv2.setNumThreads(1)
    (si, row, src_path, W, regime, T, k, outdir, stratum) = job
    rng = np.random.default_rng([SEED, si])
    gt = [np.asarray(a, np.float64) for a in row['arms_gt']]
    ign = [np.asarray(p, np.float64).reshape(-1, 2) for p in (row.get('ignore') or [])]
    c0 = np.mean([a[0] for a in gt], 0) if gt else np.array([256.0, 256.0])
    P = seq_params(rng, regime, T, k, len(gt))
    P['theta'] -= P['theta'][0]; P['lscale'] -= P['lscale'][0]; P['drift'] -= P['drift'][0]; P['phi'] = P['phi'] - P['phi'][:1]
    bend = Bend(gt) if gt else None
    img = Image.open(src_path).convert('RGB')
    base = np.asarray(img.resize((HI, HI), Image.Resampling.BILINEAR)).astype(np.float32)
    ring = np.concatenate([base[:8].reshape(-1, 3), base[-8:].reshape(-1, 3), base[:, :8].reshape(-1, 3), base[:, -8:].reshape(-1, 3)])
    fill = np.median(ring, 0)
    # output grid (coarse 256 -> upsampled maps), frame px of the 512 frame
    cg = 256
    uc = (np.arange(cg) + 0.5) * (512.0 / cg) - 0.5
    UU = np.stack(np.meshgrid(uc, uc), -1).reshape(-1, 2)
    yy, xx = np.mgrid[:512, :512].astype(np.float32)
    sd = outdir / 'images' / f's{si:03d}'; sd.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(T):
        A, crop, M = frame_geometry(P, t, c0)
        Minv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
        F = bend.field(P['phi'][t]) if bend is not None else None
        q = apply_affine(Minv, UU)
        p = q.copy()
        if F is not None:
            for _ in range(5):
                p = q - bend.interp(F, p)
        mx = ((p[:, 0] + 0.5) * (HI / 512.0) - 0.5).reshape(cg, cg).astype(np.float32)
        my = ((p[:, 1] + 0.5) * (HI / 512.0) - 0.5).reshape(cg, cg).astype(np.float32)
        # coarse map is sampled at hi-res pixel centres of a 1024 output via resize
        mxh = cv2.resize(mx, (HI, HI), interpolation=cv2.INTER_LINEAR); myh = cv2.resize(my, (HI, HI), interpolation=cv2.INTER_LINEAR)
        out = cv2.remap(base, mxh, myh, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
        valid = (out[..., 0] >= 0).astype(np.float32)
        valid = cv2.GaussianBlur(valid, (0, 0), 6.0)[..., None]
        out = np.where(out >= 0, out, fill) * valid + fill * (1 - valid)
        fr = cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA)
        # photometric chain
        bl = float(P['blur'][t])
        if bl > 0.05:
            fr = cv2.GaussianBlur(fr, (0, 0), bl)
        illum = 1.0 + P['blob_amp'][t] * np.exp(-((xx - P['blob_xy'][t, 0]) ** 2 + (yy - P['blob_xy'][t, 1]) ** 2) / (2 * P['blob_r'] ** 2))
        g = np.exp(P['gain'][t]) * (1 + P['flicker'][t])
        x = np.clip(fr / 255.0, 0, 1) ** np.exp(P['gamma'][t])
        fr = x * 255.0 * g * illum[..., None] + P['bias'][t]
        o = P['occ']
        if o is not None and o['t0'] <= t < o['t0'] + o['dur']:
            f_ = (t - o['t0'] + 0.5) / o['dur']
            cx, cy = (1 - f_) * np.array(o['a']) + f_ * np.array(o['b'])
            m = np.exp(-0.5 * (((xx - cx) / o['rx']) ** 2 + ((yy - cy) / o['ry']) ** 2) ** 2) * o['alpha']
            col = np.array([20, 20, 25.0]) if o['dark'] else np.array([235, 235, 225.0])
            fr = fr * (1 - m[..., None]) + col * m[..., None]
        if P['noise'] > 0:
            sig = P['noise'] * np.sqrt(np.clip(fr, 1, 255) / 128.0)
            fr = fr + rng.normal(0, 1, fr.shape) * sig
        fr = np.clip(np.round(fr), 0, 255).astype(np.uint8)
        ext = 'png' if k == 0 else 'jpg'          # strength 0 = renderer check: lossless, no nuisances
        prm = [] if k == 0 else [cv2.IMWRITE_JPEG_QUALITY, int(P['jpeg'][t])]
        ok, enc = cv2.imencode('.' + ext, cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), prm)
        (sd / f'{t:02d}.{ext}').write_bytes(enc.tobytes())
        # ground truth in frame px
        def fwd(pts):
            pts = np.asarray(pts, np.float64)
            if F is not None:
                pts = pts + bend.interp(F, pts)
            return apply_affine(M, pts)
        rows.append(dict(uid=f's{si:03d}_{t:02d}', seq=f's{si:03d}', t=t, time_s=round(t * REGIMES[regime]['dt'], 3),
                         image=f"images/s{si:03d}/{t:02d}.{'png' if k == 0 else 'jpg'}", src_uid=row['uid'], source_family=row['source_family'],
                         split_group_id=row['split_group_id'], stratum=stratum, regime=regime, n_gt=len(gt),
                         crop=crop, M=np.round(M, 8).tolist(), phi=np.round(P['phi'][t], 5).tolist(),
                         arms_gt=[np.round(fwd(a), 3).tolist() for a in gt], ignore=[np.round(fwd(pg), 3).tolist() for pg in ign]))
    meta = dict(seq=f's{si:03d}', src_uid=row['uid'], regime=regime, stratum=stratum, c0=c0.tolist(), T=T, strength=k,
                noise=float(P['noise']), jpeg_mean=float(P['jpeg'].mean()), occ=P['occ'],
                rot_total_deg=float(np.degrees(np.ptp(P['theta']))), blur_max=float(P['blur'].max()))
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nseq', type=int, default=160); ap.add_argument('--T', type=int, default=32)
    ap.add_argument('--strength', type=float, default=1.0); ap.add_argument('--out', default='pseudo')
    ap.add_argument('--only_regime'); ap.add_argument('--nproc', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ROOT / 'data' / 'val.jsonl')]
    idx = {r['uid']: r for r in csv.DictReader(open(REPO / 'DATA/noodles_final_20261026/splits/validation_index.csv'))}
    rng = np.random.default_rng(SEED)
    chosen = choose(rows, a.nseq, rng)
    if a.only_regime:
        chosen = [c for c in chosen if c[2] == a.only_regime]
    if a.limit:
        chosen = chosen[:a.limit]
    jobs = []
    for si, (i, s, regime) in enumerate(chosen):
        r = rows[i]; ir = idx[r['uid']]
        assert [int(ir['width']), int(ir['height'])] == r['orig_size']
        jobs.append((si, r, str(resolve_repo_path(ir['image_path'])), r['orig_size'][0], regime, a.T, a.strength, out, s))
    with Pool(a.nproc) as pool:
        res = pool.map(render_seq, jobs, chunksize=1)
    with open(out / 'labels.jsonl', 'w') as f:
        for rr, _ in res:
            for x in rr:
                f.write(json.dumps(x, separators=(',', ':')) + '\n')
    json.dump(dict(seed=SEED, nseq=len(res), T=a.T, strength=a.strength, regimes=REGIMES,
                   sequences=[m for _, m in res]), open(out / 'sequences.json', 'w'), indent=1)
    print('wrote', len(res), 'sequences', sum(len(r) for r, _ in res), 'frames ->', out)


if __name__ == '__main__':
    main()
