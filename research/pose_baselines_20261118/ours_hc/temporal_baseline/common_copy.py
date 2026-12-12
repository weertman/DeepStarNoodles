"""Shared helpers for the video / downstream-measure lens (frozen analysis, 2026-11-19)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'analysis' / 'video_downstream'
sys.path.insert(0, '$DSN_REPO/CORE')

METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'dlc', 'sleap', 'armseg', 'classical']
OTHERS = METHODS[1:]
SEED = 20261119
NBOOT = 2000


def pred_path(method, split):
    if method == 'ours':
        return ROOT / 'anchor' / f'ours_{split}.json'
    return ROOT / 'methods' / method / 'final' / f'{split}_preds_base.json'


def load_arms(lst):
    out = []
    for a in lst:
        a = np.asarray(a, np.float64).reshape(-1, 2)
        if len(a) >= 2:
            out.append(a)
    return out


def resample(p, step):
    """Linear resampling along arc length every `step` (endpoint kept)."""
    p = np.asarray(p, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot <= 1e-9:
        return p[:1]
    d = np.arange(0.0, tot, step)
    if d[-1] < tot:
        d = np.append(d, tot)
    keep = np.concatenate([[True], seg > 1e-12])
    cu, pu = cum[keep], p[keep]
    return np.stack([np.interp(d, cu, pu[:, 0]), np.interp(d, cu, pu[:, 1])], 1)


def arc_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def total_turning(p):
    """Sum |delta heading| along the polyline (rad), as noodle_polylines T1.1 numerator."""
    s = np.diff(p, axis=0)
    s = s[np.linalg.norm(s, axis=1) > 1e-9]
    if len(s) < 2:
        return 0.0
    ang = np.unwrap(np.arctan2(s[:, 1], s[:, 0]))
    return float(np.abs(np.diff(ang)).sum())


def curvature(p, step=None):
    """T1.1: total turning / arc length (rad per px). step=None -> native vertices."""
    q = p if step is None else resample(p, step)
    L = arc_length(q)
    if L <= 1e-6:
        return np.nan
    return total_turning(q) / L


def curvature_smooth(p, sigma):
    """Total turning / length after identical Gaussian smoothing (sigma px along arc) of any polyline:
    resample every 1 px, gaussian_filter1d(mode='nearest'), measure on the 1-px smoothed curve."""
    from scipy.ndimage import gaussian_filter1d
    q = resample(p, 1.0)
    if len(q) < 3:
        return np.nan
    q = np.stack([gaussian_filter1d(q[:, 0], sigma, mode='nearest'), gaussian_filter1d(q[:, 1], sigma, mode='nearest')], 1)
    L = arc_length(q)
    return total_turning(q) / L if L > 1e-6 else np.nan


def chamfer(a, b):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return 0.5 * (float(np.sqrt(d2.min(1)).mean()) + float(np.sqrt(d2.min(0)).mean()))


def frame_measures(arms, origin=None, curv_step=4.0, scale=1.0, smooth=True):
    """Paper per-frame measures (T2.2-T2.4), not divided by R0 (R0 needs Hydra's support area).
    arms: base->tip polylines in 512-px crop coordinates; scale = source px per crop px (side/512, 1 for test).
    origin: body origin in crop px (default: mean of the arm bases). Lengths and fold asymmetry are returned in
    source px (x scale); curvature (total turning / length) in rad per source px, computed after resampling every
    curv_step crop px ('curv_med'), on the native vertices ('curv_med_native') and after Gaussian smoothing with
    sigma 4 / 8 source px ('curv_med_s4', 'curv_med_s8')."""
    n = len(arms)
    out = {'n': n, 'fold_asym': np.nan, 'len_iqr': np.nan, 'curv_med': np.nan, 'len_med': np.nan,
           'curv_med_native': np.nan,
           'curv_med_s4': np.nan, 'curv_med_s8': np.nan}
    if n == 0:
        out['origin'] = np.array([np.nan, np.nan])
        return out
    bases = np.array([a[0] for a in arms]); tips = np.array([a[-1] for a in arms])
    o = bases.mean(0) if origin is None else np.asarray(origin, float)
    out['origin'] = o
    out['fold_asym'] = float(np.linalg.norm(tips.mean(0) - o)) * scale
    L = np.array([arc_length(a) for a in arms]) * scale
    out['len_med'] = float(np.median(L))
    if n >= 4:
        q75, q25 = np.percentile(L, [75, 25])
        out['len_iqr'] = float(q75 - q25)
    k = np.array([curvature(a, curv_step) for a in arms]) / scale
    out['curv_med'] = float(np.nanmedian(k)) if np.isfinite(k).any() else np.nan
    kn = np.array([curvature(a, None) for a in arms]) / scale
    out['curv_med_native'] = float(np.nanmedian(kn)) if np.isfinite(kn).any() else np.nan
    for sg in (4, 8):
        ks = np.array([curvature_smooth(a, sg / scale) for a in arms]) / scale if smooth else np.full(n, np.nan)
        out[f'curv_med_s{sg}'] = float(np.nanmedian(ks)) if np.isfinite(ks).any() else np.nan
    return out
