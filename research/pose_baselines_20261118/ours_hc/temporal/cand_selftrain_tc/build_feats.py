#!/usr/bin/env python3
"""Cache the inputs of H9's score branch (frozen trunk / neck / dense heads / arm.init / arm.refine, eval, bf16) for
every image the self-training or its evaluation needs.  See core.py.

python build_feats.py --set val|lab|pseudo|clips|unlab|eq [--device cuda:0] [--views 3] [--batch 16]

feats/<set>/: f.npy (N,64,32,243) bf16 bits as uint16, ctrl (N,64,10,2) f32, anc (N,64,2) f32, hv (N,64) f32 raw seed
logit, pt (N,64) f32, p_ref (N,64) f32 (H9's own keep prob), uids.json; plus
  lab: C (N,64,32) f16 Chamfer (64-pt curves vs <=32 GT arms of the augmented view, 1e4 pad), G (N,) int, igc (N,64) bool
       (the seed's anchor cell lies in an ignore region) - exactly what train.py's score loss needs; views = train.py's
       Augmenter (geometric + photometric + USB degradation), `--views` independent draws per train crop.
  eq:  T (N,2,3) f32 similarity view <- original crop px (p_view = T[:, :2] p + T[:, 2]), src (N,) index into unlab;
       views = build_pseudo nuisance chain at k = 1 (one random time of a 32-frame 'rest' nuisance walk, incl.
       occluder / JPEG) after a random similarity (rot <= 5 deg, shift <= 4 px, scale 0.97-1.03); uncovered border
       filled with the median colour of the outer ring, feathered over 6 px (as build_pseudo).
"""
import argparse, io, json, sys, time
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import load_h9, frozen_forward, K, P, CF, CODE  # noqa: E402
HARN = HERE.parent / "harness"
ROOT = Path("$CAMPAIGN")
FE = HERE / "feats"
SEED = 20261126


def read_rgb(p):
    p = str(p)
    if p.endswith(".jpg"):
        return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(p).convert("RGB"))


class Writer:
    def __init__(self, d, n, extra=None):
        d.mkdir(parents=True, exist_ok=True); self.d = d
        om = lambda name, dt, sh: np.lib.format.open_memmap(d / f"{name}.npy", mode="w+", dtype=dt, shape=(n,) + sh)
        self.a = dict(f=om("f", np.uint16, (K, P, CF)), ctrl=om("ctrl", np.float32, (K, 10, 2)), anc=om("anc", np.float32, (K, 2)),
                      hv=om("hv", np.float32, (K,)), pt=om("pt", np.float32, (K,)), p_ref=om("p_ref", np.float32, (K,)))
        for name, (dt, sh) in (extra or {}).items():
            self.a[name] = om(name, dt, sh)

    def put(self, i0, o, **extra):
        n = o["ctrl"].shape[0]
        self.a["f"][i0:i0 + n] = o["f"].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        for k in ("ctrl", "anc", "hv", "pt", "p_ref"):
            self.a[k][i0:i0 + n] = o[k].cpu().numpy()
        for k, v in extra.items():
            self.a[k][i0:i0 + n] = v

    def close(self, uids, meta=None):
        for v in self.a.values():
            v.flush()
        (self.d / "uids.json").write_text(json.dumps(uids))
        if meta is not None:
            (self.d / "meta.json").write_text(json.dumps(meta, indent=1))


def to_x(ims, dev):
    return torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).float().div_(255)


def plain_set(name, items, net, dev, bs):
    w = Writer(FE / name, len(items)); t0 = time.time()
    for b in range(0, len(items), bs):
        ch = items[b:b + bs]
        w.put(b, frozen_forward(net, to_x([read_rgb(p) for _, p in ch], dev)))
    w.close([u for u, _ in ch_all(items)])
    print(name, len(items), f"{time.time() - t0:.0f}s", flush=True)


def ch_all(items):
    return items


def unlab_items():
    out = []
    for d in sorted((HERE / "unlab").iterdir()):
        if not (d / "frames.jsonl").exists():
            continue
        for l in open(d / "frames.jsonl"):
            r = json.loads(l)
            if r["detected"]:
                out.append((r["uid"], str(d / r["image"])))
    return out


# ------------------------------------------------------------------ eq views
def similarity(rng):
    th = np.radians(rng.uniform(-5, 5)); s = rng.uniform(0.97, 1.03); t = rng.uniform(-4, 4, 2)
    c = 255.5
    A = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.concatenate([A, (c - A @ np.array([c, c]) + t)[:, None]], 1)


def nuisance_view(img, rng):
    """img uint8 (512,512,3) -> (view uint8, T 2x3)."""
    sys.path.insert(0, str(HARN))
    from build_pseudo import seq_params
    T = similarity(rng)
    base = img.astype(np.float32)
    ring = np.concatenate([base[:8].reshape(-1, 3), base[-8:].reshape(-1, 3), base[:, :8].reshape(-1, 3), base[:, -8:].reshape(-1, 3)])
    fill = np.median(ring, 0)
    out = cv2.warpAffine(base, T, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
    valid = cv2.GaussianBlur((out[..., 0] >= 0).astype(np.float32), (0, 0), 6.0)[..., None]
    fr = np.where(out >= 0, out, fill) * valid + fill * (1 - valid)
    Pn = seq_params(rng, "rest", 32, 1.0, 0)
    t = int(rng.integers(1, 32))
    yy, xx = np.mgrid[:512, :512].astype(np.float32)
    bl = float(Pn["blur"][t])
    if bl > 0.05:
        fr = cv2.GaussianBlur(fr, (0, 0), bl)
    illum = 1.0 + Pn["blob_amp"][t] * np.exp(-((xx - Pn["blob_xy"][t, 0]) ** 2 + (yy - Pn["blob_xy"][t, 1]) ** 2) / (2 * Pn["blob_r"] ** 2))
    g = np.exp(Pn["gain"][t]) * (1 + Pn["flicker"][t])
    x = np.clip(fr / 255.0, 0, 1) ** np.exp(Pn["gamma"][t])
    fr = x * 255.0 * g * illum[..., None] + Pn["bias"][t]
    o = Pn["occ"]
    if o is not None and o["t0"] <= t < o["t0"] + o["dur"]:
        f_ = (t - o["t0"] + 0.5) / o["dur"]
        cx, cy = (1 - f_) * np.array(o["a"]) + f_ * np.array(o["b"])
        m = np.exp(-0.5 * (((xx - cx) / o["rx"]) ** 2 + ((yy - cy) / o["ry"]) ** 2) ** 2) * o["alpha"]
        col = np.array([20, 20, 25.0]) if o["dark"] else np.array([235, 235, 225.0])
        fr = fr * (1 - m[..., None]) + col * m[..., None]
    if Pn["noise"] > 0:
        sig = Pn["noise"] * np.sqrt(np.clip(fr, 1, 255) / 128.0)
        fr = fr + rng.normal(0, 1, fr.shape) * sig
    fr = np.clip(np.round(fr), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(Pn["jpeg"][t])])
    fr = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return fr, T.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--views", type=int, default=3); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    dev = torch.device(a.device); torch.cuda.set_device(dev)
    net, _ = load_h9(dev)
    bs = a.batch
    if a.set == "val":
        rows = [json.loads(l) for l in open(ROOT / "data" / "val.jsonl")]
        plain_set("val", [(r["uid"], ROOT / "data" / r["image"]) for r in rows], net, dev, bs)
    elif a.set == "pseudo":
        rows = [json.loads(l) for l in open(HARN / "pseudo" / "labels.jsonl")]
        plain_set("pseudo", [(r["uid"], HARN / "pseudo" / r["image"]) for r in rows], net, dev, bs)
    elif a.set == "clips":
        sys.path.insert(0, str(HARN))
        from common import available_clips, clip_frames
        for c in available_clips():
            plain_set(f"clip_{c}", [(f["uid"], f["image_abs"]) for f in clip_frames(c)], net, dev, bs)
    elif a.set == "unlab":
        plain_set("unlab", unlab_items(), net, dev, bs)
    elif a.set == "eq":
        items = unlab_items(); V = a.views; n = len(items) * V
        rng = np.random.default_rng([SEED, 7])
        w = Writer(FE / "eq", n, {"T": (np.float32, (2, 3)), "src": (np.int32, ())}); t0 = time.time(); uids = []
        jobs = [(i, v) for i in range(len(items)) for v in range(V)]
        for b in range(0, n, bs):
            ims, Ts, src = [], [], []
            for i, v in jobs[b:b + bs]:
                im, T = nuisance_view(read_rgb(items[i][1]), rng)
                ims.append(im); Ts.append(T); src.append(i); uids.append(f"{items[i][0]}_v{v}")
            w.put(b, frozen_forward(net, to_x(ims, dev)), T=np.stack(Ts), src=np.array(src, np.int32))
            if b % 1600 == 0:
                print("eq", b, n, f"{time.time() - t0:.0f}s", flush=True)
        w.close(uids, dict(views=V, seed=[SEED, 7]))
        print("eq", n, f"{time.time() - t0:.0f}s", flush=True)
    elif a.set == "lab":
        sys.path.insert(0, str(CODE))
        from data import load_split, Augmenter, build_targets
        from net import chamfer_matrix, S
        TR = load_split("train", dense=True)
        N0 = len(TR["rows"]); V = a.views; n = N0 * V
        rng = np.random.default_rng([SEED, 3]); torch.manual_seed(SEED)
        aug = Augmenter(dev); B64 = net.arm.B64
        w = Writer(FE / "lab", n, {"C": (np.float16, (K, 32)), "G": (np.int16, ()), "igc": (np.bool_, (K,)), "src": (np.int32, ())})
        order = np.concatenate([rng.permutation(N0) for _ in range(V)]); uids = []; t0 = time.time(); gmax = 0
        for b in range(0, n, bs):
            idx = np.sort(order[b:b + bs]); Nb = len(idx)
            A, t = aug.params(Nb, rng)
            x = torch.from_numpy(TR["imgs"][idx]).to(dev).permute(0, 3, 1, 2).float() / 255
            x = aug.warp(x, A, t); x = aug.photometric(x, rng, TR["native"][idx])
            ign = None
            if any(j in TR["ign"] for j in idx):
                ign = torch.zeros(Nb, 1, S, S, device=dev)
                for k, j in enumerate(idx):
                    if j in TR["ign"]:
                        ign[k, 0] = torch.from_numpy(TR["ign"][j].copy()).to(dev).float()
            u8 = torch.from_numpy(np.ascontiguousarray(TR["dense"][idx])).to(dev)
            ins8 = torch.from_numpy(np.ascontiguousarray(TR["inst"][idx])).to(dev)
            _, _, ig = aug.dense(u8, ins8, ign, A, t)
            c = (S - 1) / 2
            tarms = [[(p - c) @ A[k].T + c + t[k] for p in TR["arms"][j]] for k, j in enumerate(idx)]
            tg = build_targets(tarms)
            o = frozen_forward(net, x)
            Gw = 128
            igG = (F.adaptive_max_pool2d(ig, Gw)[:, 0] > 0).float()
            cell = ((o["anc"] + 0.5) / (S / Gw) - 0.5).round().long().clamp(0, Gw - 1)
            igc = (igG[torch.arange(Nb, device=dev)[:, None], cell[..., 1], cell[..., 0]] > 0).cpu().numpy()
            ptsB = torch.einsum("pm,nkmc->nkpc", B64, o["ctrl"])
            C = np.full((Nb, K, 32), 1e4, np.float16); G = np.zeros(Nb, np.int16)
            for k in range(Nb):
                g = tg[k]; gk = min(len(g), 32); gmax = max(gmax, len(g)); G[k] = gk
                if gk:
                    C[k, :, :gk] = chamfer_matrix(ptsB[k], torch.from_numpy(g[:gk]).to(dev)).cpu().numpy().astype(np.float16)
            w.put(b, o, C=C, G=G, igc=igc, src=idx.astype(np.int32))
            uids += [TR["rows"][j]["uid"] for j in idx]
            if b % 1600 == 0:
                print("lab", b, n, f"{time.time() - t0:.0f}s", flush=True)
        w.close(uids, dict(views=V, seed=[SEED, 3], gmax=gmax))
        print("lab", n, f"{time.time() - t0:.0f}s gmax {gmax}", flush=True)


if __name__ == "__main__":
    main()
