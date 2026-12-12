"""Sanity checks: (1) the 'full' head at init reproduces the cached published tip logits; (2) losses run on a batch."""
import sys, time, torch, numpy as np
sys.path.insert(0, "."); import tiplib, evalpts
dev = "cuda"; trunk = tiplib.load_trunk(dev)
uids = [r["uid"] for r in evalpts.kp.ROWS][:8]
d = [torch.load(tiplib.B / f"ours_hc/cache_val/{u}.pt") for u in uids]
x = torch.stack([e["x"] for e in d]).to(dev).float()
f = tiplib.trunk_features(trunk, x); print("feat", tuple(f.shape))
for mode in ("full", "s4"):
    h = tiplib.TipHead(mode).to(dev); h.init_from_endpoint(trunk.endpoint_head)
    with torch.no_grad(): y = h(f).cpu()
    ref = torch.stack([e["raw"][9] for e in d])
    if mode == "full": print(mode, "max|diff| vs cached tip logits", float((y[:, 0] - ref).abs().max()), "ref std", float(ref.std()))
    else: print(mode, tuple(y.shape), "corr with ref at cell centres", float(np.corrcoef(y[:, 0].flatten(), ref[:, 1::4, 1::4].flatten())[0, 1]))
ds = tiplib.TipDS(tiplib.B / "data/train.jsonl"); t = time.time()
bt = torch.utils.data.default_collate([ds[i] for i in range(16)]); print("16 items", round(time.time() - t, 2), "s; n", bt["n"].tolist())
bt = {k: v.to(dev) for k, v in bt.items()}
ff = tiplib.trunk_features(trunk, bt["image"])
for mode, loss in (("s4", "focal"), ("full", "focal"), ("full", "mse")):
    h = tiplib.TipHead(mode).to(dev); h.init_from_endpoint(trunk.endpoint_head)
    cfg = dict(mode=mode, loss=loss, sigma=4.0 if loss == "focal" else 2.0, alpha=2, beta=4, neg_weight=1, off_weight=1, peak_weight=20,
               w_short=1, short_len=80, w_crowd=1, crowd_px=20)
    t = time.time(); l, p = tiplib.tip_loss(h(ff), bt, cfg); l.backward(); torch.cuda.synchronize()
    print(mode, loss, p, round(time.time() - t, 3), "s", "mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
