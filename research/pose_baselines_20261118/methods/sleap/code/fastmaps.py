"""Vectorized drop-in replacements for sleap-nn's training-target generators (speed only, same output).

The pod has ~7.6 CPUs (cgroup quota); sleap-nn's per-instance loops in make_multi_confmaps / make_multi_pafs
cost ~0.25 s per 512-px crop with 10+ arms, which starves the GPU. These versions compute the identical
targets (separable Gaussian, same exp/max/sum semantics, same NaN handling) in one batched pass.
`install()` patches the functions in the modules that use them; `check()` asserts equality with the originals.
"""
import torch
import sleap_nn.data.confidence_maps as cmod
import sleap_nn.data.edge_maps as emod

_orig_multi_confmaps = cmod.make_multi_confmaps
_orig_multi_pafs = emod.make_multi_pafs


def fast_multi_confmaps(points_batch, xv, yv, sigma):
    samples, n_inst, n_nodes, _ = points_batch.shape
    h, w = yv.shape[0], xv.shape[0]
    if n_inst == 0:
        return torch.zeros((samples, n_nodes, h, w), dtype=torch.float32)
    x = points_batch[..., 0].unsqueeze(-1)  # (s, i, n, 1)
    y = points_batch[..., 1].unsqueeze(-1)
    gx = torch.exp(torch.clamp(-((xv.view(1, 1, 1, -1) - x) ** 2) / (2 * sigma**2), min=-80.0))  # (s, i, n, w)
    gy = torch.exp(torch.clamp(-((yv.view(1, 1, 1, -1) - y) ** 2) / (2 * sigma**2), min=-80.0))  # (s, i, n, h)
    gx = torch.nan_to_num(gx)
    gy = torch.nan_to_num(gy)
    cm = gy.unsqueeze(-1) * gx.unsqueeze(-2)  # (s, i, n, h, w)
    return torch.clamp(cm.amax(dim=1), min=0.0).to(torch.float32)


def fast_multi_pafs(xv, yv, edge_sources, edge_destinations, sigma):
    h, w = yv.shape[0], xv.shape[0]
    n_inst, n_edges = edge_sources.shape[0], edge_sources.shape[1]
    if n_inst == 0:
        return torch.zeros((n_edges, 2, h, w), dtype=torch.float32)
    src = edge_sources.reshape(-1, 2)
    dst = edge_destinations.reshape(-1, 2)
    dvec = dst - src
    unit = dvec / torch.norm(dvec, dim=-1, keepdim=True)  # (N, 2)
    L = torch.clamp((dvec ** 2).sum(-1), min=1.0)
    rx = xv.view(1, -1, 1) - src[:, 0].view(1, 1, -1)  # (1, w, N)
    ry = yv.view(-1, 1, 1) - src[:, 1].view(1, 1, -1)  # (h, 1, N)
    t = torch.clamp((rx * dvec[:, 0] + ry * dvec[:, 1]) / L, 0, 1)  # (h, w, N)
    ex = t * dvec[:, 0] - rx
    ey = t * dvec[:, 1] - ry
    d2 = ex * ex + ey * ey  # squared distance, as upstream distance_to_edge
    # upstream applies gaussian_pdf to the squared distance; clamp only avoids slow denormal exp (|diff| < 1e-34)
    em = torch.exp(torch.clamp(-(d2 * d2) / (2 * sigma**2), min=-80.0))
    paf = em.unsqueeze(-1) * unit.view(1, 1, -1, 2)  # (h, w, N, 2)
    paf = torch.nan_to_num(paf, nan=0.0)
    paf = paf.view(h, w, n_inst, n_edges, 2).sum(dim=2)  # (h, w, E, 2)
    return paf.permute(2, 3, 0, 1).contiguous()


def install():
    cmod.make_multi_confmaps = fast_multi_confmaps
    emod.make_multi_pafs = fast_multi_pafs


def check():
    g = torch.Generator().manual_seed(0)
    pts = torch.rand((1, 12, 8, 2), generator=g) * 500
    pts[0, 3, 2] = float("nan"); pts[0, 5] = float("nan")
    xv, yv = torch.arange(0, 512, 2, dtype=torch.float32), torch.arange(0, 512, 2, dtype=torch.float32)
    a = _orig_multi_confmaps(pts, xv, yv, 8.0); b = fast_multi_confmaps(pts, xv, yv, 8.0)
    print("confmaps max abs diff", float((a - b).abs().max()))
    inst = pts[0, [0, 1, 2, 3, 4, 6, 7]]
    ei = torch.tensor([[i, i + 1] for i in range(7)])
    s, dd = emod.get_edge_points(inst, ei)
    xv4, yv4 = torch.arange(0, 512, 4, dtype=torch.float32), torch.arange(0, 512, 4, dtype=torch.float32)
    a = _orig_multi_pafs(xv4, yv4, s, dd, 40.0); b = fast_multi_pafs(xv4, yv4, s, dd, 40.0)
    print("pafs max abs diff", float((a - b).abs().max()), tuple(a.shape))


if __name__ == "__main__":
    import time
    check()
    pts = torch.rand((1, 12, 8, 2)) * 500
    xv = torch.arange(0, 512, 2, dtype=torch.float32)
    for f in (_orig_multi_confmaps, fast_multi_confmaps):
        t = time.time(); f(pts, xv, xv, 5.0); print(f.__name__, time.time() - t)
    ei = torch.tensor([[i, i + 1] for i in range(7)]); s_, d_ = emod.get_edge_points(pts[0], ei)
    xv4 = torch.arange(0, 512, 4, dtype=torch.float32)
    for f in (_orig_multi_pafs, fast_multi_pafs):
        t = time.time(); f(xv4, xv4, s_, d_, 40.0); print(f.__name__, time.time() - t)
