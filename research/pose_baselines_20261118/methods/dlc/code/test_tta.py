"""Unit test for the TTA inverse maps (scalar maps and (x, y) vector fields)."""
import sys; sys.path.insert(0, "/workspace/pb/methods/dlc/code")
import torch
from predictor import _fwd_img, _inv_map, TTA_SETS
H = 6; W = 6
r, c = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
img = (r * 10 + c)[None, None]
for t, fx, fy in TTA_SETS["d4"]:
    ti = _fwd_img(img, t, fx, fy)
    # original-frame unit +x and +y vectors expressed in the transformed frame
    ok = torch.equal(_inv_map(ti, t, fx, fy, False), img)
    res = []
    for ox, oy in ((1.0, 0.0), (0.0, 1.0)):
        vx, vy = ox, oy
        if t: vx, vy = vy, vx
        if fx: vx = -vx
        if fy: vy = -vy
        v = torch.zeros(1, 1, 2, H, W); v[:, :, 0] = vx; v[:, :, 1] = vy
        res.append(_inv_map(v, t, fx, fy, True)[0, 0, :, 0, 0].tolist())
    # point check: a peak at original (row 1, col 4) must come back there
    p = torch.zeros(1, 1, H, W); p[0, 0, 1, 4] = 1
    back = _inv_map(_fwd_img(p, t, fx, fy), t, fx, fy, False)
    print((t, fx, fy), ok, res, bool(back[0, 0, 1, 4] == 1))
