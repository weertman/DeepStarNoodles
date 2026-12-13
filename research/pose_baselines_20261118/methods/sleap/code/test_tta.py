import sys, torch; sys.path.insert(0, '/workspace/pb/methods/sleap/code')
from predictor import _TTA
H = 64; yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(H).float(), indexing='ij')
x0, y0 = 21.3, 40.7
img = torch.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 3 ** 2)).view(1, 1, H, H)
m = lambda z: z[..., ::2, ::2]
for n in (1, 2, 4, 8):
    out = _TTA(m, n)(img)[0, 0]
    w = out / out.sum(); gx = (w * torch.arange(32).float().view(1, -1)).sum() * 2; gy = (w * torch.arange(32).float().view(-1, 1)).sum() * 2
    print(n, round(float(gx), 3), round(float(gy), 3))
