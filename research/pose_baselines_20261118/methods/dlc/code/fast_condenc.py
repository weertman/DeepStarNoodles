"""GPU version of DLC 3.0.2's CTD condition encoding (CondPreNet.forward + StackedKeypointEncoder).

DLC draws every condition keypoint as a 255 delta in a (B, 256, 256, K) float64 numpy array, blurs each image with
cv2.GaussianBlur (kernel 15x15, sigma 0 -> 2.6, BORDER_REFLECT_101), rescales each image so its max is 255, and
copies the result to the GPU, all in the training process on the CPU (~130 MB per batch of 32). Here the same deltas
are drawn on the GPU and blurred with the same separable kernel (cv2.getGaussianKernel) and reflect-101 padding,
then normalised per image. Checked against the original by test_fast_condenc.py.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from deeplabcut.pose_estimation_pytorch.models.backbones import cond_prenet as _cp
from deeplabcut.pose_estimation_pytorch.models.modules.kpt_encoders import StackedKeypointEncoder, out_of_bounds_keypoints

_orig_forward = _cp.CondPreNet.forward


def encode_gpu(enc, keypoints, size, device):
    kpts = np.array(keypoints, copy=True)
    kpts[keypoints[..., 2] <= 0] = 0
    kpts[kpts[..., 2] > 0, 2] = 2
    kpts = np.nan_to_num(kpts)
    oob = out_of_bounds_keypoints(kpts, enc.img_size)
    if np.sum(oob) > 0:
        kpts[oob] = 0
    kpts = kpts.astype(int)
    B, K, _ = kpts.shape
    H, W = size
    b, j = np.nonzero(kpts[..., 2] > 0)
    x = kpts[b, j, 0] - 1
    y = kpts[b, j, 1] - 1
    x = np.where(x < 0, x + W, x); y = np.where(y < 0, y + H, y)   # numpy index -1 wraps, as in the original
    hm = torch.zeros((B, K, H, W), device=device, dtype=torch.float32)
    if len(b):
        hm[torch.as_tensor(b, device=device), torch.as_tensor(j, device=device),
           torch.as_tensor(y, device=device), torch.as_tensor(x, device=device)] = 255.0
    kh, kw = enc.kernel_size
    gy = torch.as_tensor(cv2.getGaussianKernel(kh, 0).ravel(), device=device, dtype=torch.float32)
    gx = torch.as_tensor(cv2.getGaussianKernel(kw, 0).ravel(), device=device, dtype=torch.float32)
    t = hm.reshape(B * K, 1, H, W)
    t = F.pad(t, (kw // 2, kw // 2, 0, 0), mode="reflect")
    t = F.conv2d(t, gx.view(1, 1, 1, kw))
    t = F.pad(t, (0, 0, kh // 2, kh // 2), mode="reflect")
    t = F.conv2d(t, gy.view(1, 1, kh, 1))
    t = t.reshape(B, K, H, W)
    am = t.amax(dim=(1, 2, 3), keepdim=True)
    t = torch.where(am > 0, t / torch.where(am > 0, am, torch.ones_like(am)) * 255.0, t)
    return t


def fast_forward(self, x, cond_kpts):
    if not isinstance(self.cond_enc, StackedKeypointEncoder):
        return _orig_forward(self, x, cond_kpts)
    if isinstance(cond_kpts, torch.Tensor):
        cond_kpts = cond_kpts.detach().cpu().numpy()
    cond_hm = encode_gpu(self.cond_enc, cond_kpts.squeeze(1), x.size()[2:], x.device)
    x0 = self.rgb_preNet(x)
    x1 = self.cond_preNet(cond_hm)
    return self.backbone(x0 + x1)


_cp.CondPreNet.forward = fast_forward
