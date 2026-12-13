"""Resolution-degradation augmentation for sleap-nn training (round 5).

44% of val GT arms come from crops whose original image was < 300 px and was upsampled to 512 px; the centroid
places anchors worst there. With probability p, a training image is downscaled by a random factor in [1.5, fmax]
(area) and upscaled back (bilinear), i.e. the same blur an upsampled low-res source has. Keypoints are unchanged.
Patched into sleap_nn.data.custom_datasets.apply_intensity_augmentation, so it runs only when augmentation is on
(training), before the geometric augmentation.
"""
import random
import torch
import torch.nn.functional as F
import sleap_nn.data.custom_datasets as cd

_orig = cd.apply_intensity_augmentation


def degrade(image, fmax):
    f = random.uniform(1.5, fmax)
    x = image.float(); shp = x.shape
    x4 = x.reshape(-1, *shp[-3:]) if x.dim() >= 3 else x[None, None]
    h, w = x4.shape[-2:]
    small = F.interpolate(x4, size=(max(8, int(round(h / f))), max(8, int(round(w / f)))), mode="area")
    up = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False).reshape(shp)
    if not torch.is_floating_point(image):
        up = up.round().clamp(0, 255)
    return up.to(image.dtype)


def install(p, fmax=4.0):
    def aug(image, instances, **kw):
        if random.random() < p:
            image = degrade(image, fmax)
        return _orig(image, instances, **kw)
    cd.apply_intensity_augmentation = aug
